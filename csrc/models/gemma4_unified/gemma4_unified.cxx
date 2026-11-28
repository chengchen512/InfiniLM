#include "../../global_state/forward_context.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/StreamGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>

namespace infinilm::models::gemma4_unified {
using backends::AttentionBackend;
using config::ModelConfig;
using engine::distributed::RankInfo;
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

namespace {
// ATen uses its CUDA API for MetaX. All borrowed storage is owned by the LM
// runtime; the stream guard orders provider kernels, cache writes and sampling.
at::Tensor borrow(Tensor x) {
    if (x->device().type() != runtime::Device::Type::kMetax) {
        throw std::invalid_argument("Gemma4Unified requires MetaX device tensors");
    }
    at::ScalarType dtype;
    switch (x->dtype()) {
    case DataType::kBFloat16:
        dtype = at::kBFloat16;
        break;
    case DataType::kInt64:
        dtype = at::kLong;
        break;
    case DataType::kInt32:
        dtype = at::kInt;
        break;
    default:
        throw std::invalid_argument("Unsupported Gemma4Unified tensor dtype");
    }
    const auto &shape = x->shape();
    const auto &strides = x->strides();
    return at::from_blob(x->data(), std::vector<int64_t>(shape.begin(), shape.end()),
                         std::vector<int64_t>(strides.begin(), strides.end()),
                         at::TensorOptions().device(at::kCUDA, x->device().index()).dtype(dtype));
}

Tensor publish(Runtime &r, const at::Tensor &x) {
    runtime::Shape shape(x.sizes().begin(), x.sizes().end());
    auto result = Tensor::empty(r, shape, DataType::kBFloat16);
    borrow(result).copy_(x);
    return result;
}

// Matches Transformers Gemma4UnifiedRMSNorm, including the FP32 scale.
at::Tensor rms(const at::Tensor &x, double eps, const Tensor &weight = {}) {
    auto f = x.to(at::kFloat);
    auto normalized = f * (f.pow(2).mean(-1, true) + eps).pow(-0.5);
    if (weight) {
        normalized = normalized * borrow(weight).to(at::kFloat);
    }
    return normalized.to(x.scalar_type());
}

struct Geometry {
    int64_t dim, kv_heads;
    double theta, proportion;
};

struct Rotary {
    at::Tensor cos, sin;
    Rotary(const Geometry &g, const at::Tensor &positions) {
        const int64_t pairs = static_cast<int64_t>(g.dim * g.proportion / 2);
        auto exponent = at::arange(0, 2 * pairs, 2, positions.options()).to(at::kFloat) / g.dim;
        auto inv = at::pow(g.theta, exponent).reciprocal();
        if (pairs < g.dim / 2) {
            inv = at::cat({inv, at::zeros({g.dim / 2 - pairs}, inv.options())});
        }
        auto angles = positions.reshape({-1, 1}).to(at::kFloat) * inv;
        angles = at::cat({angles, angles}, -1).unsqueeze(1);
        cos = angles.cos().to(at::kBFloat16);
        sin = angles.sin().to(at::kBFloat16);
    }
    at::Tensor apply(const at::Tensor &x) const {
        const auto halves = x.chunk(2, -1);
        return x * cos + at::cat({-halves[1], halves[0]}, -1) * sin;
    }
};

struct Layer {
    bool sliding;
    Tensor input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, scalar;
    Tensor q, k, v, o, q_norm, k_norm, gate, up, down;
};

at::Tensor causal_mask(const at::Tensor &positions, int64_t past, int64_t length, int64_t window) {
    int64_t start = window ? std::max<int64_t>(0, past - window + 1) : 0;
    auto keys = at::arange(start, past + length, positions.options()).unsqueeze(0);
    auto queries = at::arange(past, past + length, positions.options()).unsqueeze(1);
    auto invalid = keys > queries;
    if (window) {
        invalid = invalid.logical_or(keys <= queries - window);
    }
    return invalid;
}

// A sliding layer retains at most one window. Clone the needed old tiles before
// overwriting wrapped slots. Global layers use ordinary contiguous positions.
at::Tensor update_cache(const at::Tensor &slots, const at::Tensor &current,
                        int64_t past, int64_t window, bool retain_prefix) {
    const int64_t length = current.size(2), capacity = slots.size(2);
    if (!window || retain_prefix) {
        slots.narrow(2, past, length).copy_(current);
        const int64_t begin = window ? std::max<int64_t>(0, past - window + 1) : 0;
        return slots.narrow(2, begin, past + length - begin);
    }
    int64_t keep = std::min(past, window - 1);
    auto all = current;
    if (keep) {
        const int64_t first_slot = (past - keep) % capacity;
        const int64_t first_count = std::min(keep, capacity - first_slot);
        std::vector<at::Tensor> parts{slots.narrow(2, first_slot, first_count)};
        if (keep > first_count) {
            parts.push_back(slots.narrow(2, 0, keep - first_count));
        }
        parts.push_back(current);
        all = at::cat(parts, 2);
    }
    const int64_t count = std::min(capacity, length);
    const int64_t slot = (past + length - count) % capacity;
    const int64_t first = std::min(count, capacity - slot);
    slots.narrow(2, slot, first).copy_(current.narrow(2, length - count, first));
    if (first < count) {
        slots.narrow(2, 0, count - first).copy_(current.narrow(2, length - count + first, count - first));
    }
    return all;
}

std::shared_ptr<ModelConfig> configure(std::shared_ptr<ModelConfig> cfg) {
    auto &root = cfg->get_config_json();
    const auto text = root.at("text_config");
    if (text.at("model_type") != "gemma4_unified_text" || text.at("hidden_activation") != "gelu_pytorch_tanh"
        || text.value("num_kv_shared_layers", 0) || text.value("enable_moe_block", false)
        || text.value("attention_bias", false) || text.value("hidden_size_per_layer_input", 0)
        || text.value("use_double_wide_mlp", false) || text.at("use_bidirectional_attention") == "all"
        || !text.value("tie_word_embeddings", true)) {
        throw std::invalid_argument("Unsupported Gemma4Unified text architecture");
    }
    for (const auto &[name, value] : text.items()) {
        if (!root.contains(name)) {
            root[name] = value;
        }
    }
    if (text.at("layer_types").size() != text.at("num_hidden_layers").get<size_t>()) {
        throw std::invalid_argument("Gemma4Unified layer_types length mismatch");
    }
    return cfg;
}
} // namespace

class Gemma4Unified final : public InfinilmModel {
    Tensor embedding_, norm_;
    std::vector<Layer> layers_;
    Geometry local_{}, global_{};
    int64_t heads_, window_, max_position_;
    double eps_, cap_;
    bool retain_prefix_;
    mutable int64_t next_position_ = 0;

public:
    Gemma4Unified(Runtime &r, std::shared_ptr<ModelConfig> cfg, const RankInfo &rank,
                  AttentionBackend backend, const layers::moe::EPConfig &) {
        model_config_ = cfg;
        if (r.device().type() != runtime::Device::Type::kMetax || rank.world_size != 1
            || backend != AttentionBackend::STATIC_ATTN || cfg->get_dtype() != DataType::kBFloat16
            || cfg->get_kv_cache_dtype() != DataType::kBFloat16) {
            throw std::invalid_argument("Gemma4Unified text requires single-device BF16 MetaX static attention");
        }
        const auto &root = cfg->get_config_json();
        retain_prefix_ = root.value("infinilm_retain_static_prefix", true);
        const auto &text = root.at("text_config");
        const size_t hidden = text.at("hidden_size"), ff = text.at("intermediate_size");
        heads_ = text.at("num_attention_heads");
        window_ = text.at("sliding_window");
        max_position_ = text.at("max_position_embeddings");
        eps_ = text.at("rms_norm_eps");
        cap_ = text.at("final_logit_softcapping");
        const bool tied_kv = text.at("attention_k_eq_v");
        const auto &rope = text.at("rope_parameters");
        const auto &lr = rope.at("sliding_attention"), &gr = rope.at("full_attention");
        local_ = {text.at("head_dim"), text.at("num_key_value_heads"), lr.at("rope_theta"), 1.0};
        global_ = {text.at("global_head_dim"), tied_kv ? text.at("num_global_key_value_heads") : text.at("num_key_value_heads"),
                   gr.at("rope_theta"), gr.at("partial_rotary_factor")};
        if (lr.at("rope_type") != "default" || gr.at("rope_type") != "proportional" || window_ <= 0
            || max_position_ <= 0 || !hidden || !ff || heads_ <= 0 || eps_ <= 0 || cap_ <= 0) {
            throw std::invalid_argument("Invalid Gemma4Unified geometry or rotary configuration");
        }
        for (const auto &g : {local_, global_}) {
            if (g.kv_heads <= 0 || heads_ % g.kv_heads || g.dim <= 0 || g.dim % 2 || g.theta <= 0 || g.proportion <= 0 || g.proportion > 1) {
                throw std::invalid_argument("Invalid Gemma4Unified attention head geometry");
            }
        }
        const auto bind = [&](const std::string &key, runtime::Shape shape) {
            return bind_weight(key, weights::Weight(r, shape, DataType::kBFloat16));
        };
        const std::string prefix = "model.language_model.";
        embedding_ = bind(prefix + "embed_tokens.weight", {text.at("vocab_size").get<size_t>(), hidden});
        norm_ = bind(prefix + "norm.weight", {hidden});
        for (const auto &kind : text.at("layer_types")) {
            if (kind != "sliding_attention" && kind != "full_attention") {
                throw std::invalid_argument("Unknown Gemma4Unified layer type");
            }
            Layer l;
            l.sliding = kind == "sliding_attention";
            const auto &g = l.sliding ? local_ : global_;
            const size_t d = g.dim, q = heads_ * d, kv = g.kv_heads * d;
            const auto p = prefix + "layers." + std::to_string(layers_.size()) + ".";
            l.input_norm = bind(p + "input_layernorm.weight", {hidden});
            l.post_attn_norm = bind(p + "post_attention_layernorm.weight", {hidden});
            l.pre_ffn_norm = bind(p + "pre_feedforward_layernorm.weight", {hidden});
            l.post_ffn_norm = bind(p + "post_feedforward_layernorm.weight", {hidden});
            l.scalar = bind(p + "layer_scalar", {1});
            l.q = bind(p + "self_attn.q_proj.weight", {q, hidden});
            l.k = bind(p + "self_attn.k_proj.weight", {kv, hidden});
            if (l.sliding || !tied_kv) {
                l.v = bind(p + "self_attn.v_proj.weight", {kv, hidden});
            }
            l.o = bind(p + "self_attn.o_proj.weight", {hidden, q});
            l.q_norm = bind(p + "self_attn.q_norm.weight", {d});
            l.k_norm = bind(p + "self_attn.k_norm.weight", {d});
            l.gate = bind(p + "mlp.gate_proj.weight", {ff, hidden});
            l.up = bind(p + "mlp.up_proj.weight", {ff, hidden});
            l.down = bind(p + "mlp.down_proj.weight", {hidden, ff});
            layers_.push_back(std::move(l));
        }
        // The official conditional-generation checkpoint also contains the patch
        // frontend and modality projectors. Bind their real shapes for strict loading.
        const auto &vision = root.at("vision_config");
        const size_t patch = vision.at("model_patch_size"), pixels = 3 * patch * patch;
        const size_t width = vision.at("mm_embed_dim");
        const std::string vp = "model.vision_embedder.";
        bind(vp + "patch_dense.weight", {width, pixels});
        bind(vp + "patch_dense.bias", {width});
        bind(vp + "pos_embedding", {vision.at("mm_posemb_size").get<size_t>(), 2, width});
        for (const std::string k : {"weight", "bias"}) {
            bind(vp + "patch_ln1." + k, {pixels});
            bind(vp + "patch_ln2." + k, {width});
            bind(vp + "pos_norm." + k, {width});
        }
        bind("model.embed_vision.embedding_projection.weight", {hidden, vision.at("output_proj_dims").get<size_t>()});
        bind("model.embed_audio.embedding_projection.weight", {hidden, root.at("audio_config").at("output_proj_dims").get<size_t>()});
    }

    void reset_cache(const cache::CacheConfig *cfg, global_state::ForwardContext &ctx,
                     AttentionBackend backend, const RankInfo &rank) override {
        cache::validate_backend_cache_config(cfg, backend);
        if (!cfg) {
            ctx.kv_cache_vec.clear();
            cache_config_.reset();
            return;
        }
        auto sc = dynamic_cast<const cache::StaticKVCacheConfig *>(cfg);
        if (!sc || sc->max_batch_size() != 1) {
            throw std::invalid_argument("Gemma4Unified currently supports a single static cache row");
        }
        size_t limit = sc->max_cache_len();
        if (limit == 0 || limit == std::numeric_limits<size_t>::max()) {
            limit = max_position_;
        }
        if (limit > static_cast<size_t>(max_position_)) {
            throw std::invalid_argument("Gemma4Unified cache exceeds max_position_embeddings");
        }
        auto &r = ctx.require_runtime();
        std::vector<Tensor> cache;
        for (const auto &l : layers_) {
            const auto &g = l.sliding ? local_ : global_;
            size_t capacity = l.sliding && !retain_prefix_ ? std::min(limit, static_cast<size_t>(window_)) : limit;
            cache.push_back(cache::StaticKVCache::create_layer_kv_cache(
                                r, rank, g.dim, g.dim, g.kv_heads, g.kv_heads, max_position_, DataType::kBFloat16,
                                cache::StaticKVCacheConfig(1, capacity))
                                ->view({2, static_cast<size_t>(g.kv_heads), capacity, static_cast<size_t>(g.dim)}));
        }
        cache_config_ = cfg->unique_copy();
        ctx.kv_cache_vec = std::move(cache);
        next_position_ = 0;
    }

    Output forward(const Input &input, global_state::ForwardContext &ctx) const override {
        auto &r = ctx.require_runtime();
        r.assertOwnerThread();
        if (input.pixel_values || input.image_grid_thw || input.target_hidden_states || !input.input_ids || !input.position_ids
            || r.isGraphRecording() || ctx.kv_cache_vec.size() != layers_.size()) {
            throw std::invalid_argument("Gemma4Unified requires eager text inputs, position IDs and a static cache");
        }
        auto &meta = ctx.attn_metadata;
        if (meta.static_decode_recordable) {
            *meta.static_decode_recordable = false;
        }
        if (!meta.first_past_sequence_length || !meta.first_total_sequence_length) {
            throw std::invalid_argument("Gemma4Unified requires static sequence lengths");
        }
        c10::InferenceMode inference;
        c10::StreamGuard stream(c10::cuda::getStreamFromExternal(r.stream(), r.device().index()));
        auto ids = borrow(*input.input_ids);
        auto positions = borrow(*input.position_ids).reshape({-1});
        const int64_t length = ids.numel(), past = *meta.first_past_sequence_length;
        const auto limit = static_cast<const cache::StaticKVCacheConfig &>(*cache_config_).max_cache_len();
        if (ids.dim() != 2 || ids.size(0) != 1 || length == 0 || positions.numel() != length
            || past + length > max_position_ || (limit && static_cast<size_t>(past + length) > limit)
            || static_cast<size_t>(past + length) != *meta.first_total_sequence_length) {
            throw std::invalid_argument("Gemma4Unified token and cache lengths disagree");
        }
        if (past && (!retain_prefix_ ? past != next_position_ : past > next_position_)) {
            throw std::invalid_argument("Gemma4Unified requested a KV prefix that is no longer resident");
        }
        next_position_ = 0;
        const Rotary local_rope(local_, positions), global_rope(global_, positions);
        auto local_mask = causal_mask(positions, past, length, window_);
        auto global_mask = causal_mask(positions, past, length, 0);
        auto table = borrow(embedding_);
        // HF first rounds the embedding multiplier to the checkpoint dtype.
        auto scale = at::full({}, std::sqrt(table.size(1)), table.options());
        auto x = at::embedding(table, ids) * scale;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto &l = layers_[i];
            const auto &g = l.sliding ? local_ : global_;
            const auto &rope = l.sliding ? local_rope : global_rope;
            auto h = rms(x, eps_, l.input_norm);
            const auto project = [&](const Tensor &weight, int64_t heads) {
                return at::linear(h, borrow(weight)).view({1, length, heads, g.dim});
            };
            auto q = rope.apply(rms(project(l.q, heads_), eps_, l.q_norm)).transpose(1, 2);
            auto raw_k = project(l.k, g.kv_heads);
            auto k = rope.apply(rms(raw_k, eps_, l.k_norm)).transpose(1, 2);
            auto v = rms(l.v ? project(l.v, g.kv_heads) : raw_k, eps_).transpose(1, 2);
            // Our single-row ring layout has no shared physical page stride across layers.
            auto cache = borrow(ctx.kv_cache_vec[i]).unsqueeze(1);
            const auto repeat = [&](const at::Tensor &t) {
                return t.unsqueeze(2).expand({1, g.kv_heads, heads_ / g.kv_heads, t.size(2), g.dim}).reshape({1, heads_, t.size(2), g.dim});
            };
            k = repeat(update_cache(cache[0], k, past, l.sliding ? window_ : 0, retain_prefix_));
            v = repeat(update_cache(cache[1], v, past, l.sliding ? window_ : 0, retain_prefix_));
            // Gemma4Unified uses unit QK scale for both attention types.
            auto scores = at::matmul(q, k.transpose(-2, -1));
            scores.masked_fill_(l.sliding ? local_mask : global_mask, -std::numeric_limits<float>::infinity());
            auto prob = at::softmax(scores, -1, at::kFloat).to(q.scalar_type());
            auto attn = at::matmul(prob, v).transpose(1, 2).contiguous().view({1, length, heads_ * g.dim});
            x = x + rms(at::linear(attn, borrow(l.o)), eps_, l.post_attn_norm);
            h = rms(x, eps_, l.pre_ffn_norm);
            auto gated = at::gelu(at::linear(h, borrow(l.gate)), "tanh") * at::linear(h, borrow(l.up));
            x = (x + rms(at::linear(gated, borrow(l.down)), eps_, l.post_ffn_norm)) * borrow(l.scalar);
        }
        x = rms(x, eps_, norm_);
        auto out = input.sample_all_positions ? x : x.narrow(1, length - 1, 1);
        auto logits = (at::linear(out, table) / cap_).tanh() * cap_;
        Output output{publish(r, logits), publish(r, x)};
        next_position_ = past + length;
        return output;
    }
};

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, Gemma4Unified, configure);
} // namespace infinilm::models::gemma4_unified
