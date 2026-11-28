#pragma once

#include "runtime/tensor.hpp"

namespace infinilm::engine {

// Make generation scores without modifying the raw logits returned by forward.
infinilm::runtime::Tensor suppress_generation_tokens(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &logits,
    const std::vector<int64_t> &tokens);

// One request composition for the rank worker.
void sample_request_token(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor indices,
    infinilm::runtime::Tensor logits, float random_value,
    float top_p, int top_k, float temperature);

} // namespace infinilm::engine
