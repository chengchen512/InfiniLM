# Gemma4Unified text inference on MetaX

The native `gemma4_unified` model loads the official BF16 conditional-generation
checkpoint. It binds the safetensors names directly, including the modality
projectors, and shares the input embedding with the output projection. The text
path implements the decoder from Transformers' `Gemma4UnifiedTextModel` in C++.
MACA's ATen kernels run on the InfiniLM worker's external stream. The model
requires single-device eager static attention with one active cache row.

## Build

Use matching InfiniRT/InfiniOps and MACA PyTorch installations. In the usual
InfiniLM build environment, set the following variable before configuring and
building the Python extension:

```sh
export INFINILM_METAX_TORCH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')"
export LD_LIBRARY_PATH="$INFINILM_METAX_TORCH/lib:${LD_LIBRARY_PATH:-}"
xmake f -y -m release --cxx11-abi=1
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
```

The tested C500 image uses MACA 3.7.1.5 and torch 2.8.0+metax3.7.1.3 (C++11 ABI).
Other InfiniLM builds can omit `INFINILM_METAX_TORCH`.

## Text generation

```python
from infinilm import LLM, SamplingParams

llm = LLM(model_path, device="metax", dtype="bfloat16", cache_type="static",
          max_cache_len=2048, enable_prefix_caching=False)
try:
    result = llm.generate(messages=[{"role": "user", "content": "What is 17 + 28?"}],
                          sampling_params=SamplingParams(top_k=1, max_tokens=32))
    print(result[0].outputs[0].text)
finally:
    llm.close()
```

The configured positional limit is 262144. Set the allocated cache length for
the intended request. Sliding layers keep a 1024-token ring when cross-request
prefix caching is off. When it is on they retain earlier slots so the static
scheduler can resume a shorter prefix after a long request. Global layers keep
the full requested cache length. Eager prefill materializes attention scores.

## Replay the fixed Hugging Face references

```sh
python test/scripts/check_gemma4_unified_text.py \
  --model /data/models/gemma-4-12B-it \
  --reference /data/stage2/runs/reference \
  --report /data/stage3/text-results.jsonl
```

Each `text-*/result.json` supplies the rendered chat's input IDs, token budget
and expected generated IDs. The script checks physical checkpoint names against
the registered engine keys and compares every generated ID including EOS.

Pass `--chat` to start with the original user messages and compare both the
tokenized chats and completions via `LLM.generate`. Repeated `--case` arguments
can exercise prefix reuse in a chosen order. The sampling path applies the
checkpoint's generation-time suppressed token IDs to a separate score tensor.
