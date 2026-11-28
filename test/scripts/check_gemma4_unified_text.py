"""Compare Gemma4Unified native greedy generation to fixed HF text references."""

import argparse
import json
from pathlib import Path

from infinilm import LLM, SamplingParams
from infinilm import _core as core
from infinilm._safetensors_mmap import SafeTensorsMmap
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def verdict(case, prompt_ids, generated):
    expected = case["generated_ids"]
    same_prompt = prompt_ids == case["input_ids"]
    return {
        "id": case["id"],
        "prompt_tokens": len(prompt_ids),
        "prompt_ids_match": same_prompt,
        "generated_ids": generated,
        "first_token_match": generated[:1] == expected[:1],
        "match": same_prompt and generated == expected,
        **({} if generated == expected else {"expected_ids": expected}),
    }


def replay_ids(model_dir, cases, capacity):
    engine = InferEngine(
        str(model_dir),
        device=core.device("metax", 0),
        cache_config=StaticKVCacheConfig(1, capacity),
        retain_static_prefix=False,
    )
    keys = set(engine.state_dict_keyname())
    stored = set()
    for path in model_dir.glob("*.safetensors"):
        with SafeTensorsMmap(str(path)) as shard:
            if stored.intersection(shard.tensors):
                raise ValueError(f"Duplicate checkpoint names in {path}")
            stored.update(shard.tensors)
    if stored != keys:
        raise ValueError(
            f"missing={sorted(keys - stored)}, unexpected={sorted(stored - keys)}"
        )
    load_model_state_dict_by_file(engine, str(model_dir), engine.dtype)
    yield {
        "weights": len(keys),
        "max_position_embeddings": engine.hf_config["text_config"][
            "max_position_embeddings"
        ],
        "cache_capacity": capacity,
        "entry_point": "InferEngine.generate",
    }
    for case in cases:
        ids = core.from_list([case["input_ids"]], dtype=core.int64)
        output = engine.generate(
            ids, GenerationConfig(max_new_tokens=case["max_new_tokens"], top_k=1)
        )
        yield verdict(
            case, case["input_ids"], [int(step.to_numpy()[0]) for step in output]
        )


def replay_chat(model_dir, cases, capacity):
    model = LLM(
        str(model_dir),
        device="metax",
        dtype="bfloat16",
        cache_type="static",
        max_cache_len=capacity,
        enable_prefix_caching=True,
    )
    try:
        yield {"cache_capacity": capacity, "entry_point": "LLM.generate"}
        for case in cases:
            result = model.generate(
                messages=[{"role": "user", "content": case["prompt"]}],
                sampling_params=SamplingParams(
                    max_tokens=case["max_new_tokens"], top_k=1
                ),
                use_tqdm=False,
            )[0]
            yield verdict(case, result.prompt_token_ids, result.outputs[0].token_ids)
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", help="Case ID in replay order (repeatable)"
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start from user messages with static prefix caching",
    )
    args = parser.parse_args()
    cases = [
        json.loads(p.read_text())
        for p in sorted(args.reference.glob("text-*/result.json"))
    ]
    if args.case:
        by_id = {c["id"]: c for c in cases}
        if not set(args.case).issubset(by_id):
            parser.error("unknown reference case")
        cases = [by_id[name] for name in args.case]
    elif len(cases) < 20 or not any(len(c["input_ids"]) > 1024 for c in cases):
        parser.error(
            "expected at least 20 fixed text cases including a sliding-window crossing"
        )
    capacity = max(len(c["input_ids"]) + c["max_new_tokens"] for c in cases)
    replay = replay_chat if args.chat else replay_ids
    failures = 0
    with args.report.open("w", encoding="utf-8") as report:
        for row in replay(args.model, cases, capacity):
            failures += row.get("match") is False
            line = json.dumps(row, ensure_ascii=False)
            print(line, flush=True)
            print(line, file=report, flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
