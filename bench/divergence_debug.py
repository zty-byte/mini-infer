"""3B-INT4 分叉根因隔离诊断脚本（bench/divergence_debug.py）。

隔离比较以下 5 条前向路径在相同 Prompt 下的首次分叉位置与 Eager Static 重放 Top-5 Logits：
  A. Eager Dynamic (M=1)
  B. Eager Static (M=1)
  C. Compiled Static (M=1)   <-- spec_bench.py 中 ref_tokens 的来源！
  D. Speculative (Compiled Draft + Compiled Target Verify M=4/6)
  E. Speculative (Eager Draft + Eager Target Verify M=4/6)
从而精确分离“torch.compile 融合归约序” vs “M>1 并行验证宽度” vs “缓存模式”各自的真实贡献。
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model
from mini_infer.speculative.decoder import SpeculativeDecoder

PROMPTS = {
    "code_python": (
        "Write a clean Python implementation of binary search and merge sort with type annotations "
        "and docstrings:\n\n```python\n"
    ),
    "tech_explain": (
        "Explain step by step how FlashAttention reduces GPU HBM memory traffic using tiling "
        "and online softmax:"
    ),
    "structured_summary": (
        "Summarize the following technical points into a numbered checklist:\n"
        "- Weight-only INT4 quantization packs two 4-bit integers into one uint8 byte.\n"
        "- Group-wise scaling with group_size=128 preserves accuracy with 4.25 bits per weight.\n"
        "- Speculative decoding uses a small draft model to propose K tokens and a target model to verify in parallel.\n"
        "- Rejection sampling guarantees mathematically identical output distributions.\n\nChecklist:\n1."
    ),
}


def first_diff(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return len(a)


@torch.inference_mode()
def main():
    models = PROJECT_ROOT / "models"
    target, tok_t, _ = load_model(models / "Qwen2.5-3B-Instruct", quant="int4", device="cuda")
    draft, tok_d, _ = load_model(models / "Qwen2.5-0.5B-Instruct", quant="int4", device="cuda")

    e_dyn = InferenceEngine(target, cache_mode="dynamic", max_cache_len=512, compile_decode=False)
    e_sta = InferenceEngine(target, cache_mode="static", max_cache_len=512, compile_decode=False)
    e_cmp = InferenceEngine(target, cache_mode="static", max_cache_len=512, compile_decode=True)
    e_cmp.warmup(prompt_len=32, decode_steps=4)

    spec_eager = SpeculativeDecoder(
        draft, target, max_cache_len=512, draft_cache_mode="static", target_cache_mode="static",
        compile_draft=False, compile_target_verify=False, draft_tokenizer=tok_d, target_tokenizer=tok_t,
    )
    spec_comp = SpeculativeDecoder(
        draft, target, max_cache_len=512, draft_cache_mode="static", target_cache_mode="static",
        compile_draft=True, compile_target_verify=True, draft_tokenizer=tok_d, target_tokenizer=tok_t,
    )
    spec_comp.warmup(prompt_len=32, gamma=5)

    report = {}
    print("=== 3B-INT4 Divergence Isolation Diagnosis (128 tokens) ===", flush=True)
    for task, text in PROMPTS.items():
        ids = tok_t(text, return_tensors="pt").input_ids.to("cuda")
        t_edyn = e_dyn.generate(ids, max_new_tokens=128).token_ids
        t_esta = e_sta.generate(ids, max_new_tokens=128).token_ids
        t_ecmp = e_cmp.generate(ids, max_new_tokens=128).token_ids
        t_segr = spec_eager.generate(ids, max_new_tokens=128, gamma=5, temperature=0.0).token_ids
        t_scmp = spec_comp.generate(ids, max_new_tokens=128, gamma=5, temperature=0.0).token_ids

        # 关键对照矩阵：逐对找首次分叉位置（128 表示 100% 一致）
        pairs = {
            "eager_dyn_vs_eager_static": first_diff(t_edyn, t_esta),
            "eager_static_vs_compiled_m1": first_diff(t_esta, t_ecmp),
            "eager_static_vs_spec_eager": first_diff(t_esta, t_segr),
            "eager_static_vs_spec_compiled": first_diff(t_esta, t_scmp),
            "compiled_m1_vs_spec_compiled": first_diff(t_ecmp, t_scmp),
            "spec_eager_vs_spec_compiled": first_diff(t_segr, t_scmp),
        }

        # 在 compiled_m1 vs spec_compiled 首次分叉处记录精确 Top-5 logits
        div_pos = pairs["compiled_m1_vs_spec_compiled"]
        top5_info = None
        if div_pos < 128:
            # 用 Eager Static 重放到分叉前一步，查看 Top-5 logits 间隔
            c = e_sta.new_cache()
            l0 = e_sta.prefill(ids, c)
            p_len = ids.shape[1]
            cur_logits = l0
            for step in range(div_pos):
                tok_step = torch.tensor([[t_ecmp[step]]], dtype=torch.long, device="cuda")
                cur_logits = e_sta.decode_one(tok_step, p_len + step, c)
            vals, idxs = cur_logits[0].topk(5)
            top5_info = {
                "div_pos": div_pos,
                "compiled_m1_tok": [t_ecmp[div_pos], tok_t.decode([t_ecmp[div_pos]])],
                "spec_compiled_tok": [t_scmp[div_pos], tok_t.decode([t_scmp[div_pos]])],
                "eager_static_tok": [t_esta[div_pos], tok_t.decode([t_esta[div_pos]])],
                "top5": [[int(i), tok_t.decode([int(i)]), round(float(v), 4)] for v, i in zip(vals, idxs)],
            }

        report[task] = {"first_diff_positions": pairs, "div_detail": top5_info}
        print(f"\n[{task}]", flush=True)
        for k, v in pairs.items():
            print(f"  {k:32s}: {v}/128", flush=True)
        if top5_info:
            print(f"  At pos={div_pos}: top5={top5_info['top5'][:3]}", flush=True)
            print(
                f"    eager_static={top5_info['eager_static_tok']}, "
                f"compiled_m1={top5_info['compiled_m1_tok']}, "
                f"spec_compiled={top5_info['spec_compiled_tok']}",
                flush=True,
            )

    out_path = PROJECT_ROOT / "reports" / "divergence_debug_3b.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
