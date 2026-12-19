"""Stage 4 (v0.2.1) 快速多域量化精度回归套件（Fast Multi-Domain Regression）：
覆盖 4 段代表性语料（英文技术、中文技术、Python 代码、数学推理），严格按 token 加权
计算整体语料困惑度 corpus_ppl = exp(sum(NLL) / sum(N_tokens))，并报告 Token 级 KL 散度、
Top-1 吻合率与 cand_top1_in_ref_top5 命中率。
"""
import gc
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from mini_infer.loader import load_model

CORPUS = {
    "en_tech": (
        "Modern large language model inference is split into compute-bound prefill and memory-bandwidth-bound "
        "autoregressive decoding. During decoding, each generated token requires streaming the entire set of "
        "active model weights and accumulated key-value caches from HBM into on-chip SRAM. Group-wise 4-bit "
        "weight quantization compresses weights to roughly 4.25 bits per parameter, reducing HBM traffic nearly "
        "fourfold when fused with on-chip dequantization kernels. Combined with CUDA Graphs via torch.compile "
        "to eliminate CPU launch overhead and speculative decoding to amortize weight loads across multiple "
        "verified tokens, consumer 8GB GPUs can serve 7-billion-parameter models above 100 tokens per second."
    ),
    "zh_tech": (
        "现代大语言模型推理可分为预填充和自回归解码两个阶段。在解码阶段，模型每生成一个词元都需要将全部活跃参数"
        "以及历史键值缓存从显存搬运至片上高速缓存，因此性能主要受限于显存带宽而非算力峰值。通过将线性层权重按"
        "128 维分组压缩至 4 比特非对称整数，并与片上融合矩阵乘算子结合，不仅可将 7B 参数量模型的显存占用压缩至"
        "5 GB 以内，还能突破半精度带宽天花板。在长上下文场景下，分块预填充可消除一次性词表投影造成的数 GB 峰值"
        "显存爆炸，配合 INT8 键值缓存量化即可在 8 GB 消费级笔记本显卡上稳定支持 16K 上下文长度。"
    ),
    "python_code": (
        "from collections import OrderedDict\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.cache: OrderedDict[int, int] = OrderedDict()\n\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.cache:\n"
        "            return -1\n"
        "        self.cache.move_to_end(key)\n"
        "        return self.cache[key]\n\n"
        "    def put(self, key: int, value: int) -> None:\n"
        "        if key in self.cache:\n"
        "            self.cache.move_to_end(key)\n"
        "        self.cache[key] = value\n"
        "        if len(self.cache) > self.capacity:\n"
        "            self.cache.popitem(last=False)\n"
    ),
    "math_gsm8k": (
        "Question: A bookstore sells notebooks for $4 each and pens for $1.50 each. "
        "Maya buys 6 notebooks and 8 pens, and uses a 10% discount coupon on her total purchase. "
        "How much does she pay?\n"
        "Solution: First, calculate the cost of 6 notebooks: 6 * $4 = $24. "
        "Next, calculate the cost of 8 pens: 8 * $1.50 = $12. "
        "The subtotal before the discount is $24 + $12 = $36. "
        "A 10% discount on $36 is 0.10 * $36 = $3.60. "
        "Subtracting the discount gives $36 - $3.60 = $32.40. Therefore, Maya pays $32.40."
    ),
}


@dataclass
class QualityRow:
    model: str
    mode: str
    weight_mib: float
    total_tokens: int
    ppl_en: float
    ppl_zh: float
    ppl_code: float
    ppl_math: float
    corpus_ppl: float              # 严格按 token 加权: exp(sum(NLL) / sum(N))
    kl_vs_ref: float
    top1_agree_pct: float
    cand_top1_in_ref_top5_pct: float


@torch.inference_mode()
def eval_model_logits(model, tokenizer):
    ppls: dict[str, float] = {}
    logits_map: dict[str, torch.Tensor] = {}
    total_nll = 0.0
    total_tokens = 0
    for domain, text in CORPUS.items():
        ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        n_tok = targets.numel()
        nll_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
        ).item()
        ppls[domain] = math.exp(nll_sum / n_tok)
        total_nll += nll_sum
        total_tokens += n_tok
        logits_map[domain] = logits[0].cpu()
    corpus_ppl = math.exp(total_nll / total_tokens)
    return ppls, corpus_ppl, total_tokens, logits_map


def compare_distributions(ref_map, cand_map) -> tuple[float, float, float]:
    total_kl, total_t1, total_t5, total_n = 0.0, 0.0, 0.0, 0
    for domain in CORPUS:
        ref = ref_map[domain]
        cand = cand_map[domain]
        n = ref.shape[0]
        log_p = F.log_softmax(ref, dim=-1)
        p = log_p.exp()
        log_q = F.log_softmax(cand, dim=-1)
        total_kl += (p * (log_p - log_q)).sum(dim=-1).sum().item()

        ref_top1 = ref.argmax(dim=-1)
        cand_top1 = cand.argmax(dim=-1)
        total_t1 += (ref_top1 == cand_top1).float().sum().item()

        ref_top5 = ref.topk(5, dim=-1).indices
        total_t5 += (ref_top5 == cand_top1.unsqueeze(-1)).any(dim=-1).float().sum().item()
        total_n += n
    return total_kl / total_n, (total_t1 / total_n) * 100.0, (total_t5 / total_n) * 100.0


def run_suite(model_path: Path, modes: list[tuple[str, str, str | None]]) -> list[QualityRow]:
    model_name = model_path.name
    rows: list[QualityRow] = []
    ref_logits = None

    for label, quant, qlmh in modes:
        gc.collect()
        torch.cuda.empty_cache()
        model, tok, stats = load_model(model_path, quant=quant, quant_lm_head=qlmh, device="cuda")
        ppls, corpus_ppl, total_tokens, logits_map = eval_model_logits(model, tok)
        if ref_logits is None:
            ref_logits = logits_map
            kl, t1, t5 = 0.0, 100.0, 100.0
        else:
            kl, t1, t5 = compare_distributions(ref_logits, logits_map)

        row = QualityRow(
            model=model_name,
            mode=label,
            weight_mib=round(stats.weight_mib, 1),
            total_tokens=total_tokens,
            ppl_en=round(ppls["en_tech"], 3),
            ppl_zh=round(ppls["zh_tech"], 3),
            ppl_code=round(ppls["python_code"], 3),
            ppl_math=round(ppls["math_gsm8k"], 3),
            corpus_ppl=round(corpus_ppl, 3),
            kl_vs_ref=round(kl, 4),
            top1_agree_pct=round(t1, 1),
            cand_top1_in_ref_top5_pct=round(t5, 1),
        )
        rows.append(row)
        print(
            f"  [{model_name} | {label:16s}] CorpusPPL={row.corpus_ppl:6.3f} (N={total_tokens}) "
            f"[EN={row.ppl_en:.2f}, ZH={row.ppl_zh:.2f}, Code={row.ppl_code:.2f}, Math={row.ppl_math:.2f}] | "
            f"KL={row.kl_vs_ref:.4f} | Top1={row.top1_agree_pct:.1f}% | Top1∈RefTop5={row.cand_top1_in_ref_top5_pct:.1f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def main():
    models_root = PROJECT_ROOT / "models"
    all_rows: list[QualityRow] = []

    print("=== Fast Multi-Domain Quantization Quality Regression (Token-Weighted Corpus PPL + KL) ===", flush=True)
    for m_name, modes in [
        ("Qwen2.5-0.5B-Instruct", [("BF16 (ref)", "bf16", None), ("INT8", "int8", None), ("INT4 (BF16 head)", "int4", None)]),
        ("Qwen2.5-3B-Instruct", [("BF16 (ref)", "bf16", None), ("INT8", "int8", None), ("INT4 (BF16 head)", "int4", None)]),
        ("Qwen2.5-7B-Instruct", [("INT4 (BF16 head)", "int4", None), ("INT4 (INT4 head)", "int4", "int4")]),
    ]:
        p = models_root / m_name
        if p.exists():
            all_rows.extend(run_suite(p, modes))

    out_path = PROJECT_ROOT / "reports" / "quality_bench.json"
    out_path.write_text(json.dumps([asdict(r) for r in all_rows], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
