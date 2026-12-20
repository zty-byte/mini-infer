"""CPU-only unit & contract test suite for CI (no GPU or downloaded weights required).

Covers:
1. Per-channel symmetric INT8 quantization (bias/no-bias, zero-row safety, error bound)
2. Group-wise asymmetric INT4 PyTorch backend (4.25 bit/w packing, zero/const-row safety, error bound)
3. StaticInt8KVCache & Int8KVCache (Transformers 5.x nested kwargs, stale-data guard, multi-layer fast path, O(1) rollback)
4. Vectorized Rejection Sampling (60k-sample TV proof < 0.01 + 21/21 deterministic multi-step branches + batched top-p)
5. Loader API positional contract (untie_lm_head kw-only + TypeError) & benchmark gen_len >= 2 guards
"""
import inspect
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from bench.baseline_bench import run_once as baseline_run_once
from bench.quant_bench import bench_one_config
from mini_infer.chat_utils import IncrementalTextDecoder, build_trimmed_prompt_ids
from mini_infer.kv_cache import Int8KVCache, StaticInt8KVCache
from mini_infer.loader import load_model
from mini_infer.quant.int4 import Int4QuantLinear
from mini_infer.quant.int8 import Int8QuantLinear
from mini_infer.speculative.decoder import logits_to_probs, rejection_sample_batch


def _assert_raises(exc_type, fn, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} ({msg}), but nothing was raised")


@torch.inference_mode()
def test_int8_cpu() -> None:
    print("[CPU Test 1] Per-Channel INT8 quantization...")
    torch.manual_seed(0)
    for use_bias in (True, False):
        lin = nn.Linear(256, 128, bias=use_bias, dtype=torch.bfloat16)
        lin.weight.data[0].zero_()
        qlin = Int8QuantLinear.from_linear(lin)
        x = torch.randn(2, 16, 256, dtype=torch.bfloat16)
        ref = lin(x)
        out = qlin(x)
        rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8)
        assert torch.isfinite(out).all()
        assert rel_l2.item() < 0.015, f"INT8 rel_l2={rel_l2.item():.5f}"
    print("  PASS")


@torch.inference_mode()
def test_int4_pytorch_cpu() -> None:
    print("[CPU Test 2] Group-wise INT4 PyTorch bit-packing backend (gs=128)...")
    torch.manual_seed(1)
    for use_bias in (True, False):
        lin = nn.Linear(512, 256, bias=use_bias, dtype=torch.bfloat16)
        lin.weight.data[0].zero_()
        lin.weight.data[1].fill_(0.25)
        qlin = Int4QuantLinear.from_linear(lin, group_size=128, backend="pytorch")
        orig_bytes = lin.weight.numel() * lin.weight.element_size()
        quant_bytes = sum(
            b.numel() * b.element_size()
            for name, b in qlin.named_buffers()
            if name != "bias" and b is not None
        )
        bits_per_w = quant_bytes * 8.0 / lin.weight.numel()
        assert abs(bits_per_w - 4.25) < 0.05, f"bits_per_w={bits_per_w}"

        x = torch.randn(2, 8, 512, dtype=torch.bfloat16)
        ref = lin(x)
        out = qlin(x)
        rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8)
        assert torch.isfinite(out).all()
        assert rel_l2.item() < 0.08, f"INT4 rel_l2={rel_l2.item():.5f}"
    print("  PASS")


@torch.inference_mode()
def test_kv_cache_cpu() -> None:
    print("[CPU Test 3] StaticInt8KVCache multi-layer nested-kwargs guard & O(1) rollback...")
    cache = StaticInt8KVCache(num_hidden_layers=4, max_cache_len=16)
    dyn = Int8KVCache(num_hidden_layers=4)

    k0 = torch.randn(1, 2, 3, 16, dtype=torch.bfloat16)
    v0 = torch.randn(1, 2, 3, 16, dtype=torch.bfloat16)
    pos0 = torch.tensor([0, 1, 2], dtype=torch.long)

    # Simulate real Transformers 5.x call chain: cache.update(..., layer_idx, kwargs={"cache_position": pos})
    for layer_idx in range(4):
        ks, vs = cache.update(k0, v0, layer_idx, kwargs={"cache_position": pos0})
        kd, vd = dyn.update(k0, v0, layer_idx)
        assert torch.equal(ks, kd) and torch.equal(vs, vd)
    assert cache.get_seq_length() == 3

    # Stale-data / jump-write / negative position traps via nested kwargs
    k1 = torch.randn(1, 2, 1, 16, dtype=torch.bfloat16)
    v1 = torch.randn(1, 2, 1, 16, dtype=torch.bfloat16)
    _assert_raises(
        ValueError,
        lambda: cache.update(k1, v1, 0, kwargs={"cache_position": torch.tensor([6])}),
        "nested kwargs jump pos=6",
    )
    _assert_raises(
        ValueError,
        lambda: cache.update(k1, v1, 0, kwargs={"cache_position": torch.tensor([-1])}),
        "nested kwargs negative pos=-1",
    )
    assert cache.get_seq_length() == 3

    # Zero-reallocation append & O(1) rollback replay exactness
    orig_ptr = cache.layers[0].keys.data_ptr()
    pos3 = torch.tensor([3], dtype=torch.long)
    saved_k, saved_v = None, None
    for layer_idx in range(4):
        ks, vs = cache.update(k1, v1, layer_idx, kwargs={"cache_position": pos3})
        if layer_idx == 0:
            saved_k, saved_v = ks.clone(), vs.clone()
    assert cache.layers[0].keys.data_ptr() == orig_ptr
    assert cache.get_seq_length() == 4

    cache.crop(-1)
    assert cache.get_seq_length() == 3
    for layer_idx in range(4):
        ks, vs = cache.update(k1, v1, layer_idx, kwargs={"cache_position": pos3})
        if layer_idx == 0:
            assert torch.equal(ks, saved_k) and torch.equal(vs, saved_v)

    # Reset stale-data jump write guard + shape mismatch + over-crop
    cache.reset()
    assert cache.get_seq_length() == 0
    _assert_raises(
        ValueError,
        lambda: cache.update(k1, v1, 0, kwargs={"cache_position": torch.tensor([2])}),
        "post-reset jump pos=2",
    )
    k_b2 = torch.randn(2, 2, 1, 16, dtype=torch.bfloat16)
    _assert_raises(
        ValueError,
        lambda: cache.update(k_b2, k_b2, 0, kwargs={"cache_position": torch.tensor([0])}),
        "batch size mismatch B=2",
    )
    _assert_raises(ValueError, lambda: cache.crop(-5), "over-crop")
    _assert_raises(ValueError, lambda: cache.crop(1), "positive crop")
    print("  PASS")


@torch.inference_mode()
def test_speculative_rejection_cpu() -> None:
    print("[CPU Test 4] Vectorized Rejection Sampling (60k TV proof + 21/21 multi-step branches)...")
    # Batched logits_to_probs with top_p
    logits = torch.randn(4, 32)
    probs = logits_to_probs(logits, temperature=0.8, top_p=0.9)
    assert probs.shape == (4, 32)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)

    # 60,000-sample statistical distribution equivalence proof
    gen = torch.Generator(device="cpu").manual_seed(2026)
    p_true = torch.tensor([0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02], dtype=torch.float32)
    q_draft = torch.tensor([0.05, 0.10, 0.40, 0.20, 0.05, 0.10, 0.05, 0.05], dtype=torch.float32)
    q_2d = q_draft.unsqueeze(0)
    p_2d = torch.stack([p_true, p_true], dim=0)

    n_samples = 60_000
    counts = torch.zeros(len(p_true), dtype=torch.long)
    accepted_cnt = 0
    for _ in range(n_samples):
        d_tok = torch.multinomial(q_draft, 1, generator=gen)
        n_acc, next_tok = rejection_sample_batch(d_tok, q_2d, p_2d, generator=gen)
        if n_acc == 1:
            accepted_cnt += 1
            out_tok = int(d_tok.item())
        else:
            out_tok = next_tok
        counts[out_tok] += 1

    p_emp = counts.float() / n_samples
    tv_dist = 0.5 * (p_emp - p_true).abs().sum().item()
    expected_acc = torch.minimum(p_true, q_draft).sum().item()
    emp_acc = accepted_cnt / n_samples
    assert abs(emp_acc - expected_acc) < 0.01, f"acc={emp_acc:.4f} vs {expected_acc:.4f}"
    assert tv_dist < 0.01, f"tv_dist={tv_dist:.5f}"

    # 21/21 deterministic multi-step rejection & bonus branches (K=2,3,5,7)
    det_gen = torch.Generator(device="cpu").manual_seed(12345)
    vocab = 8
    cases = 0
    for k in (2, 3, 5, 7):
        for rej_idx in range(k + 1):
            draft_ids = torch.zeros(k, dtype=torch.long)
            q_k = torch.zeros((k, vocab), dtype=torch.float32)
            p_k = torch.zeros((k + 1, vocab), dtype=torch.float32)
            for i in range(k):
                if i < rej_idx:
                    draft_ids[i] = 1
                    q_k[i, 1] = 1.0
                    p_k[i, 1] = 1.0
                else:
                    draft_ids[i] = 2
                    q_k[i, 2] = 1.0
                    p_k[i, 5] = 1.0
            p_k[k, 7] = 1.0
            n_acc, next_tok = rejection_sample_batch(draft_ids, q_k, p_k, generator=det_gen)
            if rej_idx < k:
                assert n_acc == rej_idx and next_tok == 5
            else:
                assert n_acc == k and next_tok == 7
            cases += 1
    assert cases == 21
    print(f"  PASS (TV={tv_dist:.5f}, acc={emp_acc:.4f}/{expected_acc:.4f}, 21/21 branches)")


def test_api_contracts_and_reports_cpu() -> None:
    print("[CPU Test 5] Loader positional contract, benchmark gen_len guards & reports JSON validity...")
    sig = inspect.signature(load_model)
    params = list(sig.parameters.values())
    pos_names = [p.name for p in params if p.kind != inspect.Parameter.KEYWORD_ONLY]
    kw_names = [p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY]
    assert pos_names == [
        "model_path", "quant", "group_size", "int4_backend", "quant_lm_head", "device", "dtype"
    ], f"Unexpected positional params: {pos_names}"
    assert kw_names == ["untie_lm_head"], f"Unexpected kw-only params: {kw_names}"

    _assert_raises(TypeError, lambda: load_model("dummy", untie_lm_head="cuda"), "non-bool untie_lm_head")
    _assert_raises(ValueError, lambda: load_model("dummy", quant="fp4"), "invalid quant")
    _assert_raises(
        ValueError,
        lambda: bench_one_config("dummy", "t", "int4", "tinygemm", None, "dynamic", False, 16, 1, 1, 300.0),
        "quant_bench gen_len=1",
    )
    _assert_raises(
        ValueError,
        lambda: baseline_run_once(None, torch.zeros((1, 4), dtype=torch.long), 1),
        "baseline_bench gen_len=1",
    )

    report_jsons = list((PROJECT_ROOT / "reports").glob("*.json"))
    assert len(report_jsons) >= 15, f"Expected >=15 report JSON files, got {len(report_jsons)}"
    for rp in report_jsons:
        json.loads(rp.read_text(encoding="utf-8"))
    print(f"  PASS ({len(report_jsons)} report JSON files validated)")


def test_streaming_decoder_and_history_trim_cpu() -> None:
    print("[CPU Test 6] IncrementalTextDecoder (Chinese + Emoji + Code UTF-8) & turn-level history trimming...")

    class _ByteTokenizer:
        """Simulates byte-level BPE where multi-byte UTF-8 chars arrive 1 byte per token."""
        def __init__(self):
            self.eos_id = 256

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return list(text.encode("utf-8"))

        def decode(self, ids: list[int], skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
            raw = bytes(i for i in ids if not (skip_special_tokens and i == self.eos_id))
            return raw.decode("utf-8", errors="replace")

        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = True, add_generation_prompt: bool = True) -> list[int]:
            text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
            if add_generation_prompt:
                text += "<assistant>"
            return self.encode(text)

    tok = _ByteTokenizer()
    mixed_sample = "量化加速推理 🚀！```python\ndef add(a, b): return a + b  # 中文注释 ✅\n```"
    token_stream = tok.encode(mixed_sample) + [tok.eos_id]

    dec = IncrementalTextDecoder(tok, skip_special_tokens=True)
    chunks = []
    for tid in token_stream:
        delta = dec.push(tid)
        assert "�" not in delta, f"Emitted broken UTF-8 mojibake: {delta!r}"
        chunks.append(delta)
    chunks.append(dec.flush())
    streamed_text = "".join(chunks)
    full_text = tok.decode(token_stream, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert streamed_text == full_text == mixed_sample, f"Mismatch: {streamed_text!r} vs {full_text!r}"

    # Verify turn-level history trimming & single-turn overflow refusal
    sys_p = "SYS"
    hist = [
        {"role": "user", "content": "turn1-" + "A" * 20},
        {"role": "assistant", "content": "ans1-" + "B" * 20},
        {"role": "user", "content": "turn2-" + "C" * 20},
        {"role": "assistant", "content": "ans2-" + "D" * 20},
    ]
    # Tight budget that fits system + turn2 + cur_user, forcing drop of turn1 (1 complete pair)
    ids_keep1, kept1, dropped1, plen1 = build_trimmed_prompt_ids(tok, sys_p, hist, "hi", max_prompt_tokens=150)
    assert ids_keep1 is not None and dropped1 == 1 and len(kept1) == 2 and plen1 <= 150
    assert kept1[0]["content"].startswith("turn2-")

    # Extreme case: single current user message alone exceeds max_prompt_tokens -> returns None safely
    ids_over, kept_over, dropped_over, plen_over = build_trimmed_prompt_ids(
        tok, sys_p, hist, "X" * 200, max_prompt_tokens=100
    )
    assert ids_over is None and kept_over == [] and dropped_over == 2 and plen_over > 100

    # Verify InferenceEngine.generate and SpeculativeDecoder.generate expose on_token parameter defaulting to None
    from mini_infer.engine import InferenceEngine
    from mini_infer.speculative.decoder import SpeculativeDecoder
    assert inspect.signature(InferenceEngine.generate).parameters["on_token"].default is None
    assert inspect.signature(SpeculativeDecoder.generate).parameters["on_token"].default is None
    print("  PASS (Chinese+Emoji+Code exact match, zero U+FFFD, turn trim & overflow guard OK)")


if __name__ == "__main__":
    test_int8_cpu()
    test_int4_pytorch_cpu()
    test_kv_cache_cpu()
    test_speculative_rejection_cpu()
    test_api_contracts_and_reports_cpu()
    test_streaming_decoder_and_history_trim_cpu()
    print("\nAll 6/6 CPU CI unit test groups passed!")
