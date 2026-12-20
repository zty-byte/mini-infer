"""Stage 3 / v0.2.1 验收测试：流式加载、共享词表校验、引擎边界条件、回滚与编译提速。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache

from mini_infer.engine import InferenceEngine, get_cache_seq_len, rollback_cache
from mini_infer.loader import load_model
from mini_infer.quant.int4 import Int4QuantLinear

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"


def _assert_raises(exc_type, fn, msg: str):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"预期抛出 {exc_type.__name__} ({msg})，但未抛出！")


@torch.inference_mode()
def test_tied_lm_head_honesty():
    print("[Test 1] 共享词表模型 quant_lm_head 诚实校验（禁止静默忽略，支持显式解绑量化）...")
    # 默认 untie_lm_head=False 时，对共享词表的 0.5B 请求 quant_lm_head="int4" 必须报错
    _assert_raises(
        ValueError,
        lambda: load_model(MODEL_05B, quant="int4", quant_lm_head="int4", device="cuda"),
        "共享词表模型静默忽略 quant_lm_head 必须报错",
    )
    # 兼容旧 6 位置参数顺序：(path, quant, gs, backend, quant_lm_head, device)
    # "cuda" 必须绑定到 device 而不是 untie_lm_head，因而依然触发共享词表保护！
    _assert_raises(
        ValueError,
        lambda: load_model(MODEL_05B, "int4", 128, "tinygemm", "int4", "cuda"),
        "旧位置参数顺序不得绕过共享词表保护",
    )
    # 非 bool 的 untie_lm_head 必须报 TypeError
    _assert_raises(
        TypeError,
        lambda: load_model(MODEL_05B, quant="int4", quant_lm_head="int4", untie_lm_head="cuda"),
        "非 bool untie_lm_head 必须报 TypeError",
    )

    # 默认 quant_lm_head=None：保持共享 BF16
    m_tied, _, st_tied = load_model(MODEL_05B, quant="int4", quant_lm_head=None, device="cuda")
    assert st_tied.is_weight_tied is True
    assert st_tied.effective_lm_head_quant is None
    assert isinstance(m_tied.lm_head, nn.Linear)
    assert m_tied.lm_head.weight.data_ptr() == m_tied.model.embed_tokens.weight.data_ptr()
    del m_tied
    torch.cuda.empty_cache()

    # 显式 untie_lm_head=True：真正解绑并量化为 Int4QuantLinear
    m_untied, _, st_untied = load_model(
        MODEL_05B, quant="int4", quant_lm_head="int4", untie_lm_head=True, device="cuda"
    )
    assert st_untied.is_weight_tied is False
    assert m_untied.config.tie_word_embeddings is False
    assert st_untied.requested_lm_head_quant == "int4"
    assert st_untied.effective_lm_head_quant == "int4"
    assert isinstance(m_untied.lm_head, Int4QuantLinear)
    # 验证 bench_one_config 拒绝 gen_len=1（避免 float / NoneType）
    from bench.quant_bench import bench_one_config
    _assert_raises(
        ValueError,
        lambda: bench_one_config(MODEL_05B, "test", "int4", "tinygemm", None, "dynamic", False, 16, 1, 1, 300.0),
        "bench_one_config 必须拒绝 gen_len=1",
    )
    print(f"  tied VRAM={st_tied.weight_mib:.1f} MiB vs untied INT4 head VRAM={st_untied.weight_mib:.1f} MiB")
    del m_untied
    torch.cuda.empty_cache()
    print("  ✅ Test 1 通过！\n")


@torch.inference_mode()
def test_streaming_loader_and_engine_boundaries():
    print("[Test 2] 流式 meta 加载器 BF16 逐 bit 对齐 + 引擎边界条件校验 (max_new=0/1, B=2)...")
    m_hf = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16).to("cuda").eval()
    m_stream, tok, stats = load_model(MODEL_05B, quant="bf16", device="cuda")

    ids = tok("Explain KV cache rollback in speculative decoding:", return_tensors="pt").input_ids.to("cuda")
    max_diff = (m_hf(ids).logits - m_stream(ids).logits).abs().max().item()
    assert max_diff == 0.0, f"max_diff={max_diff}"
    del m_hf

    eng = InferenceEngine(m_stream, cache_mode="dynamic", max_cache_len=256)
    # max_new_tokens=0 必须报错
    _assert_raises(ValueError, lambda: eng.generate(ids, max_new_tokens=0), "max_new_tokens=0")
    # batch_size=2 必须报错（绝不悄悄丢弃第 2 条）
    ids_b2 = torch.cat([ids, ids], dim=0)
    _assert_raises(ValueError, lambda: eng.generate(ids_b2, max_new_tokens=4), "batch_size=2")
    # max_new_tokens=1 应只做 Prefill，返回 1 token 且 tpot_ms=None, decode_tps=None
    r1 = eng.generate(ids, max_new_tokens=1)
    assert len(r1.token_ids) == 1 and r1.decode_steps == 0
    assert r1.tpot_ms is None and r1.decode_tps is None
    print(f"  BF16 max_diff=0.0 | max_new=1 -> decode_steps=0, decode_tps=None (OK)")

    # Dynamic/Static 精确回滚校验
    p_len = ids.shape[1]
    for mode in ("dynamic", "static"):
        cache = StaticCache(config=m_stream.config, max_cache_len=128) if mode == "static" else DynamicCache()
        pos0 = torch.arange(p_len, device="cuda")
        t1 = m_stream(input_ids=ids, cache_position=pos0, cache=cache, use_cache=True).logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur_t = t1
        saved = None
        for step in range(3):
            o = m_stream(input_ids=cur_t, cache_position=torch.tensor([p_len + step], device="cuda"), cache=cache, use_cache=True)
            if step == 0:
                saved = o.logits[:, -1, :].clone()
            cur_t = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        rollback_cache(cache, p_len)
        o_rep = m_stream(input_ids=t1, cache_position=torch.tensor([p_len], device="cuda"), cache=cache, use_cache=True)
        assert (o_rep.logits[:, -1, :] - saved).abs().max().item() == 0.0

    del m_stream
    torch.cuda.empty_cache()
    print("  ✅ Test 2 通过！\n")


@torch.inference_mode()
def test_compile_breaks_launch_wall():
    print("[Test 3] Qwen2.5-0.5B 打破调度墙测试（Dynamic Eager vs Static + torch.compile）...")
    model, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda")
    prompt = tok(
        "Write a concise technical explanation of how speculative decoding accelerates LLM inference:",
        return_tensors="pt",
    ).input_ids.to("cuda")

    e_dyn = InferenceEngine(model, cache_mode="dynamic", max_cache_len=512, compile_decode=False)
    e_sta = InferenceEngine(model, cache_mode="static", max_cache_len=512, compile_decode=False)
    e_cmp = InferenceEngine(model, cache_mode="static", max_cache_len=512, compile_decode=True)
    e_dyn.warmup(prompt_len=prompt.shape[1], decode_steps=4)
    e_cmp.warmup(prompt_len=prompt.shape[1], decode_steps=4)
    _ = e_cmp.generate(prompt, max_new_tokens=32)

    r_dyn = e_dyn.generate(prompt, max_new_tokens=128)
    r_sta = e_sta.generate(prompt, max_new_tokens=128)
    r_cmp = e_cmp.generate(prompt, max_new_tokens=128)

    c_sta, c_cmp = e_sta.new_cache(), e_cmp.new_cache()
    _ = e_sta.prefill(prompt, c_sta)
    _ = e_cmp.prefill(prompt, c_cmp)
    max_step_diff = 0.0
    pos = prompt.shape[1]
    for step in range(16):
        tid = torch.tensor([[r_sta.token_ids[step]]], dtype=torch.long, device="cuda")
        ls = e_sta.decode_one(tid, pos + step, c_sta)
        lc = e_cmp.decode_one(tid, pos + step, c_cmp)
        max_step_diff = max(max_step_diff, (ls - lc).abs().max().item())

    speedup = r_cmp.decode_tps / r_dyn.decode_tps
    print(f"  Dynamic={r_dyn.decode_tps:.1f} -> Compiled={r_cmp.decode_tps:.1f} tok/s ({speedup:.2f}x) | 16步误差={max_step_diff:.4f}")
    assert speedup > 2.0 and max_step_diff < 0.5
    print("  ✅ Test 3 通过！\n")


if __name__ == "__main__":
    test_tied_lm_head_honesty()
    test_streaming_loader_and_engine_boundaries()
    test_compile_breaks_launch_wall()
