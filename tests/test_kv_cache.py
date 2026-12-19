"""Stage 4 单元测试：StaticInt8KVCache 原地写入、零重分配、O(1) 回滚与引擎内置 Chunked Prefill。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.engine import InferenceEngine, get_cache_seq_len, get_kv_cache_bytes, rollback_cache
from mini_infer.kv_cache import Int8KVCache, StaticInt8KVCache
from mini_infer.loader import load_model

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"


@torch.inference_mode()
def test_static_int8_kv_in_place_and_rollback():
    print("[Test 1] StaticInt8KVCache 原地写入（零重分配）、O(1) 回滚与精度校验...")
    model, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda")
    prompt = tok(
        "Static pre-allocated INT8 KV cache eliminates repeated torch.cat allocations during decoding.",
        return_tensors="pt",
    ).input_ids.to("cuda")
    p_len = prompt.shape[1]

    eng_dyn_i8 = InferenceEngine(model, cache_mode="int8", max_cache_len=256)
    eng_sta_i8 = InferenceEngine(model, cache_mode="static_int8", max_cache_len=256)

    # 1. 验证 StaticInt8KVCache 与 Dynamic Int8KVCache 逐 bit 完全一致，且指针永不重新分配
    c_dyn = eng_dyn_i8.new_cache()
    c_sta = eng_sta_i8.new_cache()
    l_dyn = eng_dyn_i8.prefill(prompt, c_dyn)
    l_sta = eng_sta_i8.prefill(prompt, c_sta)
    assert (l_dyn - l_sta).abs().max().item() == 0.0

    orig_k_ptr = c_sta.layers[0].keys.data_ptr()
    orig_v_ptr = c_sta.layers[0].values.data_ptr()
    tok_cur = l_sta.argmax(dim=-1, keepdim=True)
    saved_step0_logits = None

    for step in range(32):
        ld = eng_dyn_i8.decode_one(tok_cur, p_len + step, c_dyn)
        ls = eng_sta_i8.decode_one(tok_cur, p_len + step, c_sta)
        assert (ld - ls).abs().max().item() == 0.0, f"step={step} static vs dynamic int8 不一致"
        assert c_sta.layers[0].keys.data_ptr() == orig_k_ptr, "StaticInt8KVCache 发生了非法显存重分配！"
        assert c_sta.layers[0].values.data_ptr() == orig_v_ptr, "StaticInt8KVCache 发生了非法显存重分配！"
        if step == 0:
            saved_step0_logits = ls.clone()
        tok_cur = ls.argmax(dim=-1, keepdim=True)

    assert get_cache_seq_len(c_sta) == p_len + 32

    # 2. 验证 O(1) 回滚到 p_len 后重放第 0 步误差为 0.000000
    rollback_cache(c_sta, p_len)
    assert get_cache_seq_len(c_sta) == p_len
    first_tok = l_sta.argmax(dim=-1, keepdim=True)
    replay_logits = eng_sta_i8.decode_one(first_tok, p_len, c_sta)
    diff = (replay_logits - saved_step0_logits).abs().max().item()
    print(f"  32步零重分配断言=OK | Static vs Dynamic diff=0.0 | 回滚重放 diff={diff:.6f}")
    assert diff == 0.0
    print("  ✅ Test 1 通过！\n")

    print("[Test 2] InferenceEngine 内置 Chunked Prefill 与完整 Prefill 数值一致性校验...")
    long_text = "FlashAttention and quantization optimize GPU memory bandwidth. " * 20
    long_ids = tok(long_text, return_tensors="pt").input_ids.to("cuda")[:, :192]

    eng_bf16 = InferenceEngine(model, cache_mode="dynamic", max_cache_len=256)
    c_full = eng_bf16.new_cache()
    c_chunk = eng_bf16.new_cache()
    logits_full = eng_bf16.prefill(long_ids, c_full, chunk_size=None)
    logits_chunk = eng_bf16.prefill(long_ids, c_chunk, chunk_size=64)
    max_diff = (logits_full - logits_chunk).abs().max().item()
    top1_same = logits_full.argmax().item() == logits_chunk.argmax().item()
    print(f"  S=192 (chunk=64) -> logits max_diff={max_diff:.4f}, top1_same={top1_same}")
    assert top1_same and max_diff < 0.5
    print("  ✅ Test 2 通过！\n")


if __name__ == "__main__":
    test_static_int8_kv_in_place_and_rollback()
