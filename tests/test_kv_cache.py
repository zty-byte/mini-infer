"""Stage 4 (v0.2.1) 单元测试：StaticInt8KVCache 原地写入、零重分配、严格防脏读边界校验与 Chunked Prefill。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.engine import InferenceEngine, get_cache_seq_len, rollback_cache
from mini_infer.kv_cache import StaticInt8KVCache
from mini_infer.loader import load_model

MODEL_05B = PROJECT_ROOT / "models" / "Qwen2.5-0.5B-Instruct"


def _assert_raises(exc_type, fn, msg: str):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"预期抛出 {exc_type.__name__} ({msg})，但未抛出！")


@torch.inference_mode()
def test_static_int8_kv_boundaries():
    print("[Test 1] StaticInt8KVCache 边界安全校验（防跨请求脏读、非连续位置、维度失配、过度回滚）...")
    cache = StaticInt8KVCache(num_hidden_layers=1, max_cache_len=16)
    layer = cache.layers[0]

    # 请求 A：正常写入位置 [0, 1, 2]，全为 1.0
    k_a = torch.ones((1, 2, 3, 8), dtype=torch.bfloat16)
    v_a = torch.ones((1, 2, 3, 8), dtype=torch.bfloat16)
    layer.update(k_a, v_a, {"cache_position": torch.tensor([0, 1, 2])})
    assert layer.get_seq_length() == 3

    # reset 后模拟非法跳格写入位置 [2]（若不拦截，位置 0/1 会泄露请求 A 的残留值 1.0！）
    cache.reset()
    assert layer.get_seq_length() == 0
    k_b = torch.full((1, 2, 1, 8), 2.0, dtype=torch.bfloat16)
    v_b = torch.full((1, 2, 1, 8), 2.0, dtype=torch.bfloat16)
    _assert_raises(
        ValueError,
        lambda: layer.update(k_b, v_b, {"cache_position": torch.tensor([2])}),
        "reset 后跳格写 pos=2 必须报错防脏读",
    )
    # 负数位置
    _assert_raises(
        ValueError,
        lambda: layer.update(k_b, v_b, {"cache_position": torch.tensor([-1])}),
        "负数 cache_position 必须报错",
    )
    # 不连续位置 [0, 2]
    k_2 = torch.ones((1, 2, 2, 8), dtype=torch.bfloat16)
    _assert_raises(
        ValueError,
        lambda: layer.update(k_2, k_2, {"cache_position": torch.tensor([0, 2])}),
        "不连续 cache_position 必须报错",
    )
    # Batch Size 变化 (B=2 vs init B=1)
    k_b2 = torch.ones((2, 2, 1, 8), dtype=torch.bfloat16)
    _assert_raises(
        ValueError,
        lambda: layer.update(k_b2, k_b2, {"cache_position": torch.tensor([0])}),
        "Batch Size 不匹配必须报错",
    )
    # 正常写入 2 步后，过度回滚 crop(-5) 必须报错
    layer.update(k_2, k_2, {"cache_position": torch.tensor([0, 1])})
    _assert_raises(ValueError, lambda: layer.crop(-5), "回滚超出有效长度必须报错")
    _assert_raises(ValueError, lambda: layer.crop(1), "正数 crop 必须报错")
    print("  ✅ Test 1 通过（所有脏读与非法边界均被拦截）！\n")


@torch.inference_mode()
def test_static_int8_kv_in_place_and_chunked():
    print("[Test 2] StaticInt8KVCache 原地写入（零重分配）、O(1) 回滚与 Chunked Prefill...")
    model, tok, _ = load_model(MODEL_05B, quant="bf16", device="cuda")
    prompt = tok(
        "Static pre-allocated INT8 KV cache eliminates repeated torch.cat allocations during decoding.",
        return_tensors="pt",
    ).input_ids.to("cuda")
    p_len = prompt.shape[1]

    eng_dyn_i8 = InferenceEngine(model, cache_mode="int8", max_cache_len=256)
    eng_sta_i8 = InferenceEngine(model, cache_mode="static_int8", max_cache_len=256)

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
        assert (ld - ls).abs().max().item() == 0.0
        assert c_sta.layers[0].keys.data_ptr() == orig_k_ptr
        assert c_sta.layers[0].values.data_ptr() == orig_v_ptr
        if step == 0:
            saved_step0_logits = ls.clone()
        tok_cur = ls.argmax(dim=-1, keepdim=True)

    assert get_cache_seq_len(c_sta) == p_len + 32

    rollback_cache(c_sta, p_len)
    assert get_cache_seq_len(c_sta) == p_len
    first_tok = l_sta.argmax(dim=-1, keepdim=True)
    replay_logits = eng_sta_i8.decode_one(first_tok, p_len, c_sta)
    diff = (replay_logits - saved_step0_logits).abs().max().item()
    assert diff == 0.0

    # 内置 Chunked Prefill 校验
    long_text = "FlashAttention and quantization optimize GPU memory bandwidth. " * 20
    long_ids = tok(long_text, return_tensors="pt").input_ids.to("cuda")[:, :192]
    eng_bf16 = InferenceEngine(model, cache_mode="dynamic", max_cache_len=256)
    logits_full = eng_bf16.prefill(long_ids, eng_bf16.new_cache(), chunk_size=None)
    logits_chunk = eng_bf16.prefill(long_ids, eng_bf16.new_cache(), chunk_size=64)
    assert logits_full.argmax().item() == logits_chunk.argmax().item()
    print(f"  32步零重分配=OK | 回滚 diff={diff:.6f} | Chunked Prefill top1_same=True")
    print("  ✅ Test 2 通过！\n")


if __name__ == "__main__":
    test_static_int8_kv_boundaries()
    test_static_int8_kv_in_place_and_chunked()
