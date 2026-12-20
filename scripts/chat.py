"""Mini-Infer 轻量交互式多轮聊天 CLI。

设计原则：
- 模型加载与 torch.compile / CUDA Graph 预热只执行一次，后续每轮直接复用；
- 支持单模型（InferenceEngine）与双模型自适应投机采样（SpeculativeDecoder）；
- 使用增量 BPE/UTF-8 流式解码，投机采样仅输出已验证通过的 token，中文/Emoji/代码零乱码；
- 超出上下文预算时自动按完整 (user, assistant) 轮次裁剪最旧历史；单条输入超限时友好拒绝；
- 明确区分：Benchmark 为纯引擎吞吐，Chat 展示含终端流式打印的端到端用户感知速度。
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mini_infer.chat_utils import IncrementalTextDecoder, build_trimmed_prompt_ids
from mini_infer.engine import InferenceEngine
from mini_infer.loader import load_model
from mini_infer.speculative.decoder import SpeculativeDecoder

DEFAULT_SYSTEM = "You are Qwen, a helpful, concise, and technically accurate AI assistant."


def _check_model_dir(path_str: str, label: str) -> Path:
    p = Path(path_str)
    if not p.exists():
        repo_guess = f"Qwen/{p.name}"
        print(f"[错误] 未找到 {label} 目录: {p}", file=sys.stderr)
        print(f"请先运行一键下载脚本：", file=sys.stderr)
        print(f"  python scripts/download_models.py {repo_guess}", file=sys.stderr)
        sys.exit(1)
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini-Infer Interactive Multi-Turn CLI Chat")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "models" / "Qwen2.5-7B-Instruct"))
    parser.add_argument("--quant", type=str, default="int4", choices=["bf16", "int8", "int4"])
    parser.add_argument("--quant-lm-head", type=str, default=None, choices=[None, "int8", "int4"])
    parser.add_argument("--untie-lm-head", action="store_true", help="对共享词表模型显式解绑并量化 lm_head")
    parser.add_argument("--draft", type=str, default=None, help="草稿模型目录（传入即开启投机采样）")
    parser.add_argument("--draft-quant", type=str, default="int4", choices=["bf16", "int4"])
    parser.add_argument("--gamma", type=int, default=5, help="投机采样初始/固定草稿长度 K")
    parser.add_argument("--adaptive", action="store_true", help="开启 Adaptive Speculative Decoding (1,2,3,5)")
    parser.add_argument("--cache-mode", type=str, default="static", choices=["dynamic", "static", "static_int8"])
    parser.add_argument("--no-compile", action="store_true", help="关闭 torch.compile（兼容旧环境或快速启动）")
    parser.add_argument("--prefill-chunk-size", type=int, default=None, help="单模型模式长历史分块预填充大小（如 512）")
    parser.add_argument("--max-cache-len", type=int, default=4096, help="单轮总上下文容量（prompt + max_new + margin）")
    parser.add_argument("--max-new", type=int, default=512, help="单轮最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.7, help="0 为贪心解码，>0 为无损随机采样")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--system", type=str, default=DEFAULT_SYSTEM)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[错误] 未检测到可用 CUDA GPU。若仅需验证核心逻辑，请运行纯 CPU 测试：", file=sys.stderr)
        print("  python tests/test_cpu_unit.py", file=sys.stderr)
        sys.exit(1)

    target_path = _check_model_dir(args.model, "Target 模型")
    draft_path = _check_model_dir(args.draft, "Draft 模型") if args.draft else None

    use_compile = not args.no_compile
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    print(f"正在加载 Target 模型: {target_path.name} (quant={args.quant}, lm_head={args.quant_lm_head})...", flush=True)
    target, tok_t, t_stats = load_model(
        target_path,
        quant=args.quant,
        quant_lm_head=args.quant_lm_head,
        device="cuda",
        untie_lm_head=args.untie_lm_head,
    )
    print(f"  Target 加载完成: {t_stats.load_time_s:.2f}s | 权重显存 {t_stats.weight_mib:.1f} MiB", flush=True)

    spec_decoder: SpeculativeDecoder | None = None
    engine: InferenceEngine | None = None
    levels = (1, 2, 3, 5) if args.adaptive else (args.gamma,)

    if draft_path is not None:
        print(f"正在加载 Draft 模型 : {draft_path.name} (quant={args.draft_quant})...", flush=True)
        draft, tok_d, d_stats = load_model(draft_path, quant=args.draft_quant, device="cuda")
        print(f"  Draft  加载完成: {d_stats.load_time_s:.2f}s | 权重显存 {d_stats.weight_mib:.1f} MiB", flush=True)

        spec_mode = "static" if use_compile else "dynamic"
        spec_decoder = SpeculativeDecoder(
            draft_model=draft,
            target_model=target,
            max_cache_len=args.max_cache_len,
            draft_cache_mode=spec_mode,
            target_cache_mode=spec_mode,
            compile_draft=use_compile,
            compile_target_verify=use_compile,
            draft_tokenizer=tok_d,
            target_tokenizer=tok_t,
        )
        print(f"正在预热{'编译' if use_compile else 'Eager'}投机图 (levels={levels})，请稍候...", flush=True)
        spec_decoder.warmup(prompt_len=16, gamma=args.gamma, gamma_levels=levels)
        safety_margin = max(levels) + 1  # 与 SpeculativeDecoder.generate 内部容量校验严格对齐
        t_quant_label = "INT4 TinyGEMM" if args.quant == "int4" else args.quant.upper()
        d_quant_label = args.draft_quant.upper()
        spec_label = "Adaptive" if args.adaptive else f"Fixed K={args.gamma}"
        mode_desc = (
            f"{t_quant_label} | {spec_label} Speculative "
            f"({draft_path.name} {d_quant_label}, compile={use_compile})"
        )
    else:
        cmode = args.cache_mode
        compile_dec = use_compile and (cmode == "static")
        engine = InferenceEngine(
            target,
            cache_mode=cmode,
            max_cache_len=args.max_cache_len,
            compile_decode=compile_dec,
        )
        print(f"正在预热单模型引擎 (cache={cmode}, compile={compile_dec})...", flush=True)
        engine.warmup(prompt_len=16, decode_steps=4)
        safety_margin = 0  # 与 InferenceEngine.generate 内部容量校验严格对齐
        mode_desc = f"{args.quant.upper()} | cache={cmode} | compile={compile_dec}"

    max_prompt_tokens = args.max_cache_len - args.max_new - safety_margin
    if max_prompt_tokens < 32:
        print(
            f"[错误] max_cache_len({args.max_cache_len}) - max_new({args.max_new}) - margin({safety_margin}) = "
            f"{max_prompt_tokens} < 32，请调大 --max-cache-len 或调小 --max-new。",
            file=sys.stderr,
        )
        sys.exit(1)

    eos_id = tok_t.eos_token_id
    history: list[dict[str, str]] = []

    print("\n" + "=" * 68)
    print(f"Mini-Infer v0.3.0 | {target_path.name}")
    print(f"{mode_desc}")
    print(f"{gpu_name} ({gpu_vram_gb:.1f} GiB) | Max Context {args.max_cache_len} | Temp={args.temperature}")
    print("命令: /clear 清空历史 | /exit 退出 | Ctrl+C 结束")
    print("=" * 68)

    while True:
        try:
            user_text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出 Mini-Infer Chat。")
            break

        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            print("已退出 Mini-Infer Chat。")
            break
        if user_text == "/clear":
            history.clear()
            print("[已清空多轮对话历史，系统提示词保持不变]")
            continue

        prompt_list, kept_history, dropped, prompt_len = build_trimmed_prompt_ids(
            tok_t, args.system, history, user_text, max_prompt_tokens
        )
        if prompt_list is None:
            print(
                f"[提示] 当前单条输入本身已超出上下文预算（{prompt_len} tokens > 可用上限 {max_prompt_tokens} tokens），"
                f"请缩短输入或调大 --max-cache-len。"
            )
            continue

        if dropped > 0:
            history = kept_history
            print(f"[上下文已满，自动裁剪最早 {dropped} 轮历史 | 当前 Prompt={prompt_len} tokens]")

        prompt_ids = torch.tensor([prompt_list], dtype=torch.long, device="cuda")
        streamer = IncrementalTextDecoder(tok_t, skip_special_tokens=True)

        print("\nQwen：", end="", flush=True)

        def _on_token(tid: int) -> None:
            delta = streamer.push(tid)
            if delta:
                print(delta, end="", flush=True)

        if spec_decoder is not None:
            res = spec_decoder.generate(
                prompt_ids,
                max_new_tokens=args.max_new,
                gamma=args.gamma,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=eos_id,
                adaptive_gamma=args.adaptive,
                gamma_levels=levels,
                on_token=_on_token,
            )
            tail = streamer.flush()
            if tail:
                print(tail, end="", flush=True)
            tps_str = f"{res.decode_tps:.1f} tok/s" if res.decode_tps is not None else "N/A"
            print(
                f"\n\n[流式体感 {tps_str} | TTFT {res.ttft_ms:.0f} ms | "
                f"α {res.acceptance_rate * 100:.0f}% (avg_K={res.avg_gamma:.2f}) | "
                f"VRAM {res.peak_vram_mib / 1024:.2f} GiB | Prompt {prompt_len} + Gen {len(res.token_ids)}]"
            )
        else:
            assert engine is not None
            res = engine.generate(
                prompt_ids,
                max_new_tokens=args.max_new,
                eos_token_id=eos_id,
                prefill_chunk_size=args.prefill_chunk_size,
                temperature=args.temperature,
                top_p=args.top_p,
                on_token=_on_token,
            )
            tail = streamer.flush()
            if tail:
                print(tail, end="", flush=True)
            tps_str = f"{res.decode_tps:.1f} tok/s" if res.decode_tps is not None else "N/A"
            print(
                f"\n\n[流式体感 {tps_str} | TTFT {res.ttft_ms:.0f} ms | "
                f"VRAM {res.peak_vram_mib / 1024:.2f} GiB | Prompt {prompt_len} + Gen {len(res.token_ids)}]"
            )

        reply_text = tok_t.decode(res.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply_text})


if __name__ == "__main__":
    main()
