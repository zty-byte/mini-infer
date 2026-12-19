"""一键运行全部验收测试套件。

用法：
  python scripts/run_all_tests.py          # 运行完整测试（含 0.5B -> 7B 跨词表 P0 回归测试）
  python scripts/run_all_tests.py --fast   # 快速回归（跳过 7B 加载，仅需 0.5B）
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="跳过需要 7B 权重的跨模型测试")
    args = parser.parse_args()

    suites = [
        ("INT8 Quantization", ["tests/test_int8.py"]),
        ("INT4 Dual-Backend (PyTorch + TinyGEMM)", ["tests/test_int4.py"]),
        ("StaticInt8KVCache & Chunked Prefill", ["tests/test_kv_cache.py"]),
        ("Streaming Loader & Compiled Engine", ["tests/test_loader_engine.py"]),
        (
            "Speculative Decoding (TV-Proof + FP32 + 0.5B->7B P0)",
            ["tests/test_speculative.py"] + (["--skip-7b"] if args.fast else []),
        ),
    ]

    passed = 0
    for title, cmd_tail in suites:
        print(f"\n{'=' * 70}\n>>> Running: {title}\n{'=' * 70}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable] + cmd_tail, cwd=str(PROJECT_ROOT))
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"\n❌ FAILED: {title} ({dt:.1f}s)")
            sys.exit(proc.returncode)
        print(f"✅ PASSED: {title} ({dt:.1f}s)")
        passed += 1

    print(f"\n🎉 All {passed}/{len(suites)} test suites passed!")


if __name__ == "__main__":
    main()
