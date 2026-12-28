"""Kịch bản chạy nối tiếp toàn bộ 5 giai đoạn của đồ án trên CPU."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_stage(
    stage_label: str,
    script_rel_path: str,
    extra_args: list[str] | None = None,
) -> float:
    """Chạy một kịch bản giai đoạn bằng đúng trình thông dịch Python hiện tại và đo thời gian."""
    script_path = PROJECT_ROOT / script_rel_path
    command = [sys.executable, str(script_path)]
    if extra_args:
        command.extend(extra_args)

    print("\n" + "#" * 76)
    print(f"# RUNNING {stage_label}: {script_rel_path}" + (f" {' '.join(extra_args)}" if extra_args else ""))
    print("#" * 76)

    start_time = time.perf_counter()
    subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)
    elapsed_sec = time.perf_counter() - start_time
    print(f"--> Finished {stage_label} in {elapsed_sec:.2f}s")
    return elapsed_sec


def main() -> None:
    """Chạy trọn bộ pipeline từ GĐ 1 đến GĐ 5 (kèm nhánh GĐ 4B Walk-Forward & GĐ 4C Research)."""
    parser = argparse.ArgumentParser(
        description="Run the complete Vietlott Mega 6/45 ML Benchmark pipeline on CPU."
    )
    parser.add_argument(
        "--skip-phase1",
        action="store_true",
        help="Skip Phase 1 network fetch and reuse existing processed dataset in data/processed/.",
    )
    parser.add_argument(
        "--skip-phase4b",
        action="store_true",
        help="Skip Phase 4B (100-draw Walk-Forward, Votes & Special Number Sets) for faster runs.",
    )
    parser.add_argument(
        "--phase4b-use-cache",
        action="store_true",
        help="Pass --use-cache to Phase 4B to reuse cached 100-draw predictions.",
    )
    parser.add_argument(
        "--skip-phase4c",
        action="store_true",
        help="Skip Phase 4C (105 GBDT x Sliding Windows -> Top-15 -> C(15,3) Voting) for faster runs.",
    )
    parser.add_argument(
        "--phase4c-use-cache",
        action="store_true",
        help="Pass --use-cache to Phase 4C to reuse cached 105-model and Expanding predictions.",
    )
    args = parser.parse_args()

    stages: list[tuple[str, str, list[str]]] = []
    if not args.skip_phase1:
        stages.append(("Phase 1 (Data Acquisition & Cleaning)", "scripts/run_phase1_data.py", []))
    stages.extend(
        [
            ("Phase 2 (Baseline & Probabilistic)", "scripts/run_phase2_probabilistic.py", []),
            ("Phase 3 (Classical ML Models)", "scripts/run_phase3_ml.py", []),
            ("Phase 3B (PyTorch Deep Learning CPU)", "scripts/run_phase3b_dl.py", []),
            ("Phase 4A (Ensemble: Soft Voting & Stacking)", "scripts/run_phase4_ensemble.py", []),
        ]
    )
    if not args.skip_phase4b:
        phase4b_args = ["--use-cache"] if args.phase4b_use_cache else []
        stages.append(
            (
                "Phase 4B (100-Draw Walk-Forward & Votes)",
                "scripts/run_phase4b_walkforward.py",
                phase4b_args,
            )
        )
    if not args.skip_phase4c:
        phase4c_args = ["--use-cache"] if args.phase4c_use_cache else []
        stages.append(
            (
                "Phase 4C (105 GBDT Windows & C(15,3) Voting)",
                "scripts/run_phase4c_research.py",
                phase4c_args,
            )
        )
    stages.append(("Phase 5 (Master Benchmark & Statistics)", "scripts/run_phase5_summary.py", []))

    total_start = time.perf_counter()
    timings: list[tuple[str, float]] = []
    for stage_label, script_rel_path, extra_args in stages:
        elapsed = run_stage(stage_label, script_rel_path, extra_args=extra_args)
        timings.append((stage_label, elapsed))

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 76)
    print("ALL PIPELINE STAGES COMPLETED SUCCESSFULLY ON CPU")
    print("=" * 76)
    for stage_label, elapsed in timings:
        print(f"  {stage_label:46s}: {elapsed:7.2f}s")
    print(f"  {'TOTAL':46s}: {total_elapsed:7.2f}s")


if __name__ == "__main__":
    main()
