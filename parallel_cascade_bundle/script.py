#!/usr/bin/env python3
"""Launch independent worker.py processes, collect their NPZ files and plot spectra."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
WORKER = BASE_DIR / "worker.py"


def _concat(npz_files, key):
    chunks = []
    for path in npz_files:
        with np.load(path, allow_pickle=False) as data:
            arr = np.asarray(data[key])
            if arr.size:
                chunks.append(arr.ravel())
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=float)


def _load_meta(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata_json"].item()))


def _plot_hist(ax, values, bins, label):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size:
        ax.hist(values, bins=bins, histtype="step", linewidth=1.4,
                label=f"{label} (N={len(values)})")
        return True
    return False


def _make_log_bins(*arrays, n_bins=50):
    vals = [np.asarray(a, dtype=float).ravel() for a in arrays]
    vals = [a[np.isfinite(a) & (a > 0)] for a in vals if np.asarray(a).size]
    vals = [a for a in vals if a.size]
    if not vals:
        return None
    joined = np.concatenate(vals)
    lo, hi = float(np.min(joined)), float(np.max(joined))
    lo = max(lo, 1e-6)
    if hi <= lo:
        hi = lo * 1.01
    return np.logspace(np.log10(lo), np.log10(hi), n_bins)


def _plot_outputs(out_dir, files):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Matplotlib недоступен, графики не построены: {exc}")
        return

    ph = _concat(files, "hist_ph_E")
    born_e = _concat(files, "hist_el_E")
    born_p = _concat(files, "hist_pos_E")
    bins = _make_log_bins(ph, born_e, born_p)
    if bins is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        any_data = (
            _plot_hist(ax, ph, bins, "фотоны") |
            _plot_hist(ax, born_e, bins, "рождённые e-") |
            _plot_hist(ax, born_p, bins, "рождённые e+")
        )
        if any_data:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Энергия, MeV")
            ax.set_ylabel("Количество в бине")
            ax.set_title("Спектры каскада: объединение независимых прогонов")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "cascade_spectra.png", dpi=180)
        plt.close(fig)

    esc_e = _concat(files, "hist_esc_el_E")
    esc_p = _concat(files, "hist_esc_pos_E")
    bins = _make_log_bins(esc_e, esc_p)
    if bins is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        _plot_hist(ax, esc_e, bins, "ушедшие e-")
        _plot_hist(ax, esc_p, bins, "ушедшие e+")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Кинетическая энергия, MeV")
        ax.set_ylabel("Количество в бине")
        ax.set_title("Спектры заряженных частиц, покинувших магнитосферу")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "escaped_spectra.png", dpi=180)
        plt.close(fig)

    by_reason = {
        "e- open line": _concat(files, "hist_esc_open_el_E"),
        "e+ open line": _concat(files, "hist_esc_open_pos_E"),
        "e- Rmax": _concat(files, "hist_esc_Rmax_el_E"),
        "e+ Rmax": _concat(files, "hist_esc_Rmax_pos_E"),
    }
    bins = _make_log_bins(*by_reason.values())
    if bins is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, values in by_reason.items():
            _plot_hist(ax, values, bins, label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Кинетическая энергия, MeV")
        ax.set_ylabel("Количество в бине")
        ax.set_title("Спектры выхода по каналам")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "escaped_spectra_by_channel.png", dpi=180)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Параллельный Monte-Carlo: один worker.py на один прогон"
    )
    parser.add_argument("--runs", type=int, default=10, help="Число независимых прогонов")
    parser.add_argument("--gens", type=int, default=40, help="Число поколений каскада")
    parser.add_argument("--workers", type=int, default=None,
                        help="Максимум одновременно работающих процессов (по умолчанию число CPU)")
    parser.add_argument("--alpha-deg", type=float, default=36.0,
                        help="Наклон оси вращения относительно OZ, градусы")
    parser.add_argument("--seed-start", type=int, default=0,
                        help="Сид первого прогона; далее сид = seed_start + номер прогона")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "parallel_results")
    parser.add_argument("--verbose-workers", action="store_true",
                        help="Включить подробный лог внутри каждого каскада")
    args = parser.parse_args()

    if args.runs < 1 or args.gens < 1:
        parser.error("--runs и --gens должны быть положительными")
    if not WORKER.is_file():
        print(f"Не найден {WORKER}", file=sys.stderr)
        return 2

    out_dir = args.output_dir.resolve()
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    n_cpu = os.cpu_count() or 1
    n_workers = args.workers if args.workers is not None else min(args.runs, n_cpu)
    if n_workers < 1:
        parser.error("--workers должен быть не меньше 1")
    n_workers = min(n_workers, args.runs)

    print(f"Прогонов: {args.runs}; поколений: {args.gens}; процессов одновременно: {n_workers}")
    print(f"alpha={args.alpha_deg:.3f} deg; результаты: {out_dir}")
    print("Каждый worker — отдельный интерпретатор Python и отдельный полный прогон каскада.\n")

    env_base = os.environ.copy()
    # Один вычислительный процесс на прогон: не даём BLAS/OpenMP создавать
    # дополнительные потоки и конкурировать с другими worker-процессами.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        env_base[name] = "1"

    def launch(seed: int):
        run_path = out_dir / f"run_{seed:06d}.npz"
        log_path = logs_dir / f"run_{seed:06d}.log"
        cmd = [
            sys.executable, str(WORKER),
            "--seed", str(seed),
            "--gens", str(args.gens),
            "--alpha-deg", str(args.alpha_deg),
            "--output", str(run_path),
        ]
        if args.verbose_workers:
            cmd.append("--verbose")
        env = env_base.copy()
        completed = subprocess.run(
            cmd, cwd=BASE_DIR, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, check=False,
        )
        log_path.write_text(completed.stdout or "", encoding="utf-8")
        return seed, completed.returncode, run_path, log_path, completed.stdout

    seeds = [args.seed_start + i for i in range(args.runs)]
    failed = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(launch, seed) for seed in seeds]
        for done, future in enumerate(as_completed(futures), start=1):
            seed, code, run_path, log_path, output = future.result()
            if code == 0 and run_path.is_file():
                print(f"[{done}/{args.runs}] seed={seed}: готово -> {run_path.name}")
            else:
                failed.append((seed, code, log_path, output))
                print(f"[{done}/{args.runs}] seed={seed}: ОШИБКА; лог: {log_path}")
                if output:
                    print("\n".join(output.splitlines()[-30:]))

    if failed:
        print(f"\nНеуспешных прогонов: {len(failed)}. Агрегация не выполнена.", file=sys.stderr)
        return 1

    files = [out_dir / f"run_{seed:06d}.npz" for seed in seeds]
    # Aggregate full energy histories / escape channels, without loading pickled objects.
    merged_keys = [
        "hist_ph_E", "hist_el_E", "hist_pos_E", "hist_esc_el_E", "hist_esc_pos_E",
        "hist_esc_open_el_E", "hist_esc_open_pos_E", "hist_esc_Rmax_el_E", "hist_esc_Rmax_pos_E",
    ]
    merged = {key: _concat(files, key) for key in merged_keys}
    np.savez_compressed(out_dir / "combined_spectra.npz", **merged)

    summary_rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            escaped_pdg = np.asarray(data["escaped_pdg"], dtype=int)
            escaped_reason = np.asarray(data["escaped_reason"]).astype(str)
            final_T = np.asarray(data["final_T"], dtype=float)
            final_pdg = np.asarray(data["final_pdg"], dtype=int)
            steps = np.asarray(data["hist_steps"], dtype=float)
            summary_rows.append({
                "seed": meta["seed"],
                "runtime_seconds": round(float(meta["runtime_seconds"]), 3),
                "n_photons": int(np.asarray(data["hist_ph_E"]).size),
                "n_born_e_minus": int(np.asarray(data["hist_el_E"]).size),
                "n_born_e_plus": int(np.asarray(data["hist_pos_E"]).size),
                "n_escaped_e_minus": int(np.sum(escaped_pdg == 11)),
                "n_escaped_e_plus": int(np.sum(escaped_pdg == -11)),
                "n_escaped_open_line": int(np.sum(escaped_reason == "open_line_outward")),
                "n_escaped_Rmax": int(np.sum(escaped_reason == "Rmax")),
                "n_final_charged": int(final_pdg.size),
                "final_kinetic_energy_MeV": round(float(np.nansum(final_T)), 8),
                "E_untracked_MeV": round(float(data["E_untracked"]), 8),
                "n_generations_completed": int(steps.shape[0]),
            })

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== Сводка по прогонам ===")
    for key in ("n_photons", "n_born_e_minus", "n_born_e_plus", "n_escaped_e_minus",
                "n_escaped_e_plus", "n_escaped_open_line", "n_escaped_Rmax", "n_final_charged"):
        vals = np.asarray([row[key] for row in summary_rows], dtype=float)
        std = vals.std(ddof=1) if vals.size > 1 else 0.0
        print(f"{key:25s}: {vals.mean():.2f} ± {std:.2f}")

    _plot_outputs(out_dir, files)
    print("\nГотово. Созданы:")
    print(f"  {csv_path.name} — сводка по каждому прогону")
    print("  combined_spectra.npz — объединённые массивы спектров")
    for name in ("cascade_spectra.png", "escaped_spectra.png", "escaped_spectra_by_channel.png"):
        if (out_dir / name).exists():
            print(f"  {name}")
    print("  run_*.npz и logs/ — результаты и логи отдельных worker")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
