#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Построение графиков из результатов worker.py (NPZ) и CSV.

Стиль спектров повторяет фрагмент plot_spectra(1).py:
  - log bins, step-графики, среднее по Monte-Carlo-прогонам ± стандартная ошибка;
  - фотоны, e-/e+;
  - динамика числа заряженных частиц и кинетической энергии;
  - при наличии hist_mean_pos — 3D средняя траектория;
  - при наличии escape-массивов — спектры покинувших магнитосферу.

Примеры:
    python plot_results.py parallel_results/
    python plot_results.py parallel_results/run_*.npz --min-energy 0.1
    python plot_results.py parallel_results/ --out-dir parallel_results/plots

CSV ожидается в одном из форматов:
  1) columns energy, counts (или flux/spectrum);
  2) одна колонка energy: raw particle energies, строится histogram;
  3) columns hist_ph_E / hist_el_E / hist_pos_E: raw energies.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SPECTRUM_KEYS = ("hist_ph_E", "hist_el_E", "hist_pos_E")
ESCAPE_KEYS = (
    "hist_esc_open_el_E", "hist_esc_open_pos_E",
    "hist_esc_Rmax_el_E", "hist_esc_Rmax_pos_E",
)
CSV_ENERGY_NAMES = {"energy", "energies", "e", "ekin", "kinetic_energy", "particle_energy"}
CSV_VALUE_NAMES = {"count", "counts", "flux", "spectrum", "dnde", "dn_de", "hist", "histogram", "value"}


def _finite_positive(values):
    a = np.asarray(values, dtype=float).ravel()
    return a[np.isfinite(a) & (a > 0)]


def _concat_npz(files, key):
    arrays = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            if key in data:
                a = _finite_positive(data[key])
                if a.size:
                    arrays.append(a)
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=float)


def _load_csv_spectrum(path):
    df = pd.read_csv(path)
    if df.empty:
        return None
    names = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}

    # A CSV exported with raw particle energies in the named spectrum columns.
    for key in SPECTRUM_KEYS + ESCAPE_KEYS:
        if key in names:
            return _finite_positive(pd.to_numeric(df[names[key]], errors="coerce").to_numpy()), key

    e_col = next((names[n] for n in CSV_ENERGY_NAMES if n in names), None)
    val_col = next((names[n] for n in CSV_VALUE_NAMES if n in names), None)
    if e_col is not None and val_col is not None and e_col != val_col:
        x = pd.to_numeric(df[e_col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df[val_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0)
        return (x[valid], y[valid]), "binned spectrum"

    # Raw energy list: first numeric column.
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric:
        vals = _finite_positive(pd.to_numeric(df[numeric[0]], errors="coerce").to_numpy())
        return vals, str(numeric[0])
    return None


def _mean_sem(histograms):
    h = np.asarray(histograms, dtype=float)
    mean = h.mean(axis=0)
    sem = h.std(axis=0, ddof=1) / np.sqrt(h.shape[0]) if h.shape[0] > 1 else np.zeros_like(mean)
    return mean, sem


def _make_bins(energy_arrays, min_energy, n_bins=30):
    valid = [a for a in energy_arrays if np.size(a)]
    if not valid:
        return None
    emax = max(float(np.max(a)) for a in valid)
    emin_data = min(float(np.min(a)) for a in valid)
    emin = max(float(min_energy), emin_data)
    if not np.isfinite(emax) or emax <= 0 or emin <= 0 or emax <= emin:
        return None
    return np.logspace(np.log10(emin), np.log10(emax), n_bins + 1)


def _hist_runs(files, key, bins):
    result = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            a = _finite_positive(data[key]) if key in data else np.empty(0)
        result.append(np.histogram(a, bins=bins)[0].astype(float))
    return np.asarray(result)


def _plot_average_spectrum(files, keys, labels, title, xlabel, output, min_energy, n_bins=30):
    arrays = [_concat_npz(files, k) for k in keys]
    bins = _make_bins(arrays, min_energy, n_bins)
    if bins is None:
        print(f"Пропуск {output}: нет подходящих энергий")
        return
    bc = np.sqrt(bins[:-1] * bins[1:])
    fig, ax = plt.subplots()
    for key, label in zip(keys, labels):
        H = _hist_runs(files, key, bins)
        m, s = _mean_sem(H)
        ax.step(bc, m, where="mid", label=label)
        ax.fill_between(bc, np.clip(m - s, 1e-3, None), m + s,
                        step="mid", alpha=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("dN/dE")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=250)
    plt.close(fig)
    print(f"Сохранено: {output}")


def plot_csv_files(csv_files, out_dir, min_energy, n_bins=30):
    """Plot CSVs individually; preserves explicit binned CSV spectrum if provided."""
    for path in csv_files:
        try:
            loaded = _load_csv_spectrum(path)
            if loaded is None:
                print(f"CSV пропущен (не нашёл числовые столбцы): {path}")
                continue
            values, kind = loaded
            fig, ax = plt.subplots()
            if isinstance(values, tuple):
                x, y = values
                good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
                ax.step(x[good], y[good], where="mid", label=path.stem)
            else:
                values = _finite_positive(values)
                if values.size == 0:
                    print(f"CSV пропущен (нет положительных энергий): {path}")
                    continue
                emin = max(min_energy, float(values.min()))
                emax = float(values.max())
                if emax <= emin:
                    emax = emin * (1 + 1e-6)
                bins = np.logspace(np.log10(emin), np.log10(emax), n_bins + 1)
                counts, edges = np.histogram(values, bins=bins)
                centers = np.sqrt(edges[:-1] * edges[1:])
                good = counts > 0
                ax.step(centers[good], counts[good], where="mid", label=f"{path.stem} ({kind})")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("E, MeV")
            ax.set_ylabel("dN/dE")
            ax.set_title(f"Спектр: {path.name}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            output = out_dir / f"{path.stem}_spectrum.png"
            fig.savefig(output, dpi=250)
            plt.close(fig)
            print(f"Сохранено: {output}")
        except Exception as exc:
            print(f"Ошибка CSV {path}: {exc}", file=sys.stderr)


def plot_evolution(files, out_dir, n_gens=None):
    histories = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            if "hist_steps" not in data:
                continue
            steps = np.asarray(data["hist_steps"], dtype=float)
        if steps.ndim == 2 and steps.shape[1] >= 7 and len(steps):
            histories.append(steps)
    if not histories:
        print("Эволюция пропущена: в NPZ не найдены hist_steps (N и E).")
        return

    length = n_gens or max(len(h) for h in histories)
    N_arr, E_arr = [], []
    for h in histories:
        n = h[:length, 0]
        e = h[:length, 6]
        if len(n) < length:
            n = np.pad(n, (0, length-len(n)), constant_values=n[-1] if len(n) else 0)
            e = np.pad(e, (0, length-len(e)), constant_values=e[-1] if len(e) else 0)
        N_arr.append(n)
        E_arr.append(e)
    NN, EE = np.asarray(N_arr), np.asarray(E_arr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(length)
    m, s = _mean_sem(NN)
    ax1.step(x, m, where="mid", label="N заряженных")
    ax1.fill_between(x, np.clip(m-s, 1e-3, None), m+s, step="mid", alpha=0.3)
    ax1.set_yscale("log")
    ax1.set_xlabel("поколение")
    ax1.set_ylabel("N")
    ax1.set_title("Рост каскада")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    m, s = _mean_sem(EE)
    ax2.step(x, m, where="mid", label="E_кин")
    ax2.fill_between(x, np.clip(m-s, 1e-3, None), m+s, step="mid", alpha=0.3)
    ax2.set_xlabel("поколение")
    ax2.set_ylabel("E, MeV")
    ax2.set_title("Кинетическая энергия")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    output = out_dir / "EnergyGraph.png"
    fig.savefig(output, dpi=250)
    plt.close(fig)
    print(f"Сохранено: {output}")


def plot_mean_position(files, out_dir, r_star):
    pos_histories = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            if "hist_mean_pos" not in data:
                continue
            pos = np.asarray(data["hist_mean_pos"], dtype=float)
        if pos.ndim == 2 and pos.shape[1] == 3 and len(pos):
            pos_histories.append(pos / r_star)
    if not pos_histories:
        print("3D положение пропущено: в NPZ нет hist_mean_pos.")
        return

    mean_positions, steps, n_runs_at_step = [], [], []
    max_len = max(len(p) for p in pos_histories)
    for i in range(max_len):
        pts = np.asarray([p[i] for p in pos_histories if len(p) > i and np.all(np.isfinite(p[i]))])
        if len(pts):
            mean_positions.append(pts.mean(axis=0))
            steps.append(i)
            n_runs_at_step.append(len(pts))
    mean_positions = np.asarray(mean_positions)
    steps = np.asarray(steps, dtype=int)

    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 64), np.linspace(0, np.pi, 32))
    sx, sy, sz = np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)
    fig = plt.figure(figsize=(14, 6))
    ax_overview = fig.add_subplot(1, 2, 1, projection="3d")
    ax_zoom = fig.add_subplot(1, 2, 2, projection="3d")

    def draw(ax, title, limits=None):
        ax.plot_surface(sx, sy, sz, color="steelblue", alpha=0.45, linewidth=0,
                        antialiased=True, shade=True)
        if len(mean_positions):
            ax.plot(mean_positions[:, 0], mean_positions[:, 1], mean_positions[:, 2],
                    color="darkorange", linewidth=1.8, marker="o", markersize=4,
                    label="Среднее положение")
            ax.scatter(mean_positions[:, 0], mean_positions[:, 1], mean_positions[:, 2],
                       c=steps, cmap="viridis", s=42, depthshade=False)
            for xyz, step_i in zip(mean_positions, steps):
                ax.text(*xyz, str(step_i), fontsize=8)
            if len(mean_positions) > 1:
                delta = np.diff(mean_positions, axis=0)
                ax.quiver(mean_positions[:-1, 0], mean_positions[:-1, 1], mean_positions[:-1, 2],
                          delta[:, 0], delta[:, 1], delta[:, 2],
                          color="black", arrow_length_ratio=0.18, linewidth=0.7)
        ax.set_xlabel("x / R_star")
        ax.set_ylabel("y / R_star")
        ax.set_zlabel("z / R_star")
        ax.set_title(title)
        ax.set_box_aspect((1, 1, 1))
        ax.grid(True, alpha=0.25)
        if limits is None:
            extent = max(1.2, float(np.nanmax(np.abs(mean_positions))) * 1.12)
            ax.set_xlim(-extent, extent); ax.set_ylim(-extent, extent); ax.set_zlim(-extent, extent)
            ax.legend(loc="upper left")
        else:
            ax.set_xlim(-limits, limits); ax.set_ylim(-limits, limits); ax.set_zlim(-limits, limits)

    draw(ax_overview, f"Общий вид: средняя траектория ({len(pos_histories)} запусков)")
    draw(ax_zoom, "Приближение поверхности пульсара", limits=3.0)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(
        vmin=int(steps.min()), vmax=max(int(steps.max()), int(steps.min())+1)))
    sm.set_array([])
    fig.colorbar(sm, ax=[ax_overview, ax_zoom], shrink=0.68, pad=0.08, label="Номер шага")
    fig.suptitle("Движение среднего положения частиц относительно пульсара", y=0.98)
    fig.tight_layout()
    output = out_dir / "MeanPosition.png"
    fig.savefig(output, dpi=250)
    plt.close(fig)
    print(f"Сохранено: {output}")


def main():
    parser = argparse.ArgumentParser(description="Графики каскада из CSV/NPZ в стиле ноутбука")
    parser.add_argument("inputs", nargs="+", help="NPZ/CSV-файлы или папки")
    parser.add_argument("--out-dir", default="plots", help="Папка для графиков")
    parser.add_argument("--min-energy", type=float, default=0.1, help="Нижняя граница энергии, MeV")
    parser.add_argument("--bins", type=int, default=30, help="Число логарифмических бинов спектра")
    parser.add_argument("--n-gens", type=int, default=None, help="Длина графика поколений (по умолчанию max из файлов)")
    parser.add_argument("--r-star", type=float, default=1.0,
                        help="R_star в тех же единицах, что координаты NPZ; для нормировки 3D")
    parser.add_argument("--skip-position", action="store_true", help="Не строить 3D график среднего положения")
    args = parser.parse_args()

    if args.min_energy <= 0 or args.bins < 2 or args.r_star <= 0:
        parser.error("--min-energy и --r-star должны быть >0; --bins >=2")

    npz_files, csv_files = [], []
    for item in args.inputs:
        path = Path(item)
        candidates = sorted(path.glob("*.npz")) + sorted(path.glob("*.csv")) if path.is_dir() else [path]
        for p in candidates:
            if p.is_file() and p.suffix.lower() == ".npz":
                npz_files.append(p)
            elif p.is_file() and p.suffix.lower() == ".csv":
                csv_files.append(p)
    npz_files = sorted(set(npz_files))
    csv_files = sorted(set(csv_files))
    if not npz_files and not csv_files:
        parser.error("Не найдены .npz/.csv файлы")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV spectra, plotted individually (CSV summary table is not an energy spectrum).
    if csv_files:
        plot_csv_files(csv_files, out_dir, args.min_energy, args.bins)

    if npz_files:
        # Figure A: photon spectrum (same mean ± SEM treatment as supplied source).
        _plot_average_spectrum(
            npz_files, ["hist_ph_E"], ["фотоны"],
            f"Спектр фотонов: среднее по {len(npz_files)} запускам",
            "E, MeV", out_dir / "PhotonSpectre.png", args.min_energy, args.bins,
        )
        # Figure B: e-/e+ spectrum.
        _plot_average_spectrum(
            npz_files, ["hist_el_E", "hist_pos_E"], ["e-", "e+"],
            f"Спектры e-/e+: среднее по {len(npz_files)} запускам",
            "T, MeV", out_dir / "eSpectre.png", args.min_energy, args.bins,
        )
        # Escaped particles, split by the two exit channels.
        available = []
        with np.load(npz_files[0], allow_pickle=False) as first:
            available = [k for k in ESCAPE_KEYS if k in first]
        if available:
            _plot_average_spectrum(
                npz_files,
                available,
                ["e-: открытая линия", "e+: открытая линия", "e-: Rmax", "e+: Rmax"][:len(available)],
                f"Спектры покинувших магнитосферу: среднее по {len(npz_files)} запускам",
                "T, MeV", out_dir / "EscapedSpectre.png", args.min_energy, args.bins,
            )
        plot_evolution(npz_files, out_dir, args.n_gens)
        if not args.skip_position:
            plot_mean_position(npz_files, out_dir, args.r_star)

    print(f"\nГрафики сохранены в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
