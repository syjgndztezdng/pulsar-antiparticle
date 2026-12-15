#!/usr/bin/env python3
"""Run one Monte-Carlo cascade realization and save its result to an NPZ file."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np


def _arr(values, dtype=float):
    return np.asarray(list(values), dtype=dtype)


def _vecs(items, key):
    values = []
    for item in items:
        value = np.asarray(item.get(key, np.full(3, np.nan)), dtype=float).ravel()[:3]
        if value.size == 3:
            values.append(value)
    return np.asarray(values, dtype=float).reshape((-1, 3)) if values else np.empty((0, 3), dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser(description="Один независимый прогон каскада")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gens", type=int, default=40)
    parser.add_argument("--alpha-deg", type=float, default=36.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verbose", action="store_true", help="Подробный пошаговый лог каскада")
    args = parser.parse_args()

    # Seed both Python and NumPy RNGs. run_cascade also seeds NumPy internally.
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Import only inside main, after interpreter/environment setup.
    import simulation_core as sim

    sim.alpha_deg = float(args.alpha_deg)
    sim.alpha = np.deg2rad(sim.alpha_deg)

    started = time.perf_counter()
    print(
        f"[worker pid={os.getpid()}] seed={args.seed}, gens={args.gens}, "
        f"alpha={args.alpha_deg:.3f} deg",
        flush=True,
    )
    result = sim.run_cascade(seed=args.seed, n_gens=args.gens, verbose=args.verbose)

    escaped_all = list(result.get("escaped", []))
    escaped_spectrum = [
        p for p in escaped_all
        if p.get("reason") in ("open_line_outward", "Rmax")
        and p.get("PDG") in (11, -11)
        and np.isfinite(float(p.get("T", np.nan)))
    ]
    final_particles = list(result.get("charged", []))

    final_pdg = []
    final_T = []
    final_r = []
    final_v = []
    for p in final_particles:
        part = p.get("Particle", {})
        track = p.get("Track", {})
        final_pdg.append(int(part.get("PDG", 0)))
        final_T.append(float(part.get("T", np.nan)))
        final_r.append(np.asarray(track.get("Coordinates", np.full(3, np.nan)), dtype=float).ravel()[:3])
        final_v.append(np.asarray(track.get("Velocities", np.full(3, np.nan)), dtype=float).ravel()[:3])

    esc_r = _vecs(escaped_spectrum, "r")
    esc_v = _vecs(escaped_spectrum, "v")
    esc_reason = np.asarray([str(p.get("reason", "unknown")) for p in escaped_spectrum], dtype="U32")
    esc_pdg = _arr([p.get("PDG", 0) for p in escaped_spectrum], dtype=np.int32)
    esc_T = _arr([p.get("T", np.nan) for p in escaped_spectrum], dtype=float)
    esc_gen = _arr([p.get("gen", -1) for p in escaped_spectrum], dtype=np.int32)

    hist_steps = np.asarray(result.get("hist_steps", []), dtype=float)
    hist_steps = hist_steps.reshape((-1, 7)) if hist_steps.size else np.empty((0, 7), dtype=float)
    hist_mean_pos = np.asarray(result.get("hist_mean_pos", np.empty((0, 3))), dtype=float)
    if hist_mean_pos.size:
        hist_mean_pos = hist_mean_pos.reshape((-1, 3))
    else:
        hist_mean_pos = np.empty((0, 3), dtype=float)

    metadata = {
        "seed": args.seed,
        "n_gens_requested": args.gens,
        "alpha_deg": args.alpha_deg,
        "pid": os.getpid(),
        "runtime_seconds": time.perf_counter() - started,
        "escape_reasons": {name: int(np.sum(esc_reason == name)) for name in ("open_line_outward", "Rmax")},
    }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        hist_ph_E=np.asarray(result.get("hist_ph_E", []), dtype=float),
        hist_el_E=np.asarray(result.get("hist_el_E", []), dtype=float),
        hist_pos_E=np.asarray(result.get("hist_pos_E", []), dtype=float),
        hist_esc_el_E=np.asarray(result.get("hist_esc_el_E", []), dtype=float),
        hist_esc_pos_E=np.asarray(result.get("hist_esc_pos_E", []), dtype=float),
        hist_esc_open_el_E=np.asarray(result.get("hist_esc_open_el_E", []), dtype=float),
        hist_esc_open_pos_E=np.asarray(result.get("hist_esc_open_pos_E", []), dtype=float),
        hist_esc_Rmax_el_E=np.asarray(result.get("hist_esc_Rmax_el_E", []), dtype=float),
        hist_esc_Rmax_pos_E=np.asarray(result.get("hist_esc_Rmax_pos_E", []), dtype=float),
        escaped_pdg=esc_pdg,
        escaped_T=esc_T,
        escaped_reason=esc_reason,
        escaped_gen=esc_gen,
        escaped_r=esc_r,
        escaped_v=esc_v,
        hist_steps=hist_steps,
        hist_mean_pos=hist_mean_pos,
        final_pdg=np.asarray(final_pdg, dtype=np.int32),
        final_T=np.asarray(final_T, dtype=float),
        final_r=np.asarray(final_r, dtype=float).reshape((-1, 3)) if final_r else np.empty((0, 3)),
        final_v=np.asarray(final_v, dtype=float).reshape((-1, 3)) if final_v else np.empty((0, 3)),
        E_untracked=np.asarray(float(result.get("E_untracked", 0.0))),
        E_FULL0=np.asarray(float(result.get("E_FULL0", np.nan))),
        n_stopped=np.asarray(int(result.get("n_stopped", 0))),
        r_origin=np.asarray(result.get("r_origin", np.full(3, np.nan)), dtype=float),
    )
    tmp.replace(output)

    n_e = int(np.sum(esc_pdg == 11))
    n_p = int(np.sum(esc_pdg == -11))
    print(
        f"[worker pid={os.getpid()}] saved={output.name}; "
        f"escaped e-={n_e}, e+={n_p}; "
        f"time={metadata['runtime_seconds']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
