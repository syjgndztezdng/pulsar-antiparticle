from operator import contains
import subprocess
import sys, time
from config import *
import matplotlib.pyplot as plt

M_E = 0.51099895
procs = []
t0 = time.time()

for i in range(n_workers):
    procs.append(subprocess.Popen([
        sys.executable,
        "worker.py",
        "--id", str(i),
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1))

readiness = [False] * n_workers

while True:
    for i, proc in enumerate(procs):
        command = proc.stdout.read().strip().splitlines()[-1]
        if contains(command, "DONE"):
            print(command)
            readiness[i] = True
        else:
            print(command)
            readiness[i] = True

    if all(readiness):
        break
    time.sleep(0.1)

dt = (time.time() - t0)
print(f"All done in {dt:.2f} s")

mc_runs = []

for i in range(n_workers):
    with np.load(f"./results/results_{i}.npz", allow_pickle=True) as data:
        mc_runs.append(data["result"].item())



fin_N = np.array([len(r["charged"]) for r in mc_runs], dtype=float)
fin_E = np.array([r["hist_steps"][-1][6] if r["hist_steps"] else 0.0 for r in mc_runs])
born_ph = np.array([len(r["hist_ph_E"]) for r in mc_runs], dtype=float)
born_el = np.array([len(r["hist_el_E"]) for r in mc_runs], dtype=float)
born_ps = np.array([len(r["hist_pos_E"]) for r in mc_runs], dtype=float)
esc_el = np.array([len(r.get("hist_esc_el_E", [])) for r in mc_runs], dtype=float)
esc_ps = np.array([len(r.get("hist_esc_pos_E", [])) for r in mc_runs], dtype=float)
esc_open = np.array([
    len(r.get("hist_esc_open_el_E", [])) + len(r.get("hist_esc_open_pos_E", []))
    for r in mc_runs
], dtype=float)
esc_Rmax = np.array([
    len(r.get("hist_esc_Rmax_el_E", [])) + len(r.get("hist_esc_Rmax_pos_E", []))
    for r in mc_runs
], dtype=float)
budge = np.array([r["hist_steps"][-1][6] + M_E * len(r["charged"]) + r["E_untracked"]
                  if r["hist_steps"] else np.nan for r in mc_runs])

print("=== МОНТЕ-КАРЛО: среднее ± стд ===")
for name, v in [("финальное N", fin_N), ("финальная E_кин", fin_E),
                ("рождено фотонов", born_ph), ("рождено e-", born_el),
                ("рождено e+", born_ps), ("ушло e-", esc_el),
                ("ушло e+", esc_ps), ("ушло по открытым", esc_open),
                ("ушло через Rmax", esc_Rmax), ("бюджет E_full", budge)]:
    mean_v = v.mean()
    std_v = v.std(ddof=1)
    rel_v = 100 * std_v / mean_v if np.isfinite(mean_v) and mean_v != 0 else np.nan
    print(f"{name:18s}: {mean_v:10.2f} ± {std_v:8.2f}  (разброс {rel_v:.1f}%)")


# --- средние спектры с полосой ±std ---
all_energies = []
for r in mc_runs:
    all_energies.extend(r.get("hist_ph_E", []))
    all_energies.extend(r.get("hist_el_E", []))
    all_energies.extend(r.get("hist_pos_E", []))
    all_energies.extend(r.get("hist_esc_el_E", []))
    all_energies.extend(r.get("hist_esc_pos_E", []))

if not all_energies:
    raise ValueError("Во всех Monte Carlo-прогонах нет энергий для построения спектров.")

Emax = max(max(all_energies), min_energy * 1.001)
bins = np.logspace(np.log10(min_energy), np.log10(Emax), 31)
bc = np.sqrt(bins[:-1] * bins[1:])
Hph = np.array([np.histogram(r["hist_ph_E"], bins=bins)[0] for r in mc_runs], dtype=float)
Hel = np.array([np.histogram(r["hist_el_E"], bins=bins)[0] for r in mc_runs], dtype=float)
Hps = np.array([np.histogram(r["hist_pos_E"], bins=bins)[0] for r in mc_runs], dtype=float)
Hesc_el = np.array([
    np.histogram(r.get("hist_esc_el_E", []), bins=bins)[0] for r in mc_runs
], dtype=float)
Hesc_pos = np.array([
    np.histogram(r.get("hist_esc_pos_E", []), bins=bins)[0] for r in mc_runs
], dtype=float)

figA, axA = plt.subplots()
m, s = Hph.mean(axis=0), Hph.std(axis=0, ddof=1) / np.sqrt(N_RUNS)
axA.step(bc, m, where="mid", label=f"фотоны (всего {born_ph.mean():.0f} ± {born_ph.std(ddof=1):.0f})")
axA.fill_between(bc, np.clip(m - s, 1e-3, None), m + s, step="mid", alpha=0.3)
axA.set_xscale("log"); axA.set_yscale("log")
axA.set_xlabel("E, MeV"); axA.set_ylabel("dN/dE")
axA.set_title(f"Спектр фотонов: среднее по {N_RUNS} запускам")
axA.legend(); axA.grid(True, which="both", alpha=0.3)
figA.tight_layout(); figA.show()
# figA.savefig("PhotonSpectre", dpi=1000)

figB, axB = plt.subplots()
for H, tag in [(Hel, "e-"), (Hps, "e+")]:
    m, s = H.mean(axis=0), H.std(axis=0, ddof=1) / np.sqrt(N_RUNS)
    axB.step(bc, m, where="mid", label=tag)
    axB.fill_between(bc, np.clip(m - s, 1e-3, None), m + s, step="mid", alpha=0.3)
axB.set_xscale("log"); axB.set_yscale("log")
axB.set_xlabel("T, MeV"); axB.set_ylabel("dN/dT")
axB.set_title(f"Спектры e-/e+: среднее по {N_RUNS} запускам")
axB.legend(); axB.grid(True, which="both", alpha=0.3)
figB.tight_layout(); figB.show()
# figB.savefig("eSpectre", dpi=1000)


# --- средний спектр e-/e+, покинувших магнитосферу ---
figD, axD = plt.subplots()
for H, tag in [(Hesc_el, "ушедшие e-"), (Hesc_pos, "ушедшие e+")]:
    m, s = H.mean(axis=0), H.std(axis=0, ddof=1) / np.sqrt(N_RUNS)
    axD.step(bc, m, where="mid", label=tag)
    axD.fill_between(
        bc, np.clip(m - s, 1e-3, None), m + s,
        step="mid", alpha=0.3
    )
axD.set_xscale("log"); axD.set_yscale("log")
axD.set_xlabel("T, MeV"); axD.set_ylabel("dN/dT")
axD.set_title(f"Спектр покинувших магнитосферу частиц: среднее по {N_RUNS} запускам")
axD.legend(); axD.grid(True, which="both", alpha=0.3)
figD.tight_layout(); figD.show()


# --- эволюция N(t), E(t): среднее ± std (оборванные прогоны дополняем финалом) ---
def _pad(key, idx):
    arr = []
    for r in mc_runs:
        v = [s[idx] for s in r["hist_steps"]]
        v += [v[-1]] * (N_GENS - len(v)) if v else [0.0] * N_GENS
        arr.append(v[:N_GENS])
    return np.array(arr, dtype=float)

NN, EE = _pad(None, 0), _pad(None, 6)
figC, (axC1, axC2) = plt.subplots(1, 2, figsize=(11, 4))
m, s = NN.mean(axis=0), NN.std(axis=0, ddof=1) / np.sqrt(N_RUNS)
axC1.step(range(N_GENS), m, where="mid", label="N заряженных")
axC1.fill_between(range(N_GENS), np.clip(m - s, 1e-3, None), m + s, step="mid", alpha=0.3)
axC1.set_yscale("log"); axC1.set_xlabel("поколение"); axC1.set_ylabel("N")
axC1.set_title("Рост каскада"); axC1.legend(); axC1.grid(True, which="both", alpha=0.3)
m, s = EE.mean(axis=0), EE.std(axis=0, ddof=1) / np.sqrt(N_RUNS)
axC2.step(range(N_GENS), m, where="mid", label="E_кин")
axC2.fill_between(range(N_GENS), np.clip(m - s, 1e-3, None), m + s, step="mid", alpha=0.3)
axC2.set_xlabel("поколение"); axC2.set_ylabel("E, MeV")
axC2.set_title("Кинетическая энергия"); axC2.legend(); axC2.grid(True, alpha=0.3)
figC.tight_layout(); figC.show()
# figC.savefig("EnergyGraph", dpi=1000)
plt.show()
