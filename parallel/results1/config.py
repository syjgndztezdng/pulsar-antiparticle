from gtsimulation.Global import Units
import numpy as np

n_workers = 5
N_GENS = 10
N_RUNS = n_workers


min_energy = 1e-2  # Пороговая энергия в МэВ
dt = 1e-8
n_steps = 1e5 # для фотонов
e_dt = {"UseAdaptiveStep": True, "InitialStep": 1e-5}

ph_dt = 1e-6
photons_per_electron = 10  # размножение в el_step: фотонов на 1 электрон
low_branch_Tmax = 10.0  # ниже этой T (МэВ): только кванты low_photon_energy
low_photon_energy = 2.0  # энергия кванта низкоэнергетической ветки, МэВ
n_push = 600  # шагов Boris-push на поколение (~1 гирооборот при адаптивном шаге)
m0 = 4.4e26 #амплитуда момента магнитного поля
R_lc = 1.08e7
alpha = np.deg2rad(32)
border = 3*R_lc
R_star = 12e3
r_esc = border  # Rmax для убегающих электронов, м

T_el_prime = 0.1 * Units.TeV
radLosses = [True, {"Photons": True, "MinE": Units.GeV, "MaxE": T_el_prime}]

#latitude = 0
#r_0 = np.array([np.cos(latitude), 0, np.sin(latitude)]) * R_star 
#v_0 = np.array([np.cos(latitude), 0, np.sin(latitude)])

r_0 = np.array([0, 0, 1]) * R_star * 10
v_0 = np.array([-1, 0, 0])
