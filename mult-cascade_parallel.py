import numpy as np
from collections import defaultdict
from types import SimpleNamespace
from numba import njit
import math

from gtsimulation.Global import Units, Constants, codes
from gtsimulation.MagneticFields import AbsBfield
from gtsimulation.Particle.Generators import Distributions, Spectrums
from gtsimulation.Particle import Flux
from gtsimulation.Algos import BunemanBorisSimulator

from types import SimpleNamespace

import contextlib
import io as _io
import os
import copy
from concurrent.futures import ThreadPoolExecutor
from gtsimulation.Algos import BunemanBorisSimulator
from concurrent.futures import ProcessPoolExecutor


class dipole_field(AbsBfield):
    def __init__(self, m0: float) -> None:
        self.m0 = m0
        self.m_vector = np.array([0, 0, 1]) * m0
        self.use_meters = True
        self.use_tesla = True


    def CalcBfield(self, x, y, z):
        return np.array(self.__calc_bfield(x, y, z, self.m_vector))
    
    @staticmethod
    @njit(fastmath=True)
    def __calc_bfield(x, y, z, m_vector):
        r_mag2 = x**2 + y**2 + z**2
        r_mag = np.sqrt(r_mag2)
    
        if r_mag == 0.0:
            return 0.0, 0.0, 0.0
        
        dot_product = m_vector[0]*x + m_vector[1]*y + m_vector[2]*z
    
        r3_inv = 1.0 / (r_mag2 * r_mag)       # 1 / r^3
        r5_inv = r3_inv / r_mag2              # 1 / r^5
    
        factor1 = 3.0 * dot_product * r5_inv  
        factor2 = r3_inv                       
    
        Bx = 1e-7 * (factor1 * x - factor2 * m_vector[0]) * 1e9
        By = 1e-7 * (factor1 * y - factor2 * m_vector[1]) * 1e9
        Bz = 1e-7 * (factor1 * z - factor2 * m_vector[2]) * 1e9
    
        return Bx, By, Bz

    def UpdateState(self, newDate):
        pass

    def to_string(self):
        s = f"""Type: Dipole Magnetic Field
        Version: 1.0"""

        return s

class ArraySpectrum:
    def __init__(self, energies):
        self.energies = np.asarray(energies, dtype=float)

    def generate_energy_spectrum(self, *args, **kwargs):
        return self.energies


class ArrayDistribution:
    def __init__(self, coords, vels):
        self.coords = np.asarray(coords, dtype=float)
        self.vels = np.asarray(vels, dtype=float)

    def generate_coordinates(self, *args, **kwargs):
        return self.coords, self.vels
def el_step(
    step,
    n_steps,
    bfield,
    flux,
    photons_per_electron=2,
    sample_spectrum=True,
    min_photon_energy=0.0,
    low_branch_Tmax=10.0,
    low_photon_energy=2.0,
):
    """Синхротронные фотоны от заряженных частиц (квантово-аналитическая оценка).

    На вход - Flux или список Flux, на выход - Flux фотонов (PDG=22).
    photons_per_electron задает размножение: сколько фотонов рождает
    ждый электрон за один глобальный шаг каскада. Учитывает квантовые
    эффекты синхротронного излучения в сильных магнитных полях (параметр chi).
    """
    COEFF_EC_MEV_PER_TESLA = 1.736465e-10
    B_cr = 4.41e9  # Критическое поле Швингера в Тесла

    # --- Вложенная функция квантового сэмплирования синхротронного спектра ---
    def sample_quantum_synchrotron_fast(T_rem, M, B_perp):
        """Быстрое сэмплирование квантового синхротронного спектра без scipy.

        Использует аналитическую аппроксимацию функций Бесселя для метода
        отбора фон Неймана. Подходит для ТэВ электронов в полях магнетаров.
        """
        E_e = T_rem + M  # Полная энергия электрона в МэВ
        gamma = E_e / M
        chi = (gamma * B_perp) / B_cr

        # --- КЛАССИЧЕСКИЙ РЕЖИМ (при малых полях/энергиях) ---
        if chi < 0.01:
            E_c = COEFF_EC_MEV_PER_TESLA * (gamma**2) * B_perp
            energy_photon = np.random.gamma(shape=1.333, scale=0.231) * E_c
            return min(energy_photon, T_rem)

        # --- КВАНТОВЫЙ РЕЖИМ (Аналитический метод отбора) ---

        # 1. Быстрая аппроксимация функции Макдональда x * K_2/3(x)
        def fast_x_k23(x):
            if x <= 0:
                return 0.0
            if x < 2.0:
                return 1.022 * (x**0.3333) - 0.456 * x + 0.111 * (x**2)
            if x < 20.0:
                num = 1.2533 * np.exp(-x) * (x**0.5)
                denom = 1.0 + 0.281 / x - 0.035 / (x**2)
                return num / denom
            return 0.0  # Экспоненциальный хвост ушел в ноль

        # 2. Быстрая аппроксимация интеграла от K_1/3 (функция интенсивности излучения)
        def fast_int_k13(x):
            if x <= 0:
                return 2.118  # Предел при x -> 0
            if x < 4.0:
                return 2.118 * np.exp(-0.95 * (x**0.6666))
            if x < 20.0:
                return 1.2533 * np.exp(-x) / (np.sqrt(x) + 1e-5)
            return 0.0

        # Квантовая функция плотности вероятности (Баер-Катков)
        def quantum_pdf_fast(u, chi):
            y = (2.0 / (3.0 * chi)) * (u / (1.0 - u))
            term_k23 = fast_x_k23(y)
            term_int = fast_int_k13(y)
            shape_func = (
                1.0 - u + 1.0 / (1.0 - u)
            ) * term_k23 - y * term_int
            return max(0.0, shape_func)

        # Динамическая верхняя граница для метода отбора
        max_pdf = 1.5 if chi < 10.0 else 0.8 / (chi**0.333)
        max_pdf = max(0.2, max_pdf)

        # Цикл отбора фон Неймана
        for _ in range(100):  # Защита от бесконечного цикла
            u_trial = np.random.uniform(0.001, 0.999)
            f_trial = np.random.uniform(0.0, max_pdf)

            if f_trial < quantum_pdf_fast(u_trial, chi):
                energy_photon = u_trial * E_e
                return min(energy_photon, T_rem)

        # На крайний случай (если отбор не сошелся), отдаем безопасную оценку
        return min(0.25 * E_e, T_rem)

    # --- Основной цикл обработки потоков частиц ---
    all_coords = []
    all_dirs = []
    all_energies = []

    fluxes = flux if isinstance(flux, list) else [flux]

    for flux_item in fluxes:
        if not hasattr(flux_item, "particles"):
            continue

        for particle in flux_item.particles:
            r = np.array(particle.coordinates, dtype=float)
            v_vec = np.array(particle.velocities, dtype=float)

            # Проверка на NaN и нули в координатах/скоростях
            if np.any(np.isnan(r)) or np.any(np.isnan(v_vec)):
                continue

            v_norm = np.linalg.norm(v_vec)
            if v_norm == 0 or np.isnan(v_norm):
                continue
            v_dir = v_vec / v_norm

            T_rem = float(particle.T)
            if T_rem <= 0 or np.isnan(T_rem):
                continue

            M = particle.M if particle.M > 0 else 0.51099895

            Bx_nT, By_nT, Bz_nT = bfield.CalcBfield(r[0], r[1], r[2]) 
            B_vec_tesla = np.array([Bx_nT, By_nT, Bz_nT], dtype=float) * 1e-9
            B_mag = np.linalg.norm(B_vec_tesla)

            if B_mag == 0.0 or np.isnan(B_mag):
                continue

            B_cross_v = np.cross(v_dir, B_vec_tesla)
            B_perp = np.linalg.norm(B_cross_v)

            if B_perp == 0.0 or np.isnan(B_perp):
                continue

            if np.abs(v_dir[2]) < 0.9:
                ortho1 = np.cross(v_dir, np.array([0, 0, 1]))
            else:
                ortho1 = np.cross(v_dir, np.array([1, 0, 0]))

            ortho1_norm = np.linalg.norm(ortho1)
            if ortho1_norm == 0 or np.isnan(ortho1_norm):
                continue
            ortho1 /= ortho1_norm
            ortho2 = np.cross(v_dir, ortho1)

            def emit_dir(theta_std):
                theta = np.random.rayleigh(scale=theta_std)
                phi = np.random.uniform(0, 2 * np.pi)
                d = (
                    np.cos(theta) * v_dir
                    + np.sin(theta) * np.cos(phi) * ortho1
                    + np.sin(theta) * np.sin(phi) * ortho2
                )
                n = np.linalg.norm(d)
                if n > 0 and not np.isnan(n):
                    d /= n
                else:
                    d = v_dir.copy()
                return d

            if T_rem < low_branch_Tmax:
                # --- Низкоэнергетическая ветка: только кванты 2 МэВ ---
                if low_photon_energy < min_photon_energy:
                    pass
                else:
                    n_emit = min(
                        int(T_rem // low_photon_energy), photons_per_electron
                    )
                    for _ in range(n_emit):
                        gamma_le = (T_rem + M) / M
                        dir_photon = emit_dir(1.0 / gamma_le)
                        T_rem -= low_photon_energy
                        all_coords.append(r.copy())
                        all_dirs.append(dir_photon)
                        all_energies.append(low_photon_energy)
            else:
                # --- Релятивистская ветка: квантовое сэмплирование спектра с охлаждением ---
                for _ in range(photons_per_electron):
                    if T_rem <= 0 or np.isnan(T_rem):
                        break
                    gamma = (T_rem + M) / M
                    if gamma <= 1.0:
                        break

                    theta_std = 1.0 / gamma
                    dir_photon = emit_dir(theta_std)

                    if sample_spectrum:
                        # Используем внедренную квантовую функцию вместо классического гамма-распределения
                        energy_photon = sample_quantum_synchrotron_fast(
                            T_rem, M, B_perp
                        )
                    else:
                        # Классическая оценка критической энергии (если сэмплирование спектра выключено)
                        E_c = COEFF_EC_MEV_PER_TESLA * (gamma**2) * B_perp
                        energy_photon = min(E_c, T_rem)

                    # Финальная страховка по энергии
                    energy_photon = min(energy_photon, T_rem)
                    if not np.isfinite(energy_photon) or energy_photon <= 0:
                        break
                    if energy_photon < min_photon_energy:
                        continue

                    T_rem -= energy_photon

                    all_coords.append(r.copy())
                    all_dirs.append(dir_photon)
                    all_energies.append(energy_photon)

            # Деградация родителя: остаток после излучения
            particle.T = T_rem
            particle.E = T_rem + M

    if not all_energies:
        coords_arr = np.empty((0, 3))
        dirs_arr = np.empty((0, 3))
        energies_arr = np.empty((0,))
    else:
        coords_arr = np.array(all_coords)
        dirs_arr = np.array(all_dirs)
        energies_arr = np.array(all_energies)

    spec = SimpleNamespace(
        generate_energy_spectrum=lambda *a, e=energies_arr, **kw: e
    )
    dist = SimpleNamespace(
        generate_coordinates=lambda *a, c=coords_arr, v=dirs_arr, **kw: (c, v)
    )

    photon_flux = Flux(
        Spectrum=spec,
        Distribution=dist,
        PDGcode=22,
        Nevents=len(energies_arr),
    )
    photon_flux.generate()

    return photon_flux


def dicts_to_flux(list_part):
    """Конвертирует список словарей частиц coarse-каскада в список Flux.
    """
    grouped = defaultdict(list)
    for item in list_part:
        pdg = item["Particle"]["PDG"]
        grouped[pdg].append(item)

    flux_list = []
    for pdg, items in grouped.items():
        # Coordinates/Velocities могут быть векторами (3,) - приводим к (3,)
        coords = np.array(
            [np.asarray(p["Track"]["Coordinates"], dtype=float).ravel()[:3] for p in items]
        )
        vels = np.array(
            [np.asarray(p["Track"]["Velocities"], dtype=float).ravel()[:3] for p in items]
        )
        energies = np.array([float(p["Particle"]["T"]) for p in items])

        spec = ArraySpectrum(energies)
        dist = ArrayDistribution(coords, vels)

        flux_item = Flux(
            Spectrum=spec,
            Distribution=dist,
            PDGcode=pdg,
            Nevents=len(items),
        )
        flux_item.generate()

        flux_list.append(flux_item)

    return flux_list


def fluxes_to_dicts(flux_in, min_energy=0.0):
    """Собирает список словарей частиц из Flux / list[Flux].
    """
    fluxes = flux_in if isinstance(flux_in, list) else [flux_in]
    out = []
    for f in fluxes:
        if not hasattr(f, "particles"):
            continue
        for p in f.particles:
            T = float(p.T)
            if not np.isfinite(T) or T < min_energy:
                continue
            out.append({
                "Track": {
                    "Coordinates": np.array(p.coordinates, dtype=float).copy(),
                    "Velocities": np.array(p.velocities, dtype=float).copy(),
                },
                "Particle": {"PDG": p.PDG, "M": p.M, "T": T},
            })
    return out


from PhotonSimulator import PhotonSimulator
from gtsimulation.Global import Constants, Units

def _cascade_sample_pair_momenta(T, V, B, epsilon):
    MASS_E_C2 = Constants.me * Units.MeV

    V = np.asarray(V, dtype=float)
    _n = np.linalg.norm(V)
    if _n > 0 and np.isfinite(_n):
        V = V / _n

    b_axis = B / np.linalg.norm(B)

    cos_theta = np.clip(np.dot(V, b_axis), -1.0, 1.0)
    sin_theta = np.sqrt(1.0 - cos_theta**2)

    omega_prime = T * sin_theta
    E1_prime = epsilon * omega_prime
    E2_prime = (1.0 - epsilon) * omega_prime

    # в проростейшем приближении продольный импульс p_z' = 0
    p_z_prime = 0.0

    p_perp1_prime = np.sqrt(np.maximum(0.0, E1_prime**2 - p_z_prime**2 - MASS_E_C2**2))
    p_perp2_prime = np.sqrt(np.maximum(0.0, E2_prime**2 - p_z_prime**2 - MASS_E_C2**2))

    x_axis = V - cos_theta * b_axis
    norm_x = np.linalg.norm(x_axis)

    if norm_x > 1e-10:
        x_axis /= norm_x
    else:
        if abs(b_axis[0]) < 0.8:
            x_axis = np.array([1.0, 0.0, 0.0]) - b_axis[0] * b_axis
        else:
            x_axis = np.array([0.0, 1.0, 0.0]) - b_axis[1] * b_axis
        x_axis /= np.linalg.norm(x_axis)

    y_axis = np.cross(b_axis, x_axis)

    p1_local_prime = np.array([p_perp1_prime, 0.0, p_z_prime])
    p2_local_prime = np.array([p_perp2_prime, 0.0, -p_z_prime])

    beta = cos_theta
    gamma = 1.0 / sin_theta if sin_theta > 1e-10 else 1.0

    def lorentz_boost(E_prime, p_prime_vec, beta, gamma, x_dir, y_dir, z_dir):
        p_x_prime = p_prime_vec[0]
        p_y_prime = p_prime_vec[1]
        p_z_prime = p_prime_vec[2]

        p_z_lab = gamma * (p_z_prime + beta * E_prime)

        p_x_lab = p_x_prime
        p_y_lab = p_y_prime

        p_lab_vector = p_x_lab * x_dir + p_y_lab * y_dir + p_z_lab * z_dir
        return p_lab_vector

    P1_lab = lorentz_boost(E1_prime, p1_local_prime, beta, gamma, x_axis, y_axis, b_axis)
    P2_lab = lorentz_boost(E2_prime, p2_local_prime, beta, gamma, x_axis, y_axis, b_axis)

    return P1_lab, P2_lab

def _cascade_get_electrons_energies(self, T, chi):
    e_min = Constants.me * Units.MeV / T
    e_max = 1 - e_min
    for _ in range(20):
        rnd = np.random.random()

        is_mirrored = rnd > 0.5
        u_normalized = (rnd if not is_mirrored else 1.0 - rnd) * 2.0

        one_side_eps = self.CDF_Interpolator([np.log10(chi), u_normalized])[0]

        epsilon = one_side_eps if not is_mirrored else 1.0 - one_side_eps

        # таблица CDF создана только от 0 до 0.5 потому что она симметрична
        if e_min <= epsilon <= e_max:
            E1 = T * epsilon
            E2 = T - E1
            return E1, E2, epsilon

    eps = min(max(0.5, e_min), e_max)
    return T * eps, T * (1.0 - eps), eps


def _cascade_PMConversion(self, T, r, V, B_tesla, polarisation_mode, path, Gen=0):
    MASS_E_C2 = Constants.me * Units.MeV
    B_crit = 4.414e13  # Критическое поле в Гауссах
    a = Constants.alpha # Постоянная тонкой структуры
    l = 3.8615926744e-13 # Приведенная комптонвская длина волны [m]


    B = B_tesla * 1e4 # перевожу в Гауссы
    B_abs = np.linalg.norm(B)

    if B_abs != 0:
        cos_theta = np.clip(np.dot(V, B) / (np.linalg.norm(V) * B_abs), -1.0, 1.0)
        sin_theta = np.sqrt(1 - cos_theta ** 2)
    else:
        return None, None

    if sin_theta == 0:
        return None, None # фотон летит строго вдоль поля

    threshold_energy = 2 * MASS_E_C2 / sin_theta
    if T < threshold_energy:
        return None, None # Реакция кинематически невозможна

    chi = (T / (2 * MASS_E_C2)) * (B_abs / B_crit) * sin_theta

    if chi < 0.1:
        # вычисляю по экспонициальному приближению
        R = 0.23 * (a / l) * (B_abs * sin_theta) / B_crit * np.exp((-4/(3*chi)))
    elif chi > 10:
        # вычисляю по степеному приближению
        R = 0.38 * (a / l) * (B_abs * sin_theta) / B_crit * (chi ** (-1/3))
    else:
        f = (1 + 0.5218 * (chi ** (2/3))) / (1 + 0.8526 * (chi ** (2/3) + 0.1632 * (chi ** (4/3))))
        R = 0.46 * (a / l) * (B_abs * sin_theta) / B_crit * (chi ** (-1/3)) * np.exp((-4/(3*chi)) * f)

    chance = 1 - np.exp(-R * path)
    rnd = np.random.random()

    if rnd < chance:
        self.logger.debug("Pair Production")
        T1_full, T2_full, eps = self._PhotonSimulator__get_electrons_energies(T, chi)
        self.IsPrimDeath = True
        T1 = T1_full - MASS_E_C2
        T2 = T2_full - MASS_E_C2

        p1, p2 = PhotonSimulator._PhotonSimulator__sample_pair_momenta(T, V, B, eps)

        v1 = p1 / np.linalg.norm(p1)
        v2 = p2 / np.linalg.norm(p2)

        new_electron = {"Track": {"Coordinates": r, "Velocities": v1},
                          "Particle": {"PDG": 11, "M": MASS_E_C2, "T": T1, "Gen": Gen + 1}}

        new_positron = {"Track": {"Coordinates": r, "Velocities": v2},
                          "Particle": {"PDG": -11, "M": MASS_E_C2, "T": T2, "Gen": Gen + 1}}

        self.logger.debug(f"Epsilon : {eps}")
        return new_electron, new_positron

    return None, None

PhotonSimulator._PhotonSimulator__sample_pair_momenta = staticmethod(_cascade_sample_pair_momenta)
PhotonSimulator._PhotonSimulator__get_electrons_energies = _cascade_get_electrons_energies
PhotonSimulator._PhotonSimulator__PMConversion = _cascade_PMConversion

# КЭШ ТАБЛИЦ: __SetPMConversion при каждом создании PhotonSimulator заново
# грузит .npz с диска и строит кубический RegularGridInterpolator 1000x1000
# (~1.3 с на каждый ph_step). Таблицы от входа не зависят, поэтому строим
# один раз и переиспользуем. Idempotent: повторный запуск ячейки безопасен.
_PM_TABLES_CACHE = {}

def _cascade_SetPMConversion(self, Cond):
    if all(p.PDG in (22, -22) for p in self.Particles) and Cond:
        self.logger.debug("Using photon in magnetic field conversion")
        self.PMConversion = Cond
        if "tables" not in _PM_TABLES_CACHE:
            from scipy.interpolate import CubicSpline, RegularGridInterpolator
            with np.load("./sqa_lookup_table.npz") as data:
                chi_grid = data['chi']
                table_values = data['values']
            SQA = CubicSpline(np.log10(chi_grid), table_values, extrapolate=False)
            with np.load("epsilon_interpolation_data.npz") as data:
                loaded_table = data["epsilon_table"]
                loaded_chi = data["chi_grid"]
                loaded_prob = data["prob_grid"]
            CDF = RegularGridInterpolator(
                points=(np.log10(loaded_chi), loaded_prob),
                values=loaded_table,
                method='cubic',
                bounds_error=False,
                fill_value=0.5)
            _PM_TABLES_CACHE["tables"] = (SQA, CDF)
        self.SQA_Intepolator, self.CDF_Interpolator = _PM_TABLES_CACHE["tables"]

PhotonSimulator._PhotonSimulator__SetPMConversion = _cascade_SetPMConversion


def _sanitize_child_velocities(charged, fallback_dir=None):
    """Страховка: заменяет NaN/нулевые скорости детей направлением родителя"""
    if fallback_dir is None:
        fallback_dir = np.array([1.0, 0.0, 0.0])
    fb = np.asarray(fallback_dir, dtype=float).ravel()[:3]
    if not np.all(np.isfinite(fb)) or np.linalg.norm(fb) == 0:
        fb = np.array([1.0, 0.0, 0.0])
    fb = fb / np.linalg.norm(fb)
    for ch in charged:
        v = np.asarray(ch["Track"]["Velocities"], dtype=float).ravel()[:3]
        if v.shape != (3,) or (not np.all(np.isfinite(v))) or np.linalg.norm(v) == 0:
            # маленький случайный разброс, чтобы B_perp не был ровно 0
            rnd = np.random.normal(scale=1e-3, size=3)
            nv = fb + rnd
            nv /= np.linalg.norm(nv)
            ch["Track"]["Velocities"] = nv
    return charged


def ph_step(step, n_steps, b_field, photons, verbose=0, pm_conversion=True):
    """Выполняет симуляцию взаимодействия фотонов в магнитном поле и возвращает список образовавшихся заряженных (дочерних) частиц.
    """
    # Проверка на пустой вход
    if photons is None:
        return []
    if isinstance(photons, list) and len(photons) == 0:
        return []
    if hasattr(photons, "particles") and len(photons.particles) == 0:
        return []

    E_pair_min = 2 * (Constants.me * Units.MeV)
    photons = filter_flux(photons, E_pair_min)
    _phl = photons if isinstance(photons, list) else [photons]
    photons = dicts_to_flux(fluxes_to_dicts(_phl, E_pair_min))
    if len(photons) == 0:
        return []
    if len(photons) == 1:
        photons = photons[0]  # симулятор принимает один Flux, не список

    # Среднее направление фотонов - фолбэк для битых скоростей детей
    try:
        if isinstance(photons, list):
            _vels = [np.asarray(p.velocities, dtype=float).ravel()[:3]
                     for f in photons for p in f.particles]
        else:
            _vels = [np.asarray(p.velocities, dtype=float).ravel()[:3]
                     for p in photons.particles]
        _vels = [v / np.linalg.norm(v) for v in _vels
                 if np.all(np.isfinite(v)) and np.linalg.norm(v) > 0]
        _fallback = np.mean(_vels, axis=0) if _vels else np.array([1.0, 0.0, 0.0])
    except Exception:
        _fallback = np.array([1.0, 0.0, 0.0])

    # Инициализация и запуск симулятора (замены выше делают его crash-safe)
    sim = PhotonSimulator(
        Bfield=b_field,
        Particles=photons,
        Step=step,
        Num=int(n_steps),
        Save=[1, {"Coordinates": True, "Velocities": True, "Energy": True}],
        Verbose=verbose,
        PMConversion=pm_conversion,
    )

    results = sim()

    # Сбор всех дочерних частиц ("Child") из результатов симуляции
    charged = []
    if isinstance(results, list):
        for res_group in results:
            if isinstance(res_group, list):
                for record in res_group:
                    if isinstance(record, dict) and "Child" in record:
                        child = record["Child"]
                        if isinstance(child, list):
                            charged.extend(child)
                        elif child:
                            charged.append(child)
            elif isinstance(res_group, dict) and "Child" in res_group:
                child = res_group["Child"]
                if isinstance(child, list):
                    charged.extend(child)
                elif child:
                    charged.append(child)

    return _sanitize_child_velocities(charged, _fallback)


def filter_flux(flux_input, min_energy):
    """Фильтрует Flux или список [Flux], оставляя только частицы с T >= min_energy."""
    if isinstance(flux_input, list):
        filtered = [filter_flux(f, min_energy) for f in flux_input]
        return [f for f in filtered if len(f) > 0]

    # Маска для отбора частиц
    valid_mask = np.array([p.T >= min_energy for p in flux_input.particles])

    if not np.any(valid_mask):
        flux_input.particles = []
        flux_input.r = np.empty((0, 3))
        flux_input.v = np.empty((0, 3))
        flux_input.kinetic_energy = np.empty((0,))
        flux_input.Nevents = 0
        return flux_input

    # Обновляем внутреннее состояние Flux
    flux_input.particles = [
        p for p, valid in zip(flux_input.particles, valid_mask) if valid
    ]
    if len(flux_input.r) == len(valid_mask):
        flux_input.r = np.array(flux_input.r)[valid_mask]
    if len(flux_input.v) == len(valid_mask):
        flux_input.v = np.array(flux_input.v)[valid_mask]
    if (
        flux_input.kinetic_energy is not None
        and len(flux_input.kinetic_energy) == len(valid_mask)
    ):
        flux_input.kinetic_energy = np.array(flux_input.kinetic_energy)[
            valid_mask
        ]

    flux_input.Nevents = len(flux_input.particles)
    return flux_input


def filter_particle_list(particle_list, min_energy):
    """Фильтрует список словарей частиц, оставляя только частицы с T >= min_energy."""
    return [p for p in particle_list if float(p["Particle"]["T"]) >= min_energy]

def get_particle_count(obj):
    """Возвращает общее количество частиц для Flux, list[Flux] или list[dict]."""
    if obj is None:
        return 0
    if isinstance(obj, list):
        if len(obj) == 0:
            return 0
        if isinstance(obj[0], dict):
            return len(obj)
        return sum(len(f) for f in obj)
    elif hasattr(obj, "__len__"):
        return len(obj)
    return 0


def _iter_T_coords(obj):
    """Итератор (T, coords) по Flux / list[Flux] / list[dict]."""
    if isinstance(obj, list):
        if len(obj) == 0:
            return
        if isinstance(obj[0], dict):
            for p in obj:
                yield (float(p["Particle"]["T"]),
                       np.asarray(p["Track"]["Coordinates"], dtype=float).ravel()[:3])
        else:  # list[Flux]
            for f in obj:
                for p in f.particles:
                    yield (float(p.T),
                           np.asarray(p.coordinates, dtype=float).ravel()[:3])
    elif hasattr(obj, "particles"):
        for p in obj.particles:
            yield (float(p.T),
                   np.asarray(p.coordinates, dtype=float).ravel()[:3])


def energy_and_dist(obj, r_origin):
    """Возвращает (n, E_sum_MeV, d_mean_m, d_max_m) относительно r_origin."""
    r0 = np.asarray(r_origin, dtype=float).ravel()[:3]
    n, E, ds = 0, 0.0, []
    for T, c in _iter_T_coords(obj):
        if np.isfinite(T):
            E += float(T)
            n += 1
        if c.shape == (3,) and np.all(np.isfinite(c)):
            ds.append(float(np.linalg.norm(c - r0)))
    if ds:
        d_mean = float(sum(ds) / len(ds))
        d_max = float(max(ds))
    else:
        d_mean, d_max = 0.0, 0.0
    return n, E, d_mean, d_max


min_energy = 1  # Пороговая энергия в МэВ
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
border = 3*R_lc
R_star = 12e3
r_esc = border  # Rmax для убегающих электронов, м
b_field = dipole_field(m0)

T_el_prime = 0.1 * Units.TeV
# radLosses = [False, {"Photons": True, "MinE": Units.GeV, "MaxE": T_el_prime}]

#latitude = 0
#r_0 = np.array([np.cos(latitude), 0, np.sin(latitude)]) * R_star 
#v_0 = np.array([np.cos(latitude), 0, np.sin(latitude)])

r_0 = np.array([1, 0, 0]) * 0.3*R_lc
v_0 = np.array([-1, 0, 0])

b_field = dipole_field(m0)

e_prime = Flux(
    Spectrum=Spectrums.Monolines(energy=T_el_prime),
    Distribution=Distributions.UserInput(
        R0=r_0,
        V0=v_0
    ),
    Names="e-",
    Nevents=1
)


PUSH_CPU_FRACTION = 0.70

def _push_one_electron_worker(args):
    (
        flux_part,
        bfield,
        step,
        num,
        break_cond,
        r_star,
        verbose,
        r_esc,
        min_emit_T,
    ) = args

    return _push_electrons_serial(
        flux_part,
        bfield,
        step,
        num,
        break_cond,
        r_star,
        verbose,
        r_esc=r_esc,
        min_emit_T=min_emit_T,
        _redirect_stdout=True,
    )

def _project_vpar(v_tracked, v_input, B_vec):
    """Сохраняет продольную (к B) компоненту входной скорости.

    Boris-вращение в принципе сохраняет v_parallel, но при недоразрешенной
    гирации фаза лотерейная; проекция гарантирует инвариант v_parallel =
    const (при E=0) точно, а гирофаза берется из трекинга.
    """
    Bn = np.linalg.norm(B_vec)
    if not np.isfinite(Bn) or Bn == 0:
        return v_tracked
    bh = B_vec / Bn
    vpar_in = float(np.dot(v_input, bh))
    if abs(vpar_in) >= 1.0:
        return v_input
    vp = v_tracked - float(np.dot(v_tracked, bh)) * bh
    nvp = np.linalg.norm(vp)
    if not np.isfinite(nvp) or nvp < 1e-12:
        vp = v_input - vpar_in * bh
        nvp = np.linalg.norm(vp)
        if not np.isfinite(nvp) or nvp < 1e-12:
            return v_input
    sperp = np.sqrt(max(0.0, 1.0 - vpar_in ** 2))
    return vp / nvp * sperp + vpar_in * bh


def _make_push_sim(f, bfield, step, num, break_cond, verbose):
    nrun = max(int(num), 10)  # Num<10 роняет библиотеку (деление на ноль)
    return BunemanBorisSimulator(
        Bfield=bfield,
        Particles=f,
        Step=step,
        Num=nrun,
        BreakCondition=break_cond,
        Save=[nrun, {"Coordinates": True, "Velocities": True, "Energy": True}],
        Verbose=verbose,
        RadLosses=False,
    )


def _push_rec_to_out(rec, p0, bfield, r_star):
    """Обрабатывает одну запись трека. Возвращает (dict|None, disp, ang, drop).
    drop: None - принята, 'esc'/'abs' - выбыла физически.
    """
    r0 = np.asarray(p0.coordinates, dtype=float).ravel()[:3]
    v0 = np.asarray(p0.velocities, dtype=float).ravel()[:3]
    nv0 = np.linalg.norm(v0)
    if not np.all(np.isfinite(r0)) or not np.all(np.isfinite(v0)) or nv0 == 0:
        return None, 0.0, 0.0, None
    v0n = v0 / nv0
    tr = rec["Track"]
    r1 = np.asarray(tr["Coordinates"][-1], dtype=float).ravel()[:3]
    v1 = np.asarray(tr["Velocities"][-1], dtype=float).ravel()[:3]
    nv1 = np.linalg.norm(v1)
    if not np.all(np.isfinite(r1)) or not np.all(np.isfinite(v1)) or nv1 == 0:
        return None, 0.0, 0.0, None
    v1 = v1 / nv1
    B1 = np.asarray(bfield.CalcBfield(r1[0], r1[1], r1[2]), dtype=float) * 1e-9
    v1 = _project_vpar(v1, v0n, B1)
    if r_star is not None and np.linalg.norm(r1) < r_star - 1.0:
        return None, 0.0, 0.0, "abs"  # поглощена звездой
    disp = float(np.linalg.norm(r1 - r0))
    ang = float(np.arccos(np.clip(np.dot(v0n, v1), -1.0, 1.0)))
    return ({
        "Track": {"Coordinates": r1, "Velocities": v1},
        "Particle": {"PDG": p0.PDG, "M": p0.M, "T": float(p0.T)},
    }, disp, ang, None)


def _push_input_fallback(p0):
    r0 = np.asarray(p0.coordinates, dtype=float).ravel()[:3]
    v0 = np.asarray(p0.velocities, dtype=float).ravel()[:3]
    return {
        "Track": {"Coordinates": r0, "Velocities": v0 / np.linalg.norm(v0)},
        "Particle": {"PDG": p0.PDG, "M": p0.M, "T": float(p0.T)},
    }


def _push_electrons_serial(flux_in, bfield, step, num, break_cond=None, r_star=None, verbose=0,
                   r_esc=None, min_emit_T=2.0, _redirect_stdout=True):
    """Пробег заряженных частиц в магнитном поле (релятивистский Boris-push).
    Возвращает (list[dict], info) в формате каскада.
    """
    def _esc_dict(pdg, M, T, r, v, reason):
        """Запись об улетевшей за границу частице: r/v - в момент пролета границы."""
        r = np.asarray(r, dtype=float).ravel()[:3]
        v = np.asarray(v, dtype=float).ravel()[:3]
        nv = np.linalg.norm(v)
        return {"PDG": int(pdg), "M": float(M), "T": float(T),
                "r": r.copy(), "v": v / nv if nv > 0 else v.copy(),
                "reason": reason}  # reason: 'Rmax' | 'star' | 'NaN'

    fluxes = flux_in if isinstance(flux_in, list) else [flux_in]
    out, disp, ang = [], [], []
    escaped = []  # частицы, пересекшие границу BreakCondition (r_esc)
    n_in, n_esc, n_abs, n_numdeath, n_pole = 0, 0, 0, 0, 0
    E_in = 0.0
    for f in fluxes:
        if not hasattr(f, "particles") or len(f.particles) == 0:
            continue
        n_in += len(f.particles)
        E_in += sum(float(p.T) for p in f.particles if np.isfinite(float(p.T)))
        # --- стерильный байпас (без трекинга, статус домена статичен) ---
        act = [p for p in f.particles
               if not (np.isfinite(float(p.T)) and float(p.T) < min_emit_T)]
        for p in f.particles:
            Tp = float(p.T)
            if np.isfinite(Tp) and Tp < min_emit_T:
                r = np.asarray(p.coordinates, dtype=float).ravel()[:3]
                v = np.asarray(p.velocities, dtype=float).ravel()[:3]
                nv, rn = np.linalg.norm(v), np.linalg.norm(r)
                if (not np.all(np.isfinite(r)) or not np.all(np.isfinite(v)) or nv == 0
                        or (r_esc is not None and rn > r_esc)
                        or (r_star is not None and rn < r_star - 1.0)):
                    n_esc += 1
                    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(v)) or nv == 0:
                        _esc_reason = "NaN"
                    elif r_esc is not None and rn > r_esc:
                        _esc_reason = "Rmax"
                    else:
                        _esc_reason = "star"
                    escaped.append(_esc_dict(p.PDG, p.M, Tp, r, v, _esc_reason))
                    continue
                out.append({
                    "Track": {"Coordinates": r, "Velocities": v / nv},
                    "Particle": {"PDG": p.PDG, "M": p.M, "T": Tp},
                })
        if len(act) == 0:
            continue
        saved_particles = f.particles
        f.particles = list(act)
        try:
            sim = _make_push_sim(f, bfield, step, num, break_cond, verbose)
            if _redirect_stdout:
                with contextlib.redirect_stdout(_io.StringIO()):  # глушим print в последовательном режиме
                    results = sim()
            else:
                results = sim()  # в потоках не меняем глобальный sys.stdout
            recs = results[0] if isinstance(results, list) else []
        except ZeroDivisionError:
            recs = None  # полюс tan: разбираем по частицам ниже
        if recs is None or len(recs) != len(f.particles):
            # запасной путь: по одной частице, битую откатываем на вход
            for p0 in f.particles:
                d = {"Track": {
                         "Coordinates": np.asarray(p0.coordinates, dtype=float).copy(),
                         "Velocities": np.asarray(p0.velocities, dtype=float).copy()},
                     "Particle": {"PDG": p0.PDG, "M": p0.M, "T": float(p0.T)}}
                fl = dicts_to_flux([d])
                if not fl:
                    continue
                try:
                    sim1 = _make_push_sim(fl[0], bfield, step, num, break_cond, verbose)
                    if _redirect_stdout:
                        with contextlib.redirect_stdout(_io.StringIO()):
                            res1 = sim1()
                    else:
                        res1 = sim1()
                    r1s = res1[0] if isinstance(res1, list) else []
                except ZeroDivisionError:
                    r1s = []
                n_pole += 1  # частица прошла запасной путь полюса
                w1 = r1s[0].get("BC", {}).get("WOut", -1) if r1s else -2
                if w1 == -1:
                    conv, dd, aa, drop = _push_rec_to_out(r1s[0], fl[0].particles[0], bfield, r_star)
                    if conv is not None:
                        out.append(conv)
                        disp.append(dd)
                        ang.append(aa)
                    elif drop == "abs":
                        n_abs += 1
                    else:
                        out.append(_push_input_fallback(p0))
                elif w1 == -2:
                    out.append(_push_input_fallback(p0))  # численная смерть: откат
                else:
                    n_esc += 1  # ранний стоп (улет)
                    _tr = r1s[0].get("Track", {})
                    _rr = np.asarray(_tr.get("Coordinates", np.empty(0)), dtype=float)
                    _vv = np.asarray(_tr.get("Velocities", np.empty(0)), dtype=float)
                    if _rr.ndim == 2 and len(_rr) > 0:
                        _rr = _rr[-1]
                    if _vv.ndim == 2 and len(_vv) > 0:
                        _vv = _vv[-1]
                    if _rr.size >= 3 and _vv.size >= 3:
                        escaped.append(_esc_dict(p0.PDG, p0.M, float(p0.T), _rr, _vv, "Rmax"))
                    else:
                        escaped.append(_esc_dict(p0.PDG, p0.M, float(p0.T),
                                                 p0.coordinates, p0.velocities, "Rmax"))
            f.particles = saved_particles
            continue
        for rec, p0 in zip(recs, act):
            if rec.get("BC", {}).get("WOut", -1) != -1:
                w = rec.get("BC", {}).get("WOut", -1)
                if w == -2:  # численная смерть: откат к входу
                    out.append(_push_input_fallback(p0))
                    n_numdeath += 1
                else:  # ранний стоп (улет за Rmax)
                    n_esc += 1
                    _tr = rec.get("Track", {})
                    _rr = np.asarray(_tr.get("Coordinates", np.empty(0)), dtype=float)
                    _vv = np.asarray(_tr.get("Velocities", np.empty(0)), dtype=float)
                    if _rr.ndim == 2 and len(_rr) > 0:
                        _rr = _rr[-1]
                    if _vv.ndim == 2 and len(_vv) > 0:
                        _vv = _vv[-1]
                    if _rr.size >= 3 and _vv.size >= 3:
                        escaped.append(_esc_dict(p0.PDG, p0.M, float(p0.T), _rr, _vv, "Rmax"))
                    else:
                        escaped.append(_esc_dict(p0.PDG, p0.M, float(p0.T),
                                                 p0.coordinates, p0.velocities, "Rmax"))
                continue
            conv, dd, aa, drop = _push_rec_to_out(rec, p0, bfield, r_star)
            if conv is not None:
                out.append(conv)
                disp.append(dd)
                ang.append(aa)
            elif drop == "abs":
                n_abs += 1
            else:
                out.append(_push_input_fallback(p0))
                n_numdeath += 1
        f.particles = saved_particles
    info = {
        "n_in": n_in, "n_out": len(out),
        "E_in": E_in,
        "E_out": sum(float(p["Particle"]["T"]) for p in out),
        "d_mean": float(sum(disp) / len(disp)) if disp else 0.0,
        "d_max": float(max(disp)) if disp else 0.0,
        "ang_mean": float(sum(ang) / len(ang)) if ang else 0.0,
        "n_break": n_esc + n_abs,
        "n_numdeath": n_numdeath,
        "n_pole": n_pole,
        "escaped": escaped,
    }
    return out, info


# --- Параллельный Boris-push ---
# Доля логических CPU, выделяемая для независимых групп частиц.
PUSH_CPU_FRACTION = globals().get('PUSH_CPU_FRACTION', 0.70)
PUSH_WORKERS = max(1, int(round((os.cpu_count() or 1) * PUSH_CPU_FRACTION)))




def push_electrons(
    flux_in,
    bfield,
    step,
    num,
    break_cond=None,
    r_star=None,
    verbose=0,
    r_esc=None,
    min_emit_T=2.0,
    workers=None,
):
    """
    Каждый электрон обрабатывается отдельной задачей ProcessPoolExecutor.
    Разные электроны могут рассчитываться на разных CPU-ядрах.
    """

    n_workers = max(
        1,
        int(PUSH_WORKERS if workers is None else workers)
    )

    fluxes = flux_in if isinstance(flux_in, list) else [flux_in]

    # Формируем задачу для каждого электрона.
    tasks = []

    for flux in fluxes:
        particles = getattr(flux, "particles", None)

        if particles is None:
            continue

        for particle in particles:
            if particle is None:
                continue

            # Отдельный Flux, содержащий только одну частицу.
            part = copy.copy(flux)
            part.particles = [particle]

            tasks.append((
                part,
                bfield,
                step,
                num,
                break_cond,
                r_star,
                verbose,
                r_esc,
                min_emit_T,
            ))

    if not tasks:
        return _push_electrons_serial(
            flux_in,
            bfield,
            step,
            num,
            break_cond,
            r_star,
            verbose,
            r_esc=r_esc,
            min_emit_T=min_emit_T,
        )

    # Для одной частицы процессный пул не нужен.
    if len(tasks) == 1 or n_workers == 1:
        return _push_electrons_serial(
            tasks[0][0],
            bfield,
            step,
            num,
            break_cond,
            r_star,
            verbose,
            r_esc=r_esc,
            min_emit_T=min_emit_T,
        )

    n_workers = min(n_workers, len(tasks))

    # Каждый worker рассчитывает отдельный электрон.
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(
            pool.map(
                _push_one_electron_worker,
                tasks,
                chunksize=1,
            )
        )

    # Объединяем результаты.
    out = []
    infos = []

    for part_out, info_part in results:
        out.extend(part_out)
        infos.append(info_part)

    n_out = sum(info["n_out"] for info in infos)

    # Взвешенные средние.
    if n_out > 0:
        d_mean = sum(
            info["d_mean"] * info["n_out"]
            for info in infos
        ) / n_out

        ang_mean = sum(
            info["ang_mean"] * info["n_out"]
            for info in infos
        ) / n_out
    else:
        d_mean = 0.0
        ang_mean = 0.0

    info = {
        "n_in": sum(x["n_in"] for x in infos),
        "n_out": n_out,

        "E_in": sum(x["E_in"] for x in infos),
        "E_out": sum(x["E_out"] for x in infos),

        "d_mean": float(d_mean),
        "d_max": max(
            (x["d_max"] for x in infos),
            default=0.0,
        ),

        "ang_mean": float(ang_mean),

        "n_break": sum(x["n_break"] for x in infos),
        "n_numdeath": sum(x["n_numdeath"] for x in infos),
        "n_pole": sum(x["n_pole"] for x in infos),

        "escaped": [
            particle
            for x in infos
            for particle in x["escaped"]
        ],
    }

    return out, info


M_E = 0.51099895  # энергия покоя e±, МэВ


def _cascade_mean_position(obj):
    """Средняя абсолютная координата заряженных частиц (x, y, z), м."""
    positions = []
    if obj is None:
        return np.full(3, np.nan)
    if isinstance(obj, list):
        if not obj:
            return np.full(3, np.nan)
        if isinstance(obj[0], dict):
            for particle in obj:
                try:
                    r = np.asarray(particle["Track"]["Coordinates"], dtype=float).ravel()[:3]
                except (KeyError, TypeError, ValueError):
                    continue
                if r.shape == (3,) and np.all(np.isfinite(r)):
                    positions.append(r)
        else:  # список Flux
            for flux in obj:
                for particle in getattr(flux, "particles", []):
                    r = np.asarray(particle.coordinates, dtype=float).ravel()[:3]
                    if r.shape == (3,) and np.all(np.isfinite(r)):
                        positions.append(r)
    elif hasattr(obj, "particles"):
        for particle in obj.particles:
            r = np.asarray(particle.coordinates, dtype=float).ravel()[:3]
            if r.shape == (3,) and np.all(np.isfinite(r)):
                positions.append(r)
    if not positions:
        return np.full(3, np.nan)
    return np.mean(np.asarray(positions), axis=0)


def run_cascade(seed=0, n_gens=10, verbose=True):
    """Один прогон каскада. Возвращает словарь с историями и финалом.

    seed - сид ГСЧ (None: не трогать ГСЧ); n_gens - число поколений;
    verbose - печатать пошаговый лог."""
    if seed is not None:
        np.random.seed(seed)
    e_prime.generate()
    charged = e_prime
    r_origin = np.array(r_0, dtype=float).ravel()[:3]  # точка начала каскада

    E_untracked = 0.0  # кумулятивно ушедшее из трекинга (улетевшие фотоны + остановившиеся)
    escaped_all = []  # все заряженные, пересекшие r_esc за каскад (с номером поколения)
    N_stopped = 0  # пары ниже порога: дети 2-МэВ фотонов (T макс 0.978 МэВ < min_energy)
    E_FULL0 = float(T_el_prime) + M_E  # полный стартовый бюджет (кинетика + покой)

    # История каскада для итоговой ячейки: энергии всех фотонов и новорожденных
    hist_ph_E, hist_el_E, hist_pos_E = [], [], []
    hist_mean_pos = [_cascade_mean_position(charged)]  # начальная точка + по одной точке на поколение
    hist_steps = []  # сводка по шагам: (n_in, n_ph, n_new, E_in, E_ph, E_new, E_tot)

    for i in range(n_gens):
        n_charged = get_particle_count(charged)
        if verbose:
            print(f"=== Шаг {i} ===")
        if verbose:
            print(f"Заряженных частиц на входе: {n_charged}")


        # Энергия и разлет заряженных на входе относительно точки старта
        _, E_in, d_mean_in, d_max_in = energy_and_dist(charged, r_origin)
        if verbose:
            print(f"E заряженных на входе: {E_in:.2f} MeV, "
              f"<r>={d_mean_in:.0f} м, max r={d_max_in:.0f} м")

        # 1. Приводим к Flux при необходимости.
        if isinstance(charged, list) and charged and isinstance(charged[0], dict):
            charged_flux = dicts_to_flux(charged)
        else:
            charged_flux = charged

        # 1b. Пробег заряженных в магнитном поле (Boris-push, без излучения).
        min_emit_T = (low_branch_Tmax if low_photon_energy < min_energy
                      else min(low_branch_Tmax, low_photon_energy))
        pushed, push_info = push_electrons(
            charged_flux, b_field, e_dt, n_push,
            break_cond={"Rmax": r_esc}, r_star=R_star,
            r_esc=r_esc, min_emit_T=min_emit_T)

        

        # print("До push:", get_particle_count(charged_flux))
        # print("После push:", len(pushed))
        # print("push_info:", push_info)

        for _e in push_info.get("escaped", []):
            _e["gen"] = i
            escaped_all.append(_e)
        E_feed, n_feed = push_info["E_out"], push_info["n_out"]
        E_untracked += (E_in - E_feed) + M_E * (n_charged - n_feed)
        if verbose:
            print(f"Пробег: <Δr>={push_info['d_mean']:.3g} м, max Δr={push_info['d_max']:.3g} м, "
                  f"<Δθ>={push_info['ang_mean']:.3f} рад, выбыло: {push_info['n_break']} "
                  f"(числ.смертей: {push_info['n_numdeath']}, полюсов: {push_info['n_pole']})")
        charged_flux = dicts_to_flux(pushed)

        # 2. Генерация фотонов
        photons = el_step(e_dt, n_steps, b_field, charged_flux,
                          photons_per_electron=photons_per_electron,
                          min_photon_energy=min_energy,
                          low_branch_Tmax=low_branch_Tmax,
                          low_photon_energy=low_photon_energy)

        # 3. Фильтрация фотонов по энергии
        photons = filter_flux(photons, min_energy)
        n_photons = get_particle_count(photons)

        E_ph = 0.0  # энергия фотонов по умолчанию
        E_raw = 0.0
        E_new = 0.0
        E_old = 0.0

        if verbose:
            print(f"Сгенерировано фотонов (E >= {min_energy} MeV): {n_photons}")
        if n_photons > 0:
            _, E_ph, d_mean_ph, d_max_ph = energy_and_dist(photons, r_origin)
            if verbose:
                print(f"E фотонов: {E_ph:.2f} MeV, "
                  f"<r>={d_mean_ph:.0f} м, max r={d_max_ph:.0f} м")
            _ph_fluxes = photons if isinstance(photons, list) else [photons]
            hist_ph_E.extend(float(p.T) for _f in _ph_fluxes for p in _f.particles)

        if n_photons == 0 and n_charged == 0:
            if verbose:
                print(f"Шаг {i}: фотоны не родились и заряженных нет - останавливаем каскад.")
            break

        # 4. Рождение новых пар фотонами
        new_charged_raw = ph_step(ph_dt, n_steps, b_field, photons)
        N_raw, E_raw, _, _ = energy_and_dist(new_charged_raw, r_origin)
        new_charged = filter_particle_list(new_charged_raw, min_energy)
        N_stop_new = N_raw - len(new_charged)
        N_stopped += N_stop_new
        if verbose:
            print(f"Родилось заряженных парных частиц (E >= {min_energy} MeV): {len(new_charged)} "
                  f"(+{N_stop_new} остановленных ниже порога)")
        E_new = 0.0
        hist_el_E.extend(float(c["Particle"]["T"]) for c in new_charged if c["Particle"]["PDG"] == 11)
        hist_pos_E.extend(float(c["Particle"]["T"]) for c in new_charged if c["Particle"]["PDG"] == -11)
        if len(new_charged) > 0:
            _, E_new, d_mean_new, d_max_new = energy_and_dist(new_charged, r_origin)
            if verbose:
                print(f"E новорожденных: {E_new:.2f} MeV, "
                  f"<r_рожд>={d_mean_new:.0f} м, max r_рожд={d_max_new:.0f} м")

        # 5. ОБЪЕДИНЕНИЕ: охлажденные родители + новые пары.
        old_list = fluxes_to_dicts(charged_flux, min_energy)
        _, E_old, _, _ = energy_and_dist(old_list, r_origin)
        if verbose:
            print(f"Баланс шага: E_вход={E_feed:.2f} = E_фотоны={E_ph:.2f} + E_остаток={E_old:.2f} MeV")

        charged = old_list + new_charged
        hist_mean_pos.append(_cascade_mean_position(charged))
        N_tot, E_tot, d_mean_tot, d_max_tot = energy_and_dist(charged, r_origin)
        if verbose:
            print(f"Всего заряженных после шага {i}: {len(charged)}, "
              f"E={E_tot:.2f} MeV, <r>={d_mean_tot:.0f} м, max r={d_max_tot:.0f} м")

        E_esc_step = E_ph - E_raw - M_E * N_raw
        E_stop_old = (E_feed - E_ph - E_old) + M_E * (n_feed - len(old_list))
        E_stop_new = (E_raw - E_new) + M_E * (N_raw - len(new_charged))
        E_untracked += E_esc_step + E_stop_old + E_stop_new
        if verbose:
            print(f"Бюджет: E_кин={E_tot:.2f} + E_покоя={M_E * N_tot:.2f} + E_вне={E_untracked:.2f} "
              f"= {E_tot + M_E * N_tot + E_untracked:.2f} (старт: {E_FULL0:.2f}) MeV")
        hist_steps.append((n_charged, n_photons, len(new_charged), E_in, E_ph, E_new, E_tot))

    return {
        "seed": seed,
        "hist_mean_pos": np.asarray(hist_mean_pos, dtype=float),
        "hist_ph_E": hist_ph_E, "hist_el_E": hist_el_E, "hist_pos_E": hist_pos_E,
        "hist_steps": hist_steps, "charged": charged,
        "E_untracked": E_untracked, "E_FULL0": E_FULL0, "r_origin": r_origin,
        "n_stopped": N_stopped,
        "escaped": escaped_all,
    }

# def progon():
    # _run = run_cascade(seed=0, n_gens=10, verbose=True)
    # charged = _run['charged']
    # hist_ph_E, hist_el_E, hist_pos_E = _run['hist_ph_E'], _run['hist_el_E'], _run['hist_pos_E']
    # hist_steps = _run['hist_steps']
    # E_untracked, E_FULL0, r_origin = _run['E_untracked'], _run['E_FULL0'], _run['r_origin']
    # N_stopped = _run['n_stopped']
# _run = run_cascade(seed=0, n_gens=30, verbose=True)
# charged = _run['charged']
# hist_ph_E, hist_el_E, hist_pos_E = _run['hist_ph_E'], _run['hist_el_E'], _run['hist_pos_E']
# hist_steps = _run['hist_steps']
# E_untracked, E_FULL0, r_origin = _run['E_untracked'], _run['E_FULL0'], _run['r_origin']
# N_stopped = _run['n_stopped']

# одиночный прогон (как раньше) - имена для ячейки итогов ниже
# %prun -s cumtime progon()

# Монте-Карло: много прогонов каскада с разными сидами
import matplotlib.pyplot as plt
N_RUNS = 1 # количество прогонов
N_GENS = 30 # количество шагов на каждом из прогонов

mc_runs = []
for s in range(N_RUNS):
    print(f"run {s + 1}/{N_RUNS} (seed={s})...")
    mc_runs.append(run_cascade(seed=s, n_gens=N_GENS, verbose=True))
print("done.")

# --- сводная статистика ---
fin_N = np.array([len(r["charged"]) for r in mc_runs], dtype=float)
fin_E = np.array([r["hist_steps"][-1][6] if r["hist_steps"] else 0.0 for r in mc_runs])
born_ph = np.array([len(r["hist_ph_E"]) for r in mc_runs], dtype=float)
born_el = np.array([len(r["hist_el_E"]) for r in mc_runs], dtype=float)
born_ps = np.array([len(r["hist_pos_E"]) for r in mc_runs], dtype=float)
budge = np.array([r["hist_steps"][-1][6] + M_E * len(r["charged"]) + r["E_untracked"]
                  if r["hist_steps"] else np.nan for r in mc_runs])
print("=== МОНТЕ-КАРЛО: среднее ± стд ===")
for name, v in [("финальное N", fin_N), ("финальная E_кин", fin_E),
                ("рождено фотонов", born_ph), ("рождено e-", born_el),
                ("рождено e+", born_ps), ("бюджет E_full", budge)]:
    print(f"{name:18s}: {v.mean():10.2f} ± {v.std(ddof=1):8.2f}  (разброс {100 * v.std(ddof=1) / v.mean():.1f}%)")



# --- средние спектры с полосой ±std ---
Emax = max(max(r["hist_ph_E"] + r["hist_el_E"] + r["hist_pos_E"]) for r in mc_runs)
bins = np.logspace(np.log10(min_energy), np.log10(Emax), 31)
bc = np.sqrt(bins[:-1] * bins[1:])
Hph = np.array([np.histogram(r["hist_ph_E"], bins=bins)[0] for r in mc_runs], dtype=float)
Hel = np.array([np.histogram(r["hist_el_E"], bins=bins)[0] for r in mc_runs], dtype=float)
Hps = np.array([np.histogram(r["hist_pos_E"], bins=bins)[0] for r in mc_runs], dtype=float)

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


# ========================================================================
# NOTEBOOK CELL 12
# ========================================================================

import matplotlib.pyplot as plt

# Собираем истории среднего положения (в единицах R_star) из всех Monte Carlo-прогонов.
pos_histories = []
for run in mc_runs:
    pos = np.asarray(run.get("hist_mean_pos", []), dtype=float)
    if pos.ndim == 2 and pos.shape[1] == 3 and len(pos) > 0:
        pos_histories.append(pos / R_star)

if not pos_histories:
    raise ValueError(
        "Не удалось получить координаты частиц. Проверьте начальные координаты "
        "e_prime и перезапустите ячейки 8, 10 и 12 по порядку."
    )

# Среднее между прогонами отдельно для каждого поколения.
mean_positions = []
steps_for_plot = []
n_runs_for_step = []
max_len = max(len(p) for p in pos_histories)
for step_i in range(max_len):
    points = np.asarray([
        p[step_i] for p in pos_histories
        if len(p) > step_i and np.all(np.isfinite(p[step_i]))
    ], dtype=float)
    if len(points):
        mean_positions.append(points.mean(axis=0))
        steps_for_plot.append(step_i)
        n_runs_for_step.append(len(points))

mean_positions = np.asarray(mean_positions, dtype=float)
steps_for_plot = np.asarray(steps_for_plot, dtype=int)

# Сфера поверхности пульсара: R/R_star = 1.
u, v = np.meshgrid(
    np.linspace(0, 2 * np.pi, 64),
    np.linspace(0, np.pi, 32)
)
sphere_x = np.cos(u) * np.sin(v)
sphere_y = np.sin(u) * np.sin(v)
sphere_z = np.cos(v)

fig = plt.figure(figsize=(14, 6))
ax_overview = fig.add_subplot(1, 2, 1, projection="3d")
ax_zoom = fig.add_subplot(1, 2, 2, projection="3d")


def draw_pulsar_and_path(ax, title, limits=None):
    # Полупрозрачная поверхность пульсара в центре координат.
    ax.plot_surface(
        sphere_x, sphere_y, sphere_z,
        color="steelblue", alpha=0.45, linewidth=0,
        antialiased=True, shade=True
    )

    # Средняя траектория от поколения к поколению.
    if len(mean_positions) > 0:
        ax.plot(
            mean_positions[:, 0], mean_positions[:, 1], mean_positions[:, 2],
            color="darkorange", linewidth=1.8, marker="o", markersize=4,
            label="Среднее положение"
        )
        sc = ax.scatter(
            mean_positions[:, 0], mean_positions[:, 1], mean_positions[:, 2],
            c=steps_for_plot, cmap="viridis", s=42, depthshade=False
        )
        # Номер поколения рядом с каждой средней точкой.
        for xyz, step_i in zip(mean_positions, steps_for_plot):
            ax.text(xyz[0], xyz[1], xyz[2], str(step_i), fontsize=8)

        # Стрелки показывают направление движения между последовательными шагами.
        if len(mean_positions) > 1:
            delta = np.diff(mean_positions, axis=0)
            ax.quiver(
                mean_positions[:-1, 0], mean_positions[:-1, 1], mean_positions[:-1, 2],
                delta[:, 0], delta[:, 1], delta[:, 2],
                color="black", arrow_length_ratio=0.18, linewidth=0.7,
                normalize=False
            )

    ax.set_xlabel("x / R_star")
    ax.set_ylabel("y / R_star")
    ax.set_zlabel("z / R_star")
    ax.set_title(title)
    ax.set_box_aspect((1, 1, 1))
    ax.grid(True, alpha=0.25)
    if limits is None:
        extent = max(1.2, float(np.nanmax(np.abs(mean_positions))) * 1.12)
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_zlim(-extent, extent)
        ax.legend(loc="upper left")
    else:
        ax.set_xlim(-limits, limits)
        ax.set_ylim(-limits, limits)
        ax.set_zlim(-limits, limits)


draw_pulsar_and_path(
    ax_overview,
    f"Общий вид: средняя траектория ({len(pos_histories)} запусков)"
)
draw_pulsar_and_path(
    ax_zoom,
    "Приближение поверхности пульсара",
    limits=3.0
)

# Цвет точек соответствует номеру поколения; добавляем общую цветовую шкалу.
sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(
    vmin=int(steps_for_plot.min()), vmax=max(int(steps_for_plot.max()), int(steps_for_plot.min()) + 1)
))
sm.set_array([])
fig.colorbar(sm, ax=[ax_overview, ax_zoom], shrink=0.68, pad=0.08, label="Номер шага")
fig.suptitle("Движение среднего положения частиц относительно пульсара", y=0.98)
fig.tight_layout()
plt.show()

print("Шаг | число прогонов в среднем | среднее положение (x, y, z) / R_star")
for step_i, n_i, xyz in zip(steps_for_plot, n_runs_for_step, mean_positions):
    print(f"{step_i:>3} | {n_i:>5} | ({xyz[0]: .4f}, {xyz[1]: .4f}, {xyz[2]: .4f})")
