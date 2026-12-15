import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def calculate_conversion(T_MeV, B_gauss, path=1.0, sin_theta=1.0):
    """
    Вычисляет вероятность конверсии фотона в пару e+e- в сильном магнитном поле
    и пробег, на котором вероятность события достигает 90%.

    Параметры:
        T_MeV (ndarray): Энергия частицы в МэВ
        B_gauss (ndarray): Модуль индукции магнитного поля в Гауссах
        path (float): Фиксированная длина пути в метрах (по умолчанию 1.0 м)
        sin_theta (float): Синус угла между скоростью и полем (по умолчанию 1.0)

    Возвращает:
        chance (ndarray): Вероятность конверсии на длине path
        L_90 (ndarray): Пробег в метрах, при котором вероятность достигает 90%
    """
    MASS_E_C2 = 0.51099895  # Масса покоя электрона в МэВ
    B_crit = 4.414e13       # Критическое магнитное поле (Швингера) в Гауссах
    alpha = 1.0 / 137.035999084  # Постоянная тонкой структуры
    l_c = 3.8615926744e-13  # Приведенная комптоновская длина волны электрона [м]

    T = np.asarray(T_MeV, dtype=np.float64)
    B = np.asarray(B_gauss, dtype=np.float64)

    R = np.full(np.broadcast(T, B).shape, np.nan, dtype=np.float64)

    # Кинематический порог рождения пары: E >= 2 * m_e * c^2 / sin(theta)
    threshold_energy = 2.0 * MASS_E_C2 / sin_theta
    valid = (B > 0) & (T >= threshold_energy)

    # Безразмерный квантовый параметр chi
    chi = np.where(valid, (T / (2.0 * MASS_E_C2)) * (B / B_crit) * sin_theta, np.nan)

    mask_low = valid & (chi < 0.1)
    mask_high = valid & (chi > 10.0)
    mask_mid = valid & (chi >= 0.1) & (chi <= 10.0)

    prefactor = (alpha / l_c) * (B * sin_theta) / B_crit

    # 1. Экспоненциальное приближение (chi < 0.1)
    if np.any(mask_low):
        exp_arg_low = np.clip(-4.0 / (3.0 * chi[mask_low]), -700.0, 0.0)
        R[mask_low] = 0.23 * prefactor[mask_low] * np.exp(exp_arg_low)

    # 2. Степенное приближение (chi > 10)
    if np.any(mask_high):
        R[mask_high] = 0.38 * prefactor[mask_high] * (chi[mask_high] ** (-1.0 / 3.0))

    # 3. Промежуточная область (0.1 <= chi <= 10)
    if np.any(mask_mid):
        c_m = chi[mask_mid]
        f = (1.0 + 0.5218 * (c_m ** (2.0 / 3.0))) / (
            1.0 + 0.8526 * (c_m ** (2.0 / 3.0)) + 0.1632 * (c_m ** (4.0 / 3.0))
        )
        exp_arg_mid = np.clip((-4.0 / (3.0 * c_m)) * f, -700.0, 0.0)
        R[mask_mid] = 0.46 * prefactor[mask_mid] * (c_m ** (-1.0 / 3.0)) * np.exp(exp_arg_mid)

    # Вероятность конверсии на фиксированной длине path: P = 1 - exp(-R * path)
    chance = -np.expm1(-R * path)

    # Пробег для 90% вероятности: 0.90 = 1 - exp(-R * L_90) => L_90 = ln(10) / R
    with np.errstate(divide="ignore", invalid="ignore"):
        L_90 = np.where(R > 0, np.log(10.0) / R, np.inf)

    return chance, L_90


def plot_conversion_maps():
    # Диапазон энергий: от 1 МэВ (10^0) до 1 ТэВ (10^6 МэВ)
    energies_MeV = np.logspace(0, 10, 500)
    # Диапазон магнитного поля: от 10^7 до 10^11 Гс
    B_fields_G = np.logspace(1, 11, 500)

    T_grid, B_grid = np.meshgrid(energies_MeV, B_fields_G)

    path_fixed = 1.0  # 1 метр
    chance, L_90 = calculate_conversion(T_grid, B_grid, path=path_fixed, sin_theta=1.0)

    chance_masked = np.ma.masked_where((np.isnan(chance)) | (chance <= 1e-30), chance)
    L_90_masked = np.ma.masked_where((np.isnan(L_90)) | (~np.isfinite(L_90)) | (L_90 <= 0), L_90)

    # --- Окно 1: Карта 1 (Вероятность конверсии на пути 1 м) ---
    fig1, ax1 = plt.subplots(figsize=(8, 6), constrained_layout=True)
    cmap1 = plt.cm.viridis.copy()
    cmap1.set_bad(color="#e0e0e0")

    pcm1 = ax1.pcolormesh(
        T_grid,
        B_grid,
        chance_masked,
        norm=LogNorm(vmin=1e-12, vmax=1.0),
        cmap=cmap1,
        shading="auto",
    )
    cbar1 = fig1.colorbar(pcm1, ax=ax1, pad=0.02)
    cbar1.set_label(r"Вероятность конверсии $P(L = 1\ \mathrm{м})$", fontsize=11)

    cs1 = ax1.contour(
        T_grid,
        B_grid,
        np.nan_to_num(chance, nan=0.0),
        levels=[1e-6, 1e-3, 0.1, 0.5, 0.9],
        colors="white",
        linestyles="--",
        linewidths=1.0,
    )
    ax1.clabel(cs1, inline=True, fontsize=8, fmt="%.0e")

    ax1.axvline(
        2 * 0.51099895,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label=r"Порог $2m_e c^2 \approx 1.022$ МэВ",
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Энергия частицы $T$, МэВ", fontsize=12)
    ax1.set_ylabel(r"Магнитное поле $B$, Гс", fontsize=12)
    ax1.set_title(f"Вероятность конверсии на длине {path_fixed} м", fontsize=13)
    ax1.legend(loc="lower left", fontsize=9)
    ax1.grid(True, which="major", linestyle="-", alpha=0.25)

    fig1.savefig("pm_conversion_prob.png", dpi=200)

    # --- Окно 2: Карта 2 (Пробег для 90% вероятности события) ---
    fig2, ax2 = plt.subplots(figsize=(8, 6), constrained_layout=True)
    cmap2 = plt.cm.plasma_r.copy()
    cmap2.set_bad(color="#e0e0e0")

    pcm2 = ax2.pcolormesh(
        T_grid,
        B_grid,
        L_90_masked,
        norm=LogNorm(vmin=1e-4, vmax=1e12),
        cmap=cmap2,
        shading="auto",
    )
    cbar2 = fig2.colorbar(pcm2, ax=ax2, pad=0.02)
    cbar2.set_label(r"Длина пробега $L_{90\%}$, м", fontsize=11)

    cs2 = ax2.contour(
        T_grid,
        B_grid,
        np.where(np.isfinite(L_90), L_90, 1e30),
        levels=[1e-3, 1.0, 1e3, 1e6],
        colors="black",
        linestyles="--",
        linewidths=1.0,
    )
    ax2.clabel(cs2, inline=True, fontsize=8, fmt={1e-3: "1 мм", 1.0: "1 м", 1e3: "1 км", 1e6: "1000 км"})

    ax2.axvline(
        2 * 0.51099895,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label=r"Порог $2m_e c^2 \approx 1.022$ МэВ",
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Энергия частицы $T$, МэВ", fontsize=12)
    ax2.set_ylabel(r"Магнитное поле $B$, Гс", fontsize=12)
    ax2.set_title(r"Пробег $L_{90\%}$ для 90% вероятности конверсии", fontsize=13)
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, which="major", linestyle="-", alpha=0.25)

    fig2.savefig("pm_conversion_L90.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    plot_conversion_maps()
