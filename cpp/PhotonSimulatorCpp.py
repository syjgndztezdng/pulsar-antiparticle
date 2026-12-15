"""C++-accelerated pair-conversion patch for an existing PhotonSimulator.

This module deliberately does not reimplement the complete gtsimulation
PhotonSimulator class: its particle tracking, field integration, storage and
cascade orchestration are package-specific. Instead, it replaces the hot
__PMConversion method on the existing class while preserving the public
constructor and the rest of the simulator unchanged.

Typical use:
    from gtsimulation import PhotonSimulator as BasePhotonSimulator
    from PhotonSimulator import install_cpp_pm_conversion

    install_cpp_pm_conversion(BasePhotonSimulator, require_cpp=True)
    sim = BasePhotonSimulator(...)
    results = sim()

Build the companion C++ kernel first:
    python build_pm_kernel.py

If the C++ library is unavailable and require_cpp=False, a numerically
matching Python fallback is used and a RuntimeWarning is emitted.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


_HERE = Path(__file__).resolve().parent


def _default_library_name() -> str:
    if sys.platform == "win32":
        return "pm_conversion.dll"
    if sys.platform == "darwin":
        return "libpm_conversion.dylib"
    return "libpm_conversion.so"


class _CppPMKernel:
    """Thin ctypes wrapper around the C++ scalar kernel."""

    def __init__(self, library_path: os.PathLike | str):
        self.path = Path(library_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"C++ PM kernel not found: {self.path}")

        self._lib = ctypes.CDLL(str(self.path))
        fn = self._lib.pm_conversion_kinematics
        double_p = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [
            ctypes.c_double,       # photon kinetic/total energy T (same units as me_c2)
            double_p,              # V[3]
            double_p,              # B_tesla[3]
            ctypes.c_double,       # path
            ctypes.c_double,       # me_c2
            ctypes.c_double,       # B_crit in Gauss
            ctypes.c_double,       # fine structure alpha
            ctypes.c_double,       # reduced Compton wavelength in m
            double_p,              # out: sin(theta)
            double_p,              # out: chi
            double_p,              # out: conversion rate R
            double_p,              # out: probability
        ]
        fn.restype = ctypes.c_int
        self._fn = fn

    @staticmethod
    def _as_vec3(value, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            raise ValueError(f"{name} must contain at least 3 components")
        arr = np.ascontiguousarray(arr[:3])
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinity")
        return arr

    def evaluate(
        self,
        T: float,
        V,
        B_tesla,
        path: float,
        me_c2: float,
        B_crit: float,
        alpha: float,
        reduced_compton_wavelength: float,
    ) -> Optional[Tuple[float, float, float, float]]:
        v = self._as_vec3(V, "V")
        b = self._as_vec3(B_tesla, "B_tesla")

        sin_theta = ctypes.c_double()
        chi = ctypes.c_double()
        rate = ctypes.c_double()
        probability = ctypes.c_double()
        double_p = ctypes.POINTER(ctypes.c_double)

        status = self._fn(
            float(T),
            v.ctypes.data_as(double_p),
            b.ctypes.data_as(double_p),
            float(path),
            float(me_c2),
            float(B_crit),
            float(alpha),
            float(reduced_compton_wavelength),
            ctypes.byref(sin_theta),
            ctypes.byref(chi),
            ctypes.byref(rate),
            ctypes.byref(probability),
        )

        # status 0 = no conversion possible / zero field / below threshold;
        # status 1 = valid rate and probability were computed.
        if status == 0:
            return None
        if status != 1:
            raise FloatingPointError(
                f"C++ PM kernel returned status {status}; check input values"
            )
        return sin_theta.value, chi.value, rate.value, probability.value


def _python_evaluate(
    T: float,
    V,
    B_tesla,
    path: float,
    me_c2: float,
    B_crit: float,
    alpha: float,
    reduced_compton_wavelength: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Python fallback; mirrors the C++ equations and original implementation."""
    v = np.asarray(V, dtype=np.float64).reshape(-1)[:3]
    b_tesla = np.asarray(B_tesla, dtype=np.float64).reshape(-1)[:3]
    if v.size != 3 or b_tesla.size != 3:
        raise ValueError("V and B_tesla must be 3-vectors")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(b_tesla)):
        raise ValueError("V and B_tesla must be finite")

    b = b_tesla * 1.0e4  # Tesla -> Gauss, matching the supplied code
    b_abs = float(np.linalg.norm(b))
    v_abs = float(np.linalg.norm(v))
    if b_abs == 0.0 or v_abs == 0.0:
        return None

    cos_theta = float(np.dot(v, b) / (v_abs * b_abs))
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    sin_theta = math.sqrt(max(0.0, (1.0 - cos_theta) * (1.0 + cos_theta)))
    if sin_theta <= 0.0:
        return None

    threshold_energy = 2.0 * me_c2 / sin_theta
    if T < threshold_energy:
        return None

    chi = (T / (2.0 * me_c2)) * (b_abs / B_crit) * sin_theta
    if chi <= 0.0 or not math.isfinite(chi):
        return None

    field_factor = (b_abs * sin_theta) / B_crit
    if chi < 0.1:
        rate = 0.23 * (alpha / reduced_compton_wavelength) * field_factor * math.exp(-4.0 / (3.0 * chi))
    elif chi > 10.0:
        rate = 0.38 * (alpha / reduced_compton_wavelength) * field_factor * (chi ** (-1.0 / 3.0))
    else:
        chi_23 = chi ** (2.0 / 3.0)
        f = (1.0 + 0.5218 * chi_23) / (
            1.0 + 0.8526 * (chi_23 + 0.1632 * (chi ** (4.0 / 3.0)))
        )
        rate = (
            0.46
            * (alpha / reduced_compton_wavelength)
            * field_factor
            * (chi ** (-1.0 / 3.0))
            * math.exp((-4.0 / (3.0 * chi)) * f)
        )

    probability = -math.expm1(-rate * path)
    probability = min(1.0, max(0.0, probability))
    return sin_theta, chi, rate, probability


def _find_private_method(instance, defining_class_name: str, method_name: str):
    """Find a double-underscore method using Python's class-name mangling."""
    key = f"_{defining_class_name.lstrip('_')}{method_name}"
    method = getattr(instance, key, None)
    if method is None:
        raise AttributeError(
            f"Could not find {key!r} on {type(instance).__name__}. "
            "The supplied simulator class must define the original helper method."
        )
    return method


def install_cpp_pm_conversion(
    simulator_class,
    library_path: os.PathLike | str | None = None,
    *,
    require_cpp: bool = True,
    me_c2: float | None = None,
    alpha: float | None = None,
):
    """Patch an existing PhotonSimulator class with the C++ PM kernel.

    The class must already implement the original methods
    ``__get_electrons_energies`` and ``__sample_pair_momenta``. Its own
    propagation loop, constructor, particle formats and random number stream
    are left untouched.

    Args:
        simulator_class: the actual class imported from your gtsimulation code.
        library_path: optional path to the compiled shared library.
        require_cpp: if True (default), fail rather than silently use Python.
        me_c2: optional electron rest energy in the simulator's energy units.
            If omitted, it is read from Constants.me * Units.MeV in the class module.
        alpha: optional fine-structure constant. If omitted, read from Constants.alpha.

    Returns:
        The same class, patched in place.
    """
    if library_path is None:
        library_path = _HERE / _default_library_name()

    try:
        kernel = _CppPMKernel(library_path)
        cpp_enabled = True
    except (OSError, AttributeError, FileNotFoundError) as exc:
        if require_cpp:
            raise RuntimeError(
                "Could not load the C++ PM-conversion kernel. Build it with "
                "`python build_pm_kernel.py` or pass library_path explicitly."
            ) from exc
        warnings.warn(
            f"C++ PM kernel unavailable ({exc}); using Python fallback. "
            "This run is not C++-accelerated.",
            RuntimeWarning,
            stacklevel=2,
        )
        kernel = None
        cpp_enabled = False

    owner_name = simulator_class.__name__
    pm_method_name = f"_{owner_name.lstrip('_')}__PMConversion"
    if not hasattr(simulator_class, pm_method_name):
        raise AttributeError(
            f"{simulator_class.__name__} has no {pm_method_name}. "
            "Check that you passed the class which defines __PMConversion, "
            "not a wrapper or unrelated imported class."
        )

    # Resolve physical constants once during installation. Do not wrap __init__:
    # changing constructor behavior would be an unnecessary compatibility risk.
    module = sys.modules.get(simulator_class.__module__)
    constants = getattr(module, "Constants", None) if module else None
    units = getattr(module, "Units", None) if module else None
    if me_c2 is None:
        if constants is None or units is None:
            raise RuntimeError(
                "Cannot infer electron rest energy. Pass me_c2=... to "
                "install_cpp_pm_conversion(), or expose Constants and Units "
                "in the module defining the simulator class."
            )
        me_c2 = constants.me * units.MeV
    if alpha is None:
        if constants is None or not hasattr(constants, "alpha"):
            raise RuntimeError(
                "Cannot infer the fine-structure constant. Pass alpha=... "
                "to install_cpp_pm_conversion(), or expose Constants.alpha."
            )
        alpha = constants.alpha

    mass_e_c2 = float(me_c2)
    alpha_value = float(alpha)

    def accelerated_pm_conversion(self, T, r, V, B_tesla, polarisation_mode, path, Gen=0):
        # These constants and units intentionally match the user's existing method.
        b_crit = 4.414e13  # Gauss
        reduced_compton = 3.8615926744e-13  # metres

        if cpp_enabled:
            values = kernel.evaluate(
                T, V, B_tesla, path,
                mass_e_c2, b_crit, alpha_value, reduced_compton,
            )
        else:
            values = _python_evaluate(
                T, V, B_tesla, path,
                mass_e_c2, b_crit, alpha_value, reduced_compton,
            )

        if values is None:
            return None, None

        sin_theta, chi, rate, chance = values

        # Keep RNG in NumPy/Python to preserve the simulator's existing stream.
        rnd = np.random.random()
        if rnd >= chance:
            return None, None

        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.debug("Pair Production")

        get_energies = _find_private_method(self, owner_name, "__get_electrons_energies")
        sample_momenta = _find_private_method(self, owner_name, "__sample_pair_momenta")

        T1_full, T2_full, eps = get_energies(T, chi)
        self.IsPrimDeath = True

        T1 = T1_full - mass_e_c2
        T2 = T2_full - mass_e_c2

        # Original __PMConversion converted B from Tesla to Gauss before
        # passing it into __sample_pair_momenta. Preserve that convention.
        B_gauss = np.asarray(B_tesla, dtype=np.float64).reshape(-1)[:3] * 1.0e4
        p1, p2 = sample_momenta(T, V, B_gauss, eps)

        p1_norm = float(np.linalg.norm(p1))
        p2_norm = float(np.linalg.norm(p2))
        if not (p1_norm > 0.0 and p2_norm > 0.0):
            raise FloatingPointError("Generated pair momentum has zero norm")

        v1 = p1 / p1_norm
        v2 = p2 / p2_norm

        new_electron = {
            "Track": {"Coordinates": r, "Velocities": v1},
            "Particle": {"PDG": 11, "M": mass_e_c2, "T": T1, "Gen": Gen + 1},
        }
        new_positron = {
            "Track": {"Coordinates": r, "Velocities": v2},
            "Particle": {"PDG": -11, "M": mass_e_c2, "T": T2, "Gen": Gen + 1},
        }

        if logger is not None:
            logger.debug(f"Epsilon : {eps}")

        return new_electron, new_positron

    # Install only the method override; keep the original constructor untouched.
    setattr(simulator_class, pm_method_name, accelerated_pm_conversion)
    setattr(simulator_class, "_cpp_pm_patch_installed", True)
    simulator_class._cpp_pm_kernel_enabled = cpp_enabled
    return simulator_class


__all__ = ["install_cpp_pm_conversion"]
