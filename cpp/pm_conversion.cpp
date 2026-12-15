#include <algorithm>
#include <cmath>
#include <limits>

#if defined(_WIN32)
  #define PM_EXPORT extern "C" __declspec(dllexport)
#else
  #define PM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Returns:
//   0: no conversion calculation is needed (zero vector/field, invalid geometry,
//      or photon energy below the kinematic threshold)
//   1: outputs contain sin(theta), chi, rate and conversion probability
//   2: invalid/non-finite input
//
// Units follow the existing Python implementation:
//   T and me_c2: same energy units; B_tesla: Tesla; B_crit: Gauss;
//   path and reduced_compton_wavelength: metres.
PM_EXPORT int pm_conversion_kinematics(
    const double T,
    const double* V,
    const double* B_tesla,
    const double path,
    const double me_c2,
    const double B_crit,
    const double alpha,
    const double reduced_compton_wavelength,
    double* out_sin_theta,
    double* out_chi,
    double* out_rate,
    double* out_probability
) {
    if (!V || !B_tesla || !out_sin_theta || !out_chi || !out_rate || !out_probability) {
        return 2;
    }

    if (!std::isfinite(T) || !std::isfinite(path) || !std::isfinite(me_c2) ||
        !std::isfinite(B_crit) || !std::isfinite(alpha) ||
        !std::isfinite(reduced_compton_wavelength) || T < 0.0 || path < 0.0 ||
        me_c2 <= 0.0 || B_crit <= 0.0 || alpha <= 0.0 ||
        reduced_compton_wavelength <= 0.0) {
        return 2;
    }

    const double vx = V[0];
    const double vy = V[1];
    const double vz = V[2];
    const double bx = B_tesla[0] * 1.0e4; // Tesla -> Gauss
    const double by = B_tesla[1] * 1.0e4;
    const double bz = B_tesla[2] * 1.0e4;

    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
        !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz)) {
        return 2;
    }

    const double B_abs = std::hypot(bx, by, bz);
    const double V_abs = std::hypot(vx, vy, vz);
    if (B_abs == 0.0 || V_abs == 0.0) {
        return 0;
    }

    double cos_theta = (vx * bx + vy * by + vz * bz) / (V_abs * B_abs);
    cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
    const double sin2 = std::max(0.0, (1.0 - cos_theta) * (1.0 + cos_theta));
    const double sin_theta = std::sqrt(sin2);
    if (!(sin_theta > 0.0)) {
        return 0;
    }

    const double threshold_energy = 2.0 * me_c2 / sin_theta;
    if (T < threshold_energy) {
        return 0;
    }

    const double chi = (T / (2.0 * me_c2)) * (B_abs / B_crit) * sin_theta;
    if (!(chi > 0.0) || !std::isfinite(chi)) {
        return 0;
    }

    const double field_factor = (B_abs * sin_theta) / B_crit;
    const double prefactor = alpha / reduced_compton_wavelength;
    double rate = 0.0;

    if (chi < 0.1) {
        rate = 0.23 * prefactor * field_factor * std::exp(-4.0 / (3.0 * chi));
    } else if (chi > 10.0) {
        rate = 0.38 * prefactor * field_factor * std::pow(chi, -1.0 / 3.0);
    } else {
        const double chi_23 = std::pow(chi, 2.0 / 3.0);
        const double chi_43 = std::pow(chi, 4.0 / 3.0);
        const double f = (1.0 + 0.5218 * chi_23) /
            (1.0 + 0.8526 * (chi_23 + 0.1632 * chi_43));
        rate = 0.46 * prefactor * field_factor * std::pow(chi, -1.0 / 3.0) *
            std::exp((-4.0 / (3.0 * chi)) * f);
    }

    if (!std::isfinite(rate) || rate < 0.0) {
        return 2;
    }

    const double probability = -std::expm1(-rate * path);
    *out_sin_theta = sin_theta;
    *out_chi = chi;
    *out_rate = rate;
    *out_probability = std::max(0.0, std::min(1.0, probability));
    return 1;
}
