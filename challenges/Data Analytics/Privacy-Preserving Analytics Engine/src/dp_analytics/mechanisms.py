"""Differential privacy noise mechanisms, calibration, and OpenDP cross-checks."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Literal

import numpy as np
import opendp.prelude as dp
from scipy import stats

dp.enable_features("contrib")


def default_rng(seed: int | None = None) -> np.random.Generator:
    """Return a seeded Generator for reproducible tests/demos, or CSPRNG-seeded otherwise."""
    if seed is not None:
        return np.random.default_rng(seed)
    return np.random.default_rng(secrets.randbits(128))


def discrete_laplace_noise(scale: float, rng: np.random.Generator | None = None) -> int:
    """Sample from Discrete Laplace DLap(scale) using exact geometric draws."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    gen = rng if rng is not None else default_rng()
    p = math.exp(-1.0 / scale)
    # P(X = 0) = (1 - p) / (1 + p)
    if float(gen.random()) < (1.0 - p) / (1.0 + p):
        return 0
    sign = -1 if float(gen.random()) < 0.5 else 1
    # Geometric(1 - p) supported on {1, 2, ...}
    u = max(float(gen.random()), 1e-16)
    mag = 1 + math.floor(math.log(u) / math.log(p))
    return sign * mag


def laplace_noise(scale: float, rng: np.random.Generator | None = None) -> float:
    """Sample from continuous Laplace(0, scale)."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    gen = rng if rng is not None else default_rng()
    return float(gen.laplace(0.0, scale))


def gaussian_noise(sigma: float, rng: np.random.Generator | None = None) -> float:
    """Sample from N(0, sigma^2)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    gen = rng if rng is not None else default_rng()
    return float(gen.normal(0.0, sigma))


def zcdp_rho(sensitivity_l2: float, sigma: float) -> float:
    """zCDP privacy parameter rho = Delta_2^2 / (2 * sigma^2)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return (sensitivity_l2**2) / (2.0 * (sigma**2))


def sigma_for_zcdp(sensitivity_l2: float, rho: float) -> float:
    """Calibrate Gaussian std dev sigma for a target zCDP budget rho."""
    if rho <= 0:
        raise ValueError("rho must be positive")
    return sensitivity_l2 / math.sqrt(2.0 * rho)


def zcdp_to_approx_dp(rho: float, delta: float) -> float:
    """Convert rho-zCDP to (epsilon, delta)-DP: eps = rho + 2*sqrt(rho * ln(1/delta))."""
    if rho < 0:
        raise ValueError("rho must be non-negative")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    if rho == 0.0:
        return 0.0
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def rho_for_approx_dp(epsilon: float, delta: float) -> float:
    """Invert zcdp_to_approx_dp to find target rho for a given (epsilon, delta)."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    c = math.sqrt(math.log(1.0 / delta))
    root_rho = -c + math.sqrt(c * c + epsilon)
    return root_rho * root_rho


def stability_threshold(
    max_contributions: int,
    epsilon: float,
    delta: float,
    mechanism: Literal["laplace", "gaussian"] = "laplace",
    max_partitions: int | None = None,
    sigma: float | None = None,
    scale: float | None = None,
) -> float:
    """Compute open-domain partition selection threshold tau for user-level DP.

    A user contributes at most `max_contributions` rows total, and at most `p_part`
    partitions (`max_partitions` if set, else `max_contributions`).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    p_part = (
        min(max_partitions, max_contributions) if max_partitions else max_contributions
    )
    per_part_delta = delta / max(1, p_part)
    if mechanism == "laplace":
        b = scale if scale is not None else (max_contributions / epsilon)
        ratio = 1.0 / (2.0 * per_part_delta)
        if ratio <= 1.0:
            return float(max_contributions)
        return float(max_contributions) + b * math.log(ratio)
    if mechanism == "gaussian":
        s = (
            sigma
            if sigma is not None
            else sigma_for_zcdp(
                math.sqrt(p_part) * max_contributions, rho_for_approx_dp(epsilon, delta)
            )
        )
        z = float(stats.norm.ppf(1.0 - per_part_delta))
        return float(max_contributions) + s * max(0.0, z)
    raise ValueError(f"Unknown mechanism: {mechanism!r}")


def noise_confidence_interval(
    scale_or_sigma: float,
    mechanism: Literal["laplace", "gaussian"],
    alpha: float = 0.05,
) -> float:
    """Return symmetric (1 - alpha) half-width for zero-mean additive noise."""
    if mechanism == "laplace":
        return -scale_or_sigma * math.log(alpha)
    if mechanism == "gaussian":
        return float(stats.norm.ppf(1.0 - alpha / 2.0)) * scale_or_sigma
    raise ValueError(f"Unknown mechanism: {mechanism!r}")


@dataclass(frozen=True)
class OpenDPCrossCheckResult:
    """Comparison between our mechanisms/accounting and OpenDP 0.16.0."""

    laplace_scale: float
    sensitivity: float
    our_laplace_epsilon: float
    opendp_laplace_epsilon: float
    laplace_map_diff: float
    laplace_ks_stat: float
    laplace_ks_pvalue: float
    gaussian_sigma: float
    our_gaussian_rho: float
    opendp_gaussian_rho: float
    gaussian_map_diff: float
    gaussian_ks_stat: float
    gaussian_ks_pvalue: float

    def to_dict(self) -> dict[str, float]:
        return {
            "laplace_scale": self.laplace_scale,
            "sensitivity": self.sensitivity,
            "our_laplace_epsilon": self.our_laplace_epsilon,
            "opendp_laplace_epsilon": self.opendp_laplace_epsilon,
            "laplace_map_diff": self.laplace_map_diff,
            "laplace_ks_stat": self.laplace_ks_stat,
            "laplace_ks_pvalue": self.laplace_ks_pvalue,
            "gaussian_sigma": self.gaussian_sigma,
            "our_gaussian_rho": self.our_gaussian_rho,
            "opendp_gaussian_rho": self.opendp_gaussian_rho,
            "gaussian_map_diff": self.gaussian_map_diff,
            "gaussian_ks_stat": self.gaussian_ks_stat,
            "gaussian_ks_pvalue": self.gaussian_ks_pvalue,
        }


def cross_check_opendp(
    sensitivity: float = 2.0,
    laplace_scale: float = 2.0,
    gaussian_sigma: float = 1.5,
    n_samples: int = 5000,
    seed: int = 42,
) -> OpenDPCrossCheckResult:
    """Verify privacy maps and empirical distributions against OpenDP 0.16.0."""
    rng = default_rng(seed)

    # 1. Laplace privacy map + empirical KS test
    odp_lap = dp.m.make_laplace(
        dp.atom_domain(T=float, nan=False),
        dp.absolute_distance(T=float),
        scale=laplace_scale,
    )
    odp_eps = float(odp_lap.map(sensitivity))
    our_eps = sensitivity / laplace_scale
    our_lap_samples = [laplace_noise(laplace_scale, rng) for _ in range(n_samples)]
    odp_lap_samples = [float(odp_lap(0.0)) for _ in range(n_samples)]
    lap_ks = stats.ks_2samp(our_lap_samples, odp_lap_samples)

    # 2. Gaussian privacy map (zCDP rho) + empirical KS test
    odp_gauss = dp.m.make_gaussian(
        dp.atom_domain(T=float, nan=False),
        dp.absolute_distance(T=float),
        scale=gaussian_sigma,
    )
    odp_rho = float(odp_gauss.map(sensitivity))
    our_rho = zcdp_rho(sensitivity, gaussian_sigma)
    our_gauss_samples = [gaussian_noise(gaussian_sigma, rng) for _ in range(n_samples)]
    odp_gauss_samples = [float(odp_gauss(0.0)) for _ in range(n_samples)]
    gauss_ks = stats.ks_2samp(our_gauss_samples, odp_gauss_samples)

    return OpenDPCrossCheckResult(
        laplace_scale=laplace_scale,
        sensitivity=sensitivity,
        our_laplace_epsilon=our_eps,
        opendp_laplace_epsilon=odp_eps,
        laplace_map_diff=abs(our_eps - odp_eps),
        laplace_ks_stat=float(lap_ks.statistic),
        laplace_ks_pvalue=float(lap_ks.pvalue),
        gaussian_sigma=gaussian_sigma,
        our_gaussian_rho=our_rho,
        opendp_gaussian_rho=odp_rho,
        gaussian_map_diff=abs(our_rho - odp_rho),
        gaussian_ks_stat=float(gauss_ks.statistic),
        gaussian_ks_pvalue=float(gauss_ks.pvalue),
    )
