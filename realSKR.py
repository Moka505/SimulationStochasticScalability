import math
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple
from tqdm import tqdm

@dataclass
class SearchConfig:
    eta: float = 0.99
    p2: float = 0.99
    f0: float = 0.99
    r0: float = 1e5
    l0: float = 0.542

    skr_min: float = 1.0

    n_values: Tuple[int, ...] = tuple(range(1, 31))
    d_values: Tuple[float, ...] = tuple(range(1, 51))
    ft_values: Tuple[float, ...] = (0.5, 0.75, 0.835)
    nl_max_values: Tuple[int, ...] = (0, 1, 2)
    ne_values: Tuple[int, ...] = (0, 1, 2)
    t_coh_values: Tuple[float, ...] = (0.001, 0.01, 0.1, 0.5, 1.0, 10.0, 1000000)
    m_trials: int = 5000

def binary_entropy(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)

def K_bb84(f):
    e = (2.0 / 3.0) * (1.0 - f)
    e = np.clip(e, 0.0, 1.0)
    return np.maximum(0.0, 1.0 - 2.0 * binary_entropy(e))

def ibm_params_vec(f, p2, eta):
    A = f**2 + ((1 - f) / 3.0)**2
    B = eta**2 + (1 - eta)**2
    C = f * ((1 - f) / 3.0) + ((1 - f) / 3.0)**2
    D = 2 * eta * (1 - eta)
    E = (1 - p2**2) / (8.0 * p2**2)
    H = f**2 + (2 / 3.0) * f * (1 - f) + (5 / 9.0) * (1 - f)**2
    return A, B, C, D, E, H

def ps_vec(f, p2, eta):
    A, B, C, D, E, H = ibm_params_vec(f, p2, eta)
    return np.clip((p2**2) * (H * B + 4 * C * D + 4 * E), 0.0, 1.0)

def fout_vec(f, p2, eta):
    A, B, C, D, E, H = ibm_params_vec(f, p2, eta)
    den = H * B + 4 * C * D + 4 * E
    return (A * B + C * D + E) / den

def distill_vec(f, n, p2, eta):
    f = np.asarray(f, dtype=float).copy()
    cost = np.ones_like(f)
    alive = np.ones_like(f, dtype=bool)

    for _ in range(n):
        valid = alive & (f >= 0.5)
        ps = np.where(valid, ps_vec(np.clip(f, 0.5, 1.0), p2, eta), 0.0)
        success = valid & (np.random.random(f.shape) < ps)
        fail = alive & (~success)

        cost[alive] *= 2.0
        cost[fail] = np.inf
        f[success] = fout_vec(f[success], p2, eta)
        alive = success

    return f, cost, alive

def geometric_slots(p, size):
    return np.ceil(np.log1p(-np.random.random(size)) / np.log1p(-p))

def rate_upper_bound(p, r0):
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return r0
    return r0 * (-p * math.log(p) / (1.0 - p))

def evaluate_design_stochastic(cfg: SearchConfig, N, d, nL_max, nE, ft, t_coh):
    p = math.exp(-d / cfg.l0)

    if rate_upper_bound(p, cfg.r0) < max(cfg.skr_min, 1.0):
        return {"Tcoh": t_coh, "L": N * d, "N": N, "d": d, "nL_max": nL_max,
                "nE": nE, "Fthresh": ft, "SKR": 0.0, "F_mean": 0.25, "R_mean": 0.0}

    dt = 1.0 / cfg.r0

    K = geometric_slots(p, size=(cfg.m_trials, N))
    T_swap = np.max(K, axis=1)

    ages = T_swap[:, np.newaxis] - K
    W0 = (4 * cfg.f0 - 1) / 3.0
    F_aged = 0.25 + 0.75 * W0 * np.exp(np.clip(-ages * dt / t_coh, -700, 0))

    F_eff = np.copy(F_aged)
    costs_links = np.ones_like(F_aged)
    link_alive = np.ones_like(F_aged, dtype=bool)

    if nL_max > 0:
        distill_mask = F_aged >= ft
        if np.any(distill_mask):
            f_res, c_res, alive_res = distill_vec(F_aged[distill_mask], nL_max, cfg.p2, cfg.eta)
            F_eff[distill_mask] = f_res
            costs_links[distill_mask] = c_res
            link_alive[distill_mask] = alive_res

    trial_alive = np.all(link_alive, axis=1)

    W_eff = (4 * F_eff - 1) / 3.0
    swap_factor = (cfg.p2 * (4 * cfg.eta**2 - 1) / 3.0) ** (N - 1)
    FE1 = 0.25 + 0.75 * swap_factor * np.prod(W_eff, axis=1)

    FE_arr = FE1.copy()
    cost_e2e = np.ones(cfg.m_trials)
    e2e_alive = trial_alive.copy()

    for _ in range(nE):
        valid = e2e_alive & (FE_arr >= 0.5)
        ps = np.where(valid, ps_vec(np.clip(FE_arr, 0.5, 1.0), cfg.p2, cfg.eta), 0.0)
        success = valid & (np.random.random(cfg.m_trials) < ps)
        fail = e2e_alive & (~success)

        cost_e2e[e2e_alive] *= 2.0
        cost_e2e[fail] = np.inf
        FE_arr[success] = fout_vec(FE_arr[success], cfg.p2, cfg.eta)
        e2e_alive = success

    denom = T_swap * np.prod(costs_links, axis=1) * cost_e2e
    RE = np.divide(cfg.r0, denom,
                   out=np.zeros(cfg.m_trials),
                   where=np.isfinite(denom) & (denom > 0))

    skr_samples = RE * K_bb84(FE_arr)
    skr_samples = np.where(FE_arr < 0.835, 0.0, skr_samples)

    return {"Tcoh": t_coh, "L": N * d, "N": N, "d": d, "nL_max": nL_max,
            "nE": nE, "Fthresh": ft, "SKR": np.mean(skr_samples),
            "F_mean": np.mean(FE_arr), "R_mean": np.mean(RE)}

if __name__ == "__main__":
    c = SearchConfig()
    final_data = []

    total_iterations = (len(c.t_coh_values) * len(c.nl_max_values) * len(c.ne_values)
                        * len(c.ft_values) * len(c.n_values) * len(c.d_values))

    pbar = tqdm(total=total_iterations, desc="Filtering Stochastic Results")

    for tc in c.t_coh_values:
        for nl in c.nl_max_values:
            for ne in c.ne_values:
                for ft in c.ft_values:
                    for n in c.n_values:
                        for d in c.d_values:
                            res = evaluate_design_stochastic(c, n, d, nl, ne, ft, tc)
                            if (res["SKR"] >= c.skr_min and res["F_mean"] >= 0.835 and res["R_mean"] >= 1.0):
                                final_data.append(res)
                            pbar.update(1)

    pbar.close()

    if final_data:
        df = pd.DataFrame(final_data)
        df.to_csv("actual_skr_results.csv", index=False)
        print(f"\nSuccess: {len(df)} configurations passed all constraints.")
    else:
        print("\nNo configurations met the combined F >= 0.835, R >= 1, and SKR >= 1 requirements.")