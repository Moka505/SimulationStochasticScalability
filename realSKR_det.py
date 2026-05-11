import numpy as np
import pandas as pd

def ibm_params(F_in, eta, P2):
    A = F_in**2 + ((1 - F_in) / 3)**2
    B = eta**2 + (1 - eta)**2
    C = F_in * ((1 - F_in) / 3) + ((1 - F_in) / 3)**2
    D = 2 * eta * (1 - eta)
    E = (1 - P2**2) / (8 * P2**2)
    H = F_in**2 + (2/3) * F_in * (1 - F_in) + (5/9) * (1 - F_in)**2
    return A, B, C, D, E, H

def f_distill(F_in, eta, P2):
    if F_in < 0.5: return F_in
    A, B, C, D, E, H = ibm_params(F_in, eta, P2)
    return (A * B + C * D + E) / (H * B + 4 * C * D + 4 * E)

def ps(F_in, eta, P2):
    A, B, C, D, E, H = ibm_params(F_in, eta, P2)
    return np.clip(P2**2 * (H * B + 4 * C * D + 4 * E), 0.0, 1.0)

def distill_det(F, n, eta, P2, thresh=None):
    cost = 1.0
    if n == 0 or (thresh is not None and F < thresh):
        return F, cost
    for _ in range(n):
        if F < 0.5:
            return 0.0, np.inf
        cost *= 2.0 / ps(F, eta, P2)
        F = f_distill(F, eta, P2)
    return F, cost

def swap_fidelity(F_L, N, eta, P2):
    return 0.25 + 0.75 * ((P2 * (4 * eta**2 - 1) / 3)**(N - 1)) * (((4 * F_L - 1) / 3)**N)

def binary_entropy(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)

def calculate_skr(R_E, F_E):
    e = (2.0 / 3.0) * (1.0 - F_E)
    return R_E * np.maximum(0.0, 1.0 - 2.0 * binary_entropy(e))

L0, eta, P2, F0, R0 = 0.542, 0.99, 0.99, 0.99, 10**5
SKR_min = 1.0
ft_values = [0.5, 0.75, 0.835]

results_list = []

for N in range(1, 31):
    for d in range(1, 51):
        for ft in ft_values:
            for nL_max in [0, 1, 2]:
                F_L, cost_L = distill_det(F0, nL_max, eta, P2, thresh=ft)
                R_L = (R0 * np.exp(-d / L0)) / cost_L
                F_E_init = swap_fidelity(F_L, N, eta, P2)

                for nE in [0, 1, 2]:
                    F_E, cost_E = distill_det(F_E_init, nE, eta, P2)
                    R_E = R_L / cost_E
                    SKR = calculate_skr(R_E, F_E) if F_E >= 0.835 else 0.0

                    if SKR >= SKR_min:
                        results_list.append({
                            'L': N * d, 'N': N, 'd': d, 'nL': nL_max, 'nE': nE,
                            'Fthresh': ft, 'F': F_E, 'R': R_E, 'SKR': SKR
                        })

df = pd.DataFrame(results_list)
df.to_csv('deterministic_actual_skr.csv', index=False)
print(f"Complete. Saved {len(df)} configurations using deterministic distillation.")