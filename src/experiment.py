"""Синтетичний експеримент: схема вимірювань (Ц / ЦП) -> оцінка beta -> місце введення -> втрата dA."""
import numpy as np
import pandas as pd

from model import solve, SITES, XC, XP, T1, T2

PARAMS = dict(
    beta_true=1.75,            # еталонне значення beta
    grid_min=1.20, grid_max=2.40, grid_step=0.01,   # перебір beta
    sigmas=[0.05, 0.10, 0.20], # СКВ похибки, частка від V*(центр, t2)
    n_pairs=50,                # пар на рівень шуму (power analysis, лаб. 4)
    seed=2026,
    noise="additive_gaussian",
)


def run(p=PARAMS):
    grid = np.round(np.arange(p["grid_min"], p["grid_max"] + 1e-9, p["grid_step"]), 2)
    rng = np.random.default_rng(p["seed"])

    # 1) прогноз вимірювань і навантаження A для кожного beta з сітки
    _, rec = solve(grid, None, tend=T2, record=[(XC, T1), (XC, T2), (XP, T2)])
    A, _ = solve(np.repeat(grid, len(SITES)), np.tile(SITES, len(grid)))
    A = A.reshape(len(grid), len(SITES))
    i_true = int(np.argmin(np.abs(grid - p["beta_true"])))
    A_true = A[i_true]; A_star = A_true.min()
    v1, v2c, v2p = rec[(XC, T1)], rec[(XC, T2)], rec[(XP, T2)]

    # 2) шум -> оцінка beta -> вибір місця -> перевірка на еталонній моделі
    rows = []
    for s in p["sigmas"]:
        sd = s * v2c[i_true]
        for r in range(p["n_pairs"]):
            e1, e2 = rng.standard_normal(2)           # спільні реалізації шуму для обох схем
            y1 = v1[i_true] + sd * e1
            for name, v2 in (("Ц", v2c), ("ЦП", v2p)):
                y2 = v2[i_true] + sd * e2
                i_hat = int(np.argmin((v1 - y1) ** 2 + (v2 - y2) ** 2))   # найменші квадрати
                j = int(np.argmin(A[i_hat]))                               # місце з найменшим прогнозованим A
                rows.append(dict(pair_id=f"{s:.2f}-{r+1:02d}", sigma=s, scheme=name, beta_hat=grid[i_hat],
                                 e_beta=abs(grid[i_hat] - p["beta_true"]) / p["beta_true"],
                                 x0=SITES[j], dA=100 * (A_true[j] - A_star) / A_star))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    df.to_csv("data/experiment_data.csv", index=False, lineterminator="\n")
    print(df.groupby(["sigma", "scheme"])[["e_beta", "dA"]].mean().round(4))
