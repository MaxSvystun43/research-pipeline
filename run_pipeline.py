"""Повний pipeline: експеримент -> дані -> MLflow -> аналіз і графіки.

    python run_pipeline.py
"""
import hashlib, pathlib, subprocess, sys, time

import mlflow
from scipy import stats

sys.path.insert(0, "src")
from experiment import PARAMS, run  # noqa: E402

DATA = pathlib.Path("data/experiment_data.csv")
DVC = pathlib.Path("data/experiment_data.csv.dvc")


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    pathlib.Path("results").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("measurement-scheme-comparison")

    t0 = time.time()
    df = run(PARAMS)
    compute_s = time.time() - t0
    new = pathlib.Path("results/experiment_data_generated.csv")
    df.to_csv(new, index=False, lineterminator="\n")

    # перевірка відтворення: хеш згенерованих даних проти хешу, зафіксованого DVC
    if DVC.exists():
        tracked = [l.split()[-1] for l in DVC.read_text().splitlines() if "md5:" in l][0]
        same = md5(new) == tracked
        print("Дані відтворено ТОЧНО (md5 збігається з DVC)" if same
              else "Дані відтворено З ВІДХИЛЕННЯМ (md5 не збігається з DVC)")
    if not DATA.exists():
        DATA.write_bytes(new.read_bytes())

    common = {k: v for k, v in PARAMS.items() if k != "sigmas"}
    for s in PARAMS["sigmas"]:
        g = df[df.sigma == s].pivot(index="pair_id", columns="scheme", values="dA")
        d = (g["Ц"] - g["ЦП"]).values
        nz = d[d != 0]
        p = stats.wilcoxon(nz).pvalue
        with mlflow.start_run(run_name=f"sigma-{s:.2f}"):
            mlflow.log_params({**common, "sigma": s})
            mlflow.log_metrics({
                "mean_dA_C": g["Ц"].mean(), "mean_dA_CP": g["ЦП"].mean(), "mean_D": d.mean(),
                "e_beta_C": df[(df.sigma == s) & (df.scheme == "Ц")].e_beta.mean(),
                "e_beta_CP": df[(df.sigma == s) & (df.scheme == "ЦП")].e_beta.mean(),
                "n_nonzero_pairs": len(nz), "wilcoxon_p": p, "compute_time_s": compute_s,
            })
            part = pathlib.Path(f"results/data_sigma_{s:.2f}.csv")
            df[df.sigma == s].to_csv(part, index=False, lineterminator="\n")
            mlflow.log_artifact(str(part))
        print(f"sigma={s:.2f}: mean D = {d.mean():+.3f} %, p = {p:.4f}")

    subprocess.run([sys.executable, "src/analysis.py"], check=True, stdout=subprocess.DEVNULL)
    with mlflow.start_run(run_name="figures"):
        mlflow.log_params({**common, "sigma": "all"})
        for f in sorted(pathlib.Path("results").glob("fig*.png")):
            mlflow.log_artifact(str(f))
    print(f"Готово за {time.time() - t0:.0f} с. Графіки: results/.")
    print("Перегляд запусків: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
