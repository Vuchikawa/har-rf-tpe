from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor

RAIZ = Path(__file__).resolve().parents[3]
df = (
    pd.read_csv(RAIZ / "report" / "tables" / "optimization_trials.csv")
    .groupby("params_max_depth", as_index=False)["value"]
    .max()
)

x_obs, y_obs = df[["params_max_depth"]].values, df["value"].values
x = np.linspace(5, 45, 500).reshape(-1, 1)

gp = GaussianProcessRegressor(alpha=1e-4, normalize_y=True).fit(x_obs, y_obs)
media, incerteza = gp.predict(x, return_std=True)
proximo_x = x[np.argmax(media + 1.96 * incerteza), 0]

plt.plot(x, media, "g-", label="Média GP: μ(x)")
plt.fill_between(
    x.ravel(),
    media - 1.96 * incerteza,  # Formula para Upper Confidence Bound.
    media + 1.96 * incerteza,
    color="g",
    alpha=0.2,
    label="Incerteza (95%)",
)
plt.plot(x_obs, y_obs, "ro", label="Ocorrências")
plt.axvline(proximo_x, color="b", ls=":", label=f"Próximo max_depth = {proximo_x:.0f}")
plt.xlabel("max_depth")
plt.legend()
plt.savefig(
    RAIZ / "report" / "figures" / "bayesian_acquisition_function_1d.png",
    bbox_inches="tight",
)
