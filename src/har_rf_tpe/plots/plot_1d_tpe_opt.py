from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

RAIZ = Path(__file__).resolve().parents[3]
df = pd.read_csv(RAIZ / "report" / "tables" / "optimization_trials.csv")
df = df.groupby("params_max_depth", as_index=False)["value"].max()

# TPE divide os dados em melhores (top 25%) e piores (75% restantes)
limiar = df["value"].quantile(0.75)
bons = df.loc[df["value"] >= limiar, "params_max_depth"]
ruins = df.loc[df["value"] < limiar, "params_max_depth"]

# Estima as distribuições de probabilidade l(x) e g(x) e a razão l(x)/g(x)
x = np.linspace(5, 45, 500)
l_x = gaussian_kde(bons)(x)
g_x = gaussian_kde(ruins)(x)
aquisicao = l_x / g_x
proximo_x = x[np.argmax(aquisicao)]

# Plota l(x), g(x) e a Função de Aquisição
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)

ax1.plot(x, l_x, "g-", label="l(x): Bons (top 25%)")
ax1.plot(x, g_x, "r--", label="g(x): Ruins")
ax1.plot(bons, np.zeros_like(bons), "go", label="Ocorrências boas")
ax1.plot(ruins, np.zeros_like(ruins), "rx", label="Ocorrências ruins")
ax1.axvline(proximo_x, color="b", ls=":")
ax1.legend()

ax2.plot(x, aquisicao, "b-", label="Aquisição: l(x) / g(x)")
ax2.axvline(proximo_x, color="b", ls=":", label=f"Próximo max_depth = {proximo_x:.0f}")
ax2.set_xlabel("max_depth")
ax2.legend()

plt.savefig(
    RAIZ / "report" / "figures" / "acquisition_function_1d.png", bbox_inches="tight"
)
