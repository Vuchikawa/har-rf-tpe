from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
df = pd.read_csv(RAIZ / "report" / "tables" / "sensitivity_seeds.csv")

sementes = df["semente"].astype(str)
cv = df["acuracia_cv"] * 100
teste = df["acuracia_teste"] * 100

x = np.arange(len(sementes))
largura = 0.36

fig, ax = plt.subplots(figsize=(8.5, 4.5))

ax.bar(x - largura / 2, cv, largura, label="Validação Cruzada (CV)")
ax.bar(x + largura / 2, teste, largura, label="Teste")

ax.axhline(
    cv.mean(),
    color="C0",
    linestyle="--",
    linewidth=1.3,
    label=f"Média CV: {cv.mean():.2f}% (±{cv.std():.2f}%)",
)
ax.axhline(
    teste.mean(),
    color="C1",
    linestyle="--",
    linewidth=1.3,
    label=f"Média Teste: {teste.mean():.2f}% (±{teste.std():.2f}%)",
)

ax.set_title("Sensibilidade à Semente Inicial do TPE (10 sementes, 200 avaliações)")
ax.set_xlabel("Semente")
ax.set_ylabel("Acurácia (%)")
ax.set_xticks(x)
ax.set_xticklabels(sementes)
ax.set_ylim(91.8, 95.0)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(ncol=2, loc="upper right", fontsize=8.5)

plt.savefig(
    RAIZ / "report" / "figures" / "sensitivity_seeds.png",
    dpi=150,
    bbox_inches="tight",
)
