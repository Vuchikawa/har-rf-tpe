from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score

matplotlib.use("Agg")


SEMENTE = 42
SEMENTES_BUSCA = [42, 7, 123, 99, 2026, 10, 21, 55, 77, 100]
TOTAL_AVALIACOES = 200
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
PASTA_DADOS = RAIZ_PROJETO / "data" / "UCI HAR Dataset"
PASTA_RESULTADOS = RAIZ_PROJETO / "report"
PASTA_FIGURAS = PASTA_RESULTADOS / "figures"
PASTA_TABELAS = PASTA_RESULTADOS / "tables"


def main():
    """Otimiza e treina um Random Forest com Optuna."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)

    print("Carregando os dados...")
    x_treino = pd.read_csv(
        PASTA_DADOS / "train" / "X_train.txt",
        sep=r"\s+",
        header=None,
        dtype="float32",
    )
    y_treino = pd.read_csv(
        PASTA_DADOS / "train" / "y_train.txt",
        header=None,
    ).squeeze("columns")

    x_teste = pd.read_csv(
        PASTA_DADOS / "test" / "X_test.txt",
        sep=r"\s+",
        header=None,
        dtype="float32",
    )
    y_teste = pd.read_csv(
        PASTA_DADOS / "test" / "y_test.txt",
        header=None,
    ).squeeze("columns")

    # O Optuna chama esta função uma vez para cada tentativa.
    def objetivo(tentativa):
        modelo = RandomForestClassifier(
            n_estimators=tentativa.suggest_int("n_estimators", 50, 400),
            max_depth=tentativa.suggest_int("max_depth", 5, 45),
            min_samples_split=tentativa.suggest_int("min_samples_split", 2, 30),
            min_samples_leaf=tentativa.suggest_int("min_samples_leaf", 2, 25),
            max_features=tentativa.suggest_float("max_features", 0.005, 0.5, log=True),
            random_state=SEMENTE,
            n_jobs=-1,
        )

        acuracias = cross_val_score(
            modelo,
            x_treino,
            y_treino,
            cv=3,
            scoring="accuracy",
        )
        return acuracias.mean()

    # Executa o mesmo estudo com diferentes sementes no TPE para análise de sensibilidade.
    estudos = []
    resultados_sementes = []

    for semente in SEMENTES_BUSCA:
        print(f"Otimizando o Random Forest com TPE (semente {semente})...")
        estudo_atual = optuna.create_study(
            study_name=f"Semente {semente}",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=semente),
            # sampler = optuna.samplers.GPSampler(seed=semente),
        )
        estudo_atual.optimize(objetivo, n_trials=TOTAL_AVALIACOES)
        estudos.append(estudo_atual)

        # Avalia o melhor modelo encontrado por esta semente no conjunto de teste.
        modelo_atual = RandomForestClassifier(
            **estudo_atual.best_params,
            random_state=SEMENTE,
            n_jobs=-1,
        )
        modelo_atual.fit(x_treino, y_treino)
        acuracia_teste = modelo_atual.score(x_teste, y_teste)

        trials_atual = estudo_atual.trials_dataframe(attrs=("duration",))
        tempo_total = trials_atual["duration"].dt.total_seconds().sum()

        linha = {
            "semente": semente,
            "melhor_trial": estudo_atual.best_trial.number,
            "acuracia_cv": estudo_atual.best_value,
            "acuracia_teste": acuracia_teste,
            "tempo_total_s": round(tempo_total, 2),
        }
        linha.update(estudo_atual.best_params)
        resultados_sementes.append(linha)

    # Salva os resultados e o gráfico comparativo da sensibilidade às sementes.
    sensibilidade_df = pd.DataFrame(resultados_sementes)
    sensibilidade_df.to_csv(
        PASTA_TABELAS / "sensitivity_seeds.csv",
        index=False,
    )

    sementes_str = sensibilidade_df["semente"].astype(str)
    cv_pct = sensibilidade_df["acuracia_cv"] * 100
    teste_pct = sensibilidade_df["acuracia_teste"] * 100
    x = np.arange(len(sementes_str))
    largura = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - largura / 2, cv_pct, largura, label="Validação Cruzada (CV)")
    ax.bar(x + largura / 2, teste_pct, largura, label="Teste")
    ax.axhline(
        cv_pct.mean(),
        color="C0",
        linestyle="--",
        linewidth=1.3,
        label=f"Média CV: {cv_pct.mean():.2f}% (±{cv_pct.std():.2f}%)",
    )
    ax.axhline(
        teste_pct.mean(),
        color="C1",
        linestyle="--",
        linewidth=1.3,
        label=f"Média Teste: {teste_pct.mean():.2f}% (±{teste_pct.std():.2f}%)",
    )
    ax.set_title(
        f"Sensibilidade à Semente Inicial do TPE ({len(SEMENTES_BUSCA)} sementes, {TOTAL_AVALIACOES} avaliações)"
    )
    ax.set_xlabel("Semente")
    ax.set_ylabel("Acurácia (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(sementes_str)
    ax.set_ylim(91.8, 95.0)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(ncol=2, loc="upper right", fontsize=8.5)
    fig.savefig(
        PASTA_FIGURAS / "sensitivity_seeds.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Usa o estudo da semente principal (42) para os gráficos detalhados e matriz de confusão.
    estudo = estudos[0]

    trials_df = estudo.trials_dataframe(attrs=("number", "value", "duration", "params"))
    trials_df["duration"] = trials_df["duration"].dt.total_seconds().round(2)
    trials_df.to_csv(
        PASTA_TABELAS / "optimization_trials.csv",
        index=False,
    )

    # Gráficos nativos do Optuna.
    plot_optimization_history(estudo).figure.savefig(
        PASTA_FIGURAS / "optimization_history.png",
        bbox_inches="tight",
    )
    plot_param_importances(estudo).figure.savefig(
        PASTA_FIGURAS / "param_importances.png",
        bbox_inches="tight",
    )
    plot_parallel_coordinate(estudo).figure.savefig(
        PASTA_FIGURAS / "parallel_coordinate.png",
        bbox_inches="tight",
    )

    print("Treinando o melhor modelo da semente principal...")
    modelo = RandomForestClassifier(
        **estudo.best_params,
        random_state=SEMENTE,
        n_jobs=-1,
    )
    modelo.fit(x_treino, y_treino)

    atividades = pd.read_csv(
        PASTA_DADOS / "activity_labels.txt", sep=r"\s+", header=None
    )[1]
    disp = ConfusionMatrixDisplay.from_estimator(
        modelo,
        x_teste,
        y_teste,
        display_labels=atividades,
        cmap="Blues",
        xticks_rotation=45,
    )
    disp.ax_.grid(False)
    disp.figure_.savefig(PASTA_FIGURAS / "confusion_matrix.png", bbox_inches="tight")

    print("\nResumo da sensibilidade às sementes:")
    print(sensibilidade_df.to_string(index=False))
    print(
        f"Acurácia CV (média +- desvio): "
        f"{sensibilidade_df['acuracia_cv'].mean():.4f} +- "
        f"{sensibilidade_df['acuracia_cv'].std():.4f}"
    )
    print(
        f"Acurácia Teste (média +- desvio): "
        f"{sensibilidade_df['acuracia_teste'].mean():.4f} +- "
        f"{sensibilidade_df['acuracia_teste'].std():.4f}"
    )

    print(f"\nMelhores parâmetros (semente {SEMENTE}): {estudo.best_params}")
    print(f"Acurácia na validação cruzada: {estudo.best_value:.4f}")
    print(f"Acurácia no teste: {modelo.score(x_teste, y_teste):.4f}")
    print(f"Arquivos salvos em: {PASTA_RESULTADOS}")


if __name__ == "__main__":
    main()
