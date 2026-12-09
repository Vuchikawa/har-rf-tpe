# Otimização de Random Forest via TPE (UCI HAR)

Trabalho final da disciplina de **Otimização de Processos** (UFSC): otimização de hiperparâmetros de um classificador *Random Forest* utilizando **TPE** (*Tree-structured Parzen Estimator*) com **Optuna** para o reconhecimento de atividades humanas (*Human Activity Recognition*).

## Apresentação

A apresentação do projeto está disponível no [YouTube](https://youtu.be/TD65f0HR0iE).

## Estrutura do Projeto

- `src/har_rf_tpe/main.py`: executa a otimização com validação cruzada (3-fold, 200 *trials* em 10 sementes), avalia o modelo no conjunto de teste e salva figuras e tabelas em `report/`.
- `src/har_rf_tpe/plots/`: scripts auxiliares para geração de gráficos (`plot_1d_tpe_opt.py`, `plot_1d_bayesian_opt.py` e `plot_sensitivity_seeds.py`).

## Como Executar

1. Baixe o [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) e extraia-o em `data/UCI HAR Dataset/`.
2. Instale as dependências com [uv](https://docs.astral.sh/uv/) (Python >= 3.12):

```bash
uv sync
```

3. Execute o experimento principal:

```bash
uv run har-rf-tpe
```

4. Para gerar os gráficos auxiliares (após gerar as tabelas em `report/tables/`):

```bash
uv run python src/har_rf_tpe/plots/plot_1d_tpe_opt.py
uv run python src/har_rf_tpe/plots/plot_1d_bayesian_opt.py
uv run python src/har_rf_tpe/plots/plot_sensitivity_seeds.py
```
