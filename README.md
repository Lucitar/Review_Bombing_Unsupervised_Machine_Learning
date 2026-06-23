# Review Bombing Detection — Pipeline de Anomalia Não Supervisionada

Detecção de Review Bombing na Steam usando 
Aprendizado Não Supervisionado e Dados Temporais Minerados

---

## Estrutura

```
review_bombing_unsupervised_machine_learning/
├── pipeline_v7.py          # Pipeline principal com 5 modelos
├── miner_v6.py             # Mineração de reviews da Steam API pública
├── data/                   # Dados brutos
├── data_updated_ground/    # Dados com labels
├── data_to_predict/        # Amostra cortada dos dados com label para teste com predict posteriormente
├── outputs/                # Gráficos e CSVs gerados
├── melhores_modelos.py     # Consolida as métricas de média, máximo e mínimo dos resultados
├── melhores_modelos.py     # Verifica o intervalo/pasta com os melhores resultados
├── add_ground_truth.py     # Adicionar os labels aos dados
└── utils                   # Utilitários usados
```

---

## Instalação

```bash
pip install scikit-learn pandas numpy matplotlib seaborn requests
```

---

## Como usar

### 1. Mineração (Steam API pública)

```bash
# Edite games.txt com os app_ids desejados, depois:
python miner_v6.py --games games.txt
```

### 2. Aplicação do Ground Truth (Hardcoded)

```bash
python add_ground_truth.py
```
Adiciona alguns casos documentados de review bombing
com app_id e período. Usado apenas para **avaliação** — os
modelos não usam esses rótulos no treinamento (cenário não supervisionado).

Exemplos de casos incluídos:
- Cyberpunk 2077 (bugs de lançamento)
- Firewatch (ameaça DMCA)
- GTA Trilogy (qualidade)
- Warframe (remoção de conteúdo)
- Rocket League (loot boxes)

### 3. Pipeline de detecção

```bash
# Uso:
python pipeline_v7.py --train --data-dir data_updated_ground
python pipeline_v7.py --predict data/novo_jogo.csv
python pipeline_v7.py --predict data/novo_jogo.csv --model "One-Class SVM"
```

---

## Modelos implementados

| Modelo | Estratégia de detecção |
|---|---|
| **Isolation Forest** | Isola pontos anômalos por particionamento aleatório |
| **One-Class SVM** | Aprende fronteira do comportamento normal |
| **LOF** | Detecta anomalias por densidade local |
| **K-Means** | Janelas distantes do centroide mais próximo |
| **DBSCAN** | Pontos sem cluster (ruído) = anomalias |

---

## Features do dataset

| Feature | Descrição |
|---|---|
| `review_count` | Total de reviews recebidas no mês |
| `review_spike_ratio` | Reviews no mês / média histórica do jogo |
| `negative_rate` | % de reviews negativas na mês |
| `negative_rate_delta` | Variação de `negative_rate` vs semana anterior |
| `sentiment_shift` | Variação abrupta no score geral, -(negative_rate_delta) |

---

