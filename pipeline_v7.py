"""
Review Bombing Detection — Pipeline v7
  - Divisão temporal: treino/val/teste por data
  - Random search NÃO SUPERVISIONADO (sem label no treino)
    objetivo = estabilidade (Jaccard) − penalidade de contaminação
  - Threshold tuning na validação (usa label só aqui para calibrar o corte)
  - Label usado na avaliação final (teste) e no threshold tuning (val)
  - 5 modelos comparados

Uso:
    python pipeline_v7.py --train
    python pipeline_v7.py --predict data/novo_jogo.csv
    python pipeline_v7.py --predict data/novo_jogo.csv --model "One-Class SVM"

Ajuste os intervalos de corte temporal em date_intervals para
garantir pelo menos 1 bombing em cada split.
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import json
import random
from pathlib import Path

from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import randint, uniform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix, f1_score, fbeta_score,
    precision_score, recall_score, roc_auc_score,
    jaccard_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# ── Configuração ──────────────────────────────────────────────────────────────

SEED       = 42
BETA       = 0.5    # F-beta: <1 prioriza precisão (reduz falsos positivos)
N_ITER     = 200    # iterações do random search por modelo
STABILITY_REPEATS = 5   # seeds usadas no stability_score
CONTAMINATION_TARGET = 0.02  # contaminação esperada (penalidade de desvio)

DATA_DIR   = Path("data_updated_ground")
global model_dir
model_dir = Path("models")
global output_dir
output_dir = Path("outputs")

# Datas de corte para divisão temporal
#global train_end # = "2020-01-01"
#train_end = "2020-01-01"
#global val_end # = "2023-01-01"
#val_end = "2023-01-01"
# teste: >= val_end

FEATURE_COLS = [
    "review_count",
    "review_spike_ratio",
    "negative_rate",
    "negative_rate_delta",
    "sentiment_shift",
]

# Modelos que não suportam predict() em dados novos
NO_PREDICT_MODELS = {"DBSCAN"}

np.random.seed(SEED)
random.seed(SEED)

# ── Grade de hiperparâmetros (distribuições contínuas para random search) ─────

PARAM_GRIDS = {
    "Isolation Forest": {
        "n_estimators":  randint(100, 501),
        "contamination": uniform(0.001, 0.01),
        "max_samples":   ["auto", 0.8],
    },
    "One-Class SVM": {
        "nu":    uniform(0.01, 0.09),
        "gamma": ["scale", "auto", 0.1, 0.01],
        "kernel": ["rbf"],
    },
    "LOF": {
        "n_neighbors":   randint(5, 51),
        "contamination": uniform(0.01, 0.04),
    },
    "K-Means": {
        "n_clusters":           randint(2, 11),
        "threshold_percentile": randint(90, 100),
    },
    "DBSCAN": {
        "eps":         uniform(0.1, 2.0),
        "min_samples": randint(2, 20),
    },
}

CLUSTER_MODELS = {"K-Means", "DBSCAN"}


# ── 1. DADOS ──────────────────────────────────────────────────────────────────

def load_all(data_dir: Path) -> pd.DataFrame:
    csvs = sorted(data_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"Nenhum CSV encontrado em {data_dir}/")

    dfs = [pd.read_csv(p, parse_dates=["date"]) for p in csvs]
    df = pd.concat(dfs, ignore_index=True).sort_values("date").reset_index(drop=True)

    print(f"✓ {len(csvs)} jogos | {len(df)} períodos | "
          f"bombing={int(df['label'].sum())} ({df['label'].mean()*100:.1f}%)")
    return df


def prepare_temporal(df: pd.DataFrame):
    """
    Divisão temporal: treino < train_end ≤ val < val_end ≤ teste
    O scaler é ajustado apenas no treino e aplicado nos demais splits.
    Labels são retornados para avaliação mas NÃO usados no treino/busca.
    """
    global train_end
    global val_end
    train = df[df["date"] < train_end]
    val   = df[(df["date"] >= train_end) & (df["date"] < val_end)]
    test  = df[df["date"] >= val_end]

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURE_COLS].fillna(0))
    X_val   = scaler.transform(val[FEATURE_COLS].fillna(0))
    X_test  = scaler.transform(test[FEATURE_COLS].fillna(0))

    print(f"\nDivisão temporal (treino até {train_end}, val até {val_end}):")
    print(f"  Treino : {len(X_train)} períodos | bombing={int(train['label'].sum())}")
    print(f"  Val    : {len(X_val)} períodos | bombing={int(val['label'].sum())}")
    print(f"  Teste  : {len(X_test)} períodos | bombing={int(test['label'].sum())}")

    return X_train, X_val, X_test, train, val, test, scaler


# ── 2. FIT POR MODELO ─────────────────────────────────────────────────────────

def fit_model(name: str, X: np.ndarray, **params):
    """Treina um modelo e retorna (modelo, y_pred, scores)."""
    if name == "Isolation Forest":
        m = IsolationForest(random_state=SEED, **params).fit(X)
        scores = -m.score_samples(X)
        y_pred = (m.predict(X) == -1).astype(int)

    elif name == "One-Class SVM":
        m = OneClassSVM(**params).fit(X)
        scores = -m.score_samples(X)
        y_pred = (m.predict(X) == -1).astype(int)

    elif name == "LOF":
        m = LocalOutlierFactor(novelty=True, **params)
        m.fit(X)
        scores = -m.negative_outlier_factor_
        y_pred = (m.predict(X) == -1).astype(int)

    elif name == "K-Means":
        thr_pct = params.pop("threshold_percentile")
        m = KMeans(random_state=SEED, n_init=20, **params).fit(X)
        distances = np.min(
            np.linalg.norm(X[:, None] - m.cluster_centers_[None, :], axis=2),
            axis=1,
        )
        threshold = np.percentile(distances, thr_pct)
        y_pred = (distances > threshold).astype(int)
        scores = distances
        params["threshold_percentile"] = thr_pct  # restaura para log

    elif name == "DBSCAN":
        m = DBSCAN(**params).fit(X)
        y_pred = (m.labels_ == -1).astype(int)
        scores = y_pred.astype(float)

    else:
        raise ValueError(f"Modelo desconhecido: {name}")

    return m, y_pred, scores


# ── 3. RANDOM SEARCH NÃO SUPERVISIONADO ──────────────────────────────────────

def sample_params(grid: dict) -> dict:
    """Amostra um conjunto de parâmetros da grade (suporta distribuições scipy)."""
    return {
        k: (v.rvs() if hasattr(v, "rvs") else random.choice(v))
        for k, v in grid.items()
    }


def stability_score(name: str, X: np.ndarray, params: dict,
                    repeats: int = STABILITY_REPEATS) -> float:
    """
    Mede consistência do modelo repetindo com seeds diferentes e
    calculando similaridade de Jaccard par-a-par entre as predições.
    Quanto maior, mais estável o modelo com esses parâmetros.
    """
    preds = []
    for seed in range(repeats):
        p = params.copy()
        if name in ("Isolation Forest", "K-Means"):
            p["random_state"] = seed
        try:
            _, y_pred, _ = fit_model(name, X, **p)
            preds.append(y_pred)
        except Exception:
            pass

    if len(preds) < 2:
        return 0.0

    scores = [
        jaccard_score(preds[i], preds[j], zero_division=0)
        for i in range(len(preds))
        for j in range(i + 1, len(preds))
    ]
    return float(np.mean(scores))


def random_search_unsupervised(name: str, X: np.ndarray,
                                n_iter: int = N_ITER) -> dict:
    """
    Busca hiperparâmetros SEM usar labels.
    Objetivo = estabilidade (Jaccard) − penalidade de desvio de contaminação.
    A penalidade evita modelos que marcam quase tudo como anomalia.
    """
    grid = PARAM_GRIDS[name]
    best = None

    for _ in range(n_iter):
        params = sample_params(grid)
        try:
            _, y_pred, _ = fit_model(name, X, **params)
            stab    = stability_score(name, X, params)
            penalty = abs(y_pred.mean() - CONTAMINATION_TARGET)
            obj     = stab - penalty
        except Exception:
            continue

        if best is None or obj > best["objective"]:
            best = {"params": params, "objective": obj,
                    "stability": stab, "contamination": float(y_pred.mean())}

    return best


# ── 4. AVALIAÇÃO (usa labels apenas aqui) ────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             scores: np.ndarray = None) -> dict:
    m = {
        "precision":  float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":     float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":         float(f1_score(y_true, y_pred, zero_division=0)),
        "f_beta":     float(fbeta_score(y_true, y_pred, beta=BETA, zero_division=0)),
        "n_detected": int(y_pred.sum()),
        "n_true":     int(y_true.sum()),
    }
    if scores is not None and len(np.unique(y_true)) > 1:
        try:
            m["roc_auc"] = float(roc_auc_score(y_true, scores))
        except Exception:
            pass
    return m


# ── 5. THRESHOLD TUNING ───────────────────────────────────────────────────────

def tune_threshold(scores_val: np.ndarray, y_val: np.ndarray,
                   n_thresholds: int = 200) -> dict:
    """
    Varre thresholds no score contínuo da validação e escolhe o que
    maximiza F-beta. Retorna o threshold ótimo e as métricas associadas.

    Só faz sentido se y_val tiver pelo menos 1 positivo — caso contrário
    retorna None e o pipeline usa o threshold padrão do modelo.

    Parâmetros:
        scores_val   — scores de anomalia na validação (maior = mais anômalo)
        y_val        — labels reais da validação (1 = bombing)
        n_thresholds — quantos cortes testar entre min e max do score
    """
    if y_val.sum() == 0:
        return None  # sem positivos na val, não é possível calibrar

    thresholds = np.linspace(scores_val.min(), scores_val.max(), n_thresholds)
    best = {"threshold": None, "f_beta": -1.0}
    rows = []

    for thr in thresholds:
        y_pred = (scores_val >= thr).astype(int)
        fb = fbeta_score(y_val, y_pred, beta=BETA, zero_division=0)
        pr = precision_score(y_val, y_pred, zero_division=0)
        rc = recall_score(y_val, y_pred, zero_division=0)
        rows.append({"threshold": thr, "f_beta": fb,
                     "precision": pr, "recall": rc,
                     "n_detected": int(y_pred.sum())})

        # desempate por precisão (reduz FP)
        if (fb, pr) > (best["f_beta"], best.get("precision", -1)):
            best = {"threshold": float(thr), "f_beta": fb,
                    "precision": pr, "recall": rc}

    return {"best": best, "curve": pd.DataFrame(rows)}


def save_threshold_curve(curve_df: pd.DataFrame, best_thr: float, name: str):
    """Plota F-beta, precisão e recall em função do threshold."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(curve_df["threshold"], curve_df["f_beta"],
            label=f"F-beta (β={BETA})", color="#2a6f97", linewidth=2)
    ax.plot(curve_df["threshold"], curve_df["precision"],
            label="Precisão", color="#27ae60", linewidth=1.5, linestyle="--")
    ax.plot(curve_df["threshold"], curve_df["recall"],
            label="Revocação", color="#e67e22", linewidth=1.5, linestyle="--")
    ax.axvline(best_thr, color="red", linestyle=":", linewidth=1.5,
               label=f"Threshold ótimo = {best_thr:.3f}")
    ax.set_title(f"Threshold Tuning (val) — {name}")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    slug = name.lower().replace(" ", "_")
    path = output_dir / f"threshold_curve_{slug}.png"
    fig.savefig(path, dpi=130); plt.close()


# ── 6. PERMUTATION IMPORTANCE ─────────────────────────────────────────────────

def permutation_importance(name: str, X: np.ndarray, y: np.ndarray,
                            params: dict, n_repeats: int = 20) -> pd.Series:
    """
    Embaralha cada feature individualmente e mede queda no F-beta.
    Quanto maior a queda, mais importante a feature.
    Usa labels apenas para medir o impacto — não para treinar.
    """
    _, base_pred, _ = fit_model(name, X, **params)
    baseline = fbeta_score(y, base_pred, beta=BETA, zero_division=0)

    rng = np.random.RandomState(SEED)
    importances = []

    for col_idx in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            rng.shuffle(X_perm[:, col_idx])
            _, y_perm, _ = fit_model(name, X_perm, **params)
            drops.append(baseline - fbeta_score(y, y_perm, beta=BETA, zero_division=0))
        importances.append(float(np.mean(drops)))

    return pd.Series(importances, index=FEATURE_COLS).sort_values(ascending=False)


# ── 6. GRÁFICOS E OUTPUTS ─────────────────────────────────────────────────────

def save_confusion(y_true, y_pred, name: str, split: str = "test"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Normal", "Bombing"],
                yticklabels=["Normal", "Bombing"])
    ax.set_title(f"{name} — {split}")
    ax.set_ylabel("Real"); ax.set_xlabel("Predito")
    plt.tight_layout()
    slug = name.lower().replace(" ", "_")
    path = output_dir / f"cm_{slug}_{split}.png"
    fig.savefig(path, dpi=120); plt.close()


def save_scores_plot(scores, y_true, name: str, split: str = "test"):
    fig, ax = plt.subplots(figsize=(10, 3))
    colors = ["red" if y else "steelblue" for y in y_true]
    ax.scatter(range(len(scores)), scores, c=colors, s=14, alpha=0.75)
    ax.set_title(f"Anomaly Scores — {name} [{split}]  (vermelho = bombing)")
    ax.set_xlabel("Período"); ax.set_ylabel("Score de anomalia")
    plt.tight_layout()
    slug = name.lower().replace(" ", "_")
    path = output_dir / f"scores_{slug}_{split}.png"
    fig.savefig(path, dpi=120); plt.close()


def save_importance_plot(importance: pd.Series, name: str):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ["#2a6f97" if v >= 0 else "#c0392b" for v in importance.values]
    importance.plot(kind="barh", ax=ax, color=colors)
    ax.set_title(f"Permutation Importance — {name}")
    ax.set_xlabel(f"Queda em F-beta (β={BETA})")
    ax.invert_yaxis()
    plt.tight_layout()
    slug = name.lower().replace(" ", "_")
    path = output_dir / f"importance_{slug}.png"
    fig.savefig(path, dpi=120); plt.close()


def save_comparison_chart(summary_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4))
    summary_df.set_index("model")[["precision", "recall", "f1", "f_beta"]].plot(
        kind="bar", ax=ax, colormap="Set2", edgecolor="white", width=0.75
    )
    ax.set_title(f"Comparação de Modelos — Teste (F-beta β={BETA})")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
    ax.set_xticklabels(summary_df["model"], rotation=20, ha="right")
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = output_dir / "model_comparison.png"
    fig.savefig(path, dpi=150); plt.close()


def save_importance_comparison(importances: dict):
    imp_df = pd.DataFrame(importances)
    fig, ax = plt.subplots(figsize=(9, 4))
    imp_df.plot(kind="bar", ax=ax, colormap="tab10", width=0.8)
    ax.set_title("Importância das Features por Modelo")
    ax.set_ylabel(f"Queda em F-beta (β={BETA})")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(loc="best", fontsize=8)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    path = output_dir / "feature_importance_comparison.png"
    fig.savefig(path, dpi=150); plt.close()


# ── 7. PERSISTÊNCIA ───────────────────────────────────────────────────────────

def save_model(name: str, model, scaler: StandardScaler,
               params: dict, metrics: dict, importance: pd.Series,
               search_result: dict, threshold: float = None):
    model_dir.mkdir(parents=True, exist_ok=True)
    slug = name.lower().replace(" ", "_")

    if name not in NO_PREDICT_MODELS:
        joblib.dump(model, model_dir / f"{slug}.pkl")

    joblib.dump(scaler, model_dir / f"{slug}_scaler.pkl")

    meta = {
        "model_name":       name,
        "features":         FEATURE_COLS,
        "train_end":        train_end,
        "val_end":          val_end,
        "params":           {k: str(v) for k, v in params.items()},
        "search_objective": search_result.get("objective"),
        "search_stability": search_result.get("stability"),
        "threshold":        threshold,        # None = usa padrão do modelo
        "threshold_tuned":  threshold is not None,
        "test_metrics":     metrics,
        "importance":       importance.to_dict(),
        "supports_predict": name not in NO_PREDICT_MODELS,
    }
    with open(model_dir / f"{slug}_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"  ✓ Salvo em models/{slug}.pkl + scaler + meta")


def load_model(name: str):
    slug = name.lower().replace(" ", "_")
    scaler_path = model_dir / f"{slug}_scaler.pkl"
    model_path  = model_dir / f"{slug}.pkl"
    meta_path   = model_dir / f"{slug}_meta.json"

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Modelo '{name}' não encontrado em {model_dir}/. "
            "Rode --train primeiro."
        )

    scaler = joblib.load(scaler_path)
    model  = joblib.load(model_path) if model_path.exists() else None
    with open(meta_path) as f:
        meta = json.load(f)

    return model, scaler, meta


# ── 8. TREINO COMPLETO ────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print(f"  Review Bombing Detection — Pipeline v7")
    print(f"  Random search NÃO SUPERVISIONADO | F-beta β={BETA}")
    print("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_all(DATA_DIR)
    X_train, X_val, X_test, train_df, val_df, test_df, scaler = prepare_temporal(df)

    # Combina treino+val para avaliação de importância (mais dados)
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([train_df["label"].values, val_df["label"].values])
    y_test     = test_df["label"].values

    all_metrics    = []
    all_importance = {}

    models_to_run = [
        "Isolation Forest",
        "One-Class SVM",
        "LOF",
        "K-Means",
        "DBSCAN",
    ]

    for name in models_to_run:
        print(f"\n{'─'*55}")
        print(f"  {name}")

        # ── Busca não supervisionada (sem label, só treino) ──────────────────
        print(f"  Random search não supervisionado ({N_ITER} iterações)...")
        search = random_search_unsupervised(name, X_train)

        if search is None:
            print("  ⚠ Busca falhou. Pulando.")
            continue

        params = search["params"]
        print(f"  Params: {params}")
        print(f"  Estabilidade: {search['stability']:.3f} | "
              f"Contaminação: {search['contamination']:.3f} | "
              f"Objetivo: {search['objective']:.3f}")

        # ── Retreina com melhores params no treino completo ──────────────────
        model, _, _ = fit_model(name, X_train, **params)

        # ── Avalia no teste com label ────────────────────────────────────────
        _, y_pred_test, scores_test = fit_model(name, X_test, **params)
        metrics = evaluate(y_test, y_pred_test, scores_test)

        print(f"  [TESTE] Precision={metrics['precision']:.3f} | "
              f"Recall={metrics['recall']:.3f} | "
              f"F1={metrics['f1']:.3f} | "
              f"F-beta={metrics['f_beta']:.3f} | "
              f"Detectados={metrics['n_detected']}/{metrics['n_true']}")

        # ── Avalia também na val (para referência) ───────────────────────────
        _, y_pred_val, scores_val = fit_model(name, X_val, **params)
        metrics_val = evaluate(val_df["label"].values, y_pred_val, scores_val)
        print(f"  [VAL]   Precision={metrics_val['precision']:.3f} | "
              f"Recall={metrics_val['recall']:.3f} | "
              f"F1={metrics_val['f1']:.3f} | "
              f"F-beta={metrics_val['f_beta']:.3f}")

        # ── Threshold tuning na val ──────────────────────────────────────────
        tuning = tune_threshold(scores_val, val_df["label"].values)
        best_threshold = None

        if tuning is None:
            print(f"  [THRESHOLD] Val sem positivos — usando threshold padrão do modelo")
        else:
            best_threshold = tuning["best"]["threshold"]
            print(f"  [THRESHOLD] Ótimo na val: {best_threshold:.4f} "
                  f"→ Precision={tuning['best']['precision']:.3f} | "
                  f"Recall={tuning['best']['recall']:.3f} | "
                  f"F-beta={tuning['best']['f_beta']:.3f}")
            save_threshold_curve(tuning["curve"], best_threshold, name)

            # Aplica threshold calibrado no teste
            y_pred_tuned = (scores_test >= best_threshold).astype(int)
            metrics_tuned = evaluate(y_test, y_pred_tuned, scores_test)
            print(f"  [TUNED TEST] Precision={metrics_tuned['precision']:.3f} | "
                  f"Recall={metrics_tuned['recall']:.3f} | "
                  f"F1={metrics_tuned['f1']:.3f} | "
                  f"F-beta={metrics_tuned['f_beta']:.3f} | "
                  f"Detectados={metrics_tuned['n_detected']}/{metrics_tuned['n_true']}")

            # Usa métricas do threshold tuned como resultado principal
            metrics = metrics_tuned
            y_pred_test = y_pred_tuned

        # ── Permutation importance (trainval + labels) ───────────────────────
        imp = permutation_importance(name, X_trainval, y_trainval, params)
        print(f"  Feature mais importante: {imp.index[0]} ({imp.iloc[0]:+.3f})")

        # ── Gráficos ─────────────────────────────────────────────────────────
        save_confusion(y_test, y_pred_test, name, "test")
        save_confusion(val_df["label"].values, y_pred_val, name, "val")
        save_scores_plot(scores_test, y_test, name, "test")
        save_importance_plot(imp, name)

        # ── CSVs de detecção ─────────────────────────────────────────────────
        slug = name.lower().replace(" ", "_")

        test_out = test_df.copy()
        test_out["anomaly_score"] = scores_test
        test_out["predicted"]     = y_pred_test
        test_out.to_csv(output_dir / f"predictions_{slug}_test.csv", index=False)
        test_out[test_out["predicted"] == 1].to_csv(
            output_dir / f"detected_{slug}_test.csv", index=False
        )

        val_out = val_df.copy()
        val_out["anomaly_score"] = scores_val
        val_out["predicted"]     = y_pred_val
        val_out[val_out["predicted"] == 1].to_csv(
            output_dir / f"detected_{slug}_val.csv", index=False
        )

        # ── Persiste modelo ──────────────────────────────────────────────────
        save_model(name, model, scaler, params, metrics, imp, search,
                   threshold=best_threshold)

        all_metrics.append({"model": name, **metrics})
        all_importance[name] = imp

    # ── Tabela comparativa ───────────────────────────────────────────────────
    summary = pd.DataFrame(all_metrics)
    summary.to_csv(output_dir / "model_comparison.csv", index=False)
    save_comparison_chart(summary)
    save_importance_comparison(all_importance)

    print("\n" + "=" * 60)
    print("  RESULTADOS FINAIS — TESTE")
    print("=" * 60)
    cols = ["model", "precision", "recall", "f1", "f_beta", "n_detected", "n_true"]
    if "roc_auc" in summary.columns:
        cols.append("roc_auc")
    print(summary[cols].to_string(index=False))

    print("\n  FEATURE MAIS IMPORTANTE POR MODELO")
    for name, imp in all_importance.items():
        print(f"  {name:20s}: {imp.index[0]} ({imp.iloc[0]:+.3f})")

    print(f"\n✓ Modelos salvos em {model_dir}/")
    print(f"✓ Outputs salvos em {output_dir}/")
    print(f"   → model_comparison.csv  (tabela de resultados)")
    print(f"   → model_comparison.png  (gráfico de barras)")
    print(f"   → feature_importance_comparison.png")
    print(f"   → predictions_<modelo>_test.csv  (todos os períodos com score)")
    print(f"   → detected_<modelo>_test.csv     (só os detectados)")
    print(f"   → cm_<modelo>_test.png           (matriz de confusão)")
    print(f"   → scores_<modelo>_test.png       (distribuição dos scores)")
    print(f"   → importance_<modelo>.png        (permutation importance)")


# ── 9. PREDIÇÃO EM JOGO NOVO ──────────────────────────────────────────────────

def predict(csv_path: str, model_name: str = "Isolation Forest"):
    print(f"\nModelo: {model_name}")

    model, scaler, meta = load_model(model_name)

    if not meta["supports_predict"]:
        print(f"⚠ {model_name} não suporta predição em dados novos.")
        print("  Modelos disponíveis: Isolation Forest, One-Class SVM, K-Means")
        return

    df = pd.read_csv(csv_path, parse_dates=["date"])
    print(f"✓ {len(df)} períodos carregados de {csv_path}")

    X = scaler.transform(df[FEATURE_COLS].fillna(0).values)

    scores = -model.score_samples(X)

    # Usa threshold calibrado na val se disponível, senão padrão do modelo
    threshold = meta.get("threshold")
    if threshold is not None:
        y_pred = (scores >= threshold).astype(int)
        print(f"  Threshold calibrado: {threshold:.4f}")
    else:
        raw    = model.predict(X)
        y_pred = (raw == -1).astype(int)
        print(f"  Threshold padrão do modelo")

    df["anomaly_score"]     = scores
    df["predicted_bombing"] = y_pred

    n = y_pred.sum()
    print(f"\nDetectados como review bombing: {n}/{len(df)} períodos")

    if n > 0:
        print("\nDetalhes (ordenado por score):")
        cols = [c for c in ["game_id","date","review_count",
                             "negative_rate","anomaly_score"] if c in df.columns]
        print(
            df[df["predicted_bombing"] == 1][cols]
            .sort_values("anomaly_score", ascending=False)
            .to_string(index=False)
        )

    out_path = Path(csv_path).with_suffix("") .as_posix() + "_predicted.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✓ Resultado salvo em {out_path}")

# ── 10. OTIMIZAR INTERVALOS DE DATA ──────────────────────────────────────────────────────────────────


DATE_INTERVALS = [
    ("2019-01-01","2021-01-01"),
    ("2019-01-01","2022-01-01"),
    ("2020-01-01","2023-01-01"),
    ("2021-01-01","2024-01-01"),
    ("2022-01-01","2025-01-01"),
    ("2017-01-01","2020-01-01"),
    ("2018-01-01","2022-01-01"),
    ("2018-01-01","2021-01-01"),
    ("2020-01-01","2021-01-01"),
    ("2020-01-01","2022-01-01"),
]

# ── 11. MAIN ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Review Bombing Detection — Pipeline v5")
    parser.add_argument("--train",   action="store_true",
                        help="Treina os modelos com os CSVs em data/")
    parser.add_argument("--predict", metavar="CSV",
                        help="Prediz em um novo jogo (CSV no formato padrão)")
    parser.add_argument("--model",   default="Isolation Forest",
                        choices=list(PARAM_GRIDS.keys()),
                        help="Modelo a usar na predição (default: Isolation Forest)")
    parser.add_argument("--data-dir", default="data",
                        help="Diretório com CSVs de treino (default: data/)")
    parser.add_argument("--model-dir", default="models",
                        help="Diretório com modelo para predict (default: models/)")
    args = parser.parse_args()

    global DATA_DIR
    DATA_DIR = Path(args.data_dir)
    global train_end
    global val_end
    if args.train:
        for train_end, val_end in DATE_INTERVALS:
            global model_dir
            model_dir = Path(f"models/{train_end}_{val_end}")
            global output_dir
            output_dir = Path(f"outputs/{train_end}_{val_end}")
            train()
    elif args.predict:
        
        model_dir = Path(args.model_dir)
        predict(args.predict, args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
