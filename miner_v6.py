"""
Steam Histogram Miner
Extrai o histograma de reviews da Steam para uma lista de jogos.
Sem autenticação, sem ground truth — só os dados brutos.

Uso:
    python miner.py                          # usa lista DEFAULT_GAMES
    python miner.py --games games.txt        # um app_id por linha
    python miner.py --outdir outro_diretorio
"""

import json
import time
import argparse
from pathlib import Path

import requests
import pandas as pd

HEADERS = {"User-Agent": "Mozilla/5.0 (research-bot)"}
HISTOGRAM_URL = "https://store.steampowered.com/appreviewhistogram/{app_id}"

DEFAULT_GAMES = [
    "1091500", "24240",   "397540",  "1238810",
    "990080",  "569480",  "252950",  "730",
    "1245620", "1172470", "892970",  "1086940",
    "413150",  "1794680", "1599340", "359550",
    "1517290", "286160", "1546990", "322500",
    "782330", "582010", "271590", "275850",
    "1237950", "220200", "584400", "578080",
]


def fetch_histogram(app_id: str) -> list[dict]:
    try:
        r = requests.get(
            HISTOGRAM_URL.format(app_id=app_id),
            params={"l": "english", "rollup_type": 1},
            headers=HEADERS, timeout=20
        )
        data = json.loads(r.content.decode("utf-8-sig"))
    except Exception as e:
        print(f"  ⚠ Erro: {e}")
        return []

    if data.get("success") != 1:
        print(f"  ⚠ API retornou success={data.get('success')}")
        return []

    results = data.get("results", {})
    rollups = results.get("rollups", []) or results.get("recent", [])
    return rollups


def parse_histogram(rollups: list[dict], app_id: str) -> pd.DataFrame:
    if not rollups:
        return pd.DataFrame()

    rows = []
    for r in rollups:
        total    = r.get("num_reviews") or (r.get("recommendations_up", 0) + r.get("recommendations_down", 0))
        positive = r.get("recommendations_up", 0)
        rows.append({
            "date":          pd.Timestamp(r["date"], unit="s").normalize(),
            "review_count":  total,
            "positive_count": positive,
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df = df[df["review_count"] > 0].copy()

    if df.empty:
        return pd.DataFrame()

    df["negative_rate"]       = (1 - df["positive_count"] / df["review_count"]).round(6)
    df["negative_rate_delta"] = df["negative_rate"].diff().fillna(0).round(6)
    df["review_spike_ratio"]  = (df["review_count"] / df["review_count"].mean()).round(6)
    df["sentiment_shift"]     = (-df["negative_rate_delta"]).round(6)
    df["game_id"]             = str(app_id)
    df["label"]               = 0

    return df[["game_id", "date", "review_count", "positive_count",
               "negative_rate", "negative_rate_delta",
               "review_spike_ratio", "sentiment_shift", "label"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games",  default=None, help="Arquivo com app_ids (um por linha)")
    parser.add_argument("--outdir", default="data", help="Diretório de saída (default: data/)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    if args.games and Path(args.games).exists():
        with open(args.games) as f:
            app_ids = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    else:
        app_ids = DEFAULT_GAMES

    print(f"Minerando {len(app_ids)} jogos → {outdir}/\n")

    for i, app_id in enumerate(app_ids, 1):
        print(f"[{i}/{len(app_ids)}] app_id={app_id}")

        rollups = fetch_histogram(app_id)
        if not rollups:
            print("  ⚠ Sem dados. Pulando.\n")
            continue

        df = parse_histogram(rollups, app_id)
        if df.empty:
            print("  ⚠ Nenhum período gerado. Pulando.\n")
            continue

        out = outdir / f"{app_id}.csv"
        df.to_csv(out, index=False)
        print(f"  {len(df)} períodos | {df['date'].min().date()} → {df['date'].max().date()} | salvo em {out}\n")

        time.sleep(0.5)

    print("Mineração concluída.")


if __name__ == "__main__":
    main()
