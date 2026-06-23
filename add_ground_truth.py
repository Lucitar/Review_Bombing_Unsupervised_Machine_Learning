import pandas as pd
import os
import glob
import json
from datetime import datetime

# ==========================
# CONFIGURAÇÕES
# ==========================

PASTA_ENTRADA = "data"
PASTA_SAIDA = "data_updated_ground"


COLUNAS = [
    "game_id",
    "date",
    "review_count",
    "positive_count",
    "negative_rate",
    "negative_rate_delta",
    "review_spike_ratio",
    "sentiment_shift"
]

EVENTOS = [

    # Firewatch - DMCA PewDiePie / Campo Santo
    {
        "game_id": "24240",
        "start": "2017-09-10",
        "end": "2017-09-20"
    },

    # PlayerUnknown's Battlegrounds - anúncios VPN China
    {
        "game_id": "578080",
        "start": "2017-10-01",
        "end": "2017-10-15"
    },

    # Sonic Mania - DRM inesperado
    {
        "game_id": "584400",
        "start": "2017-08-30",
        "end": "2017-09-10"
    },

    # Kerbal Space Program - tradução controversa chinesa
    {
        "game_id": "220200",
        "start": "2017-10-10",
        "end": "2017-10-20"
    },

    # Star Wars Battlefront II - loot boxes / pay to win
    {
        "game_id": "1237950",
        "start": "2017-11-10",
        "end": "2017-11-25"
    },

    # No Man's Sky - promessas quebradas / lançamento
    {
        "game_id": "275850",
        "start": "2016-08-09",
        "end": "2016-08-25"
    },

    # GTA V - mod OpenIV removido (Steam review bomb)
    {
        "game_id": "271590",
        "start": "2017-06-10",
        "end": "2017-06-25"
    },

    # Monster Hunter World - filme / controvérsia China
    {
        "game_id": "582010",
        "start": "2020-12-05",
        "end": "2020-12-20"
    },

    # Doom Eternal - Denuvo adicionado
    {
        "game_id": "782330",
        "start": "2020-05-15",
        "end": "2020-05-25"
    },

    # Superhot - remoção de conteúdo relacionado a self-harm
    {
        "game_id": "322500",
        "start": "2021-07-20",
        "end": "2021-08-01"
    },

    # GTA Trilogy Definitive Edition
    {
        "game_id": "1546990",
        "start": "2021-11-11",
        "end": "2021-11-30"
    },

    # Tabletop Simulator - moderação controversa
    {
        "game_id": "286160",
        "start": "2022-01-10",
        "end": "2022-01-20"
    },

    # Lost Ark - servidores/fila
    {
        "game_id": "1599340",
        "start": "2022-02-10",
        "end": "2022-02-20"
    },

    # Cyberpunk 2077 - lançamento quebrado
    {
        "game_id": "1091500",
        "start": "2020-12-10",
        "end": "2020-12-31"
    },

    # Rocket League - Epic Games compra Psyonix
    {
        "game_id": "252950",
        "start": "2019-05-01",
        "end": "2019-05-20"
    },

    # Counter Strike 2 - substituição do CS:GO
    {
        "game_id": "730",
        "start": "2023-09-27",
        "end": "2023-10-15"
    },

]


# prepara eventos
for e in EVENTOS:
    e["start"] = pd.Timestamp(e["start"])
    e["end"] = pd.Timestamp(e["end"])



# ==========================
# PROCESSAMENTO
# ==========================

os.makedirs(
    PASTA_SAIDA,
    exist_ok=True
)


arquivos = glob.glob(
    os.path.join(PASTA_ENTRADA, "*.csv")
)


for arquivo in arquivos:

    print(f"Processando {arquivo}")


    df = pd.read_csv(arquivo)


    # mantém apenas colunas disponíveis
    df = df[
        [
            c for c in COLUNAS
            if c in df.columns
        ]
    ]


    # normalização
    df["game_id"] = (
        df["game_id"]
        .astype(str)
        .str.strip()
    )


    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )


    # label inicial
    df["label"] = 0


    # transforma data em mês
    df["month"] = (
        df["date"]
        .dt.to_period("M")
    )


    # aplica eventos
    for evento in EVENTOS:

        inicio = evento["start"].to_period("M")
        fim = evento["end"].to_period("M")


        mask = (
            (df["game_id"] == evento["game_id"])
            &
            (df["month"] >= inicio)
            &
            (df["month"] <= fim)
        )


        df.loc[mask, "label"] = 1



    # remove auxiliar
    df.drop(
        columns=["month"],
        inplace=True
    )


    # salva
    nome = os.path.basename(arquivo)

    saida = os.path.join(
        PASTA_SAIDA,
        nome
    )


    df.to_csv(
        saida,
        index=False,
        encoding="utf-8"
    )


print("\nProcessamento concluído!")