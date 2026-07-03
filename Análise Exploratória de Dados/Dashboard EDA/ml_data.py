"""
ml_data.py
Pipelines de ML alinhados aos notebooks:
  - ML_Regressao_BrasilEmFoco.ipynb
  - ML_Clusterizacao_BrasilEmFoco.ipynb
"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

from data_loader import DF

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "melhor_regressor_turismo.pkl")

SEED = 42
K_FINAL = 4

# ── Regressão (notebook ML_Regressao) ─────────────────────────────────────────
FEATURES_NUM_REG = ["PIB_per_capita", "Populacao", "Densidade"]
FEATURES_CAT_REG = ["Regiao"]
FEATURES_ALL_REG = FEATURES_NUM_REG + FEATURES_CAT_REG
TARGET_REG = "Leitos_por_Mil_Hab"

# ── Clusterização (notebook ML_Clusterizacao) ─────────────────────────────────
FEATURES_CLUSTER = [
    "gdp_capita",
    "idhm",
    "leitos_1000hab",
    "hoteis_1000hab",
    "servicos_1000hab",
    "agencias_total",
    "uber",
    "estimated_pop",
]

FEATURE_LABELS = {
    "gdp_capita": "PIB per Capita",
    "idhm": "IDHM",
    "leitos_1000hab": "Leitos / mil hab.",
    "hoteis_1000hab": "Hotéis / mil hab.",
    "servicos_1000hab": "Serviços / mil hab.",
    "agencias_total": "Agências bancárias",
    "uber": "Presença Uber",
    "estimated_pop": "População estimada",
}

COLS_WINSORIZE_CLUSTER = [
    "gdp_capita",
    "leitos_1000hab",
    "hoteis_1000hab",
    "servicos_1000hab",
    "agencias_total",
    "estimated_pop",
]

COLS_EXTRA_CLUSTER = [
    "potencial_joia_escondida",
    "quadrante",
    "indice_infraestrutura",
    "indice_potencial_turistico_proxy",
    "indice_conversao_turistica_proxy",
]


def load_regression_artifact() -> dict:
    """Carrega o artefato exportado pelo notebook de regressão."""
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Arquivo de modelo não encontrado: {MODEL_PATH}. "
            "Copie melhor_regressor_turismo.pkl do notebook ML_Regressao."
        )
    return joblib.load(MODEL_PATH)


def build_regression_dataset() -> pd.DataFrame:
    """
    Dataset de regressão — mesma lógica do notebook:
      PIB_per_capita, Populacao, Densidade, Regiao, Leitos_por_Mil_Hab
      + winsorização p1–p99 no target.
    """
    df = DF.copy()
    pop = df["IBGE_RES_POP"]
    area = df["AREA"]

    out = pd.DataFrame(
        {
            "CITY": df["CITY"],
            "STATE": df["STATE"],
            "PIB_per_capita": pd.to_numeric(df["GDP_CAPITA"], errors="coerce"),
            "Populacao": pd.to_numeric(pop, errors="coerce"),
            "Densidade": pop / (area + 1),
            "Regiao": df["REGIAO"],
            "Leitos_por_Mil_Hab": (
                pd.to_numeric(df["BEDS"], errors="coerce") / (pop + 1)
            )
            * 1000,
        }
    )

    out = out.dropna(
        subset=["PIB_per_capita", "Populacao", "Leitos_por_Mil_Hab", "Regiao"]
    ).reset_index(drop=True)

    p01 = out[TARGET_REG].quantile(0.01)
    p99 = out[TARGET_REG].quantile(0.99)
    out[TARGET_REG] = out[TARGET_REG].clip(lower=p01, upper=p99)
    return out


def _winsorize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    result = df.copy()
    for col in cols:
        if col not in result.columns:
            continue
        p01 = result[col].quantile(0.01)
        p99 = result[col].quantile(0.99)
        result[col] = result[col].clip(lower=p01, upper=p99)
    return result


def build_clustering_frame() -> pd.DataFrame:
    """Monta o dataframe de clusterização com as 8 features do notebook."""
    df = DF.copy()
    pop_ref = df["IBGE_RES_POP"].replace(0, np.nan) + 1

    frame = pd.DataFrame(
        {
            "city": df["CITY"],
            "state": df["STATE"],
            "macrorregiao": df["REGIAO"],
            "gdp_capita": pd.to_numeric(df["GDP_CAPITA"], errors="coerce"),
            "idhm": pd.to_numeric(df["IDHM"], errors="coerce"),
            "leitos_1000hab": df["leitos_1000hab"],
            "hoteis_1000hab": (df["HOTELS"] / pop_ref) * 1000,
            "servicos_1000hab": (df["COMP_I"] / pop_ref) * 1000,
            "agencias_total": df["agencias_total"],
            "uber": pd.to_numeric(df["UBER"], errors="coerce").fillna(0),
            "estimated_pop": pd.to_numeric(df["ESTIMATED_POP"], errors="coerce"),
            "potencial_joia_escondida": df["potencial_joia_escondida"],
            "quadrante": df["quadrante"],
            "indice_infraestrutura": df["indice_infraestrutura"],
            "indice_potencial_turistico_proxy": df["indice_potencial_turistico_proxy"],
            "indice_conversao_turistica_proxy": df["indice_conversao_turistica_proxy"],
        }
    )

    frame = frame.dropna(subset=["gdp_capita", "idhm", "estimated_pop"]).fillna(0)
    return frame.reset_index(drop=True)


def _name_clusters(perfil_full: pd.DataFrame) -> dict[int, str]:
    """Nomeação dinâmica dos clusters — Fase 5.1 do notebook."""
    clusters_disponiveis = list(perfil_full.index)
    nomes: dict[int, str] = {}

    c_urbano = perfil_full["estimated_pop"].idxmax()
    nomes[c_urbano] = "Polos Urbanos Consolidados"
    clusters_disponiveis.remove(c_urbano)

    infra_score = perfil_full.loc[
        clusters_disponiveis, ["leitos_1000hab", "hoteis_1000hab"]
    ].sum(axis=1)
    c_conversao = infra_score.idxmax()
    nomes[c_conversao] = "Destinos com Conversão Turística Alta"
    clusters_disponiveis.remove(c_conversao)

    c_joia = perfil_full.loc[clusters_disponiveis, "potencial_joia_escondida"].idxmax()
    nomes[c_joia] = "Potencial Não Convertido / Joias Potenciais"
    clusters_disponiveis.remove(c_joia)

    for cluster_id in clusters_disponiveis:
        nomes[cluster_id] = "Municípios com Baixa Estrutura Turística"

    return nomes


def run_clustering_pipeline(k: int = K_FINAL) -> dict:
    """
    Pipeline completo de clusterização do notebook:
      winsorização → RobustScaler → K-Means → PCA 2D → interpretação.
    """
    df_ml = build_clustering_frame()
    df_proc = _winsorize(df_ml, COLS_WINSORIZE_CLUSTER)

    x = df_proc[FEATURES_CLUSTER].values
    x_scaled = RobustScaler().fit_transform(x)

    kmeans = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=20,
        max_iter=500,
    )
    labels = kmeans.fit_predict(x_scaled)

    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(x_scaled)

    df_resultado = df_proc[
        ["city", "state", "macrorregiao"] + FEATURES_CLUSTER + COLS_EXTRA_CLUSTER
    ].copy()
    df_resultado["cluster_kmeans"] = labels
    df_resultado["pca_x"] = coords[:, 0]
    df_resultado["pca_y"] = coords[:, 1]

    perfil = (
        df_resultado.groupby("cluster_kmeans")[FEATURES_CLUSTER]
        .mean()
        .round(2)
    )
    perfil["n_cidades"] = df_resultado["cluster_kmeans"].value_counts().sort_index()

    perfil_full = df_resultado.groupby("cluster_kmeans")[
        FEATURES_CLUSTER + ["potencial_joia_escondida"]
    ].mean()
    nomes_clusters = _name_clusters(perfil_full)
    df_resultado["perfil_turistico"] = df_resultado["cluster_kmeans"].map(nomes_clusters)

    joias = df_resultado[
        df_resultado["quadrante"] == "Alto IDH + Estrutura Limitada"
    ].sort_values("potencial_joia_escondida", ascending=False)

    return {
        "df_resultado": df_resultado,
        "perfil": perfil,
        "nomes_clusters": nomes_clusters,
        "joias": joias,
        "pca_explained": pca.explained_variance_ratio_,
        "k": k,
        "n_municipios": len(df_resultado),
    }
