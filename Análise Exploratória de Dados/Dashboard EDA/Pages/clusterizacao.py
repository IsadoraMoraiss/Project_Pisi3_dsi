"""
Pages/clusterizacao.py
Aba de Clusterização — pipeline alinhado ao notebook ML_Clusterizacao_BrasilEmFoco.ipynb

Pipeline fixo:
  8 features → winsorização p1–p99 → RobustScaler → K-Means (K=4) → PCA 2D
  + nomeação interpretável dos clusters + Joias Escondidas (quadrante canônico)
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import html, dcc, Input, Output, callback, no_update
import dash_bootstrap_components as dbc

from ml_data import (
    run_clustering_pipeline,
    FEATURES_CLUSTER,
    FEATURE_LABELS,
    K_FINAL,
)
from Components.chart_card import PLOTLY_LAYOUT_DEFAULTS, STORY_COLORS

CLUSTER_COLORS = px.colors.qualitative.Set2


def _card_container(*children, extra_style=None):
    base = {
        "background": "white",
        "borderRadius": "12px",
        "padding": "24px",
        "boxShadow": "0 2px 12px rgba(0,0,0,0.07)",
        "marginBottom": "24px",
    }
    if extra_style:
        base.update(extra_style)
    return html.Div(children, style=base)


def _build_profile_table(perfil: pd.DataFrame, nomes: dict[int, str]) -> dbc.Table:
    display = perfil.reset_index().rename(columns={"cluster_kmeans": "Cluster"})
    display["Perfil"] = display["Cluster"].map(nomes)
    cols = ["Cluster", "Perfil", "n_cidades"] + FEATURES_CLUSTER
    display = display[cols]

    header = html.Thead(html.Tr([html.Th(FEATURE_LABELS.get(c, c)) for c in cols]))
    rows = []
    for _, row in display.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                cells.append(html.Td(f"{val:.2f}"))
            else:
                cells.append(html.Td(str(val)))
        rows.append(html.Tr(cells))
    return dbc.Table([header, html.Tbody(rows)], bordered=True, hover=True, striped=True, size="sm")


def _build_joias_table(joias: pd.DataFrame, limit: int = 15) -> dbc.Table:
    top = joias.head(limit)[["city", "state", "macrorregiao", "perfil_turistico", "potencial_joia_escondida"]]
    header = html.Thead(html.Tr([
        html.Th("Município"), html.Th("UF"), html.Th("Região"),
        html.Th("Cluster"), html.Th("Potencial Joia"),
    ]))
    rows = [
        html.Tr([
            html.Td(r["city"]),
            html.Td(r["state"]),
            html.Td(r["macrorregiao"]),
            html.Td(r["perfil_turistico"]),
            html.Td(f"{r['potencial_joia_escondida']:.1f}"),
        ])
        for _, r in top.iterrows()
    ]
    return dbc.Table([header, html.Tbody(rows)], bordered=True, hover=True, striped=True, size="sm")


layout = html.Div(
    className="fade-up fade-up-1",
    children=[
        html.Div(
            style={"marginBottom": "32px"},
            children=[
                html.H2(
                    [
                        html.I(className="fa-solid fa-project-diagram", style={"marginRight": "12px", "color": "#4A6CF7"}),
                        "Clusterização de Municípios",
                    ],
                    style={"fontWeight": "700", "color": STORY_COLORS["text"], "marginBottom": "6px"},
                ),
                html.P(
                    "Pipeline fixo do notebook PISI 3: 8 indicadores socioeconômicos e turísticos, "
                    f"winsorização, RobustScaler e K-Means com K={K_FINAL}. "
                    "A visualização usa PCA 2D; os índices compostos do dashboard entram apenas na interpretação.",
                    style={"color": STORY_COLORS["muted"], "fontSize": "0.95rem"},
                ),
            ],
        ),

        html.Div(
            style={"display": "flex", "gap": "24px", "flexWrap": "wrap", "marginBottom": "24px"},
            children=[
                _card_container(
                    html.Div([
                        html.I(className="fa-solid fa-sliders", style={"marginRight": "8px", "color": "#4A6CF7"}),
                        html.Span("Parâmetros do Modelo", style={"fontWeight": "bold"}),
                    ], style={"marginBottom": "16px", "fontSize": "1rem"}),

                    html.P(
                        "Features de clusterização (fixas, conforme notebook):",
                        style={"fontWeight": "600", "fontSize": "0.85rem", "marginBottom": "8px"},
                    ),
                    html.Ul(
                        [html.Li(FEATURE_LABELS[f], style={"fontSize": "0.85rem"}) for f in FEATURES_CLUSTER],
                        style={"paddingLeft": "18px", "marginBottom": "16px", "color": STORY_COLORS["text"]},
                    ),

                    html.Div([
                        html.Span("K-Means: ", style={"fontWeight": "600"}),
                        html.Span(f"K = {K_FINAL} | n_init = 20 | RobustScaler | PCA 2D"),
                    ], style={"fontSize": "0.85rem", "color": STORY_COLORS["muted"], "marginBottom": "16px"}),

                    html.Button(
                        "Executar Clusterização",
                        id="btn-cluster",
                        n_clicks=0,
                        style={
                            "width": "100%", "padding": "12px",
                            "background": "#4A6CF7", "color": "white",
                            "border": "none", "borderRadius": "8px",
                            "fontWeight": "bold", "cursor": "pointer",
                        },
                    ),
                    html.Div(id="cluster-alert", style={"marginTop": "16px"}),
                    extra_style={"flex": "0 0 320px"},
                ),

                html.Div(
                    id="cluster-results-container",
                    style={"flex": "1", "minWidth": "300px"},
                    children=[
                        _card_container(
                            html.Div(
                                "Clique em Executar para rodar o pipeline do notebook e ver os clusters.",
                                style={"textAlign": "center", "padding": "40px", "color": STORY_COLORS["muted"]},
                            )
                        )
                    ],
                ),
            ],
        ),
    ],
)


@callback(
    Output("cluster-results-container", "children"),
    Output("cluster-alert", "children"),
    Input("btn-cluster", "n_clicks"),
    prevent_initial_call=True,
)
def run_clustering(_n_clicks):
    try:
        result = run_clustering_pipeline(k=K_FINAL)
    except Exception as exc:
        return no_update, dbc.Alert(f"Erro na clusterização: {exc}", color="danger")

    df = result["df_resultado"]
    perfil = result["perfil"]
    nomes = result["nomes_clusters"]
    joias = result["joias"]
    var_exp = result["pca_explained"]

    df_plot = df.copy()
    df_plot["cluster_label"] = df_plot["cluster_kmeans"].map(
        lambda c: f"C{c} — {nomes.get(c, c)}"
    )

    fig_pca = px.scatter(
        df_plot,
        x="pca_x",
        y="pca_y",
        color="cluster_label",
        hover_data=["city", "state", "macrorregiao", "perfil_turistico"],
        title=(
            f"Clusters K-Means (K={K_FINAL}) — Visualização PCA 2D "
            f"(PC1={var_exp[0]*100:.1f}%, PC2={var_exp[1]*100:.1f}%)"
        ),
        color_discrete_sequence=CLUSTER_COLORS,
        labels={"pca_x": "PC1", "pca_y": "PC2"},
    )
    fig_pca.update_layout(**PLOTLY_LAYOUT_DEFAULTS)
    fig_pca.update_layout(height=480, margin=dict(l=20, r=20, t=60, b=20))

    joias_cluster = df_plot[df_plot["quadrante"] == "Alto IDH + Estrutura Limitada"]
    if not joias_cluster.empty:
        fig_pca.add_trace(go.Scatter(
            x=joias_cluster["pca_x"],
            y=joias_cluster["pca_y"],
            mode="markers",
            name="💎 Joias Escondidas",
            marker=dict(color="#F9A825", size=6, symbol="diamond", opacity=0.45),
            hovertemplate="<b>%{customdata[0]}</b><extra></extra>",
            customdata=joias_cluster[["city"]].values,
        ))

    alert = dbc.Alert(
        [
            html.I(className="fa-solid fa-circle-check me-2"),
            f"{result['n_municipios']:,} municípios clusterizados | "
            f"{len(joias):,} Joias Escondidas "
            f'(critério: quadrante "Alto IDH + Estrutura Limitada").',
        ],
        color="success",
    )

    results = html.Div([
        _card_container(dcc.Graph(figure=fig_pca, config={"displayModeBar": False})),
        _card_container(
            html.H5("Perfil Médio por Cluster (K-Means)", style={"marginBottom": "16px"}),
            html.Div(_build_profile_table(perfil, nomes), style={"overflowX": "auto"}),
        ),
        _card_container(
            html.H5("Top 15 Joias Escondidas por Potencial", style={"marginBottom": "16px"}),
            html.P(
                'Critério canônico do dashboard: quadrante "Alto IDH + Estrutura Limitada".',
                style={"color": STORY_COLORS["muted"], "fontSize": "0.85rem", "marginBottom": "12px"},
            ),
            html.Div(_build_joias_table(joias), style={"overflowX": "auto"}),
        ),
    ])

    return results, alert

