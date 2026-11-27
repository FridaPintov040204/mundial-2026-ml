"""Aprendizaje no supervisado: perfiles de selecciones con PCA, K-Means y
agrupamiento jerárquico.

Pregunta: ¿qué "tipos" de selección existen, según cómo juegan y qué tan
fuertes son? Se usa el ciclo 2018 - 10 jun 2026 (justo antes del Mundial).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import graficas as G
from src.elo import EloSelecciones
from src.features import a_formato_largo

VARIABLES = ["pct_victorias", "pct_empates", "goles_favor", "goles_contra",
             "elo", "pct_vict_vs_fuertes", "ventaja_local"]
DESCRIPCION = {
    "pct_victorias": "% de victorias", "pct_empates": "% de empates",
    "goles_favor": "Goles a favor por partido", "goles_contra": "Goles en contra por partido",
    "elo": "Rating Elo al 10/jun/2026", "pct_vict_vs_fuertes": "% victorias vs rivales Elo > 1800",
    "ventaja_local": "% vict. de local − % vict. de visita",
}


def construir_perfiles(partidos: pd.DataFrame, df: pd.DataFrame, desde="2018-01-01",
                       min_partidos: int = 30) -> pd.DataFrame:
    hasta = pd.Timestamp(config.INICIO_MUNDIAL)
    p = partidos[(partidos["fecha"] >= desde) & (partidos["fecha"] < hasta)]
    largo = a_formato_largo(p)
    # Elo del rival ANTES del partido (para saber si era un rival fuerte)
    elo = df.set_index("id_partido")[["elo_local", "elo_visitante"]]
    largo = largo.join(elo, on="id_partido")
    largo["elo_rival"] = np.where(largo["es_local"], largo["elo_visitante"], largo["elo_local"])

    previos = partidos[partidos["fecha"] < hasta]
    rater = EloSelecciones()
    rater.recorrer(previos)

    def perfil(g: pd.DataFrame) -> pd.Series:
        no_neutral = g  # aproximación: es_local=True incluye neutrales listados como local
        fuertes = g[g["elo_rival"] > 1800]
        return pd.Series({
            "partidos": len(g),
            "pct_victorias": g["victoria"].mean(),
            "pct_empates": g["empate"].mean(),
            "goles_favor": g["gf"].mean(),
            "goles_contra": g["gc"].mean(),
            "pct_vict_vs_fuertes": fuertes["victoria"].mean() if len(fuertes) >= 5 else np.nan,
            "ventaja_local": no_neutral[no_neutral["es_local"]]["victoria"].mean()
                             - no_neutral[~no_neutral["es_local"]]["victoria"].mean(),
        })

    t = largo.groupby("equipo").apply(perfil)
    t["elo"] = pd.Series(rater.ratings)
    t = t[t["partidos"] >= min_partidos]
    # Sin suficientes partidos contra fuertes -> se imputa con 0 (casi nunca les ganan)
    t["pct_vict_vs_fuertes"] = t["pct_vict_vs_fuertes"].fillna(0)
    return t


def escalar_pca(perfiles: pd.DataFrame, n: int | None = None):
    modelo = make_pipeline(StandardScaler(), PCA(n_components=n, random_state=config.SEMILLA))
    Z = modelo.fit_transform(perfiles[VARIABLES])
    return modelo, Z


def fig_varianza_pca(perfiles: pd.DataFrame) -> pd.DataFrame:
    modelo, _ = escalar_pca(perfiles)
    pca = modelo.named_steps["pca"]
    var = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(1, len(var) + 1)
    ax.bar(x, var, color=G.AZUL, width=0.6, label="Varianza de cada componente")
    ax.plot(x, np.cumsum(var), color=G.NARANJA, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label="Varianza acumulada")
    for xi, v in zip(x, np.cumsum(var)):
        ax.text(xi, v + 0.04, f"{v:.0%}", ha="center", fontsize=9.5, color=G.TINTA_2)
    ax.set_xticks(x, [f"CP{i}" for i in x]); ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Dos componentes resumen casi todo el perfil", pad=26)
    G.subtitulo(ax, f"Las primeras 2 componentes principales explican {np.cumsum(var)[1]:.0%} de la varianza de 7 variables")
    ax.legend(loc="center right")
    G.guardar(fig, "11_pca_varianza")
    cargas = pd.DataFrame(pca.components_[:2].T, index=[DESCRIPCION[v] for v in VARIABLES], columns=["CP1", "CP2"])
    return cargas


def elegir_k(perfiles: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    _, Z = escalar_pca(perfiles)
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=config.SEMILLA).fit(Z)
        filas.append({"k": k, "inercia": km.inertia_, "silueta": silhouette_score(Z, km.labels_)})
    t = pd.DataFrame(filas).set_index("k")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(t.index, t["inercia"], marker="o", color=G.AZUL, markersize=7)
    axes[0].set_title("Método del codo", fontsize=12); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inercia")
    axes[1].plot(t.index, t["silueta"], marker="o", color=G.NARANJA, markersize=7)
    axes[1].set_title("Coeficiente de silueta", fontsize=12); axes[1].set_xlabel("k")
    for a in axes:
        a.axvline(4, color=G.GRIS, linestyle="--", linewidth=1)
    fig.suptitle("¿Cuántos grupos? k = 2 tiene mejor silueta, pero solo separa 'fuertes' de 'débiles'.\n"
                 "Elegimos k = 4: el codo se suaviza ahí y los grupos se pueden interpretar", x=0.06, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    G.guardar(fig, "12_elegir_k")
    return t


def agrupar(perfiles: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """K-Means y jerárquico (Ward) sobre los datos estandarizados.

    Los grupos se nombran según su Elo promedio, para que el nombre no dependa
    del número arbitrario que asigna K-Means.
    """
    _, Z = escalar_pca(perfiles)
    km = KMeans(n_clusters=k, n_init=20, random_state=config.SEMILLA).fit(Z)
    jer = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Z)
    t = perfiles.copy()
    t["cp1"], t["cp2"] = Z[:, 0], Z[:, 1]
    t["kmeans"], t["jerarquico"] = km.labels_, jer.labels_
    nombres = ["Élite", "Competitivas", "Intermedias", "En desarrollo"][:k]
    orden_km = t.groupby("kmeans")["elo"].mean().sort_values(ascending=False).index
    t["grupo"] = t["kmeans"].map(dict(zip(orden_km, nombres)))
    orden_j = t.groupby("jerarquico")["elo"].mean().sort_values(ascending=False).index
    t["grupo_jerarquico"] = t["jerarquico"].map(dict(zip(orden_j, nombres)))
    return t


def concordancia(t: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    ari = adjusted_rand_score(t["kmeans"], t["jerarquico"])
    orden = ["Élite", "Competitivas", "Intermedias", "En desarrollo"]
    tabla = pd.crosstab(t["grupo"], t["grupo_jerarquico"]).reindex(index=orden, columns=orden, fill_value=0)
    return ari, tabla


COLOR_GRUPO = {"Élite": G.AZUL, "Competitivas": G.NARANJA, "Intermedias": G.AQUA, "En desarrollo": G.AMARILLO}


def fig_mapa_pca(t: pd.DataFrame, cargas: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.4))
    for g, c in COLOR_GRUPO.items():
        s = t[t["grupo"] == g]
        ax.scatter(s["cp1"], s["cp2"], s=46, color=c, label=f"{g} ({len(s)})",
                   edgecolor="white", linewidth=1.2, zorder=3)
    destacar = ["Mexico", "Argentina", "Spain", "Brazil", "United States", "Japan",
                "Haiti", "New Zealand", "Uzbekistan"]
    for e in destacar:
        if e in t.index:
            x, y = t.loc[e, ["cp1", "cp2"]]
            ax.annotate(G.nombre_es(e), (x, y), xytext=(6, 5), textcoords="offset points",
                        fontsize=9.5, color=G.TINTA, fontweight="bold" if e == "Mexico" else "normal", zorder=4)
    ax.axhline(0, color=G.EJE, linewidth=0.8); ax.axvline(0, color=G.EJE, linewidth=0.8)
    ax.grid(False)
    ax.set_xlabel("CP1 → más fuerte (más Elo, más victorias, menos goles en contra)")
    ax.set_ylabel("CP2")
    ax.set_title("El mapa de las selecciones del mundo", pad=26)
    G.subtitulo(ax, "Cada punto es una selección (2018 - jun 2026). Posición = PCA; color = grupo de K-Means")
    ax.legend(loc="upper right", title=None, fontsize=9.5)
    G.guardar(fig, "13_mapa_pca_kmeans")


def fig_perfil_grupos(t: pd.DataFrame) -> pd.DataFrame:
    orden = ["Élite", "Competitivas", "Intermedias", "En desarrollo"]
    medias = t.groupby("grupo")[VARIABLES].mean().reindex(orden)
    z = (medias - t[VARIABLES].mean()) / t[VARIABLES].std()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    im = ax.imshow(z.T, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(orden)), [f"{g}\n({(t['grupo'] == g).sum()} selecciones)" for g in orden], fontsize=10)
    ax.set_yticks(range(len(VARIABLES)), [DESCRIPCION[v] for v in VARIABLES], fontsize=10)
    ax.grid(False)
    for j, g in enumerate(orden):
        for i, v in enumerate(VARIABLES):
            val = medias.loc[g, v]
            txt = f"{val:.0f}" if v == "elo" else (f"{val:.0%}" if v.startswith("pct") or v == "ventaja_local" else f"{val:.2f}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.5,
                    color="white" if abs(z.loc[g, v]) > 1.2 else G.TINTA)
    ax.set_title("¿Qué distingue a cada grupo?", pad=12)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Desviaciones respecto al promedio")
    G.guardar(fig, "14_perfil_grupos")
    return medias


def fig_dendrograma_mundial(t: pd.DataFrame, partidos: pd.DataFrame) -> list[str]:
    """Dendrograma (Ward) de las 48 selecciones del Mundial 2026."""
    wc = partidos[(partidos["torneo"] == "FIFA World Cup") & (partidos["fecha"].dt.year == 2026)]
    equipos = sorted((set(wc["local"]) | set(wc["visitante"])) & set(t.index))
    sub = t.loc[equipos]
    Z = StandardScaler().fit_transform(sub[VARIABLES])
    enlace = linkage(Z, method="ward")
    fig, ax = plt.subplots(figsize=(13, 5.4))
    dendrogram(enlace, labels=[G.nombre_es(e) for e in equipos], leaf_rotation=90, leaf_font_size=9,
               color_threshold=0.7 * enlace[:, 2].max(), above_threshold_color=G.GRIS, ax=ax)
    ax.grid(False); ax.set_ylabel("Distancia (Ward)")
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "México":
            lbl.set_fontweight("bold"); lbl.set_color(G.VERDE)
    ax.set_title("Agrupamiento jerárquico de las 48 selecciones del Mundial 2026", pad=26)
    G.subtitulo(ax, "Las que se unen abajo tienen perfiles parecidos (fuerza y estilo de juego, no solo nivel)")
    G.guardar(fig, "15_dendrograma_mundial")
    return equipos
