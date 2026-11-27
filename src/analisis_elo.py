"""Series de tiempo de fuerza (Elo) y poder predictivo de las variables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import graficas as G
from src.elo import EloSelecciones, historial_elo



def serie_anual(partidos: pd.DataFrame, df: pd.DataFrame, equipos: list[str]) -> pd.DataFrame:
    """Elo de cada selección al final de cada año (último valor observado)."""
    h = historial_elo(partidos, df[["id_partido", "elo_local", "elo_visitante", "elo_prob_local"]])
    h = h[h["equipo"].isin(equipos)]
    return h.groupby(["equipo", h["fecha"].dt.year])["elo"].last().unstack(0)


def fig_elo_historico(partidos: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    equipos = ["Mexico", "Argentina", "Spain", "Brazil", "United States"]
    s = serie_anual(partidos, df, equipos).loc[1950:]
    s = s.rolling(3, min_periods=1).mean()  # suavizado: media móvil de 3 años
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for eq in equipos:
        grosor = 3.2 if eq == "Mexico" else 1.8
        ax.plot(s.index, s[eq], color=G.COLOR_PAIS[eq], linewidth=grosor, label=G.nombre_es(eq))
        ax.text(s.index.max() + 1, s[eq].dropna().iloc[-1], G.nombre_es(eq), color=G.TINTA_2,
                va="center", fontsize=10, fontweight="bold" if eq == "Mexico" else "normal")
    ax.set_xlim(1950, s.index.max() + 13)
    ax.set_ylabel("Rating Elo (media móvil 3 años)")
    ax.set_title("La fuerza de las selecciones, año con año", pad=26)
    G.subtitulo(ax, "Rating Elo calculado con nuestro propio código a partir de los 47 mil partidos")
    ax.legend(loc="lower right", ncol=5, fontsize=9)
    G.guardar(fig, "07_elo_historico")
    return s


def ranking_antes_del_mundial(partidos: pd.DataFrame, n: int = 15) -> pd.Series:
    """Top de selecciones según el Elo justo antes de la inauguración."""
    previos = partidos[partidos["fecha"] < pd.Timestamp(config.INICIO_MUNDIAL)]
    elo = EloSelecciones()
    elo.recorrer(previos)
    return pd.Series(elo.ratings).sort_values(ascending=False).head(n)


def fig_ranking(partidos: pd.DataFrame) -> pd.Series:
    completo = ranking_antes_del_mundial(partidos, 300)
    pos_mx = list(completo.index).index("Mexico") + 1
    r = completo.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    colores = [G.VERDE if e == "Mexico" else G.AZUL for e in r.index]
    ax.barh([G.nombre_es(e) for e in r.index], r.values - 1500, left=1500, color=colores, height=0.65)
    for i, v in enumerate(r.values):
        ax.text(v + 5, i, f"{v:.0f}", va="center", fontsize=9.5, color=G.TINTA_2)
    ax.set_xlim(1500, r.max() + 60)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_title("Las favoritas según el Elo, el 10 de junio de 2026", pad=26)
    G.subtitulo(ax, f"Top 15 por rating Elo un día antes de la inauguración. México: lugar {pos_mx} ({completo['Mexico']:.0f})")
    G.guardar(fig, "08_ranking_elo_pre_mundial")
    return completo


def fig_poder_elo(df: pd.DataFrame) -> pd.DataFrame:
    """¿El Elo sirve? Frecuencia real de cada resultado según la diferencia de Elo."""
    d = df[df["fecha"] >= pd.Timestamp(config.INICIO_MODELADO)].copy()
    ventaja = np.where(d["neutral"], 0, config.ELO_LOCALIA)
    d["dif_ajustada"] = d["dif_elo"] + ventaja
    bins = np.arange(-600, 601, 100)
    d["rango"] = pd.cut(d["dif_ajustada"].clip(-599, 599), bins)
    t = d.groupby("rango", observed=True)["resultado"].value_counts(normalize=True).unstack()[["L", "E", "V"]]
    centros = [i.mid for i in t.index]
    fig, ax = plt.subplots()
    for r in ["L", "E", "V"]:
        ax.plot(centros, t[r], marker="o", markersize=7, color=G.COLOR_RESULTADO[r],
                label=G.NOMBRE_RESULTADO[r], markeredgecolor="white", markeredgewidth=1.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Diferencia de Elo (local − visitante, incluye ventaja de localía)")
    ax.set_ylabel("Frecuencia real")
    ax.set_title("Entre más Elo de ventaja, más probable ganar", pad=26)
    G.subtitulo(ax, "Partidos 1994-2026. El empate nunca pasa de ~30%: es el resultado más difícil de predecir")
    ax.legend(loc="center left")
    G.guardar(fig, "09_poder_predictivo_elo")
    return t


def fig_correlaciones(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    d = df[df["fecha"] >= pd.Timestamp(config.INICIO_MODELADO)][columnas].dropna()
    c = d.corr()
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(c)), c.columns, fontsize=9)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            if abs(c.iloc[i, j]) >= 0.5 and i != j:
                ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(c.iloc[i, j]) > 0.75 else G.TINTA)
    fig.colorbar(im, ax=ax, shrink=0.75)
    ax.set_title("Correlación entre variables", pad=12)
    G.guardar(fig, "10_correlaciones")
    return c
