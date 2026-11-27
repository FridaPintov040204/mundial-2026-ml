"""Fase 2 de CRISP-DM: análisis exploratorio. Cada función hace UNA gráfica,
la guarda en reports/figures y regresa los números clave que la sustentan."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import graficas as G


def calidad(partidos: pd.DataFrame) -> pd.DataFrame:
    """Tabla de calidad de datos: completitud, unicidad, validez."""
    claves = ["fecha", "local", "visitante"]
    return pd.DataFrame({
        "filas": [len(partidos)],
        "valores_faltantes": [int(partidos.isna().sum().sum())],
        "duplicados_fecha_equipos": [int(partidos.duplicated(claves).sum())],
        "goles_negativos": [int((partidos[["goles_local", "goles_visitante"]] < 0).sum().sum())],
        "local_igual_visitante": [int((partidos["local"] == partidos["visitante"]).sum())],
        "selecciones": [pd.concat([partidos["local"], partidos["visitante"]]).nunique()],
        "desde": [partidos["fecha"].min().date()], "hasta": [partidos["fecha"].max().date()],
    }).T.rename(columns={0: "valor"})


def fig_resultados(partidos: pd.DataFrame) -> pd.DataFrame:
    """Proporción L/E/V en cancha propia vs neutral: la ventaja de jugar en casa."""
    tabla = (partidos.assign(cancha=np.where(partidos["neutral"], "Cancha neutral", "Con local"))
             .groupby("cancha")["resultado"].value_counts(normalize=True).unstack()[["L", "E", "V"]])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    izquierda = np.zeros(len(tabla))
    for r in ["L", "E", "V"]:
        ax.barh(tabla.index, tabla[r], left=izquierda, color=G.COLOR_RESULTADO[r],
                label=G.NOMBRE_RESULTADO[r], height=0.55, edgecolor="white", linewidth=2)
        for i, v in enumerate(tabla[r]):
            ax.text(izquierda[i] + v / 2, i, f"{v:.0%}", ha="center", va="center",
                    color="white", fontsize=11, fontweight="bold")
        izquierda += tabla[r].to_numpy()
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.set_title("La localía pesa: el local gana la mitad de los partidos", pad=26)
    G.subtitulo(ax, "Proporción de resultados, todos los partidos internacionales (1872-2026)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    G.guardar(fig, "01_resultados_localia")
    return tabla


def fig_goles_tiempo(partidos: pd.DataFrame) -> pd.Series:
    """Serie de tiempo: goles por partido por año + media móvil de 10 años."""
    p = partidos[partidos["fecha"].dt.year >= 1900]
    anual = p.groupby(p["fecha"].dt.year).apply(lambda d: (d["goles_local"] + d["goles_visitante"]).mean())
    movil = anual.rolling(10, center=True, min_periods=5).mean()
    fig, ax = plt.subplots()
    ax.plot(anual.index, anual.values, color=G.SECUENCIAL[1], linewidth=1, label="Promedio anual")
    ax.plot(movil.index, movil.values, color=G.AZUL, linewidth=2.5, label="Media móvil 10 años")
    ax.set_ylabel("Goles por partido"); ax.set_ylim(0, None)
    ax.set_title("El fútbol internacional se volvió más cerrado", pad=26)
    G.subtitulo(ax, f"De ~{movil.loc[1930:1950].max():.1f} goles por partido en los años 40 a ~{movil.dropna().iloc[-1]:.1f} hoy")
    ax.legend(loc="upper right")
    G.guardar(fig, "02_goles_por_partido")
    return movil


def fig_localia_tiempo(partidos: pd.DataFrame) -> pd.Series:
    """Serie de tiempo: % de victorias locales (solo partidos NO neutrales)."""
    p = partidos[(~partidos["neutral"]) & (partidos["fecha"].dt.year >= 1920)]
    tasas = p.groupby(p["fecha"].dt.year)["resultado"].value_counts(normalize=True).unstack()
    movil = tasas.rolling(10, center=True, min_periods=5).mean()
    fig, ax = plt.subplots()
    for r in ["L", "E", "V"]:
        ax.plot(movil.index, movil[r], color=G.COLOR_RESULTADO[r], linewidth=2.5, label=G.NOMBRE_RESULTADO[r])
        ax.text(movil.index.max() + 1, movil[r].dropna().iloc[-1], G.NOMBRE_RESULTADO[r],
                color=G.TINTA_2, va="center", fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 0.65); ax.set_xlim(None, movil.index.max() + 14)
    ax.set_ylabel("Porcentaje de partidos")
    ax.set_title("La ventaja de jugar en casa es muy estable desde hace 100 años", pad=26)
    G.subtitulo(ax, "Resultados en partidos con local (sin canchas neutrales), media móvil de 10 años")
    ax.legend(loc="upper left", ncol=3)
    G.guardar(fig, "03_localia_en_el_tiempo")
    return movil


def fig_volumen(partidos: pd.DataFrame) -> pd.Series:
    """Partidos por año: cuánta información hay en cada época."""
    anual = partidos.groupby(partidos["fecha"].dt.year).size()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(anual.index, anual.values, color=G.AZUL, width=0.8)
    ax.axvspan(1994, 2023.5, color=G.AZUL, alpha=0.07)
    ax.text(2008, anual.max() * 1.02, "Periodo de modelado", ha="center", color=G.TINTA_2, fontsize=10)
    ax.set_ylabel("Partidos")
    ax.set_title("Cada vez hay más partidos internacionales", pad=26)
    G.subtitulo(ax, "Número de partidos por año. Las caídas coinciden con guerras mundiales y la pandemia (2020)")
    G.guardar(fig, "04_partidos_por_anio")
    return anual


def fig_dif_goles(partidos: pd.DataFrame) -> pd.Series:
    d = partidos["dif_goles"].clip(-6, 6)
    conteo = d.value_counts(normalize=True).sort_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    colores = [G.COLOR_RESULTADO["V"] if x < 0 else G.COLOR_RESULTADO["E"] if x == 0 else G.COLOR_RESULTADO["L"]
               for x in conteo.index]
    ax.bar(conteo.index, conteo.values, color=colores, width=0.8)
    ax.set_xticks(conteo.index, [("≤-6" if x == -6 else "≥6" if x == 6 else f"{x:+d}" if x else "0") for x in conteo.index])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Goles del local menos goles del visitante")
    ax.set_title("La mayoría de los partidos se decide por uno o dos goles", pad=26)
    G.subtitulo(ax, f"Empates: {conteo.loc[0]:.0%} · ganar por 1 gol (cualquier lado): {conteo.loc[[-1, 1]].sum():.0%}")
    G.guardar(fig, "05_diferencia_goles")
    return conteo


def mexico_por_mundial(partidos: pd.DataFrame) -> pd.DataFrame:
    """Partidos jugados por México en cada Mundial (el famoso 'quinto partido')."""
    m = partidos[(partidos["torneo"] == "FIFA World Cup") &
                 ((partidos["local"] == "Mexico") | (partidos["visitante"] == "Mexico"))]
    return (m.groupby(m["fecha"].dt.year).size().rename("partidos").to_frame())


def fig_quinto_partido(partidos: pd.DataFrame) -> pd.DataFrame:
    t = mexico_por_mundial(partidos)
    fig, ax = plt.subplots(figsize=(9, 4))
    colores = [G.VERDE if v >= 5 else G.SECUENCIAL[2] for v in t["partidos"]]
    ax.bar(t.index.astype(str), t["partidos"], color=colores, width=0.7)
    ax.axhline(5, color=G.TINTA_2, linewidth=1, linestyle="--")
    ax.text(len(t) - 0.5, 5.1, "quinto partido", color=G.TINTA_2, ha="right", fontsize=10)
    ax.set_ylabel("Partidos jugados"); ax.set_ylim(0, 6)
    ax.set_title("México y el 'quinto partido'", pad=26)
    G.subtitulo(ax, "Partidos que jugó México en cada Mundial. Solo ha llegado al quinto dos veces, ambas como sede: 1986 y 2026")
    ax.tick_params(axis="x", labelsize=9, rotation=45)
    G.guardar(fig, "06_mexico_quinto_partido")
    return t
