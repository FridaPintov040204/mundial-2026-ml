"""Fase 3 de CRISP-DM: construcción de variables previas al partido.

Paradigma funcional: cada paso es una función pura (recibe un DataFrame y
devuelve uno nuevo, sin modificar el original) y el flujo completo se arma
encadenando funciones con `.pipe()`.

REGLA DE ORO: toda variable de un partido se calcula SOLO con partidos
anteriores. Por eso se usa `shift(1)` antes de cada ventana móvil: el partido
actual nunca entra en su propio promedio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src.elo import EloSelecciones

VENTANA_PERFIL = 20  # ventana más larga, para el "estilo" de la selección (clustering)

# Columnas que usa el modelo
NUMERICAS = [
    "elo_local", "elo_visitante", "dif_elo", "elo_prob_local",
    "forma_local", "forma_visitante",
    "gf_local", "gc_local", "gf_visitante", "gc_visitante",
    "exp_local", "exp_visitante",
]
CATEGORICAS = ["tipo_torneo", "neutral"]
PERFIL = ["victorias_20", "empates_20", "gf_20", "gc_20", "elo"]
PERFIL_LOCAL = [f"{c}_local" for c in PERFIL]
PERFIL_VISITANTE = [f"{c}_visitante" for c in PERFIL]
OBJETIVO = "resultado"


def a_formato_largo(partidos: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (partido, equipo): goles a favor, en contra y puntos."""
    def lado(es_local: bool) -> pd.DataFrame:
        eq, gf, gc = (("local", "goles_local", "goles_visitante") if es_local
                      else ("visitante", "goles_visitante", "goles_local"))
        return pd.DataFrame({
            "id_partido": partidos["id_partido"], "fecha": partidos["fecha"],
            "equipo": partidos[eq], "gf": partidos[gf], "gc": partidos[gc],
            "es_local": es_local,
        })

    largo = pd.concat([lado(True), lado(False)], ignore_index=True)
    largo["victoria"] = (largo["gf"] > largo["gc"]).astype(float)
    largo["empate"] = (largo["gf"] == largo["gc"]).astype(float)
    largo["puntos"] = 3 * largo["victoria"] + largo["empate"]
    return largo.sort_values(["fecha", "id_partido"], kind="stable").reset_index(drop=True)


def ventanas_previas(largo: pd.DataFrame) -> pd.DataFrame:
    """Promedios móviles de los partidos ANTERIORES de cada equipo."""
    g = largo.groupby("equipo", sort=False)

    def previo(col: str, n: int) -> pd.Series:
        # shift(1): el partido actual queda fuera de su propio promedio
        return g[col].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())

    return largo.assign(
        forma=previo("puntos", config.VENTANA_FORMA),
        gf_10=previo("gf", config.VENTANA_FORMA),
        gc_10=previo("gc", config.VENTANA_FORMA),
        victorias_20=previo("victoria", VENTANA_PERFIL),
        empates_20=previo("empate", VENTANA_PERFIL),
        gf_20=previo("gf", VENTANA_PERFIL),
        gc_20=previo("gc", VENTANA_PERFIL),
        partidos_previos=g.cumcount(),
    )


def unir_a_partidos(partidos: pd.DataFrame, largo: pd.DataFrame) -> pd.DataFrame:
    """Regresa las ventanas al formato de un renglón por partido."""
    cols = ["forma", "gf_10", "gc_10", "victorias_20", "empates_20", "gf_20", "gc_20", "partidos_previos"]

    def lado(es_local: bool, sufijo: str) -> pd.DataFrame:
        sub = largo[largo["es_local"] == es_local][["id_partido"] + cols]
        return sub.rename(columns={c: f"{c}_{sufijo}" for c in cols})

    return (partidos
            .merge(lado(True, "local"), on="id_partido")
            .merge(lado(False, "visitante"), on="id_partido")
            .rename(columns={"gf_10_local": "gf_local", "gc_10_local": "gc_local",
                             "gf_10_visitante": "gf_visitante", "gc_10_visitante": "gc_visitante"}))


def agregar_elo(partidos: pd.DataFrame) -> pd.DataFrame:
    elo = EloSelecciones().recorrer(partidos)
    return partidos.merge(elo, on="id_partido")


def variables_derivadas(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        dif_elo=df["elo_local"] - df["elo_visitante"],
        exp_local=np.log1p(df["partidos_previos_local"]),
        exp_visitante=np.log1p(df["partidos_previos_visitante"]),
    )


def construir_dataset(partidos: pd.DataFrame) -> pd.DataFrame:
    """Pipeline funcional completo: partidos crudos -> tabla lista para modelar."""
    largo = partidos.pipe(a_formato_largo).pipe(ventanas_previas)
    return (partidos
            .pipe(agregar_elo)
            .pipe(unir_a_partidos, largo)
            .pipe(variables_derivadas)
            .sort_values(["fecha", "id_partido"], kind="stable")
            .reset_index(drop=True))


def filtrar_modelado(df: pd.DataFrame) -> pd.DataFrame:
    """Partidos usables para modelar: era moderna y ambos equipos con historial."""
    m = (df["fecha"] >= pd.Timestamp(config.INICIO_MODELADO)) & \
        (df["partidos_previos_local"] >= config.MIN_PARTIDOS_PREVIOS) & \
        (df["partidos_previos_visitante"] >= config.MIN_PARTIDOS_PREVIOS)
    return df[m].reset_index(drop=True)


def dividir(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """División TEMPORAL: entrenamiento | prueba 2024-2026 | Mundial 2026."""
    f = df["fecha"]
    mundial = (f >= pd.Timestamp(config.INICIO_MUNDIAL)) & (f <= pd.Timestamp(config.FIN_MUNDIAL)) & \
              (df["torneo"] == "FIFA World Cup")
    return {
        "entrenamiento": df[f <= pd.Timestamp(config.FIN_ENTRENAMIENTO)].reset_index(drop=True),
        "prueba": df[(f > pd.Timestamp(config.FIN_ENTRENAMIENTO)) &
                     (f < pd.Timestamp(config.INICIO_MUNDIAL))].reset_index(drop=True),
        "mundial": df[mundial].reset_index(drop=True),
    }
