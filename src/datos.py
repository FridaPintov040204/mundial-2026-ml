"""Fase 2-3 de CRISP-DM: obtención y limpieza de los datos.

- `descargar()` baja los CSV del repositorio público si no existen localmente.
- `cargar_partidos()` devuelve la tabla de partidos limpia y ordenada.
"""
from __future__ import annotations

import urllib.request

import pandas as pd

import config


def descargar(forzar: bool = False) -> None:
    """Descarga los archivos crudos. No vuelve a bajarlos si ya existen."""
    config.DATOS_CRUDOS.mkdir(parents=True, exist_ok=True)
    for nombre in config.ARCHIVOS:
        destino = config.DATOS_CRUDOS / nombre
        if destino.exists() and not forzar:
            continue
        print(f"Descargando {nombre} ...")
        urllib.request.urlretrieve(config.URL_BASE + nombre, destino)


def _tipo_torneo(nombre: str) -> str:
    """Agrupa los ~190 torneos distintos en 5 categorías con sentido futbolístico."""
    if nombre == "FIFA World Cup":
        return "mundial"
    if nombre == "Friendly":
        return "amistoso"
    if "qualification" in nombre:
        return "eliminatoria"
    continentales = {
        "UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup",
        "Gold Cup", "CONCACAF Championship", "Oceania Nations Cup",
        "UEFA Nations League", "CONCACAF Nations League", "Confederations Cup",
    }
    if nombre in continentales:
        return "continental"
    return "otro_torneo"


def cargar_partidos(hasta: str | None = None) -> pd.DataFrame:
    """Carga y limpia `results.csv`.

    Decisiones de limpieza (todas justificadas en el notebook 01):
    1. Se unifican nombres históricos (p. ej. "Zaire" -> "DR Congo").
    2. Solo se conservan selecciones FIFA: equipos que han jugado al menos una
       eliminatoria mundialista. Así salen equipos no oficiales (CONIFA,
       Island Games), que no son comparables con las selecciones.
    3. Se crea la variable objetivo `resultado` (L = gana local, E = empate,
       V = gana visitante) y la diferencia de goles.
    4. `hasta` permite cortar la historia en una fecha; se usa en la prueba
       automática anti-fuga de datos.
    """
    partidos = pd.read_csv(config.DATOS_CRUDOS / "results.csv", parse_dates=["date"])
    nombres = pd.read_csv(config.DATOS_CRUDOS / "former_names.csv")

    # 1) Nombres históricos -> nombre actual
    mapa = dict(zip(nombres["former"], nombres["current"]))
    for col in ["home_team", "away_team"]:
        partidos[col] = partidos[col].replace(mapa)

    # 2) Solo selecciones FIFA
    elim = partidos[partidos["tournament"] == "FIFA World Cup qualification"]
    fifa = set(elim["home_team"]) | set(elim["away_team"])
    partidos = partidos[partidos["home_team"].isin(fifa) & partidos["away_team"].isin(fifa)]

    if hasta is not None:
        partidos = partidos[partidos["date"] <= pd.Timestamp(hasta)]

    partidos = partidos.rename(columns={
        "date": "fecha", "home_team": "local", "away_team": "visitante",
        "home_score": "goles_local", "away_score": "goles_visitante",
        "tournament": "torneo", "city": "ciudad", "country": "pais", "neutral": "neutral",
    })
    partidos["tipo_torneo"] = partidos["torneo"].map(_tipo_torneo)
    partidos["dif_goles"] = partidos["goles_local"] - partidos["goles_visitante"]
    partidos["resultado"] = pd.cut(
        partidos["dif_goles"], bins=[-99, -0.5, 0.5, 99], labels=["V", "E", "L"]
    ).astype(str)

    # Orden cronológico estable: indispensable para que todo cálculo
    # "hacia atrás" (Elo, rachas) use solo el pasado.
    partidos = partidos.sort_values(["fecha"], kind="stable").reset_index(drop=True)
    partidos["id_partido"] = range(len(partidos))
    return partidos


def cargar_penales() -> pd.DataFrame:
    """Tandas de penales (sirven para contextualizar empates en eliminación directa)."""
    return pd.read_csv(config.DATOS_CRUDOS / "shootouts.csv", parse_dates=["date"])


def cargar_goleadores() -> pd.DataFrame:
    return pd.read_csv(config.DATOS_CRUDOS / "goalscorers.csv", parse_dates=["date"])
