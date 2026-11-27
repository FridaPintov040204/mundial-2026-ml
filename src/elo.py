"""Rating Elo para selecciones (paradigma orientado a objetos + imperativo).

El Elo es un número que resume la fuerza de un equipo: sube cuando gana y baja
cuando pierde, más o menos según lo sorpresivo del resultado. Se basa en la
fórmula del World Football Elo Ratings (eloratings.net):

    E_local = 1 / (10^(-(R_local - R_visitante + localía) / 400) + 1)
    R_nuevo = R + K * G * (resultado - E)

- K depende de la importancia del torneo (un Mundial pesa más que un amistoso).
- G crece con la diferencia de goles (golear mueve más el rating que ganar 1-0).

Por qué es imperativo: el Elo es *estado que cambia en el tiempo*. La forma más
clara de calcularlo es recorrer los partidos en orden y actualizar un
diccionario. Por qué es una clase: encapsula ese estado (los ratings) junto con
las reglas para actualizarlo.

CLAVE ANTI-FUGA: para cada partido se guarda el Elo ANTES de jugarlo y solo
después se actualiza. Así ninguna variable conoce el resultado que predice.
"""
from __future__ import annotations

import pandas as pd

import config

K_POR_TORNEO = {
    "mundial": 60,
    "continental": 50,
    "eliminatoria": 40,
    "otro_torneo": 30,
    "amistoso": 20,
}


class EloSelecciones:
    def __init__(self, inicial: float = config.ELO_INICIAL, localia: float = config.ELO_LOCALIA):
        self.inicial = inicial
        self.localia = localia
        self.ratings: dict[str, float] = {}

    def rating(self, equipo: str) -> float:
        return self.ratings.get(equipo, self.inicial)

    def esperado(self, r_local: float, r_visit: float, neutral: bool) -> float:
        """Probabilidad 'esperada' de que gane el local según el Elo."""
        ventaja = 0 if neutral else self.localia
        return 1 / (10 ** (-(r_local - r_visit + ventaja) / 400) + 1)

    @staticmethod
    def _multiplicador_goles(dif: int) -> float:
        dif = abs(dif)
        if dif <= 1:
            return 1.0
        if dif == 2:
            return 1.5
        return (11 + dif) / 8

    def actualizar(self, local: str, visit: str, gl: int, gv: int, neutral: bool, tipo: str) -> None:
        r_l, r_v = self.rating(local), self.rating(visit)
        e_l = self.esperado(r_l, r_v, neutral)
        real = 1.0 if gl > gv else (0.5 if gl == gv else 0.0)
        cambio = K_POR_TORNEO[tipo] * self._multiplicador_goles(gl - gv) * (real - e_l)
        self.ratings[local] = r_l + cambio
        self.ratings[visit] = r_v - cambio

    def recorrer(self, partidos: pd.DataFrame) -> pd.DataFrame:
        """Recorre los partidos en orden cronológico.

        Devuelve, por partido, el Elo de cada equipo ANTES del partido y la
        probabilidad esperada del local. Después actualiza los ratings.
        """
        filas = []
        for p in partidos.itertuples(index=False):
            r_l, r_v = self.rating(p.local), self.rating(p.visitante)
            filas.append((p.id_partido, r_l, r_v, self.esperado(r_l, r_v, p.neutral)))
            self.actualizar(p.local, p.visitante, p.goles_local, p.goles_visitante,
                            p.neutral, p.tipo_torneo)
        return pd.DataFrame(filas, columns=["id_partido", "elo_local", "elo_visitante", "elo_prob_local"])


def historial_elo(partidos: pd.DataFrame, elo_previo: pd.DataFrame) -> pd.DataFrame:
    """Serie de tiempo del Elo de cada selección (formato largo: equipo, fecha, elo).

    Se usa el Elo *previo* a cada partido; sirve para graficar la evolución.
    """
    t = partidos[["id_partido", "fecha", "local", "visitante"]].merge(elo_previo, on="id_partido")
    a = t[["fecha", "local", "elo_local"]].set_axis(["fecha", "equipo", "elo"], axis=1)
    b = t[["fecha", "visitante", "elo_visitante"]].set_axis(["fecha", "equipo", "elo"], axis=1)
    return pd.concat([a, b]).sort_values("fecha", kind="stable").reset_index(drop=True)
