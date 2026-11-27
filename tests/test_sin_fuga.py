"""Prueba automática ANTI-FUGA de datos (data leakage).

Idea: si las variables de un partido usan solo el pasado, entonces deben ser
EXACTAMENTE iguales si calculamos todo con la historia completa o con la
historia cortada justo en la fecha de ese partido. Si algún valor cambia al
"borrar el futuro", el futuro se estaba filtrando.

Correr con:  python -m pytest tests/   (o)   python tests/test_sin_fuga.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import datos, features as F  # noqa: E402

COLUMNAS = F.NUMERICAS + F.PERFIL_LOCAL + F.PERFIL_VISITANTE


def _comparar(fecha_corte: str) -> None:
    completo = F.construir_dataset(datos.cargar_partidos())
    cortado = F.construir_dataset(datos.cargar_partidos(hasta=fecha_corte))
    a = completo[completo["fecha"] <= fecha_corte].set_index("id_partido")[COLUMNAS]
    b = cortado.set_index("id_partido")[COLUMNAS]
    assert len(a) == len(b) and len(a) > 0
    np.testing.assert_allclose(a.loc[b.index].to_numpy(), b.to_numpy(), equal_nan=True)


def test_resultado_propio_no_influye():
    """Segunda trampa posible: que un partido use SU PROPIO marcador.

    Cambiamos el resultado de los partidos del Mundial 2026 (los volteamos
    10-0) y verificamos que sus variables previas no se muevan ni un decimal.
    """
    partidos = datos.cargar_partidos()
    original = F.construir_dataset(partidos)
    alterados = partidos.copy()
    mundial = (alterados["torneo"] == "FIFA World Cup") & (alterados["fecha"].dt.year == 2026)
    # Solo alteramos la FINAL: es el último partido del Mundial, así que
    # nada de lo que pasó antes debería enterarse del cambio.
    final = alterados[mundial]["fecha"].max()
    sel = mundial & (alterados["fecha"] == final)
    alterados.loc[sel, ["goles_local", "goles_visitante"]] = [10, 0]
    nuevo = F.construir_dataset(alterados)
    ids = alterados.loc[sel, "id_partido"]
    a = original.set_index("id_partido").loc[ids, COLUMNAS].to_numpy()
    b = nuevo.set_index("id_partido").loc[ids, COLUMNAS].to_numpy()
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_sin_fuga_antes_del_mundial():
    _comparar("2026-06-10")


def test_sin_fuga_a_mitad_del_mundial():
    _comparar("2026-06-28")


def test_sin_fuga_historica():
    _comparar("2010-12-31")


if __name__ == "__main__":
    for t in (test_resultado_propio_no_influye, test_sin_fuga_antes_del_mundial,
              test_sin_fuga_a_mitad_del_mundial, test_sin_fuga_historica):
        t()
        print(f"OK  {t.__name__}")
