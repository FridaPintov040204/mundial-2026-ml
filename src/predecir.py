"""Despliegue (Fase 6 de CRISP-DM): pronosticar cualquier partido futuro.

Uso desde la terminal:
    python -m src.predecir Mexico Argentina
    python -m src.predecir Mexico "United States" --local --torneo amistoso

Cómo funciona: agrega el partido hipotético al final de la historia y corre
EXACTAMENTE el mismo pipeline de variables. Como ya probamos que el marcador
de un partido no afecta sus propias variables (tests/test_sin_fuga.py), el
marcador ficticio 0-0 no influye en el pronóstico.
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

import config
from src import datos, features as F
from src.graficas import nombre_es

RUTA_MODELO = config.RAIZ / "models" / "modelo_final.joblib"


def pronosticar(local: str, visitante: str, neutral: bool = True, tipo_torneo: str = "mundial",
                modelo=None) -> dict:
    modelo = modelo or joblib.load(RUTA_MODELO)
    partidos = datos.cargar_partidos()
    equipos = set(partidos["local"]) | set(partidos["visitante"])
    for e in (local, visitante):
        if e not in equipos:
            raise ValueError(f"'{e}' no está en los datos. Usa el nombre en inglés, p. ej. 'Mexico', 'United States'.")
    hipotetico = pd.DataFrame([{
        "fecha": partidos["fecha"].max() + pd.Timedelta(days=1), "local": local, "visitante": visitante,
        "goles_local": 0, "goles_visitante": 0, "torneo": "Hipotético", "ciudad": "", "pais": "",
        "neutral": neutral, "tipo_torneo": tipo_torneo, "dif_goles": 0, "resultado": "E",
        "id_partido": partidos["id_partido"].max() + 1,
    }])
    df = F.construir_dataset(pd.concat([partidos, hipotetico], ignore_index=True))
    fila = df[df["id_partido"] == hipotetico["id_partido"].iloc[0]]
    salida = {"prediccion": modelo.predict(fila)[0],
              "elo_local": float(fila["elo_local"].iloc[0]), "elo_visitante": float(fila["elo_visitante"].iloc[0])}
    if hasattr(modelo, "predict_proba"):
        salida["probabilidades"] = dict(zip(modelo.classes_, modelo.predict_proba(fila)[0].round(3)))
    return salida


def main() -> None:
    ap = argparse.ArgumentParser(description="Pronóstico de un partido internacional")
    ap.add_argument("local"); ap.add_argument("visitante")
    ap.add_argument("--local", dest="con_local", action="store_true",
                    help="el primer equipo juega en casa (por defecto: cancha neutral)")
    ap.add_argument("--torneo", default="mundial",
                    choices=["mundial", "continental", "eliminatoria", "otro_torneo", "amistoso"])
    a = ap.parse_args()
    r = pronosticar(a.local, a.visitante, neutral=not a.con_local, tipo_torneo=a.torneo)
    print(f"\n{nombre_es(a.local)} (Elo {r['elo_local']:.0f})  vs  {nombre_es(a.visitante)} (Elo {r['elo_visitante']:.0f})")
    texto = {"L": f"Gana {nombre_es(a.local)}", "E": "Empate", "V": f"Gana {nombre_es(a.visitante)}"}
    print(f"Predicción: {texto[r['prediccion']]}")
    for clase in ["L", "E", "V"]:
        p = r.get("probabilidades", {}).get(clase)
        if p is not None:
            print(f"  {texto[clase]:<24} {p:6.1%}  {'█' * int(p * 40)}")


if __name__ == "__main__":
    main()
