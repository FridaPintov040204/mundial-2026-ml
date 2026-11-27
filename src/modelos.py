"""Fase 4 de CRISP-DM: modelado con Pipelines + GridSearchCV + validación
cruzada temporal (TimeSeriesSplit).

Cada modelo es UN solo objeto Pipeline:

    estilo (K-Means propio) -> preprocesamiento -> modelo

así el escalamiento, la codificación y el agrupamiento se aprenden solo con
los datos de entrenamiento de cada pliegue. Nada se calcula "por fuera".
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from src.features import CATEGORICAS, NUMERICAS, OBJETIVO
from src.transformadores import EstiloSeleccion, RegresionDiferenciaGoles, diferencia_a_resultado


def preprocesamiento() -> ColumnTransformer:
    return ColumnTransformer([
        ("numericas", StandardScaler(), NUMERICAS),
        ("estilo", "passthrough", make_column_selector(pattern="^estilo_")),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])


def pipeline(modelo) -> Pipeline:
    return Pipeline([("estilo", EstiloSeleccion()), ("prep", preprocesamiento()), ("modelo", modelo)])


# Espacios de búsqueda. "estilo__usar" deja que la validación cruzada decida
# si los grupos de K-Means aportan información o no.
MODELOS = {
    "Perceptrón": (
        Perceptron(random_state=config.SEMILLA, max_iter=2000, tol=1e-4),
        {"modelo__penalty": [None, "l2"], "modelo__alpha": [1e-4, 1e-3, 1e-2],
         "estilo__usar": [False, True]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {"modelo__n_neighbors": [10, 50, 100, 150, 250, 400], "modelo__weights": ["uniform", "distance"],
         "estilo__usar": [False, True]},
    ),
    "Árbol de decisión": (
        DecisionTreeClassifier(random_state=config.SEMILLA),
        {"modelo__max_depth": [2, 3, 4, 5, 7, 10, 15], "modelo__min_samples_leaf": [25, 100, 300],
         "modelo__criterion": ["gini", "entropy"], "estilo__usar": [False, True]},
    ),
    "Regresión lineal": (
        RegresionDiferenciaGoles(),
        {"modelo__banda": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5], "estilo__usar": [False, True]},
    ),
}


def _exactitud_dif(est, X, y):
    return accuracy_score(diferencia_a_resultado(y), est.predict(X))


def _f1_dif(est, X, y):
    return f1_score(diferencia_a_resultado(y), est.predict(X), average="macro")


def entrenar_todos(entrenamiento: pd.DataFrame, verbose: bool = True) -> dict[str, GridSearchCV]:
    """Búsqueda en malla con validación cruzada temporal para cada modelo.

    TimeSeriesSplit: en cada pliegue se entrena con el pasado y se valida con
    el bloque de tiempo inmediatamente posterior. Nunca se valida con
    partidos anteriores a los de entrenamiento.
    """
    cv = TimeSeriesSplit(n_splits=config.N_PLIEGUES)
    X = entrenamiento
    resultados = {}
    for nombre, (modelo, malla) in MODELOS.items():
        t0 = time.time()
        es_regresion = isinstance(modelo, RegresionDiferenciaGoles)
        y = entrenamiento["dif_goles"] if es_regresion else entrenamiento[OBJETIVO]
        puntuacion = ({"exactitud": _exactitud_dif, "f1_macro": _f1_dif} if es_regresion
                      else {"exactitud": "accuracy", "f1_macro": "f1_macro"})
        gs = GridSearchCV(pipeline(modelo), malla, cv=cv, scoring=puntuacion, refit="exactitud", n_jobs=-1)
        gs.fit(X, y)
        resultados[nombre] = gs
        if verbose:
            print(f"{nombre:<18} exactitud CV = {gs.best_score_:.3f}  "
                  f"({len(gs.cv_results_['params'])} combinaciones, {time.time() - t0:.0f}s)  {gs.best_params_}")
    return resultados


def tabla_cv(resultados: dict[str, GridSearchCV]) -> pd.DataFrame:
    filas = []
    for nombre, gs in resultados.items():
        i = gs.best_index_
        r = gs.cv_results_
        filas.append({
            "modelo": nombre,
            "exactitud_cv": r["mean_test_exactitud"][i], "desv_cv": r["std_test_exactitud"][i],
            "f1_macro_cv": r["mean_test_f1_macro"][i],
            "usa_estilo": gs.best_params_.get("estilo__usar"),
            "mejores_parametros": {k.replace("modelo__", ""): v for k, v in gs.best_params_.items()
                                   if k != "estilo__usar"},
        })
    return pd.DataFrame(filas).set_index("modelo").sort_values("exactitud_cv", ascending=False)


def efecto_estilo(resultados: dict[str, GridSearchCV]) -> pd.DataFrame:
    """Mejor exactitud CV con y sin los grupos de K-Means, por modelo."""
    filas = []
    for nombre, gs in resultados.items():
        r = pd.DataFrame(gs.cv_results_)
        usar = r["params"].apply(lambda p: p["estilo__usar"])
        filas.append({"modelo": nombre,
                      "sin_estilo": r.loc[~usar, "mean_test_exactitud"].max(),
                      "con_estilo": r.loc[usar, "mean_test_exactitud"].max()})
    t = pd.DataFrame(filas).set_index("modelo")
    t["diferencia"] = t["con_estilo"] - t["sin_estilo"]
    return t


def curva_hiperparametro(gs: GridSearchCV, parametro: str, fijos: dict | None = None) -> pd.DataFrame:
    r = pd.DataFrame(gs.cv_results_)
    params = pd.json_normalize(r["params"])
    m = np.ones(len(r), dtype=bool)
    for k, v in (fijos or {}).items():
        m &= (params[k] == v).to_numpy()
    out = pd.DataFrame({parametro: params.loc[m, parametro].to_numpy(),
                        "exactitud": r.loc[m, "mean_test_exactitud"].to_numpy(),
                        "desv": r.loc[m, "std_test_exactitud"].to_numpy()})
    return out.groupby(parametro, dropna=False).max().reset_index()
