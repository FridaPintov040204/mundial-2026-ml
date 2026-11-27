"""Piezas propias compatibles con scikit-learn (paradigma orientado a objetos).

Heredar de BaseEstimator / TransformerMixin / ClassifierMixin permite que estas
clases vivan DENTRO de un Pipeline y que GridSearchCV ajuste sus parámetros
igual que los de cualquier modelo de la librería.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features import PERFIL_LOCAL, PERFIL_VISITANTE


class EstiloSeleccion(BaseEstimator, TransformerMixin):
    """Agrega el "estilo" (grupo de K-Means) de cada selección como variable.

    fit: toma los perfiles móviles (últimos 20 partidos) de locales y
         visitantes del conjunto de ENTRENAMIENTO, los estandariza, los
         reduce con PCA y agrupa con K-Means.
    transform: asigna a cada equipo su grupo y lo agrega como columnas 0/1.

    Como vive dentro del Pipeline, en cada pliegue de la validación cruzada
    el agrupamiento se aprende SOLO con los datos de entrenamiento de ese
    pliegue: cero fuga de información.

    usar=False desactiva la pieza; así GridSearchCV decide si los grupos
    realmente ayudan a predecir.
    """

    def __init__(self, k: int = 4, componentes: int = 2, usar: bool = True):
        self.k = k
        self.componentes = componentes
        self.usar = usar

    def fit(self, X: pd.DataFrame, y=None):
        if self.usar:
            perfiles = np.vstack([X[PERFIL_LOCAL].to_numpy(), X[PERFIL_VISITANTE].to_numpy()])
            self.modelo_ = make_pipeline(
                StandardScaler(), PCA(n_components=self.componentes, random_state=config.SEMILLA),
                KMeans(n_clusters=self.k, n_init=10, random_state=config.SEMILLA))
            self.modelo_.fit(perfiles)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if not self.usar:
            return X
        for lado, cols in (("local", PERFIL_LOCAL), ("visitante", PERFIL_VISITANTE)):
            grupo = self.modelo_.predict(X[cols].to_numpy())
            for g in range(self.k):
                X[f"estilo_{lado}_{g}"] = (grupo == g).astype(float)
        return X


class RegresionDiferenciaGoles(BaseEstimator, ClassifierMixin):
    """Regresión lineal usada como clasificador.

    1. Ajusta una regresión lineal que predice la DIFERENCIA DE GOLES.
    2. Si la diferencia predicha está dentro de ±banda -> "E" (empate);
       si es mayor -> "L"; si es menor -> "V".

    `banda` es un hiperparámetro: GridSearchCV encuentra el ancho que
    maximiza aciertos. Es la única forma "natural" en que un modelo lineal
    puede predecir empates.
    El `y` que recibe es la diferencia de goles (numérica).
    """

    def __init__(self, banda: float = 0.25):
        self.banda = banda

    def fit(self, X, y):
        self.reg_ = LinearRegression().fit(X, y)
        self.classes_ = np.array(["E", "L", "V"])
        return self

    def predecir_diferencia(self, X):
        return self.reg_.predict(X)

    def predict(self, X):
        d = self.predecir_diferencia(X)
        return np.where(d > self.banda, "L", np.where(d < -self.banda, "V", "E"))

    def score(self, X, y):
        real = np.where(np.asarray(y) > 0, "L", np.where(np.asarray(y) < 0, "V", "E"))
        return float(np.mean(self.predict(X) == real))


def diferencia_a_resultado(y) -> np.ndarray:
    y = np.asarray(y)
    return np.where(y > 0, "L", np.where(y < 0, "V", "E"))


class SiempreLocal(BaseEstimator, ClassifierMixin):
    """Línea base 1: siempre predice que gana el local."""

    def fit(self, X, y=None):
        self.classes_ = np.array(["E", "L", "V"])
        return self

    def predict(self, X):
        return np.full(len(X), "L")


class MayorElo(BaseEstimator, ClassifierMixin):
    """Línea base 2: gana el que tenga más Elo (contando la localía).

    No necesita entrenarse: es la "regla de sentido común" que cualquier
    aficionado aplicaría. El modelo de ML tiene que superarla para valer la pena.
    """

    def fit(self, X, y=None):
        self.classes_ = np.array(["E", "L", "V"])
        return self

    def predict(self, X):
        return np.where(X["elo_prob_local"].to_numpy() >= 0.5, "L", "V")
