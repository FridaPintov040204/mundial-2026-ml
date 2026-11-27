"""Fase 5 de CRISP-DM: evaluación en datos que el modelo NUNCA vio.

Dos pruebas:
1. Prueba temporal: todos los partidos de ene-2024 a jun-2026.
2. El Mundial 2026 completo (104 partidos).

Las variables de cada partido del Mundial se calculan con la información
disponible antes de que se jugara (Elo y rachas actualizados jornada a
jornada, como haría un analista). El modelo NO se reentrena durante el torneo.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.tree import plot_tree

from src import graficas as G
from src.transformadores import MayorElo, SiempreLocal

ORDEN = ["L", "E", "V"]
FASES = [("Fase de grupos", 72), ("Dieciseisavos", 16), ("Octavos", 8), ("Cuartos", 4),
         ("Semifinales", 2), ("Tercer lugar", 1), ("Final", 1)]


def con_lineas_base(modelos: dict, entrenamiento: pd.DataFrame) -> dict:
    todos = {"Línea base: siempre gana local": SiempreLocal().fit(entrenamiento),
             "Línea base: gana el de mayor Elo": MayorElo().fit(entrenamiento)}
    todos.update(modelos)
    return todos


def metricas(modelos: dict, datos: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for nombre, m in modelos.items():
        pred = m.predict(datos)
        filas.append({"modelo": nombre,
                      "exactitud": accuracy_score(datos["resultado"], pred),
                      "f1_macro": f1_score(datos["resultado"], pred, average="macro", labels=ORDEN, zero_division=0),
                      "empates_predichos": float(np.mean(pred == "E")),
                      "aciertos": int((pred == datos["resultado"]).sum()), "partidos": len(datos)})
    return pd.DataFrame(filas).set_index("modelo")


def fig_comparacion(prueba: pd.DataFrame, mundial: pd.DataFrame) -> None:
    """Dot plot: exactitud de cada modelo en la prueba 2024-26 y en el Mundial."""
    orden = prueba.sort_values("exactitud").index
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(orden))
    for i, m in enumerate(orden):
        ax.plot([prueba.loc[m, "exactitud"], mundial.loc[m, "exactitud"]], [i, i], color=G.REJILLA, linewidth=3, zorder=1)
    ax.scatter(prueba.loc[orden, "exactitud"], y, s=110, color=G.AZUL, label="Prueba ene 2024 – jun 2026",
               zorder=3, edgecolor="white", linewidth=1.5)
    ax.scatter(mundial.loc[orden, "exactitud"], y, s=110, color=G.NARANJA, label="Mundial 2026 (104 partidos)",
               zorder=3, edgecolor="white", linewidth=1.5)
    for i, m in enumerate(orden):
        a, b = prueba.loc[m, "exactitud"], mundial.loc[m, "exactitud"]
        ax.text(max(a, b) + 0.012, i, f"{a:.0%} | {b:.0%}", va="center", fontsize=9.5, color=G.TINTA_2)
    etiquetas = [m.replace("Línea base: ", "Base: ") for m in orden]
    ax.set_yticks(y, etiquetas)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0.3, 0.8); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Exactitud (partidos acertados)")
    ax.set_title("Todos le ganan a 'siempre gana el local'... ninguno a la regla del Elo", pad=26)
    G.subtitulo(ax, "Exactitud en datos que el modelo nunca vio. Cada fila: prueba 2024-26 | Mundial 2026")
    ax.legend(loc="lower right", fontsize=9.5)
    G.guardar(fig, "18_comparacion_modelos")


def fig_matriz_confusion(modelo, datos: pd.DataFrame, nombre_modelo: str, archivo: str, titulo: str) -> np.ndarray:
    pred = modelo.predict(datos)
    cm = confusion_matrix(datos["resultado"], pred, labels=ORDEN)
    porcentaje = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.imshow(porcentaje, cmap="Blues", vmin=0, vmax=1)
    nombres = [G.NOMBRE_RESULTADO[r] for r in ORDEN]
    ax.set_xticks(range(3), nombres); ax.set_yticks(range(3), nombres)
    ax.set_xlabel("Predicción del modelo"); ax.set_ylabel("Resultado real")
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({porcentaje[i, j]:.0%})", ha="center", va="center", fontsize=11,
                    color="white" if porcentaje[i, j] > 0.55 else G.TINTA)
    ax.set_title(titulo, pad=26, fontsize=13)
    G.subtitulo(ax, f"{nombre_modelo}. Porcentajes por fila (de lo que realmente pasó)")
    G.guardar(fig, archivo)
    return cm


def tabla_mundial(modelo, mundial: pd.DataFrame) -> pd.DataFrame:
    t = mundial.sort_values(["fecha", "id_partido"]).reset_index(drop=True).copy()
    t["fase"] = np.concatenate([[f] * n for f, n in FASES])[: len(t)]
    t["prediccion"] = modelo.predict(t)
    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(t)
        clases = list(modelo.classes_)
        for r in ORDEN:
            t[f"prob_{r}"] = proba[:, clases.index(r)]
    t["acierto"] = t["prediccion"] == t["resultado"]
    return t


def fig_mundial_por_fase(t: pd.DataFrame, nombre_modelo: str) -> pd.DataFrame:
    orden = [f for f, _ in FASES]
    res = t.groupby("fase", sort=False).agg(aciertos=("acierto", "sum"), partidos=("acierto", "size")).reindex(orden)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(res))
    ax.bar(x, res["partidos"], color=G.REJILLA, width=0.62, label="Partidos")
    ax.bar(x, res["aciertos"], color=G.AZUL, width=0.62, label="Acertados")
    for i, (a, n) in enumerate(zip(res["aciertos"], res["partidos"])):
        ax.text(i, n + 1.2, f"{a}/{n}", ha="center", fontsize=10, color=G.TINTA)
    ax.set_xticks(x, orden, fontsize=10)
    ax.set_ylabel("Partidos")
    total = t["acierto"].mean()
    ax.set_title(f"¿Se podía predecir el Mundial 2026? El modelo acertó {t['acierto'].sum()} de {len(t)} ({total:.0%})", pad=26)
    G.subtitulo(ax, f"{nombre_modelo}. Aciertos por fase; en eliminación directa, un partido que se fue a penales cuenta como empate")
    ax.legend(loc="upper right")
    G.guardar(fig, "21_mundial_por_fase")
    return res


def _arbol_en_unidades_originales(modelo):
    """Copia del árbol con los umbrales "des-estandarizados" (x = z·σ + μ),
    para que se lean en unidades reales (puntos de Elo, goles...)."""
    import copy
    arbol = copy.deepcopy(modelo.named_steps["modelo"])
    escalador = modelo.named_steps["prep"].named_transformers_["numericas"]
    n_num = len(escalador.mean_)
    umbrales = arbol.tree_.threshold
    for nodo, f in enumerate(arbol.tree_.feature):
        if 0 <= f < n_num:
            umbrales[nodo] = umbrales[nodo] * escalador.scale_[f] + escalador.mean_[f]
    return arbol


def fig_arbol(modelo, archivo: str = "19_arbol_decision", profundidad: int = 2) -> None:
    arbol = _arbol_en_unidades_originales(modelo)
    nombres = [n.split("__", 1)[1] for n in modelo.named_steps["prep"].get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(15, 6.5))
    plot_tree(arbol, feature_names=nombres, class_names=[G.NOMBRE_RESULTADO[c] for c in arbol.classes_],
              filled=True, rounded=True, impurity=False, proportion=True, precision=2, fontsize=10, ax=ax,
              max_depth=profundidad)
    ax.set_title(f"El árbol de decisión final (primeros {profundidad} niveles de {arbol.get_depth()})",
                 fontsize=15, fontweight="bold", loc="left", pad=28)
    ax.text(0, 1.01, "samples = % de partidos que llegan al nodo · value = proporción de [Empate, Gana local, "
            "Gana visitante] · umbrales en unidades reales", transform=ax.transAxes, fontsize=11, color=G.TINTA_2)
    G.guardar(fig, archivo)


def importancias(modelo) -> pd.Series:
    arbol = modelo.named_steps["modelo"]
    nombres = [n.split("__", 1)[1] for n in modelo.named_steps["prep"].get_feature_names_out()]
    return pd.Series(arbol.feature_importances_, index=nombres).sort_values(ascending=False)


def fig_curvas(curva_knn: pd.DataFrame, curva_arbol: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, c, col, titulo, color in ((axes[0], curva_knn, "modelo__n_neighbors", "KNN: número de vecinos (k)", G.AZUL),
                                       (axes[1], curva_arbol, "modelo__max_depth", "Árbol: profundidad máxima (hojas de ≥ 25 partidos)", G.NARANJA)):
        ax.plot(c[col], c["exactitud"], marker="o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=1.5)
        ax.fill_between(c[col], c["exactitud"] - c["desv"], c["exactitud"] + c["desv"], color=color, alpha=0.12)
        mejor = c.loc[c["exactitud"].idxmax()]
        ax.annotate(f"mejor: {mejor[col]:.0f}", (mejor[col], mejor["exactitud"]), xytext=(8, 10),
                    textcoords="offset points", fontsize=10, color=G.TINTA)
        ax.set_title(titulo, fontsize=12); ax.set_xlabel(col.replace("modelo__", ""))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylabel("Exactitud en validación cruzada")
    fig.suptitle("Búsqueda de hiperparámetros: muy pocos vecinos o árboles muy profundos memorizan ruido",
                 x=0.06, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout()
    G.guardar(fig, "17_curvas_hiperparametros")
