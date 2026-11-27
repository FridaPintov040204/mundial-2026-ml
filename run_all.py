"""Corre el proyecto completo de principio a fin con un solo comando:

    python run_all.py                # usa los datos incluidos en data/raw
    python run_all.py --actualizar   # vuelve a descargar los datos más recientes

1. Descarga los datos (si no existen)          -> data/raw/
2. Construye las variables sin fuga de datos    -> data/processed/
3. Genera todas las gráficas                    -> reports/figures/
4. Entrena y ajusta los modelos (GridSearchCV)  -> models/
5. Evalúa en 2024-2026 y en el Mundial 2026     -> reports/
"""
import json
import sys
import time
import warnings

import joblib
import pandas as pd

import config
from src import analisis_elo, datos, eda, evaluacion, features, modelos, perfiles

warnings.filterwarnings("ignore")


def paso(n: int, texto: str) -> None:
    print(f"\n[{n}/6] {texto}")


def main() -> None:
    t0 = time.time()
    for carpeta in (config.DATOS_PROCESADOS, config.FIGURAS, config.RAIZ / "models"):
        carpeta.mkdir(parents=True, exist_ok=True)

    paso(1, "Datos")
    datos.descargar(forzar="--actualizar" in sys.argv)
    partidos = datos.cargar_partidos()
    print(f"  {len(partidos):,} partidos entre selecciones FIFA, "
          f"{partidos['fecha'].min().date()} a {partidos['fecha'].max().date()}")

    paso(2, "Variables previas al partido (Elo, forma reciente, perfiles)")
    df = features.construir_dataset(partidos)
    df.to_csv(config.DATOS_PROCESADOS / "partidos_con_variables.csv", index=False)
    d = features.dividir(features.filtrar_modelado(df))
    print("  " + " | ".join(f"{k}: {len(v):,}" for k, v in d.items()))

    paso(3, "Análisis exploratorio y series de tiempo")
    eda.fig_resultados(partidos); eda.fig_goles_tiempo(partidos); eda.fig_localia_tiempo(partidos)
    eda.fig_volumen(partidos); eda.fig_dif_goles(partidos); eda.fig_quinto_partido(partidos)
    analisis_elo.fig_elo_historico(partidos, df); ranking = analisis_elo.fig_ranking(partidos)
    analisis_elo.fig_poder_elo(df); analisis_elo.fig_correlaciones(df, features.NUMERICAS)

    paso(4, "Aprendizaje no supervisado: PCA + K-Means + jerárquico")
    t = perfiles.construir_perfiles(partidos, df)
    cargas = perfiles.fig_varianza_pca(t)
    perfiles.elegir_k(t)
    grupos = perfiles.agrupar(t, k=4)
    ari, _ = perfiles.concordancia(grupos)
    perfiles.fig_mapa_pca(grupos, cargas); perfiles.fig_perfil_grupos(grupos)
    perfiles.fig_dendrograma_mundial(grupos, partidos)
    grupos.to_csv(config.REPORTES / "grupos_selecciones.csv")
    print(f"  Concordancia K-Means vs jerárquico (ARI): {ari:.2f}")

    paso(5, "Modelado: Pipelines + GridSearchCV + TimeSeriesSplit")
    resultados = modelos.entrenar_todos(d["entrenamiento"])
    cv = modelos.tabla_cv(resultados)
    cv.to_csv(config.REPORTES / "validacion_cruzada.csv")
    mejores = {k: v.best_estimator_ for k, v in resultados.items()}
    # El modelo final se elige con la VALIDACIÓN CRUZADA, nunca con la prueba.
    nombre_final = cv.index[0]
    final = mejores[nombre_final]
    joblib.dump(final, config.RAIZ / "models" / "modelo_final.joblib")
    joblib.dump(mejores, config.RAIZ / "models" / "todos_los_modelos.joblib")
    evaluacion.fig_curvas(
        modelos.curva_hiperparametro(resultados["KNN"], "modelo__n_neighbors", {"estilo__usar": False}),
        modelos.curva_hiperparametro(resultados["Árbol de decisión"], "modelo__max_depth",
                                     {"estilo__usar": False, "modelo__min_samples_leaf": 25, "modelo__criterion": "gini"}))
    print(f"  Modelo final (mejor en validación cruzada): {nombre_final}")

    paso(6, "Evaluación: prueba 2024-2026 y Mundial 2026")
    todos = evaluacion.con_lineas_base(mejores, d["entrenamiento"])
    m_prueba = evaluacion.metricas(todos, d["prueba"])
    m_mundial = evaluacion.metricas(todos, d["mundial"])
    m_prueba.to_csv(config.REPORTES / "metricas_prueba.csv")
    m_mundial.to_csv(config.REPORTES / "metricas_mundial.csv")
    evaluacion.fig_comparacion(m_prueba, m_mundial)
    evaluacion.fig_matriz_confusion(final, d["prueba"], nombre_final, "20_matriz_confusion_prueba",
                                    "Matriz de confusión: prueba 2024-2026")
    if nombre_final == "Árbol de decisión":
        evaluacion.fig_arbol(final)
    tabla = evaluacion.tabla_mundial(final, d["mundial"])
    evaluacion.fig_mundial_por_fase(tabla, nombre_final)
    tabla.to_csv(config.REPORTES / "predicciones_mundial_2026.csv", index=False)

    resumen = {
        "partidos": len(partidos), "modelo_final": nombre_final,
        "exactitud_cv": round(float(cv.loc[nombre_final, "exactitud_cv"]), 4),
        "exactitud_prueba": round(float(m_prueba.loc[nombre_final, "exactitud"]), 4),
        "aciertos_mundial": int(m_mundial.loc[nombre_final, "aciertos"]),
        "exactitud_mundial": round(float(m_mundial.loc[nombre_final, "exactitud"]), 4),
        "ari_kmeans_jerarquico": round(float(ari), 3),
        "elo_mexico_pre_mundial": round(float(ranking["Mexico"]), 1),
        "segundos": round(time.time() - t0),
    }
    (config.REPORTES / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print("\nResumen:", json.dumps(resumen, indent=2, ensure_ascii=False))
    print(pd.concat({"prueba": m_prueba["exactitud"], "mundial": m_mundial["exactitud"]}, axis=1).round(3))


if __name__ == "__main__":
    main()
