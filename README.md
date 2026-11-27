# ¿Se podía predecir el Mundial 2026? ⚽

**Proyecto final · Paradigmas de Programación para Ciencia de Datos · FES Acatlán, UNAM**
Autora: Frida Pinto Veizaga

Una solución de ciencia de datos de principio a fin, siguiendo **CRISP-DM**, que predice el resultado de partidos internacionales (gana local / empate / gana visitante) usando **solo información disponible antes del partido**. Se pone a prueba con los **104 partidos del Mundial 2026**.

![Aciertos por fase](reports/figures/21_mundial_por_fase.png)

---

## Resultados principales

| | Prueba 2024 – jun 2026 (2,463 partidos) | Mundial 2026 (104 partidos) |
|---|---|---|
| Línea base: siempre gana el local | 47.2% | 47.1% |
| Línea base: gana el de mayor Elo | 60.4% | 65.4% |
| Perceptrón | 51.2% | 58.7% |
| KNN (k = 150) | 59.8% | 63.5% |
| **Árbol de decisión (modelo final)** | **60.3%** | **64.4% (67/104)** |
| Regresión lineal (diferencia de goles) | 60.6% | 65.4% |

**Hallazgos:**
1. El modelo final acertó **67 de 104 partidos del Mundial**, los **5 de México** y el **100% de cuartos y semifinales**.
2. Todos los modelos superan por mucho a "siempre gana el local", pero **ninguno supera de forma significativa a la regla del Elo**. Los modelos aprendieron solos a "seguir al Elo": el valor del proyecto está en la **ingeniería de variables**.
3. Los **empates son el límite**: nunca son el resultado más probable, así que un modelo que maximiza la exactitud no los predice. Las 7 grandes sorpresas del Mundial fueron empates.
4. El agrupamiento encontró **4 tipos de selección** (Élite, Competitivas, Intermedias, En desarrollo) y diferencias de estilo. México está en el grupo Élite.

---

## Cómo correrlo

```bash
git clone <URL-de-este-repositorio>
cd <carpeta-del-repositorio>
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py            # todo el proyecto, ~1-2 minutos
python -m pytest tests/      # prueba automática anti-fuga de datos
```

`run_all.py` regenera **todo**: variables, 20 gráficas, modelos, métricas y predicciones del Mundial. No hay que ajustar rutas ni correr celdas a mano.

Los datos crudos vienen incluidos en `data/raw/` (corte al 17-nov-2026) para que los resultados sean idénticos en cualquier computadora. Para bajar la versión más reciente: `python run_all.py --actualizar`. Como todas las variables usan solo el pasado, agregar partidos nuevos **no cambia** ningún resultado de la prueba ni del Mundial.

**Pronosticar cualquier partido** (después de correr `run_all.py`):
```bash
python -m src.predecir Mexico Argentina
python -m src.predecir Mexico "United States" --local --torneo amistoso
```

**Pronosticador web** (`web/index.html`): una página de un solo archivo, con los datos adentro, que muestra el pronóstico de cualquier cruce entre 199 selecciones, los 104 partidos del Mundial y el mapa de grupos. Abre con doble clic, sin Python y sin internet. Para publicarla gratis con GitHub Pages: en el repositorio, *Settings → Pages → Branch: main, carpeta / (root) → Save*; queda en `https://<usuario>.github.io/<repositorio>/web/`. Para regenerar sus datos después de `run_all.py`: `python -m src.exportar_web`.

Los notebooks (`notebooks/01` a `05`) cuentan la historia completa, con explicaciones y gráficas, y ya están ejecutados. Para volver a correr el notebook 05 se necesita haber corrido `run_all.py` antes.

---

## Estructura del repositorio

```
├── run_all.py                  # pipeline completo con un solo comando
├── config.py                   # rutas, fechas de corte, semillas (sin "números mágicos")
├── requirements.txt
├── data/raw/                   # datos originales (results, goalscorers, shootouts, former_names)
├── src/
│   ├── datos.py                # descarga y limpieza
│   ├── elo.py                  # rating Elo propio (clase + ciclo imperativo)
│   ├── features.py             # variables previas al partido (funciones puras + .pipe)
│   ├── eda.py                  # análisis exploratorio
│   ├── analisis_elo.py         # series de tiempo de fuerza y poder predictivo
│   ├── perfiles.py             # PCA + K-Means + agrupamiento jerárquico
│   ├── transformadores.py      # piezas propias compatibles con scikit-learn
│   ├── modelos.py              # Pipelines + GridSearchCV + TimeSeriesSplit
│   ├── evaluacion.py           # métricas, matriz de confusión, Mundial 2026
│   ├── graficas.py             # estilo visual común
│   ├── predecir.py             # despliegue: pronóstico de cualquier partido desde la terminal
│   └── exportar_web.py         # despliegue: mete los pronósticos de todos los cruces en la página web
├── tests/test_sin_fuga.py      # prueba automática anti-fuga de datos
├── web/index.html              # pronosticador web (un solo archivo, datos incluidos)
├── notebooks/                  # 01 EDA · 02 variables · 03 no supervisado · 04 modelos · 05 Mundial
└── reports/
    ├── figures/                # todas las gráficas
    ├── predicciones_mundial_2026.csv
    ├── metricas_prueba.csv, metricas_mundial.csv, validacion_cruzada.csv
    └── resumen.json
```

---

## Metodología CRISP-DM

| Fase | Qué se hizo | Dónde |
|---|---|---|
| 1. Comprensión del problema | Predecir L/E/V antes del partido; criterios de éxito contra dos líneas base; métricas: exactitud y F1 macro | Notebook 01 |
| 2. Comprensión de los datos | Calidad (0 faltantes), distribución de clases, series de tiempo de goles y localía | Notebook 01, `src/eda.py` |
| 3. Preparación | Elo propio, forma reciente, ataque/defensa, experiencia; división **temporal**; prueba anti-fuga | Notebook 02, `src/features.py` |
| 4. Modelado | 4 modelos del curso en Pipelines; GridSearchCV con validación cruzada temporal; K-Means dentro del Pipeline | Notebooks 03-04, `src/modelos.py` |
| 5. Evaluación | Prueba 2024-2026 y Mundial 2026; comparación con líneas base; matriz de confusión; análisis de errores | Notebooks 04-05 |
| 6. Despliegue | `src/predecir.py` (terminal) y el pronosticador web `web/index.html` | Notebook 05, `web/` |

### Decisiones técnicas clave
- **División temporal, nunca aleatoria.** Entrenamiento 1994-2023, prueba ene 2024 - jun 2026, Mundial 2026 aparte. Con datos que son una serie de tiempo, un `train_test_split` aleatorio dejaría al modelo ver el futuro.
- **Cero fuga de datos, demostrado.** Cada variable usa solo partidos anteriores (`shift(1)` antes de cada ventana móvil; el Elo se registra antes de actualizarse). `tests/test_sin_fuga.py` lo verifica de dos formas: (a) borrar el futuro no cambia las variables del pasado; (b) alterar el marcador de la final no cambia las variables de la final. Un control negativo confirma que la prueba sí detecta una fuga real.
- **Todo dentro del Pipeline.** Escalamiento, One-Hot y K-Means se ajustan solo con datos de entrenamiento en cada pliegue.
- **El modelo final se eligió con la validación cruzada**, no viendo el conjunto de prueba.
- **Regresión lineal como clasificador.** Predice la diferencia de goles y una "banda de empate" (hiperparámetro) la convierte en L/E/V.

## Paradigmas de programación en el proyecto

| Paradigma | Dónde | Por qué ahí |
|---|---|---|
| **Orientado a objetos** | `EloSelecciones`, `EstiloSeleccion`, `RegresionDiferenciaGoles`, líneas base | Encapsular estado (ratings) y crear piezas que se integran a scikit-learn por herencia (`BaseEstimator`, `TransformerMixin`, `ClassifierMixin`) |
| **Imperativo** | ciclo de actualización del Elo | El Elo es estado que cambia partido a partido; un ciclo explícito es lo más claro |
| **Funcional** | `features.py`: funciones puras encadenadas con `.pipe()`, `lambda` en ventanas móviles | Transformaciones sin efectos secundarios, fáciles de probar (de ahí la prueba anti-fuga) |
| **Declarativo** | `Pipeline`, `ColumnTransformer`, mallas de `GridSearchCV` | Se describe *qué* hacer y la librería decide *cómo* |

## Fuente de datos
*International football results from 1872 to 2026*, dataset público de Mart Jürisoo: [github.com/martj42/international_results](https://github.com/martj42/international_results).
