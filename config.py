"""Configuración central del proyecto: rutas, fechas de corte y semillas.

Todo lo que podría cambiar de una corrida a otra vive aquí, para que el resto
del código no tenga "números mágicos" escondidos.
"""
from pathlib import Path

# --- Rutas -------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DATOS_CRUDOS = RAIZ / "data" / "raw"
DATOS_PROCESADOS = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "reports" / "figures"
REPORTES = RAIZ / "reports"

# --- Fuente de datos ---------------------------------------------------------
# Dataset público "International football results from 1872" (Mart Jürisoo),
# mantenido en GitHub y actualizado continuamente.
URL_BASE = "https://raw.githubusercontent.com/martj42/international_results/master/"
ARCHIVOS = ["results.csv", "goalscorers.csv", "shootouts.csv", "former_names.csv"]

# --- Fechas de corte (división temporal, nunca aleatoria) --------------------
INICIO_MODELADO = "1994-01-01"   # era moderna: 3 puntos por victoria, más partidos
FIN_ENTRENAMIENTO = "2023-12-31"  # entrenamiento + validación cruzada temporal
INICIO_MUNDIAL = "2026-06-11"     # inauguración: México vs Sudáfrica (Estadio Azteca)
FIN_MUNDIAL = "2026-07-19"        # final
# Prueba 1: 2024-01-01 -> 2026-06-10 (partidos que el modelo nunca vio)
# Prueba 2: los 104 partidos del Mundial 2026

# --- Parámetros de las variables --------------------------------------------
ELO_INICIAL = 1500
ELO_LOCALIA = 100        # puntos extra al local cuando NO es cancha neutral
VENTANA_FORMA = 10       # últimos N partidos para la "forma reciente"
MIN_PARTIDOS_PREVIOS = 10  # ambas selecciones deben tener historial suficiente

SEMILLA = 42
N_PLIEGUES = 5  # pliegues de TimeSeriesSplit
