"""Estilo visual común para todas las gráficas del proyecto.

Una sola paleta y un solo estilo hacen que el reporte y la presentación se vean
como un sistema coherente. Los colores categóricos se asignan SIEMPRE en el
mismo orden, y cada entidad conserva su color en todas las gráficas.
"""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:  # en notebooks se usa el backend inline
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

# Paleta categórica (orden fijo, validada para daltonismo en pares adyacentes)
AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICA = [AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO]
GRIS = "#9c9c9c"
TINTA, TINTA_2 = "#191919", "#666666"
REJILLA, EJE = "#e7e7e7", "#c2c2c2"
SECUENCIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# Colores con significado fijo en todo el proyecto
COLOR_RESULTADO = {"L": AZUL, "V": NARANJA, "E": GRIS}
NOMBRE_RESULTADO = {"L": "Gana local", "E": "Empate", "V": "Gana visitante"}
COLOR_PAIS = {"Mexico": VERDE, "Argentina": AZUL, "Spain": ROJO, "United States": VIOLETA,
              "Brazil": AMARILLO, "France": AQUA, "England": MAGENTA, "Germany": TINTA_2}


NOMBRES_ES = {
    "Mexico": "México", "Spain": "España", "United States": "Estados Unidos", "Brazil": "Brasil",
    "France": "Francia", "England": "Inglaterra", "Germany": "Alemania", "Netherlands": "Países Bajos",
    "Japan": "Japón", "Morocco": "Marruecos", "Norway": "Noruega", "Turkey": "Turquía",
    "Belgium": "Bélgica", "Croatia": "Croacia", "Switzerland": "Suiza", "Italy": "Italia",
    "Denmark": "Dinamarca", "Sweden": "Suecia", "South Korea": "Corea del Sur", "Iran": "Irán",
    "Canada": "Canadá", "South Africa": "Sudáfrica", "Czech Republic": "Chequia",
    "Saudi Arabia": "Arabia Saudita", "Egypt": "Egipto", "Algeria": "Argelia", "Tunisia": "Túnez",
    "Scotland": "Escocia", "Wales": "Gales", "Austria": "Austria", "Poland": "Polonia",
    "Ivory Coast": "Costa de Marfil", "Senegal": "Senegal", "Ghana": "Ghana", "Cameroon": "Camerún",
    "Nigeria": "Nigeria", "Australia": "Australia", "New Zealand": "Nueva Zelanda", "Qatar": "Catar",
    "Jordan": "Jordania", "Uzbekistan": "Uzbekistán", "Haiti": "Haití", "Panama": "Panamá",
    "Curaçao": "Curazao", "Cape Verde": "Cabo Verde", "Paraguay": "Paraguay", "Ukraine": "Ucrania",
    "Serbia": "Serbia", "Greece": "Grecia", "Hungary": "Hungría", "Russia": "Rusia", "Iraq": "Irak",
    "DR Congo": "RD del Congo", "Bosnia and Herzegovina": "Bosnia", "Republic of Ireland": "Irlanda",
    "Northern Ireland": "Irlanda del Norte", "Slovakia": "Eslovaquia", "Slovenia": "Eslovenia",
    "Romania": "Rumania", "Peru": "Perú", "Jamaica": "Jamaica", "Costa Rica": "Costa Rica",
}


def nombre_es(equipo: str) -> str:
    return NOMBRES_ES.get(equipo, equipo)


def estilo() -> None:
    plt.rcParams.update({
        "figure.figsize": (9, 4.8), "figure.dpi": 110, "savefig.dpi": 170,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": TINTA, "axes.labelcolor": TINTA_2, "axes.labelsize": 11,
        "axes.edgecolor": EJE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": REJILLA, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TINTA_2, "ytick.color": TINTA_2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 10,
        "axes.prop_cycle": matplotlib.cycler(color=CATEGORICA),
    })


def subtitulo(ax, texto: str) -> None:
    """Subtítulo gris debajo del título (la 'conclusión' de la gráfica)."""
    ax.text(0, 1.02, texto, transform=ax.transAxes, color=TINTA_2, fontsize=10.5, va="bottom")


def guardar(fig, nombre: str) -> None:
    config.FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURAS / f"{nombre}.png", bbox_inches="tight", facecolor="white")


estilo()
