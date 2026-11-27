"""Despliegue web (Fase 6): mete los pronósticos del modelo final dentro de web/index.html.

    python -m src.exportar_web      (después de python run_all.py)

Calcula, con el estado actual de cada selección (Elo y rachas con toda la historia),
la hoja del árbol de decisión para cada cruce posible, en cancha neutral y con local.
La página es un solo archivo: no necesita Python, servidor ni internet.
Antes de guardar, verifica que coincide con el pipeline completo y con src/predecir.py.
"""
import json
import warnings

warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
import config
from src import datos, features as F
from src.elo import EloSelecciones
from src.graficas import nombre_es
from src.predecir import pronosticar

# Nombres en español que no están en src/graficas.py
ES = {"Afghanistan": "Afganistán", "Antigua and Barbuda": "Antigua y Barbuda", "Azerbaijan": "Azerbaiyán", "Bahrain": "Baréin", "Bangladesh": "Bangladés", "Belarus": "Bielorrusia", "Belize": "Belice", "Benin": "Benín", "Bermuda": "Bermudas", "British Virgin Islands": "Islas Vírgenes Británicas", "Brunei": "Brunéi", "Cambodia": "Camboya", "Cayman Islands": "Islas Caimán", "Central African Republic": "República Centroafricana", "Comoros": "Comoras", "Cyprus": "Chipre", "Djibouti": "Yibuti", "Dominican Republic": "República Dominicana", "Equatorial Guinea": "Guinea Ecuatorial", "Eswatini": "Esuatini", "Ethiopia": "Etiopía", "Faroe Islands": "Islas Feroe", "Finland": "Finlandia", "Gabon": "Gabón", "Guinea-Bissau": "Guinea-Bisáu", "Iceland": "Islandia", "Kazakhstan": "Kazajistán", "Kenya": "Kenia", "Kyrgyzstan": "Kirguistán", "Latvia": "Letonia", "Lebanon": "Líbano", "Lesotho": "Lesoto", "Libya": "Libia", "Lithuania": "Lituania", "Luxembourg": "Luxemburgo", "Malawi": "Malaui", "Malaysia": "Malasia", "Maldives": "Maldivas", "Mauritius": "Mauricio", "Moldova": "Moldavia", "Myanmar": "Birmania", "New Caledonia": "Nueva Caledonia", "Niger": "Níger", "North Korea": "Corea del Norte", "North Macedonia": "Macedonia del Norte", "Oman": "Omán", "Pakistan": "Pakistán", "Palestine": "Palestina", "Papua New Guinea": "Papúa Nueva Guinea", "Philippines": "Filipinas", "Rwanda": "Ruanda", "Saint Kitts and Nevis": "San Cristóbal y Nieves", "Saint Lucia": "Santa Lucía", "Saint Vincent and the Grenadines": "San Vicente y las Granadinas", "Sierra Leone": "Sierra Leona", "Singapore": "Singapur", "Solomon Islands": "Islas Salomón", "South Sudan": "Sudán del Sur", "Sudan": "Sudán", "Suriname": "Surinam", "Syria": "Siria", "São Tomé and Príncipe": "Santo Tomé y Príncipe", "Taiwan": "Taiwán", "Tajikistan": "Tayikistán", "Thailand": "Tailandia", "Timor-Leste": "Timor Oriental", "Trinidad and Tobago": "Trinidad y Tobago", "Turkmenistan": "Turkmenistán", "United Arab Emirates": "Emiratos Árabes Unidos", "Zimbabwe": "Zimbabue"}

modelo = joblib.load(config.RAIZ/'models'/'modelo_final.joblib')
p = datos.cargar_partidos()
grupos = pd.read_csv(config.REPORTES/'grupos_selecciones.csv', index_col=0)
equipos = sorted(grupos.index)

# Estado actual de cada selección (equivale a un partido agregado al final de la historia)
largo = F.a_formato_largo(p)
r = EloSelecciones(); r.recorrer(p)
est = {}
for e, g in largo.groupby('equipo'):
    g10, g20 = g.tail(10), g.tail(20)
    est[e] = dict(elo=r.ratings[e], forma=g10.puntos.mean(), gf=g10.gf.mean(), gc=g10.gc.mean(),
                  v20=g20.victoria.mean(), e20=g20.empate.mean(), gf20=g20.gf.mean(), gc20=g20.gc.mean(), n=len(g))

def fila(a, b, neutral):
    A, B = est[a], est[b]
    ventaja = 0 if neutral else 100
    return {'local': a, 'visitante': b, 'neutral': neutral, 'tipo_torneo': 'mundial',
            'elo_local': A['elo'], 'elo_visitante': B['elo'], 'dif_elo': A['elo']-B['elo'],
            'elo_prob_local': 1/(10**(-(A['elo']-B['elo']+ventaja)/400)+1),
            'forma_local': A['forma'], 'forma_visitante': B['forma'], 'gf_local': A['gf'], 'gc_local': A['gc'],
            'gf_visitante': B['gf'], 'gc_visitante': B['gc'], 'exp_local': np.log1p(A['n']), 'exp_visitante': np.log1p(B['n']),
            'victorias_20_local': A['v20'], 'empates_20_local': A['e20'], 'gf_20_local': A['gf20'], 'gc_20_local': A['gc20'],
            'victorias_20_visitante': B['v20'], 'empates_20_visitante': B['e20'], 'gf_20_visitante': B['gf20'], 'gc_20_visitante': B['gc20']}

pares = [(a, b) for a in equipos for b in equipos if a != b]
X = pd.DataFrame([fila(a, b, n) for n in (True, False) for a, b in pares])
Xt = modelo.named_steps['prep'].transform(modelo.named_steps['estilo'].transform(X))
arbol = modelo.named_steps['modelo']
hojas = arbol.apply(Xt)
uniq = sorted(set(hojas)); idx = {h: i for i, h in enumerate(uniq)}
clases = list(arbol.classes_)
proba = arbol.predict_proba(Xt)
# verificación contra el pipeline completo
pp = modelo.predict_proba(X)
assert np.allclose(pp, proba)
leaf_p = {}
for h, pr in zip(hojas, proba): leaf_p[idx[h]] = [round(float(pr[clases.index(c)]), 4) for c in ['L', 'E', 'V']]
codigos = ''.join(chr(65+idx[h]) for h in hojas)
N = len(pares)
# verificación contra predecir.py (pipeline de variables real) para 3 pares
for a, b, neu in [('Mexico', 'Argentina', True), ('Mexico', 'United States', False), ('Spain', 'Brazil', True)]:
    ref = pronosticar(a, b, neutral=neu, tipo_torneo='mundial', modelo=modelo)['probabilidades']
    k = pares.index((a, b)) + (0 if neu else N)
    got = leaf_p[ord(codigos[k])-65]
    assert np.allclose([ref['L'], ref['E'], ref['V']], got, atol=1e-3), (a, b, ref, got)
print('verificado', len(uniq), 'hojas', N, 'pares')

wc = pd.read_csv(config.REPORTES/'predicciones_mundial_2026.csv')
partidos_wc = [[r.fecha, r.fase, r.local, r.visitante, int(r.goles_local), int(r.goles_visitante), r.resultado, r.prediccion,
                round(r.prob_L, 3), round(r.prob_E, 3), round(r.prob_V, 3)] for r in wc.itertuples()]
eq_wc = sorted(set(wc.local) | set(wc.visitante))
mapa = [[e, round(float(g.cp1), 3), round(float(g.cp2), 3), g.grupo, round(float(g.elo))] for e, g in grupos.iterrows()]
out = {'equipos': [[e, ES.get(e, nombre_es(e)), round(est[e]['elo']), e in eq_wc] for e in equipos],
       'hojas': [leaf_p[i] for i in range(len(uniq))], 'neutral': codigos[:N], 'local': codigos[N:],
       'mundial': partidos_wc, 'mapa': mapa, 'corte': str(p.fecha.max().date())}
s = json.dumps(out, ensure_ascii=False, separators=(',', ':'))
# Los datos van DENTRO de la página: así abre con doble clic, sin internet y en GitHub Pages
pagina = config.RAIZ / 'web' / 'index.html'
html = pagina.read_text(encoding='utf-8')
a = '<script id="datos" type="application/json">'
i = html.index(a) + len(a)
j = html.index('</script>', i)
pagina.write_text(html[:i] + s.replace('</', '<\\/') + html[j:], encoding='utf-8')
print(f'web/index.html actualizado ({len(s)/1024:.0f} KB de datos)')
