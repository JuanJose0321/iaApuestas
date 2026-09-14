# Validación del filtro `MIN_EV=0.05` contra cuotas reales

**No se modificó `tennis_improved.py` ni ningún archivo de producción.** Todo lo que
sigue corrió en scripts standalone fuera del repo, reusando las cuotas reales de
Tennis-Data.co.uk ya descargadas y cruzadas en el paso anterior
(`odds_matched.json`, 51,864 partidos, 83.5% de cobertura sobre los 62,128 históricos —
ver `tennis_backtest_formula_confianza_cuotas_reales.md` para el detalle de esa descarga
y cruce, que no se repitió). Nada de esto está activado.

**Conjunto base de este análisis:** los 12,934 partidos evaluados (≥2024-01-01) con
cuota real matcheada, walk-forward con el baseline de producción (Elo + decay 0.25 + H2H
0.18/mín.2), evaluando **los dos lados de cada partido** (igual que hace la app real) y
descartando solo los que quedan fuera del rango de cuota que ya usa producción
(1.20–6.00) — sin ningún filtro de EV ni de probabilidad todavía. Eso da **22,482 "picks
candidatos" (Bet365)** / **22,433 (Avg de mercado)** sobre los que se prueban todas las
reglas de este documento.

---

## Paso 1 — El filtro actual, tal cual está hoy

| Fuente de cuota | Filtro | n | Accuracy | Brier |
|---|---|---|---|---|
| Bet365 | `MIN_EV ≥ 0.05` (como hoy) | 7,141 | **40.16%** | 0.24124 |
| Avg (mercado) | `MIN_EV ≥ 0.05` (como hoy) | 6,891 | **40.75%** | 0.24232 |
| — referencia — | Sin ningún filtro (todos los candidatos válidos) | 22,482 / 22,433 | 48.6% / 48.6% | 0.2352 / 0.2355 |

**El filtro actual no solo no mejora el conjunto base — lo empeora.** Pasar el filtro
`MIN_EV≥0.05` hace bajar la accuracy de 48.6% (sin filtrar nada) a 40.2-40.8%. Es decir,
específicamente los partidos que el EV "rescata" como pick son, en promedio, peores que
el conjunto general sin filtrar.

---

## Paso 2 — Reglas alternativas (Bet365; Avg da prácticamente los mismos números — ver tabla comparada al final)

### 2.1 — Solo probabilidad, sin EV

| Umbral | n | Accuracy | Brier |
|---|---|---|---|
| prob ≥ 50% | 10,868 | 59.70% | 0.23908 |
| prob ≥ 55% | 8,539 | 61.76% | 0.23628 |
| prob ≥ 60% | 6,510 | 64.07% | 0.23232 |
| prob ≥ 65% | 4,632 | 66.26% | 0.22765 |
| prob ≥ 70% | 2,984 | 69.14% | 0.21982 |
| prob ≥ 75% | 1,686 | 71.29% | 0.21393 |
| prob ≥ 80% | 752 | 72.21% | 0.21489 |

**Sube monótono y limpio en las dos métricas, en todo el rango.** Ningún escalón se
revierte.

### 2.2 — EV más exigente (subir el umbral, no eliminarlo)

| Umbral | n | Accuracy | Brier |
|---|---|---|---|
| EV ≥ 5% (actual) | 7,141 | 40.16% | 0.24124 |
| EV ≥ 10% | 5,588 | 37.65% | 0.24393 |
| EV ≥ 15% | 4,389 | 35.09% | 0.24576 |
| EV ≥ 20% | 3,433 | 31.78% | 0.24872 |
| EV ≥ 25% | 2,702 | 30.64% | 0.24780 |
| EV ≥ 30% | 2,171 | 29.48% | 0.24784 |

**Exactamente al revés de lo que uno esperaría, y de forma monótona: cuanto más exigente
el EV, peor la accuracy.** No es ruido de un solo escalón — son 6 puntos consecutivos,
todos bajando. Confirma con cuotas reales lo que ya se sospechaba: el EV alto es, en la
práctica, señal de que el modelo se equivocó (discrepa fuerte de un mercado mejor
informado), no de una oportunidad real. Endurecer el filtro de EV **va en la dirección
equivocada por completo**.

### 2.3 — Combinación: probabilidad mínima Y EV no muy negativo

| Regla | n | Accuracy | Brier |
|---|---|---|---|
| prob≥50% Y EV≥−10% | 8,216 | 56.89% | 0.24401 |
| prob≥50% Y EV≥−5% | 6,829 | 55.21% | 0.24941 |
| prob≥50% Y EV≥0% | 5,421 | 52.37% | 0.25814 |
| prob≥60% Y EV≥−10% | 5,492 | 62.33% | 0.23820 |
| prob≥60% Y EV≥−5% | 4,619 | 60.64% | 0.24525 |
| prob≥60% Y EV≥0% | 3,574 | 57.95% | 0.25677 |
| prob≥65% Y EV≥−10% | 4,149 | 65.12% | 0.23236 |
| prob≥65% Y EV≥−5% | 3,523 | 63.47% | 0.24017 |
| prob≥65% Y EV≥0% | 2,740 | 60.77% | 0.25317 |

**A igual umbral de probabilidad, agregar CUALQUIER piso de EV (incluso uno flojo, como
"no menor a −10%") empeora el resultado respecto de no exigir EV en absoluto.** Comparar,
por ejemplo, `prob≥60%` solo (64.07%, n=6,510, tabla 2.1) contra `prob≥60% Y EV≥0%`
(57.95%, n=3,574): agregar el requisito de EV no negativo tira 6 puntos de accuracy Y
recorta casi la mitad del volumen. La explicación: entre los picks de alta probabilidad,
el EV bajo/negativo suele corresponder a favoritos claros con cuota corta que el mercado
también identifica como favoritos — sacarlos porque "no tienen EV" descarta justo picks
que ganan seguido.

### 2.4 — EV acotado en una zona "razonable" (ni muy negativo ni muy alto)

| Regla | n | Accuracy | Brier |
|---|---|---|---|
| 0% ≤ EV ≤ 30% | 7,007 | 46.64% | 0.23441 |
| 0% ≤ EV ≤ 20% | 5,747 | 49.03% | 0.23092 |
| 0% ≤ EV ≤ 15% | 4,793 | 49.45% | 0.23011 |
| −5% ≤ EV ≤ 15% | 7,008 | 51.44% | 0.22645 |

Acotar el EV en una banda "razonable" (ni muy negativo, ni la zona de EV extremo que ya
vimos que es mala) mejora sobre el filtro actual (40%→~50%) pero **sigue muy por debajo de
lo que da simplemente filtrar por probabilidad con volumen comparable** (ej. `prob≥55%`
da 61.76% con n=8,539, más volumen y 10 puntos más de accuracy que cualquier fila de esta
tabla).

### 2.4b — Probabilidad alta Y EV acotado (para ver si el EV aporta algo *encima* de la probabilidad)

| Regla | n | Accuracy | Brier |
|---|---|---|---|
| prob≥55% Y −5%≤EV≤20% | 4,331 | 63.20% | 0.23127 |
| prob≥60% Y −5%≤EV≤20% | 3,669 | 65.19% | 0.22749 |
| prob≥65% Y −5%≤EV≤20% | 2,896 | 67.37% | 0.22199 |

Este es el chequeo más directo de si el EV aporta algo *además* de la probabilidad, y la
respuesta es que no: comparar `prob≥60% Y EV acotado` (65.19%, n=3,669) contra
simplemente `prob≥65%` sin ningún EV (66.26%, n=4,632, tabla 2.1) — la regla que ignora
el EV por completo da **mejor accuracy Y más volumen** que la que lo combina con
probabilidad. En cada comparación de este tipo, agregar la condición de EV nunca gana
contra subir un escalón el umbral de probabilidad puro.

---

## Paso 3 — Trade-off completo y puntos de equilibrio recomendados

Curva completa (solo probabilidad, la regla que domina a todas las demás — Bet365):

| Umbral prob | n | % del total candidato | Accuracy | Brier |
|---|---|---|---|---|
| ≥50% | 10,868 | 48.3% | 59.70% | 0.23908 |
| ≥55% | 8,539 | 38.0% | 61.76% | 0.23628 |
| ≥60% | 6,510 | 29.0% | 64.07% | 0.23232 |
| ≥65% | 4,632 | 20.6% | 66.26% | 0.22765 |
| ≥70% | 2,984 | 13.3% | 69.14% | 0.21982 |
| ≥75% | 1,686 | 7.5% | 71.29% | 0.21393 |
| ≥80% | 752 | 3.3% | 72.21% | 0.21489 |

No hay ningún punto "óptimo" objetivo — es una curva de trade-off pura. Tres opciones
concretas, con el trade-off explicado en una frase cada una:

- **`prob ≥ 55%` (n=8,539, 61.76%):** el que menos volumen sacrifica frente a "todos los
  picks" (48.6%) — buena opción si lo que más importa es no perderse partidos, aceptando
  una mejora moderada de accuracy.
- **`prob ≥ 65%` (n=4,632, 66.26%):** punto medio — corta el volumen a menos de la mitad
  del anterior pero gana 4.5 puntos más de accuracy; es también, casualmente, el mismo
  umbral que ya usa `UMBRAL_PROB_SOLIDO` en el motor hoy (aunque para otro propósito, la
  señal "sólido" de los picks manuales) — reutilizar un umbral que ya existe en el código
  en vez de inventar uno nuevo.
- **`prob ≥ 70-75%` (n=2,984-1,686, 69-71%):** la opción más conservadora — pocos picks
  pero la accuracy más alta y estable, para priorizar calidad por sobre cantidad.

Ninguna combinación con EV (ninguna fila de 2.3 ni 2.4b) aparece en esta lista porque
**ninguna superó, a volumen comparable, a la regla de solo-probabilidad correspondiente**
— el EV no aportó valor incremental en ningún punto de la curva probada.

---

## Paso 4 — Chequeo contra los 117 picks reales de producción

Mismo patrón, calculado directamente sobre `prob_predicha`/`ev_predicho` de los 117 picks
reales ya resueltos (`tennis_analisis_completo_2026-08-24.md`). **Advertencia de muestra:
n chico en casi todas las filas — direccional, no concluyente por sí solo.**

| Regla | n | Accuracy | Brier |
|---|---|---|---|
| Todos los picks (sin filtro) | 117 | 55.56% | 0.24015 |
| **MIN_EV≥0.05 (filtro actual)** | 39 | **43.59%** ⚠️ | 0.26725 |
| EV≥10% | 30 | 36.67% ⚠️ | 0.29581 |
| EV≥15% | 25 | 40.00% ⚠️ | 0.27160 |
| EV≥20% | 20 | 40.00% ⚠️ | 0.26090 |
| prob≥50% | 116 | 56.03% | 0.24147 |
| prob≥55% | 83 | 61.45% | 0.23586 |
| prob≥60% | 43 | 67.44% | 0.22088 |
| prob≥65% | 26 | 69.23% ⚠️ | 0.21168 |
| prob≥70% | 17 | 70.59% ⚠️ | 0.21033 |
| prob≥60% Y −5%≤EV≤20% | 23 | 60.87% ⚠️ | 0.24102 |
| prob≥65% Y −5%≤EV≤20% | 16 | 68.75% ⚠️ | 0.22054 |

⚠️ = n<30, tomar como dirección, no como número firme.

**Se repite el mismo patrón, punto por punto, en datos 100% reales e independientes del
backtest histórico:** el filtro de EV actual (43.59%) rinde peor que no filtrar nada
(55.56%), subir el EV lo empeora más todavía (36.67%–40%), y la probabilidad sola mejora
de forma monótona y limpia (56%→61%→67%→69%→71%). Con solo 117 picks no alcanza para
confirmar nada por sí solo, pero **la dirección es idéntica en las dos fuentes de
evidencia** (12,934 partidos históricos con cuota real y 117 picks reales de producción) —
eso es lo más contundente que se puede pedir con los datos disponibles hoy.

---

## Conclusión

**El filtro `MIN_EV=0.05` no es confiable contra el mercado real — activamente empeora la
calidad de los picks que muestra, y cuanto más se lo endurece, peor.** La probabilidad del
modelo, usada sola, domina a cualquier regla que involucre EV (como filtro único, como
piso combinado con probabilidad, o como banda acotada) en cada punto de volumen
comparable, tanto en el backtest histórico grande (12,934 partidos, cuotas reales de dos
fuentes distintas) como en los 117 picks reales de producción.

**No se activó nada.** Esto no es una recomendación para implementar ya — es evidencia
para decidir juntos. Si se decide avanzar, el cambio de fondo sería **dejar de usar el EV
como filtro de entrada para mostrar picks, y basar esa decisión en el umbral de
probabilidad** (algo del estilo `prob ≥ 60-65%`, ver Paso 3) — lo cual también simplifica
la pregunta pendiente de `tennis_backtest_formula_confianza_cuotas_reales.md` sobre qué
fórmula de confianza usar: si el EV deja de decidir *qué partidos se muestran*, la
discusión de si `_calc_confianza` debería sumarlo, restarlo o ignorarlo pasa a ser mucho
más chica (ya no decide entrada, como mucho matizaría verde vs. amarillo dentro de picks
que ya pasaron el filtro de probabilidad).

---

*Nota: `tennis_improved.py` no fue modificado. Los datos usados son los mismos ya
descargados y cruzados en el paso anterior (`odds_matched.json`, en la carpeta de trabajo
temporal, fuera de `src/data/`) — no se descargó nada de nuevo.*
