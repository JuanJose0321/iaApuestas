# Backtest de mejoras al motor de fútbol — XGBoost, mezcla y filtro de selección

**No se tocó `src/engines/football.py`, `src/core/model.py`, `app.py` ni
ningún archivo de producción.** Todo lo que sigue corrió en dos scripts
standalone nuevos en la raíz del repo (`backtest_football_variants.py` para
los Pasos 1-3 de este documento, reusando `backtest_football.py` del
diagnóstico anterior) — nada de esto está activado.

Punto de partida (`futbol_diagnostico_completo.md`): el ensemble de
producción (60% XGBoost + 40% Poisson) no le gana al mercado ni al favorito
ingenuo, y el Poisson solo (sin XGBoost) ya rendía mejor que el ensemble
completo.

---

## Paso 1 — Por qué el XGBoost diluye en vez de sumar

La metodología walk-forward en sí **no tiene fuga de información**: el
`split_temporal` de `src/core/model.py` ordena por fecha antes de separar
train/test, y las rolling stats de forma (`Home_Form_5`, etc.) ya vienen
shifteadas por partido (`src/core/features.py`) — nada de esto usa datos
futuros. El diagnóstico anterior ya lo confirmó indirectamente: nuestro
propio backtest walk-forward (reentrenando en cada frontera de temporada,
sin usar nunca el futuro) **ya usaba esa disciplina** y el ensemble seguía
rindiendo peor que el Poisson solo. El problema no es fuga de datos.

**El problema real es sobreajuste por falta de early stopping/regularización.**
`_entrenar_booster` (`src/core/model.py`) siempre entrena exactamente
**300 rondas fijas**, sin `eval_set` ni `early_stopping_rounds` — no hay
ninguna señal que frene el entrenamiento cuando el modelo empieza a memorizar
ruido en vez de aprender patrón real. Con solo 9 features simples (forma y
goles de los últimos 5 partidos + las 3 cuotas del propio partido), medimos
la brecha train/test en un fold representativo (train 2122-2425, test 2526,
mismo split que usa el walk-forward):

| | Log-loss | Accuracy |
|---|---|---|
| Train (in-sample) | 0.8635 | 59.82% |
| Test (out-of-sample) | 0.9932 | 52.75% |

Una brecha de **7 puntos de accuracy y 0.13 de log-loss** entre train y test
es sobreajuste claro para un modelo de solo 9 variables — el booster está
memorizando ruido específico del período de entrenamiento (rachas
particulares de equipos concretos) en vez de una relación que generalice.
Ese ruido, mezclado al 60% en el ensemble, es lo que diluye la señal limpia
que ya traía el Poisson (que no entrena nada, así que no puede sobreajustar).

**Variables**: sin cambios respecto al diagnóstico anterior — `Home_Form_5`,
`Away_Form_5`, `Home_GF_5`, `Away_GF_5`, `Home_GC_5`, `Away_GC_5`, `B365H`,
`B365D`, `B365A`. No hay nada mal calibrado en el paso de calibración
isotónica en sí (esa parte replica bien lo que hace sklearn) — el problema
está antes, en el booster crudo que la calibración isotónica recibe como
insumo.

### Corrección probada

Se armó una variante "XGBoost corregido": misma disciplina walk-forward por
temporada, pero con:
- **Early stopping real**, usando como validación el último 15% cronológico
  del propio período de entrenamiento (siempre antes de la temporada
  evaluada — no toca el futuro).
- Hiperparámetros más conservadores: profundidad 2 (vs 4), `min_child_weight=20`,
  `reg_lambda=5.0`, `eta=0.03` (vs sin regularización explícita y `eta=0.05`).

El número de rondas que eligió el early stopping en cada frontera de
temporada (70 a 222) confirma que 300 rondas fijas era demasiado en casi
todos los casos:

| Temporada evaluada | Rondas elegidas por early stopping |
|---|---|
| 2223 | 118 |
| 2324 | 70 |
| 2425 | 222 |
| 2526 | 164 |
| 2627 | 208 |

---

## Paso 2 — Comparación de variantes (walk-forward, n=7,008, temporadas 2223-2627)

| Variante | Accuracy | Brier | Log-loss | ¿Supera mercado en Acc **y** Brier? |
|---|---|---|---|---|
| **Mercado (vig-removed)** — referencia | 54.14% | 0.5767 | 0.9699 | — |
| Favorito (cuota más baja) — referencia | 54.14% | — | — | — |
| **Poisson solo (0% XGB)** | 54.10% | 0.5767 | 0.9700 | No |
| 80% Poisson / 20% XGB actual (sin corregir) | 54.00% | 0.5777 | 0.9716 | No |
| 50% Poisson / 50% XGB actual | 53.97% | 0.5811 | 0.9767 | No |
| 40% Poisson / 60% XGB actual (**mezcla de producción hoy**) | 53.94% | 0.5827 | 0.9791 | No |
| 20% Poisson / 80% XGB actual | 53.52% | 0.5867 | 0.9849 | No |
| XGB actual solo (100%, sin corregir) | 52.83% | 0.5916 | 0.9964 | No |
| 80% Poisson / 20% XGB corregido | 54.11% | 0.5767 | 0.9700 | No (empata con Poisson solo) |
| 50% Poisson / 50% XGB corregido | 53.95% | 0.5773 | 0.9709 | No |
| 40% Poisson / 60% XGB corregido | 53.88% | 0.5776 | 0.9715 | No |
| 20% Poisson / 80% XGB corregido | 53.94% | 0.5785 | 0.9731 | No |
| XGB corregido solo (100%) | 53.77% | 0.5796 | 0.9966 | No |

**La corrección del Paso 1 sí funciona** en el sentido de que reduce
drásticamente el daño: comparando a igual peso, `40% Poisson / 60% XGB`
pasa de 53.94%/0.5827 (sin corregir, la mezcla actual de producción) a
53.88%/0.5776 (corregido) — mejor Brier, prácticamente igual accuracy. Y
con poco peso de XGBoost (80/20), el corregido queda **empatado con el
Poisson solo** (54.11%/0.5767 vs 54.10%/0.5767) en vez de perder 0.14 puntos
como pasaba con el XGBoost sin corregir al mismo peso (54.00%/0.5777). O sea:
arreglar el sobreajuste elimina casi toda la dilución.

**Pero ninguna variante — ni siquiera el XGBoost corregido a distintos
pesos, ni Poisson solo — le gana al mercado.** El máximo que se alcanza es
un empate técnico con el mercado (Poisson solo y el blend 80/20 corregido
quedan clavados en la misma accuracy y el mismo Brier que el mercado, hasta
la tercera cifra decimal) — lo cual tiene sentido: el Poisson deriva sus
probabilidades de las propias cuotas del mercado, así que por construcción
no puede superarlo, solo igualarlo. El XGBoost corregido, aun sin
sobreajustar, tampoco aporta una ventaja real por encima de eso.

---

## Paso 3 — Decisión: ninguna variante gana

**Ninguna de las variantes probadas —incluida la corrección del Paso
1— supera al mercado real y al favorito ingenuo en accuracy Y Brier
score a la vez, que era el criterio acordado para considerar una variante
"ganadora".** El mejor resultado posible con los datos y features actuales
es *empatar* con el mercado (Poisson solo, o un blend con muy poco peso de
XGBoost corregido) — nunca superarlo.

Esto no es un problema de mala calibración ni de mala metodología de
entrenamiento (el Paso 1 y 2 ya lo corrigieron y no cambió la conclusión de
fondo): es que **las 6 variables de forma/goles de los últimos 5 partidos,
tal como están hoy, no contienen información que el mercado no tenga ya
incorporada en la cuota**. Corregir el sobreajuste evita que el XGBoost
*reste* valor, pero no le da al modelo una fuente de información nueva para
*sumar* valor por encima del mercado.

**Conclusión explícita: el motor de fútbol necesita trabajo de fondo
—features nuevas (algo que el mercado no vea: xG real de partido a partido,
lesiones/bajas, calendario/fatiga, contexto de la competición) y/o más
datos— antes de ser considerado usable para apostar plata real, en
Champions League o en cualquier otra competición. No se activa ningún
cambio en producción.**

---

## Paso 4 — Filtro de selección (EV vs probabilidad)

**No corresponde retestear esto todavía.** El Paso 4 estaba condicionado
explícitamente a que el Paso 3 encontrara una variante con ventaja real
sobre el mercado — no la encontró. Validar un criterio de selección de
picks (EV, probabilidad, o cualquier combinación) solo tiene sentido cuando
las probabilidades de base que ese filtro estaría seleccionando son
mejores que las del mercado; filtrar las salidas de un modelo que en el
mejor de los casos solo empata al mercado no puede generar una ventaja que
no existe en la fuente. El diagnóstico anterior ya mostró, de hecho, que ni
el filtro de EV actual ni un filtro de probabilidad solo dan ROI positivo
de forma robusta con el modelo tal como está — coherente con este hallazgo.

---

## Resumen de hallazgos

1. **Causa raíz identificada**: el XGBoost de producción sobreajusta por
   falta de early stopping (300 rondas fijas siempre, sin validación) —
   brecha de 7 puntos de accuracy entre train y test en el fold de prueba.
2. **La corrección (early stopping + regularización) funciona**: reduce
   casi a cero la dilución que el XGBoost le metía al Poisson, pero **no
   convierte al XGBoost en una fuente de ventaja real** — en el mejor caso,
   el modelo corregido con poco peso queda empatado con el Poisson/mercado.
3. **Ninguna de las 12 variantes probadas (2 métodos de entrenamiento × 6
   pesos de mezcla) supera al mercado real en accuracy y Brier a la vez.**
   El techo actual del motor, con las features que tiene hoy, es *empatar*
   con el mercado — no superarlo.
4. **No se retesteó el filtro EV vs probabilidad** porque el Paso 3 no
   encontró una base con ventaja real sobre la cual tuviera sentido hacerlo.
5. Nada de esto se activó en producción. La recomendación de fondo es
   invertir en features nuevas (xG real, lesiones, contexto de competición)
   y/o más datos antes de volver a intentar esto, no seguir ajustando pesos
   o hiperparámetros sobre las mismas 9 variables actuales.
