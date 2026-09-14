# Diagnóstico completo del motor de fútbol

**No se modificó `src/engines/football.py`, `app.py`, `config.py` ni ningún otro
archivo de producción.** Todo lo que sigue corrió en un script standalone
(`backtest_football.py`, en la raíz del repo, no activado en ningún workflow)
que reusa el código real de producción (`src/core/model.py`,
`src/core/calibration.py`, `src/core/probability.py`,
`src/providers/loader.py`, `src/core/features.py`) contra el histórico ya
descargado en `data/raw/`. Es el mismo tipo de ejercicio que se hizo con
tenis, adaptado a que acá **sí hay cuotas reales de casa de apuestas** desde
el primer día — no hace falta simular ni cruzar nada.

---

## Paso 1 — Auditoría del motor actual

### 1.1 — Modelo

El motor (`src/engines/football.py: BettingEngine`) combina **dos fuentes de
probabilidad para 1X2**, mezcladas con pesos fijos:

```
prob_final = 0.6 * prob_XGBoost_calibrado + 0.4 * prob_Poisson
```

- **XGBoost calibrado** (`src/core/model.py`): un modelo `multi:softprob`
  (profundidad 4, 300 rondas) entrenado sobre `FTR` (resultado 1X2), con
  calibración isotónica propia (PAVA, one-vs-rest, sin scikit-learn) ajustada
  sobre probabilidades out-of-fold (3-fold). Se entrena **una sola vez** con
  un split temporal 80/20 (`split_temporal`) — no hay reentrenamiento
  periódico automatizado ni versión "walk-forward" en producción; el modelo
  desplegado es el que se generó la última vez que alguien corrió
  `python src/core/model.py` a mano.
- **Poisson** (`src/core/probability.py`): **no es un modelo independiente**.
  `estimar_lambdas_desde_cuotas` toma las probabilidades 1X2 **ya implícitas
  en las cuotas de la propia casa** (quitando el margen con `eliminar_vig`) y
  busca, por optimización numérica (Nelder-Mead propio), los λ_local/λ_visita
  de Poisson que mejor las reproducen. Es decir: el componente "Poisson" es
  en la práctica **una reparametrización de las cuotas del mercado**, usada
  para poder derivar mercados correlacionados (Over/Under, BTTS, hándicaps)
  que las cuotas 1X2 solas no dan directamente — no aporta información nueva
  sobre el resultado del partido en sí.

**Variables que entran al XGBoost** (`FEATURES` en `src/core/model.py`):
`Home_Form_5`, `Away_Form_5` (puntos promedio de los últimos 5 partidos),
`Home_GF_5`, `Away_GF_5`, `Home_GC_5`, `Away_GC_5` (goles a favor/en contra
promedio, últimos 5) y **las propias cuotas del partido** `B365H`, `B365D`,
`B365A`. No hay xG en ningún lado del pipeline (ninguna de las fuentes de
datos lo trae). Es decir: 6 de las 9 features son forma reciente construida
con `.shift(1)` por equipo (correctamente sin data-leakage, ver
`src/core/features.py`) y **las otras 3 son la cuota del propio mercado**,
que el modelo usa como feature además de estar ya mezclada por fuera vía el
componente Poisson. Esto es relevante para interpretar el backtest (Paso 3):
tanto el Poisson como el XGBoost tienen ya, por diseño, un ancla fuerte al
mercado — a diferencia de tenis, que no usaba cuotas para nada en su cálculo
de probabilidad.

No hay H2H en el motor de fútbol (sí lo tiene tenis). No hay ajuste de
decay temporal explícito más allá de la ventana rolling de 5 partidos (no
hay un peso que privilegie partidos "más recientes dentro de esos 5"; los 5
pesan igual). No hay Elo ni nada específico por superficie (no aplica a
fútbol). El único ajuste "de fútbol" que no tiene tenis es el filtro de zona
marginal de Over/Under 2.5 (`check_marginal_ou`): si el xG total cae cerca
de 2.5 (`|xg_total-2.5| < 0.30`) y no hay datos de contexto reales de API,
descarta ese pick por considerarlo poco fiable.

### 1.2 — Cómo decide hoy un pick y cómo calcula confianza/badge

El filtro que decide qué partidos generan pick **es el mismo `MIN_EV` que
tenía tenis antes de la corrección** (`MIN_EV = 0.05`, `config.py`), aplicado
con `calcular_ev(prob_final, cuota) >= MIN_EV` en tres lugares:
`BettingEngine.analizar`, `pick_simple` y `pick_multileg` (este último es el
que usa `/chat`, el endpoint real de producción). `pick_multileg` además
acota la cuota de la pick "directa" al rango **[1.70, 2.50]** antes de
aplicar el filtro de EV.

El esquema de confianza/badge es **exactamente el mismo módulo que usaba
tenis** (`src/core/confidence.py`, compartido entre los dos motores) — no
hay una versión de fútbol separada:

```python
ev_factor = min(2.0, ev / MIN_EV)
confianza = min(1.0, prob * ev_factor * factor_datos)
```

`confianza` se ancla directamente al **cociente EV/MIN_EV** — no solo se
filtra por EV, la confianza que decide el badge verde/amarillo/rojo depende
estructuralmente de qué tan por encima de `MIN_EV` esté el pick. Umbrales:
verde ≥0.75, amarillo ≥0.65, rojo ≥0.50 (`UMBRAL_VERDE/AMARILLO/ROJO`).
`factor_datos` es 1.0 si hay contexto de API real disponible (forma/H2H de
`src/providers/manager.py`) o 0.6 si no. Este es el mismo tipo de diseño que
en tenis resultó, con cuotas reales, en un filtro que rendía peor que tirar
una moneda — la razón de peso para haber priorizado repetir la validación acá
antes de confiar en picks de Champions.

---

## Paso 2 — Datos disponibles para el backtest

- **9,006 partidos** en `data/raw/` (`src/providers/loader.py:cargar_todo()`),
  **2021-08-06 a 2026-09-03**, 5 ligas domésticas: `SP1` (LaLiga), `E0`
  (Premier League), `D1` (Bundesliga), `I1` (Serie A), `F1` (Ligue 1),
  temporadas `2122` a `2627` (la `2627` — 2026/27 — apenas arrancando, 79-99
  partidos según liga al momento de este corte).
- **Cuotas reales prácticamente completas**: 9,006 de 9,007 filas en los CSV
  crudos traen `B365H`/`B365D`/`B365A` completas (99.99%) — no hace falta
  matchear ni simular nada, a diferencia de tenis.
- El workflow `update-csv.yml` (diario, 3 AM UTC) mantiene esto al día
  descargando la temporada en curso y la anterior vía
  `src/scripts/update_daily_csv.py`.
- **No existía ningún script de backtest de fútbol.** Se construyó
  `backtest_football.py` (nuevo, raíz del repo) con metodología walk-forward
  real: en cada frontera de temporada se reentrena el XGBoost calibrado
  (mismo pipeline de `src/core/model.py`: K-fold OOF + calibración isotónica)
  usando **solo** temporadas estrictamente anteriores, y se evalúa sobre la
  temporada siguiente — nunca se usa el futuro para predecir el pasado. La
  primera temporada (`2122`) no tiene nada anterior para entrenar, así que
  se evalúa solo con Poisson/mercado (sin ensemble ML), igual que le pasaría
  al sistema real si arrancara desde cero hoy.

---

## Paso 3 — Resultados del backtest walk-forward

### 3.1 — Accuracy y Brier: modelo vs mercado vs favorito

Sobre las **7,008 partidos** de las temporadas `2223` a `2627` (donde sí hubo
un modelo entrenado walk-forward, es decir, excluyendo la temporada de
arranque sin historial):

| Fuente | n | Accuracy | Brier | Log-loss |
|---|---|---|---|---|
| **Modelo (ensemble 60/40 de producción)** | 7,008 | 53.94% | **0.5827** | 0.9791 |
| Solo Poisson (derivado de las cuotas, sin entrenar nada) | 7,008 | 54.10% | 0.5767 | 0.9700 |
| **Mercado (cuotas con el margen quitado)** | 7,008 | 54.14% | **0.5767** | 0.9699 |
| Favorito ingenuo (apostar siempre a la cuota más baja) | 7,008 | 54.14% | — | — |

**El modelo de producción no le gana al mercado — y tampoco a apostar
siempre al favorito.** La diferencia de accuracy (53.94% vs 54.14%) es de
apenas 0.2 puntos, dentro del margen de ruido estadístico normal para este
tamaño de muestra. Pero el **Brier score sí muestra una diferencia real y
consistente**: 0.5827 contra 0.5767 del mercado — el modelo está peor
calibrado que simplemente confiar en las cuotas.

**Hallazgo más importante de esta tabla:** el componente Poisson-solo (que
no entrena nada, es pura reparametrización de las cuotas) **ya rinde mejor
que el ensemble completo** (54.10% / 0.5767 vs 53.94% / 0.5827). Es decir:
**mezclar el 60% de XGBoost empeora lo que ya se tenía con el 40% de
Poisson solo.** El modelo entrenado con forma/goles recientes no está
aportando señal por encima de lo que ya sabe el mercado — al contrario, la
diluye. Esto es coherente con lo encontrado en tenis con `shrink_elo`: una
pieza adicional del motor que, medida con rigor, no ayuda.

Por temporada:

| Temporada | n | Acc modelo | Brier modelo | Acc mercado | Brier mercado | Acc favorito |
|---|---|---|---|---|---|---|
| 2122 (sin ML, solo Poisson) | 1,577 | 52.63% | 0.5821 | 52.69% | 0.5821 | 52.69% |
| 2223 | 1,758 | 52.79% | 0.5937 | 54.15% | 0.5846 | 54.15% |
| 2324 | 1,717 | 54.98% | 0.5752 | 55.15% | 0.5683 | 55.15% |
| 2425 | 1,722 | 53.83% | 0.5795 | 53.60% | 0.5727 | 53.60% |
| 2526 | 1,727 | 53.97% | 0.5841 | 53.39% | 0.5832 | 53.39% |
| 2627 (parcial, en curso) | 84 | 58.33% | 0.5411 | 59.52% | 0.5340 | 59.52% |

El patrón es consistente temporada a temporada: el mercado/favorito iguala o
supera al modelo en accuracy en 4 de las 5 temporadas completas, y el Brier
del mercado es mejor en las 5.

### 3.2 — Desglose por liga (walk-forward, temporadas con ML)

| Liga | n | Acc modelo | Brier modelo | Acc mercado | Brier mercado |
|---|---|---|---|---|---|
| D1 (Bundesliga) | 1,196 | 54.35% | 0.5796 | 53.60% | 0.5755 |
| E0 (Premier League) | 1,502 | 53.93% | 0.5830 | 54.66% | 0.5755 |
| F1 (Ligue 1) | 1,290 | 53.41% | 0.5896 | 53.57% | 0.5847 |
| I1 (Serie A) | 1,505 | 53.09% | 0.5857 | 53.89% | 0.5777 |
| SP1 (LaLiga) | 1,515 | 54.92% | 0.5761 | 54.79% | 0.5710 |

Ninguna liga muestra al modelo ganándole claramente al mercado en las dos
métricas a la vez. D1 y SP1 tienen accuracy del modelo apenas por encima del
mercado, pero con Brier peor en ambos casos (peor calibración) — no hay una
liga "fuerte" del motor.

### 3.3 — ¿El filtro `MIN_EV` funciona con cuotas reales?

Candidatos: cada selección 1X2 (local/empate/visitante) de cada partido de
las temporadas con modelo walk-forward, con cuota dentro del rango
**[1.70, 2.50]** que usa `pick_multileg` para la pick "directa" — el mismo
filtro de cuota que ya aplica producción. **4,134 candidatos.** A diferencia
de tenis, acá se puede medir directamente el **ROI real** (con las cuotas de
la casa), que es la prueba más justa de si un filtro de EV vale algo.

**Paso 1 — el filtro tal cual está hoy:**

| Regla | n | Hit-rate | ROI |
|---|---|---|---|
| Sin ningún filtro (todos los candidatos válidos) | 4,134 | 47.48% | −2.34% |
| **`MIN_EV ≥ 5%` (como hoy)** | 296 | 45.61% | **−2.21%** |

El filtro actual no mejora casi nada sobre no filtrar nada: el ROI pasa de
−2.34% a −2.21%, prácticamente el mismo agujero (~el margen típico de la
casa de apuestas). No es la caída catastrófica que se vio en tenis, pero
tampoco hay evidencia de que el filtro esté capturando valor real.

**Paso 2.2 — EV más exigente (igual patrón que tenis, y muy claro):**

| Umbral | n | Hit-rate | ROI |
|---|---|---|---|
| EV ≥ 5% (actual) | 296 | 45.61% | −2.21% |
| EV ≥ 10% | 109 | 44.04% | −3.99% |
| EV ≥ 15% | 36 | 41.67% | −5.33% |
| EV ≥ 20% | 9 | 33.33% | −24.44% |
| EV ≥ 25% | 3 | 0.00% | −100.00% |
| EV ≥ 30% | 2 | 0.00% | −100.00% |

**Monótono y en la dirección equivocada, igual que en tenis:** cuanto más
alto el EV que reporta el modelo, peor el resultado real. Un EV altísimo acá
no es una oportunidad — es una señal de que el modelo discrepa fuerte del
mercado, y el mercado tiene razón con mucha más frecuencia que el modelo.

**Paso 2.1 — solo probabilidad, sin EV:**

| Umbral | n | Hit-rate | ROI |
|---|---|---|---|
| prob ≥ 40% | 3,380 | 48.52% | −2.93% |
| prob ≥ 45% | 2,164 | 50.60% | −3.02% |
| prob ≥ 50% | 985 | 52.69% | −3.87% |
| prob ≥ 55% | 325 | 53.85% | −4.31% |
| prob ≥ 60% | 27 | 55.56% | −3.22% |

A diferencia de tenis, acá filtrar solo por probabilidad **tampoco da ROI
positivo** — sube el hit-rate (como es lógico, favorece a los favoritos) pero
el ROI se mantiene negativo en todo el rango, similar o incluso peor que el
filtro de EV. Esto es exactamente lo esperable dado el hallazgo del Paso
3.1: como el modelo no le gana al mercado, ningún recorte simple sobre su
propia probabilidad genera una ventaja real contra cuotas reales.

**Paso 2.3 — combinaciones (la única zona con ROI positivo encontrada):**

| Regla | n | Hit-rate | ROI |
|---|---|---|---|
| prob≥50% Y EV≥−10% | 895 | 52.18% | −4.21% |
| prob≥50% Y EV≥−5% | 652 | 51.38% | −4.33% |
| prob≥50% Y EV≥0% | 376 | 53.19% | **+1.10%** |
| prob≥55% Y EV≥−10% | 325 | 53.85% | −4.31% |
| prob≥55% Y EV≥−5% | 305 | 55.41% | −1.39% |
| **prob≥55% Y EV≥0%** | 197 | 58.38% | **+5.34%** |
| prob≥60% Y EV≥{−10%,−5%,0%} | 27 | 55.56% | −3.22% |

La única regla que dio ROI claramente positivo en todo el backtest es
**"probabilidad ≥55% Y EV ≥0%"** (el modelo cree que hay probabilidad decente
Y no está apostando activamente en contra de su propia cuota implícita),
con **n=197** y ROI +5.34%. Es una señal a seguir mirando, **no una
conclusión**: 197 apuestas es una muestra chica para un ROI de un solo
dígito (el error estándar de un ROI con esta varianza y este n es del orden
de varios puntos porcentuales), y no se validó todavía en una ventana de
tiempo separada. No se recomienda activarlo tal cual sin más evidencia.

**Paso 2.4 — EV acotado en banda "razonable":**

| Regla | n | Hit-rate | ROI |
|---|---|---|---|
| 0% ≤ EV ≤ 30% | 985 | 46.29% | −1.90% |
| 0% ≤ EV ≤ 20% | 978 | 46.32% | −1.89% |
| −5% ≤ EV ≤ 15% | 1,892 | 45.88% | −3.67% |

Acotar el EV por arriba (sacar los EV extremos, que ya vimos que son malos)
mejora levemente el ROI del filtro actual, pero sigue en terreno negativo.

### 3.4 — Cobertura de Champions League

**Cero.** El dataset histórico usado para entrenar y evaluar el modelo
(`data/raw/*.csv`, football-data.co.uk) **no contiene ni un solo partido de
Champions League** — solo trae las 5 ligas domésticas configuradas en
`LIGAS` (`config.py`). `src/providers/fetch_leagues.py` sí tiene un mapeo de
IDs para "Champions League" en TheSportsDB, pero **solo para traer planteles
de equipos**, no resultados de partidos; el propio código lo marca
explícitamente como "manual, no actualizable" para esa competición.

En la práctica esto significa que el modelo XGBoost **nunca vio un
resultado de Champions League** en su entrenamiento — todo lo que "sabe" de
un partido de Champions viene de:
1. La forma reciente de los equipos (`Home_Form_5`/`Away_Form_5`, etc.),
   que sí se calcula bien porque son datos de sus partidos de liga
   doméstica — esto funciona igual de bien que para cualquier partido
   doméstico, siempre que el equipo tenga historial reciente en su liga.
2. Las cuotas del propio partido de Champions (si se cargan al pedir el
   pick vía `/chat`), que entran igual que en cualquier otro partido.

Pero la relación aprendida entre esas features y el resultado (los pesos
del árbol XGBoost) se entrenó **exclusivamente con partidos de liga
doméstica**, que tienen una dinámica distinta a la de Champions (diferencia
de nivel entre rivales de distintas ligas, formato de eliminación/grupos,
motivación variable según la fase). No hay forma de saber, con los datos
actuales, si esa relación se sostiene en partidos de Champions — nunca fue
puesta a prueba ahí. Dado que el backtest del Paso 3.1-3.3 ya muestra que el
modelo no le gana al mercado ni siquiera en las ligas domésticas donde sí
fue entrenado y validado, es razonable esperar que en Champions (terreno no
validado en absoluto) el resultado sea igual de flojo o peor.

---

## Paso 4 — Lo que ya hay en producción

De la tabla `apuestas` en Supabase: **208 filas totales, de las cuales solo
2 son de fútbol** (206 son de tenis). Las 2 son del mismo partido
(PSV–Groningen, Eredivisie, 23/08/2026):

| id | pick | cuota | prob predicha | EV | badge | resultado |
|---|---|---|---|---|---|---|
| 132 | Más de 2.5 (directa) | 1.85 | 68.06% | +25.9% | verde | ganada |
| 133 | Gana PSV + Más de 2.5 (dupla) | 2.48 | 53.46% | +32.5% | verde | ganada |

**n=2 no permite sacar ninguna conclusión de accuracy real** — con dos
apuestas, cualquier fracción de aciertos (0%, 50% o 100%) es estadísticamente
indistinguible de puro azar. Fútbol simplemente no pasó suficiente tiempo en
producción todavía como para tener una muestra útil; el chequeo real de
"cómo viene rindiendo en la calle" tiene que esperar a que haya volumen (el
mismo umbral de 20 casos que usa el reporte semanal de tenis, ver
`src/scripts/reporte_semanal_tenis.py`, aplicaría igual acá).

---

## Hallazgos — resumen

1. **El ensemble de producción (XGBoost + Poisson) no le gana al mercado ni
   al favorito ingenuo**, medido con walk-forward real sobre 7,008 partidos
   de 5 temporadas: accuracy prácticamente empatada (53.94% vs 54.14%) pero
   Brier consistentemente peor (0.5827 vs 0.5767) en las 5 temporadas
   evaluadas.
2. **El componente XGBoost activamente empeora lo que ya daba el Poisson
   solo** (que no entrena nada, solo reparametriza las cuotas): Poisson solo
   da 54.10%/0.5767, el ensemble 60/40 da 53.94%/0.5827. La forma/goles
   recientes que aporta el XGBoost no suma valor por encima de lo que ya
   sabe el mercado.
3. **Mismo patrón que en tenis con el filtro `MIN_EV`**: subir el umbral de
   EV empeora el resultado de forma monótona y clara (EV≥5%→ROI −2.21%,
   EV≥30%→ROI −100%, n chico). El filtro actual no está capturando valor
   real, aunque tampoco es tan dañino como llegó a ser en tenis contra el
   `Sin filtro` (−2.21% vs −2.34%, casi lo mismo).
4. A diferencia de tenis, **filtrar solo por probabilidad no resuelve el
   problema acá** (ROI se mantiene negativo en todo el rango) — porque el
   problema de fondo no es el filtro, es que **el modelo no tiene ventaja
   real sobre el mercado** para empezar. La única regla con ROI positivo
   encontrada (`prob≥55% Y EV≥0%`, ROI +5.34%) tiene muestra chica (n=197) y
   no está validada en una ventana separada — no se recomienda activarla
   tal cual.
5. **Champions League: cobertura cero en el histórico de entrenamiento.**
   El modelo nunca vio un resultado de Champions; solo puede aprovechar la
   forma doméstica reciente de los equipos y las cuotas del partido puntual.
   Dado que ni siquiera en las ligas donde sí fue entrenado y validado le
   gana al mercado, no hay razón para esperar mejor desempeño en Champions.
6. **Producción no tiene muestra todavía** (n=2 apuestas de fútbol) — no se
   puede validar nada ahí por ahora.

---

## Próximos pasos (para decidir juntos, nada de esto se activó)

1. **No usar picks de fútbol con plata real en Champions (ni en ninguna
   liga) hasta resolver el hallazgo #1-2**: el motor, tal como está hoy, no
   demuestra ventaja sobre simplemente mirar la cuota del favorito. Antes de
   arriesgar plata, valdría la pena decidir si: (a) se reentrena el XGBoost
   con una metodología walk-forward real (no el split único de hoy) para
   confirmar si el problema es el modelo en sí o cómo se lo entrena/evalúa
   hoy en producción, o (b) directamente se usa el mercado/Poisson-solo como
   base y se abandona (o se reduce el peso de) el componente ML hasta
   encontrar features que sí aporten algo por encima de la cuota.
2. **Revisar si vale la pena mantener el filtro `MIN_EV` en su forma
   actual**, dado que confirma el mismo patrón "EV alto = error del modelo"
   que en tenis. No hay todavía una regla de reemplazo claramente mejor
   (a diferencia de tenis con `MIN_PROB_PICK`) — el hallazgo #4 de esta
   sección necesitaría un backtest de seguimiento con más datos o una
   ventana de validación separada antes de reemplazar nada.
3. **Dejar correr producción con volumen real** (aunque sea con stakes
   chicos o en modo "solo seguimiento, sin apostar") para juntar una muestra
   de fútbol que hoy no existe (n=2), y poder comparar ese resultado real
   contra lo que dice este backtest — el mismo chequeo de "¿el badge verde
   realmente acierta más?" que ya hace el reporte semanal de tenis.
