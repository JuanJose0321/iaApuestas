# MLB — Diagnóstico de arquitectura, fuentes de datos, diseño y backtest

**No se tocó nada de producción.** Todo lo que sigue es investigación,
diseño y un backtest standalone (`backtest_mlb.py`, raíz del repo, no
importa nada de `src/engines/` ni `src/providers/`, no escribe en
`apuestas` ni en ningún JSON de config). MLB no existe todavía en la app —
nada de esto se activó ni se conectó a la UI.

---

## Paso 1 — Arquitectura existente (el patrón a calcar)

Tenis y fútbol comparten estructura de carpetas pero **cada uno decidió su
propia fórmula de confianza y su propio criterio de selección con
evidencia propia** — no hay una fórmula "genérica" que MLB deba heredar
por defecto. Esto importa mucho para el Paso 5: la decisión de MLB tiene
que salir de su propio backtest, igual que salió de tenis y de fútbol por
separado.

| Pieza | Tenis (`tennis_improved.py`) | Fútbol (`football.py` + `app.py`) |
|---|---|---|
| Modelo de probabilidad | Elo dinámico + forma (ensemble 70/30), todo en una clase (`TennisImprovedEngine`) | XGBoost calibrado (60%) + Poisson derivado de las cuotas (40%), en `BettingEngine` |
| Constantes de selección | `MIN_PROB_PICK = 0.60` — **local al módulo del engine**, no en `config.py` | `MIN_EV` — sí está en `config.py` (compartido con tenis solo nominalmente; tenis dejó de usarlo para filtrar) |
| Confianza | `certeza = abs(prob - 0.5) * 2.0` (distancia a 50/50), propia del engine, con `UMBRAL_VERDE=0.50`/`UMBRAL_AMARILLO=0.20` recalibrados **en la escala de certeza**, no de probabilidad | `confianza = prob * factor_datos` para picks individuales y para combinadas (`src/core/confidence.py`, compartido), con `UMBRAL_VERDE=0.75`/`UMBRAL_AMARILLO=0.65`/`UMBRAL_ROJO=0.50` **en escala de probabilidad** |
| Por qué ese criterio | Validado contra 12,934 partidos reales (`tennis_validacion_filtro_ev.md`): EV daba ~40% de accuracy, probabilidad subía monótono hasta 71%+ | EV se auditó igual (`futbol_diagnostico_completo.md`) pero el resultado fue "el modelo no le gana al mercado" — no se activó ningún cambio de criterio |
| Proveedor de datos históricos | `src/providers/tennis_data_loader.py` + JSON pre-calculados (`src/data/tennis_elo_ratings.json`, `tennis_h2h.json`) actualizados por `calibrate_tennis_elo.py` | `src/providers/loader.py` (CSV de football-data.co.uk) + `src/core/features.py` (rolling stats) |
| Wiring API | `POST /api/analizar_tenis` en `app.py` → `_get_tennis_engine()` (singleton) → `engine.analizar(...)` → logueo en `predicciones_tenis` (Supabase) | `POST /chat` en `app.py` → `_get_football_engine()` → `eng.pick_multileg(...)` → clasificación en `_clasificar_picks` → logueo en `apuestas` al confirmar |
| Frontend | Sección de tenis en `templates/index.html`, JS propio | Sección de fútbol, dropdown de liga/equipos vía `/api/teams` |
| Reporte de seguimiento | `src/scripts/reporte_semanal_tenis.py` + workflow lunes | (pendiente para fútbol, no forma parte de este documento) |

**Conclusión para MLB**: mismo patrón de carpetas (`src/engines/mlb.py`,
`src/providers/mlb_data_loader.py` o similar, ruta `/api/analizar_mlb` en
`app.py`, sección propia en el frontend, `reporte_semanal_mlb.py` más
adelante) — pero **ni la fórmula de confianza ni el criterio EV/probabilidad
se heredan de tenis o de fútbol sin evidencia propia**. Nada de esto se
implementó todavía (fuera de alcance de este prompt).

---

## Paso 2 — Fuentes de datos

### 2.1 — Resultados históricos de partidos: Retrosheet

Real, gratis, sin API key. `retrosheet.org/downloads/csvdownloads.html`
publica game logs en CSV desde 1871 hasta la temporada más reciente
(161 campos por partido, incluye carreras por equipo, fecha, local/visita
y, según la guía de campos de Retrosheet, **abridores de cada equipo** —
relevante para el Paso 3. No se descargó ni parseó en este pase (ver
"Qué falta" al final) — se confirmó que la fuente existe y es gratuita,
pero la integración de abridores queda como trabajo pendiente concreto,
no como algo ya construido.

### 2.2 — Cuotas históricas reales: sportsbookreviewsonline.com está caído

**El sitio original ya no responde**: confirmado con `curl` (no solo
WebFetch) que `sportsbookreviewsonline.com` devuelve `404` incluso en la
raíz del dominio (detrás de Cloudflare, no es un bloqueo temporal tipo
503 como vimos con football-data.co.uk) — probablemente discontinuado.

**Alternativa real que sí funcionó**: un mirror en GitHub
(`github.com/FinnedAI/sportsbookreview-scraper`, fork de
`flancast90/sportsbookreview-scraper`) trae un dataset ya scrapeado del
mismo sitio, `data/mlb_archive_10Y.json` (18.2 MB), que se descargó y
verificó en este pase:

- **25,597 partidos, temporadas 2011-2021** (2020 correctamente truncada a
  949 partidos — la temporada COVID de 60 juegos, buena señal de que el
  dato es real y no sintético).
- **Moneyline (open/close) y over/under (open/close): 100% completos.**
- **Run line (spread): 100% completo desde 2014 en adelante, 0% antes**
  (football-data-style: hay que cortar el rango de evaluación por mercado).
- **Limitación real: no llega a 2022-2026.** Faltan ~5 temporadas
  recientes (incluida la actual). Para un backtest de metodología (¿el
  enfoque funciona?) esto no es un problema — para confiar en el modelo
  con la composición de equipos/reglas actuales (pitch clock desde 2023,
  por ejemplo) hay que conseguir esas temporadas después, con otra fuente.
- **Limitación real de formato**: el archivo trae **una sola cuota de
  over/under** (no cuotas separadas para "over" y "under"), así que no se
  puede reconstruir la probabilidad implícita real del mercado de
  totales — solo aproximarla asumiendo simetría (ver Paso 4, sección de
  limitaciones).
- **Calidad de datos, dos problemas reales encontrados y corregidos**:
  1. Nombres de equipo inconsistentes: 6 códigos abreviados sin ambigüedad
     (`SDG`→Padres, `SFO`→Giants, `TAM`→Rays, `KAN`→Royals, `CUB`→Cubs,
     `BRS`→Red Sox) que se mapearon a nombre canónico, y **un código
     ambiguo real** (`LOS`, ~1,176 partidos entre 2011-2017) que identifica
     indistintamente a Dodgers O Angels sin forma de diferenciarlos en este
     dataset — se descartaron esos partidos en vez de adivinar.
  2. **2,538 partidos (~10% del total) con `home_final == away_final`** —
     el béisbol no tiene empates, así que es un artefacto de scraping
     (columnas desalineadas). Se descartaron. Quedan **21,874 partidos
     limpios**, todavía una muestra grande.

### 2.3 — Temporada en curso: MLB Stats API

Confirmado: `statsapi.mlb.com` es gratis, oficial, **sin API key**, con
endpoints de calendario, rosters, standings y stats por jugador. Sirve
para roster/calendario vigente cuando llegue el momento de construir el
proveedor de producción — no hizo falta usarlo en este backtest (que es
100% histórico).

### Conclusión del Paso 2

**Sí alcanza para un backtest walk-forward serio**: 21,874 partidos
limpios en 11 temporadas es un volumen comparable o mayor al usado en los
backtests de tenis y fútbol. La limitación real no es de volumen sino de
(a) que no llega a la temporada actual, y (b) que la fuente de over/under
no separa las dos cuotas del mercado.

---

## Paso 3 — Diseño propuesto (sin implementar en producción)

### Moneyline

**Opción base (la que se backtesteó en el Paso 4): Elo de equipo puro.**
Igual esqueleto que el Elo de tenis (`src/core/tennis_elo.py`): rating por
equipo, actualización tras cada partido, ventaja de local sumada al rating
del local antes de calcular la probabilidad logística. Usé las constantes
históricas de los modelos Elo de MLB de FiveThirtyEight (K=4,
ventaja de local=24 puntos Elo) como punto de partida razonable, no
calibradas contra este dataset — un ajuste fino de K y de la ventaja de
local es trabajo pendiente concreto si se sigue con esto.

**Mejora candidata (no implementada, evaluada en el Paso 4): rating de
abridor.** El pedido preguntaba si conviene incorporarlo ya. La evidencia
del propio backtest (ver Paso 4) es clara: el Elo de solo equipo pierde
contra el mercado por casi 5 puntos de accuracy, con una diferencia
enorme en términos estadísticos (~9 desvíos estándar, no es ruido). En
béisbol el abridor explica una fracción grande de la varianza de un
partido puntual (mucho más que un solo jugador en fútbol) y el mercado sí
lo tiene en cuenta al fijar la cuota del día — es la explicación más
probable del hueco. **Recomendación: no vale la pena seguir puliendo el
Elo de solo equipo; el próximo paso de valor real es sumar abridor.**
Retrosheet trae los abridores por partido (Paso 2.1) — la propuesta
concreta sería un Elo/rating simple por pitcher (mismo mecanismo que el
de equipo, actualizado con runs permitidas o con el resultado del
partido) blendeado con el Elo de equipo (70/30 o a calibrar), en el mismo
espíritu que tenis blendea Elo+forma. Esto queda como trabajo futuro, no
implementado en este pase.

### Over/Under de carreras

Matriz conjunta de Poisson (mismo mecanismo que `src/core/probability.py`
en fútbol), con λ_local/λ_visita estimados por el clásico "ataque ×
defensa ÷ promedio de liga" — acá con tasas de anotación/permitidas
rolling (ventana de 20 partidos) en vez de goles. Es el mismo patrón que
ya usa fútbol, solo cambiando goles por carreras.

**Caveat real de este enfoque, a validar**: la distribución de carreras
en béisbol está documentada como *sobredispersa* respecto de Poisson
(varianza > media) — a diferencia de los goles de fútbol, donde Poisson
ajusta razonablemente bien. El backtest de este pase usó Poisson puro
como baseline rápido (ver resultados); si se sigue con esto, una
Binomial Negativa sería el reemplazo natural a probar antes de descartar
el enfoque completo.

### Run line

Derivada de la misma matriz de Poisson de carreras: `P(diferencia_local >
-spread_local)`, sumando las celdas de la matriz donde se cumple —
exactamente el mismo principio que usa fútbol para derivar Over/Under y
BTTS de la misma matriz que ya generó para 1X2 (una sola distribución
conjunta, varios mercados derivados). No hace falta un modelo aparte.

---

## Paso 4 — Backtest walk-forward (resultados completos)

Metodología: Elo y tasas de anotación se actualizan partido a partido en
orden cronológico; la predicción de cada partido usa solo información
anterior a ese partido (nunca el resultado del propio partido ni de
partidos futuros). Burn-in de 2 temporadas (2011-2012) antes de evaluar
moneyline/over-under; run line se evalúa desde 2014 (primera temporada
con spread en los datos), con el Elo/tasas ya "calentados" desde 2011.

**Dos bugs reales encontrados y corregidos durante este mismo backtest**
(se documentan por transparencia, no se escondieron): (1) la baseline de
"favorito del mercado" al principio comparaba contra la variable
equivocada (daba 47.9%, un número sin sentido — corregido, ahora coincide
exactamente con la accuracy del mercado, como matemáticamente tiene que
ser); (2) la cuota de over/under no se estaba pasando al comparador de
mercado (usaba un valor sintético fijo de -110 para todos los partidos en
vez de la cuota real de cada uno) — corregido.

### Moneyline (n=17,769 partidos, 2013-2021)

| Fuente | Accuracy | Brier |
|---|---|---|
| Modelo (Elo de equipo puro) | 50.71% | 0.2524 |
| **Mercado (vig-removed)** | **55.37%** | **0.2456** |
| Favorito del mercado | 55.37% | — |

**El modelo pierde contra el mercado en las dos métricas, y por mucho.**
Diferencia de accuracy: 4.66 puntos porcentuales, con un error estándar
combinado de ~0.53pp — una diferencia de casi 9 desvíos estándar, nada
que se explique por ruido de muestra. Coherente con la hipótesis del
Paso 3: sin abridor, el modelo le falta la señal más importante que sí
tiene el mercado.

### Over/Under de carreras (n=16,942 partidos, 2013-2021)

| Fuente | Accuracy | Brier |
|---|---|---|
| Modelo (Poisson de carreras) | 52.48% | 0.2836 |
| "Mercado" (ver limitación abajo) | 51.14% | 0.2500 |

**Esta comparación NO es una comparación real contra el mercado.** El
dataset solo trae una cuota de over/under combinada (no separa "cuota de
over" de "cuota de under"), así que la única forma de estimar la
probabilidad "de mercado" con ese dato es asumir que el over y el under
pagan lo mismo — lo cual matemáticamente da 50.0% siempre, para
cualquier partido, sin importar cuál sea la cuota real. La fila
"Mercado" de esta tabla es en los hechos "accuracy de adivinar siempre
'over'" (51.14% ≈ la fracción real de partidos que terminaron over en la
muestra), no una lectura real de qué tan bien calibrado está el mercado.
**No se puede concluir nada todavía sobre si el modelo le gana al
mercado real de totales** — hace falta una fuente con cuotas de over y
under por separado antes de poder decirlo.

### Run line (n=15,693 partidos, 2014-2021)

| Fuente | Accuracy | Brier |
|---|---|---|
| Modelo (Poisson de carreras) | 54.73% | 0.2824 |
| **Mercado (vig-removed)** | **54.03%** | **0.2486** |

Acá sí es una comparación real (hay cuota de local y de visita por
separado en el spread). El modelo tiene una ventaja de accuracy de 0.70pp
— con error estándar combinado de ~0.56pp, **no es estadísticamente
significativo** (~1.25 desvíos estándar, muy dentro del rango de ruido).
Además el Brier del modelo es peor (0.2824 vs 0.2486) — la misma señal
mixta que ya vimos en fútbol (accuracy ligeramente mejor, calibración
peor): no alcanza para decir que hay ventaja real.

### ROI real siguiendo siempre el lado que favorece el modelo (cuotas reales, stake=1 unidad)

| Mercado | n | ROI |
|---|---|---|
| Moneyline | 17,769 | +2.37% |
| Over/Under | 16,942 | +0.67% |
| Run line | 15,693 | +2.99% |

**Este resultado hay que mirarlo con desconfianza, no como buena noticia.**
Un ROI positivo en moneyline es directamente inconsistente con que el
modelo pierda contra el mercado por casi 5 puntos de accuracy y 9 desvíos
estándar en la tabla de arriba — la explicación más plausible es
varianza de una sola corrida de backtest (los pagos de moneyline no son
±1 unidad parejo, así que el ROI tiene una desviación estándar mucho más
grande de lo que sugiere n=17,769 "apuestas"), no una señal real. No se
tomó como evidencia de nada — se reporta por transparencia y para dejar
constancia de que, antes de confiar en cualquier ROI positivo futuro con
este motor, hace falta un intervalo de confianza de verdad (bootstrap),
no un solo número.

---

## Paso 5 — Decisión sobre el criterio de selección: no corresponde todavía

**Ningún mercado mostró una ventaja real y robusta sobre el mercado en
accuracy Y Brier a la vez** (el mismo criterio bidireccional que ya
usamos en fútbol):

- Moneyline: pierde claramente en ambas métricas.
- Run line: la ventaja de accuracy no es significativa, y pierde en Brier.
- Over/Under: la comparación no es válida todavía (falta de datos de
  mercado separados) para sacar ninguna conclusión.

**Por lo tanto, siguiendo la misma disciplina que en fútbol: no se probó
EV vs. probabilidad como criterio de selección para MLB.** No tendría
sentido optimizar el filtro de un modelo que todavía no demuestra ventaja
de base. Esta decisión queda pendiente hasta que exista una variante de
moneyline con abridor (o cualquier otra mejora) que sí le gane al mercado.

---

## Qué falta antes de considerar esto para producción

1. **Rating de abridor para moneyline** — la mejora de mayor impacto
   esperado, según la propia evidencia de este backtest. Requiere
   descargar y parsear los game logs de Retrosheet (no se hizo en este
   pase) para extraer abridores por partido, y diseñar cómo blendearlo
   con el Elo de equipo.
2. **Cuotas de over/under separadas** (no combinadas) para poder evaluar
   ese mercado contra un mercado real, no contra una baseline de 50/50.
3. **Datos 2022-2026** — el dataset usado termina en 2021; hace falta una
   fuente que cubra hasta la temporada actual antes de confiar en
   cualquier modelo con la composición de equipos y reglas de hoy.
4. **Binomial Negativa en vez de Poisson** para carreras, si se quiere
   afinar la calibración de Over/Under y Run line (el Poisson puro
   subestima la dispersión real de carreras en béisbol).
5. **Validación estadística más rigurosa de cualquier ROI positivo**
   (bootstrap, no un solo número) antes de tomarlo como señal real —
   ver el caso de este mismo backtest, donde el ROI positivo de
   moneyline contradice la accuracy/Brier y no debe creerse sin más.
6. Nada de esto se conecta a producción hasta que el punto 1 (o cualquier
   otra mejora) le gane al mercado con evidencia igual de sólida a la que
   ya exigimos en tenis.

**Archivo de datos usado**: `data/raw/mlb_odds_2011_2021.json` (18.2 MB,
descargado de un mirror en GitHub de datos de sportsbookreviewsonline.com,
ver Paso 2.2) — vale la pena decidir si se commitea al repo o se deja
fuera de git (es un archivo de terceros, no generado por este proyecto,
y bastante pesado para el historial de git).

---

## Ronda 2 — Rating de abridor, Binomial Negativa y backtest ampliado

Siguiendo la recomendación del cierre de la Ronda 1 ("el próximo paso de
valor real es sumar abridor"), se atacaron en orden los puntos 1-4 de "Qué
falta". El punto 1 (abridor) llevó a un hallazgo que cambió el enfoque de
todo lo demás — se documenta primero porque condiciona la lectura del
resto.

### Paso 1a — Hallazgo crítico: el cruce Retrosheet ↔ cuotas no es confiable

Retrosheet publica game logs gratis, sin API key, con abridores por
partido (`retrosheet.org/gamelogs/gl{temporada}.zip`) — confirmado que
cubre **2011 hasta 2025 completo** (más años que el dataset de cuotas, que
termina en 2021). El plan original era cruzar cada partido del dataset de
cuotas con su fila de Retrosheet por (fecha, equipo local, equipo
visitante) para pegarle el abridor de cada lado.

**Ese cruce resultó no confiable — se verificó con cuatro chequeos
independientes, no fue una sola señal aislada:**

1. **Coincidencia exacta por (fecha, local, visitante)**: revisando las
   11 temporadas completas contra Retrosheet, **0.0%** de las filas del
   dataset de cuotas coincide con el partido real que Retrosheet registra
   para esa fecha exacta con esos dos equipos.
2. **Aflojando a "¿ese resultado exacto existió en algún momento de esa
   temporada?"** (mismos equipos, mismo marcador, sin importar la fecha):
   solo **4.7%** coincide.
3. **Aflojando más, a "¿esos dos equipos se enfrentaron alguna vez esa
   temporada?"** (sin importar fecha ni marcador): **86.5%** — por encima
   de lo esperable por azar (con 30 equipos y calendario real, adivinar al
   azar rondaría 46-50%), lo cual sugiere que la identidad de los equipos
   sí suele ser correcta, pero la fecha y el marcador puntual pegados a
   esa fila no lo son.
4. **Causa raíz identificada en el código fuente del scraper** (el mismo
   mirror de GitHub, `flancast90/sportsbookreview-scraper`): la función
   `_to_schema()` arma cada partido emparejando una fila "visitante" con
   la fila siguiente asumida "local" (`_pairwise`), asumiendo alternancia
   estricta. Ese supuesto se rompe en algún punto de la tabla original de
   sportsbookreviewsonline.com y arrastra el desalineamiento para el
   resto de la temporada. Como el sitio original está caído (404,
   confirmado en la Ronda 1), **no se puede volver a scrapear para
   corregirlo** — el error ya quedó "cocinado" en el único artefacto
   disponible (`data/mlb_archive_10Y.json` del mirror).

**Se intentó reparar el cruce** (agrupar por par de equipos dentro de la
temporada, emparejar en orden de aparición dentro del grupo cuando la
cantidad de partidos de Retrosheet y de filas de cuotas coincide) y **la
reparación falló su propio chequeo de validación**: sobre el subconjunto
reparado (2,190 partidos, 9.0% de cobertura), el favorito de mercado
acertó apenas **49.95%** — prácticamente una moneda, cuando un mercado de
moneyline real y bien emparejado ronda 55%. Eso confirma que ni siquiera
dentro de un mismo par de equipos el orden de aparición en el JSON
preserva la cronología real. **La reparación se descartó — no se usa en
ningún resultado de este documento.**

**Buena noticia parcial, que sí se pudo confirmar**: cada fila del
dataset de cuotas **es internamente consistente en sí misma** (el
equipo, su marcador y su cuota pertenecen genuinamente al mismo partido
real, aunque no sepamos con certeza cuál). Se verificó con el mismo tipo
de chequeo del Paso 6 de la Ronda 1: usando *solo* los campos de cada
fila (sin cruzar con nada externo), el favorito de mercado acierta
**54.96%** sobre las 11 temporadas — un número realista de mercado real,
consistente con el 55.37% ya reportado en la Ronda 1. Y el orden original
de scrapeo (antes de ordenar por fecha) resultó **100% monótono no
decreciente en el campo fecha** en todas las temporadas revisadas — es
decir, aunque la fecha exacta de una fila puntual pueda estar mal
etiquetada, la *secuencia* cronológica gruesa sí se preserva. Conclusión
práctica: **el backtest de moneyline/run line de la Ronda 1 sigue siendo
válido como comparación modelo-vs-mercado** (no se retractan esos
números), pero **cruzarlo con una fuente externa fila por fila (como
Retrosheet) no es seguro** — por eso este dataset no se tocó para el
rating de abridor.

### Paso 1b — Rating de abridor, sin cruzar cuotas (`backtest_mlb_pitcher.py`)

Como Retrosheet ya trae equipos, marcador **y abridores** en la misma
fila (no hace falta cruzar nada), se armó un backtest walk-forward
separado que compara Elo de solo equipo contra Elo de equipo + abridor,
prediciendo el **resultado real** de Retrosheet — sin cuotas, sin
mercado, sobre las 15 temporadas completas 2011-2025 (burn-in 2011-2012).

**Diseño del rating de abridor**: mismo mecanismo de Elo que el de
equipo (actualización logística tras cada resultado), pero por pitcher
abridor en vez de por equipo, con `K=3.0` (más chico que el `K=4.0` de
equipo — un abridor tiene ~30-33 aperturas por temporada contra ~162
partidos por equipo, señal más ruidosa). Se combina con el Elo de equipo
sumando el desvío del abridor respecto del promedio (1500), ponderado:
`elo_combinado = elo_equipo + 0.30 × (elo_abridor − 1500)` — el mismo
70/30 equipo/abridor que había quedado propuesto en el Paso 3 de diseño
de la Ronda 1. Ni el peso (0.30) ni el K del abridor (3.0) se calibraron
contra este dataset — son constantes razonables, igual criterio que ya
se usó para el K y la ventaja de local del Elo de equipo (evita
sobreajuste a esta muestra puntual).

**Cobertura**: 100% de los 30,054 partidos evaluados (2013-2025) tienen
ambos abridores identificados en Retrosheet — no hubo que descartar nada
por dato faltante.

| Variante | Accuracy | Brier |
|---|---|---|
| Solo equipo (Elo) | 56.39% | 0.2439 |
| Equipo + abridor (Elo) | 56.60% | 0.2437 |
| **Diferencia** | **+0.22pp** | **−0.0002** |

La diferencia es chica pero **estadísticamente real**: bootstrap (5,000
remuestreos) da un intervalo de confianza 95% de accuracy de
**[+0.02pp, +0.41pp]** (no cruza cero) y de Brier de
**[−0.00026, −0.00006]** (tampoco cruza cero). Se repitió el barrido con
varias combinaciones de peso (0.15/0.30/0.50/1.0) y K del abridor
(2/3/5) por transparencia (no para elegir la mejor): **todas** las
combinaciones probadas dieron una mejora positiva de accuracy, entre
+0.10pp y +0.22pp — la señal es consistente y no depende de un ajuste
fino puntual.

**Lectura honesta**: el abridor sí aporta señal real por encima del Elo
de equipo, en la dirección que predijo la Ronda 1 — pero con este diseño
tan simple (Elo actualizado por resultado del partido, no por carreras
permitidas atribuidas al pitcher) el aporte es modesto, muy lejos de
cerrar por sí solo la brecha de ~4.7 puntos porcentuales contra el
mercado real que se documentó en la Ronda 1. Eso es esperable: un Elo por
"quién ganó" reparte crédito entre abridor, bullpen y ofensiva por igual,
mientras que el mercado seguramente usa señales más ricas del abridor
(ERA reciente, WHIP, matchup vs. bateadores zurdos/derechos). Nota
importante de honestidad epistémica: **esta comparación no valida contra
el mercado real** (por el problema del Paso 1a) — solo confirma que el
abridor mejora la predicción del ganador *frente al modelo de solo
equipo*, no que cierre la brecha frente al mercado.

### Paso 2 — Binomial Negativa vs. Poisson para carreras (`backtest_mlb.py`)

Se agregó una Binomial Negativa con el mismo mecanismo que la matriz de
Poisson existente (mismas λ de ataque×defensa rolling), pero con
dispersión `r` estimada walk-forward (Welford, sin mirar el futuro) a
partir de las carreras reales anotadas hasta ese punto del backtest
(`var = mean + mean²/r`; Poisson es el caso límite `r→∞`). **`r` final
sobre toda la muestra: 3.5** — confirma con evidencia propia la
sospecha de la Ronda 1: las carreras de béisbol están claramente
sobredispersas respecto de Poisson (un `r` chico = mucha sobredispersión;
Poisson puro equivaldría a `r` gigante).

| Mercado | Distribución | Accuracy | Brier |
|---|---|---|---|
| Over/Under (n=16,942) | Poisson | 52.48% | 0.2836 |
| Over/Under (n=16,942) | **Binomial Neg.** | 52.01% | **0.2626** |
| Run line (n=15,693) | Poisson | 54.73% | 0.2824 |
| Run line (n=15,693) | **Binomial Neg.** | **55.67%** | **0.2615** |

Binomial Negativa gana en calibración (Brier) en los dos mercados, de
forma clara y estadísticamente significativa (bootstrap, n=5,000): OU
Brier −0.0209 [−0.0224, −0.0195]; run line Brier −0.0208
[−0.0220, −0.0197] — ninguno de los dos intervalos cruza cero. En
accuracy el resultado es mixto: en OU, NB queda 0.48pp por debajo de
Poisson pero **no** es significativo (IC [−1.01pp, +0.04pp], cruza
cero); en run line, NB gana +0.95pp y **sí** es significativo
(IC [+0.58pp, +1.33pp]). **Conclusión: Binomial Negativa es la
distribución más apropiada para carreras de MLB** — mejor calibración
en ambos mercados, sin perder accuracy de forma significativa, y con
respaldo directo del dato (`r`=3.5, no r→∞).

**Run line vs. mercado real, con Binomial Negativa**: accuracy 55.67%
vs. 54.03% del mercado — **ahora sí es una diferencia estadísticamente
significativa** (+1.64pp, IC 95% [+0.74pp, +2.52pp], no cruza cero;
antes, con Poisson, la ventaja de accuracy no era significativa). Pero
el Brier del modelo (0.2615) sigue siendo peor que el del mercado
(0.2486) — la diferencia también es significativa, en contra del modelo
(IC [+0.0105, +0.0155]). Mismo patrón mixto que ya se había visto en
fútbol: accuracy mejor, calibración peor. **Por el criterio del Paso 6
(hay que ganarle al mercado en accuracy Y Brier a la vez), esto sigue sin
calificar como "ganador"** — pero Binomial Negativa deja el run line
mucho más cerca de cumplir ambas condiciones que Poisson, y es la mejora
concreta más prometedora de todo este backtest.

### Paso 3 — Cuotas de over/under separadas: no se encontraron, con causa identificada

Se buscó activamente una fuente gratuita con cuotas de "over" y "under"
por separado (no combinadas):

- **El mismo mirror de GitHub no las tiene** — y ahora se sabe por qué,
  no es solo una limitación del archivo: se revisó el código fuente del
  scraper y el formato original de sportsbookreviewsonline.com sí
  separaba la información en dos filas (visitante/local), pero
  `_to_schema()` descarta los datos de una de las dos filas al armar el
  over/under combinado (se queda solo con `next_row`, la fila "local").
  Como el sitio original está caído, **ese dato descartado no se puede
  recuperar** — no es que nunca haya existido, es que se perdió en la
  transformación y la fuente original ya no está disponible para
  volver a extraerlo.
- Se revisó `sports-statistics.com` (mismo origen/rango de temporadas,
  2010-2021) y no aporta algo distinto.
- Se revisó **The Odds API**: tiene cuotas históricas de MLB desde
  mediados de 2020, pero el endpoint histórico es de plan pago — fuera
  de alcance ("sin gastar en fuente paga", como pidió el prompt).
- No se encontró ninguna fuente gratuita con cuotas de over/under
  separadas para 2011-2021. **Se deja explícitamente sin resolver** — el
  Over/Under sigue sin poder validarse contra un mercado real (la fila
  "Mercado" de la tabla de Paso 2 sigue siendo una pseudo-baseline de
  "¿cuántos partidos terminan over?", no una lectura real de mercado).

### Paso 4 — Extender el dataset: resultados sí, cuotas no

- **Resultados y abridores (Retrosheet)**: se extendió sin costo hasta
  **2025 completo** (15 temporadas, 2011-2025) — se usó para el
  backtest de abridor del Paso 1b, que por eso corre con mucha más
  muestra (30,054 partidos) que el backtest de cuotas (17,769-21,874
  según el mercado).
- **Cuotas reales 2022-2026**: se buscó activamente (GitHub, la misma
  API de The Odds, otros scrapers públicos) y **no se encontró ninguna
  fuente gratuita y confiable**. Los candidatos encontrados o bien
  vuelven a scrapear el mismo sitio caído (`sportsbookreviewsonline.com`,
  404 confirmado), o requieren plan pago para datos históricos (The Odds
  API), o implican armar un scraper propio contra un sitio con
  protección anti-bot (oddsportal.com vía `OddsHarvester`) — fuera de
  alcance para este pase. **El backtest de cuotas reales (moneyline,
  over/under, run line) sigue limitado a 2011-2021**, igual que en la
  Ronda 1. Esto queda como limitación explícita, no resuelta.

### Paso 5 — Backtest completo: qué corrió y con qué muestra

| Backtest | Fuente | Muestra | Qué compara |
|---|---|---|---|
| Moneyline (equipo) | Cuotas reales | n=17,769 (2013-2021) | Sin cambios vs. Ronda 1 — no se tocó, sigue siendo válido (ver Paso 1a) |
| Moneyline (equipo+abridor) | Solo Retrosheet | n=30,054 (2013-2025) | Modelo vs. modelo, **no** vs. mercado (ver limitación del Paso 1a) |
| Over/Under (Poisson vs. Bin. Neg.) | Cuotas reales | n=16,942 (2013-2021) | Ambas distribuciones vs. pseudo-mercado (limitación ya conocida) |
| Run line (Poisson vs. Bin. Neg.) | Cuotas reales | n=15,693 (2014-2021) | Ambas distribuciones vs. mercado real |

### Paso 6 — Decisión, mismo criterio bidireccional de siempre

**Ninguna variante nueva le gana al mercado real en accuracy Y Brier a la
vez todavía:**

- **Moneyline con abridor**: no se puede evaluar contra el mercado real
  (Paso 1a). Contra el modelo de solo equipo sí mejora, de forma
  estadísticamente significativa pero chica (+0.22pp accuracy). No
  alcanza para decir que esto cierra la brecha con el mercado.
- **Over/Under con Binomial Negativa**: mejor Brier que Poisson (con
  significancia), accuracy sin diferencia significativa. Sigue sin poder
  compararse contra un mercado real (Paso 3).
- **Run line con Binomial Negativa**: le gana al mercado real en
  accuracy de forma significativa (+1.64pp) — la primera vez en todo
  este proceso (tenis, fútbol, MLB) que un modelo le gana al mercado en
  accuracy con significancia estadística real — pero **pierde en Brier**
  de forma también significativa. No cumple el criterio bidireccional.

**Por lo tanto, siguiendo la misma disciplina que en fútbol y en la Ronda
1: no se activa nada en producción.** El run line con Binomial Negativa
es, de lejos, la variante más cerca de calificar — quedaría como el
candidato más prometedor para una próxima ronda si se consigue mejorar
la calibración (por ejemplo, recalibrando `r` por separado en vez de un
valor global, o revisando si el modelo está sobreestimando la cola —
brier peor con accuracy mejor suele indicar probabilidades demasiado
extremas).

### Paso 7 — Nada en producción

Confirmado: `backtest_mlb.py` y `backtest_mlb_pitcher.py` son standalone,
no importan nada de `src/engines/` ni `src/providers/`, no escriben en
`apuestas` ni en ningún JSON de configuración. MLB sigue sin existir en
la UI ni en el backend de producción.

### Qué falta — actualizado

1. ~~Rating de abridor~~ — hecho (Paso 1b), con la limitación de que no
   se pudo validar contra mercado real por el problema de integridad del
   Paso 1a. Próximo paso de valor, si se sigue: un rating de abridor
   basado en carreras permitidas reales (no en el resultado del partido),
   que necesitaría datos de pitcheo más ricos que un game log (por
   ejemplo, líneas de pitcheo por partido de Retrosheet event files, o
   una fuente tipo FanGraphs/Baseball Reference).
2. **Cuotas de over/under separadas** — investigado, no encontrado
   (Paso 3). Sigue abierto; requeriría una fuente nueva no identificada
   todavía.
3. **Datos de cuotas 2022-2026** — investigado, no encontrado gratis
   (Paso 4). Los resultados/abridores sí están disponibles gratis hasta
   2025 (Retrosheet) para cuando se consiga una fuente de cuotas que
   los acompañe.
4. ~~Binomial Negativa~~ — hecho (Paso 2). Gana en calibración en los
   dos mercados de carreras; el run line con NB es el candidato más
   cerca de ganarle al mercado de todo este proceso.
5. **Validación estadística rigurosa de cualquier resultado positivo**
   — aplicada en esta ronda con bootstrap (5,000 remuestreos) en cada
   comparación nueva, tal como quedó pendiente en la Ronda 1. Seguir
   aplicándola a cualquier resultado futuro.
6. **Integridad del dataset de cuotas** (nuevo, encontrado en esta
   ronda): el archivo `mlb_odds_2011_2021.json` es internamente
   consistente fila por fila pero no se puede cruzar de forma confiable
   con fuentes externas por fecha/equipos. Si se consigue una fuente de
   cuotas nueva (puntos 2 o 3), conviene exigirle mejor trazabilidad
   (idealmente un ID de partido, no solo fecha+equipos) antes de
   repetir este mismo problema.
7. Nada de esto se conecta a producción hasta que alguna variante le
   gane al mercado en accuracy Y Brier a la vez, con la misma evidencia
   sólida que ya se exige en tenis.

**Archivos de este pase**: `backtest_mlb_pitcher.py` (rating de abridor,
raíz del repo) y cambios en `backtest_mlb.py` (Binomial Negativa). Datos
nuevos: `data/raw/retrosheet/gl{2011..2025}.txt` (game logs de Retrosheet,
~40MB en total, no comiteados — mismo criterio que el JSON de cuotas, es
data de terceros pesada para el historial de git).

---

## Ronda 3 — Segundo intento de reparar el cruce, y blend modelo×mercado en run line

Dos líneas en paralelo: (1) un segundo intento, más agresivo, de reparar
el cruce Retrosheet↔cuotas antes de darlo por perdido, y (2) explorar si
mezclar la probabilidad del modelo de Binomial Negativa con la
probabilidad implícita del mercado puede quedarse con la ventaja de
accuracy del run line sin perder la calibración (Brier) — el hallazgo más
prometedor de la Ronda 2.

### Paso 1 — Segundo intento de reparación: sigue sin ser confiable

Se probaron heurísticas más flexibles que las de la Ronda 2, exactamente
las que pedía el prompt:

1. **Tolerancia de fecha** (por si era un problema de zona horaria o
   dobleheaders corridos un día): se relajó el cruce (mismos equipos,
   misma temporada) a una ventana de ±N días alrededor de la fecha
   etiquetada, para N = 0, 1, 2, 3, 5, 7 y 14 días.

   | Tolerancia | Coincide equipos+fecha | Coincide equipos+fecha+marcador |
   |---|---|---|
   | ±0 días | 0.0% | 0.0% |
   | ±1 día | 1.0% | 0.0% |
   | ±3 días | 3.9% | 0.1% |
   | ±7 días | 17.6% | 0.5% |
   | ±14 días | 27.6% | 1.1% |

   No hay ningún "escalón" que sugiera un desfasaje fijo (por ejemplo, si
   fuera un problema de huso horario esperaríamos un salto grande ya en
   ±1 día). El crecimiento es gradual y consistente con lo que se
   obtendría por puro azar a medida que se agranda la ventana — no hay
   una fecha "correcta" cerca de la etiquetada.
2. **Mapeo de abreviaturas de equipo**: se revisaron todos los nombres de
   equipo presentes en el dataset de cuotas (34 valores) contra el mapeo
   ya usado — no aparecieron variantes nuevas sin mapear; los 6 códigos
   ambiguos (`BRS`, `CUB`, `KAN`, `SDG`, `SFG`/`SFO`, `TAM`) y el
   descartado (`LOS`) ya estaban identificados desde la Ronda 1. Un
   chequeo de agregados por equipo (ej. el récord de temporada de los
   Yankees en 2011, calculado sumando victorias/derrotas de cada fila)
   da un porcentaje de victorias casi idéntico al real (59.9% vs 59.9%
   real) — descarta que el problema sea un error de mapeo de equipo
   puntual, porque un error así rompería ese agregado.
3. **Emparejamiento por marcador dentro del mismo par de equipos** (ya
   probado en la Ronda 2, se repite acá con el resto de las heurísticas
   para que quede completo): 4.7% de coincidencia exacta de marcador
   dentro de la temporada, sin restricción de fecha.

**Conclusión: ninguna heurística razonable acerca la cobertura ni de
lejos al 90% que pediste como piso de confianza** — el techo real,
combinando todo lo probado, es 27.6% (y ahí sin verificar el marcador,
que es lo que de verdad importa para el backtest). Se documenta como
limitación abierta y **no se fuerza** — tal como pediste. El cruce
Retrosheet↔cuotas queda descartado para este dataset; si en el futuro
aparece una fuente de cuotas nueva, la prioridad es que traiga algún ID
de partido, no solo fecha+equipos (ya señalado en la Ronda 2).

### Paso 2 — No aplica

No hubo reparación exitosa del cruce, así que no hay backtest nuevo de
moneyline/run line con abridor contra mercado real para reportar. El
único resultado disponible de rating de abridor sigue siendo el de la
Ronda 2 (`backtest_mlb_pitcher.py`, contra resultado real de Retrosheet,
sin mercado): +0.22pp de accuracy, estadísticamente significativo pero
chico.

### Paso 3 — Blend modelo (Binomial Negativa) × mercado para run line

**Resultado: sí existe un punto intermedio que le gana al mercado real en
accuracy Y Brier a la vez — validado fuera de muestra, no solo en la
mezcla que mejor quedó a posteriori.**

**Por qué la validación tiene que ser fuera de muestra**: probar 11-21
pesos de mezcla contra los mismos datos que después se usan para "confirmar"
el resultado es hacer trampa — de tantos pesos probados, alguno gana por
puro azar con una probabilidad nada despreciable. Por eso el backtest se
partió en dos:

- **Calibración** (temporadas 2014-2017, n=8,179): se prueban pesos de
  0.00 a 1.00 (paso 0.05, `peso_modelo × p_modelo + (1-peso_modelo) ×
  p_mercado`) y se elige el mejor **solo mirando estos datos**,
  priorizando que mejore Brier además de accuracy (no solo accuracy, para
  no repetir el problema original).
- **Test fuera de muestra** (temporadas 2018-2021, n=7,514): el peso
  queda **fijo** (el elegido en calibración) y ahí se mide el resultado
  que realmente cuenta, con bootstrap (5,000 remuestreos) para
  significancia.

**Peso elegido en calibración: 30% modelo / 70% mercado.** Resultado en
el test fuera de muestra, con ese peso fijo:

| Fuente | Accuracy | Brier |
|---|---|---|
| Blend (30% modelo Bin. Neg. / 70% mercado) | **56.36%** | **0.2458** |
| Mercado real | 54.67% | 0.2476 |

- Diferencia de accuracy: **+1.69pp**, IC 95% (bootstrap) **[+0.61pp,
  +2.70pp]** — no cruza cero.
- Diferencia de Brier: **−0.0018**, IC 95% (bootstrap) **[−0.0029,
  −0.0007]** — tampoco cruza cero, y ahora en la dirección correcta
  (mejor calibración que el mercado, no peor).

**Esta es la primera vez en todo el proyecto (tenis, fútbol o MLB) que
una variante le gana al mercado real en accuracy Y Brier a la vez, con
significancia estadística, en un test genuinamente fuera de muestra.**

**Chequeo de robustez** (para descartar que el resultado dependa del
corte de temporada elegido): se repitió el mismo proceso completo
(calibrar peso solo con datos anteriores al corte, confirmar con datos
posteriores) con otros tres cortes:

| Corte calibración/test | Peso elegido | Accuracy test (blend vs. mercado) | Brier test (blend vs. mercado) |
|---|---|---|---|
| ≤2015 / >2015 | 30/70 | 55.92% vs. 53.98% | 0.2469 vs. 0.2485 |
| ≤2016 / >2016 | 30/70 | 56.06% vs. 54.33% | 0.2463 vs. 0.2478 |
| ≤2017 / >2017 (el reportado arriba) | 30/70 | 56.36% vs. 54.67% | 0.2458 vs. 0.2476 |
| ≤2018 / >2018 | 30/70 | 56.74% vs. 54.94% | 0.2455 vs. 0.2474 |

**El peso elegido es siempre 30/70 y el blend le gana al mercado en las
dos métricas en los cuatro cortes probados** — no es un resultado frágil
que dependa de dónde se corta la muestra.

Para contexto, el panorama completo de pesos (barrido de 0.00 a 1.00,
paso 0.05) evaluado directamente sobre 2018-2021 (solo a modo
descriptivo, no fue el criterio de selección): el rango que le gana al
mercado en ambas métricas va aproximadamente de 5% a 50% de peso modelo,
con el mejor punto puntual alrededor de 20-30%; a partir de ahí el Brier
se deteriora rápido a medida que se le da más peso al modelo puro (en
peso=100%, que es el modelo sin mezclar, Brier queda +0.0122 peor que el
mercado — coincide con el resultado ya reportado en la Ronda 2).

### Paso 4 — Decisión: primer candidato serio fuera de tenis

**El blend de run line (30% modelo Binomial Negativa / 70% mercado real)
le gana al mercado real en accuracy Y Brier a la vez**, con significancia
estadística en un test fuera de muestra, y el resultado es robusto a
distintos cortes de calibración/test. Por el mismo criterio bidireccional
que se viene usando desde tenis, **esto califica como candidato serio** —
la primera vez que algo fuera de tenis llega a este punto en todo el
proyecto.

**Esto NO significa activarlo en producción todavía.** Antes de eso,
como mínimo faltaría:
- Confirmar el resultado con un dataset de cuotas más reciente (2022+)
  cuando aparezca (ver limitación de la Ronda 1/2 — no hay fuente gratis
  identificada todavía).
- Decidir el mecanismo de selección de picks (¿qué umbral de probabilidad
  o de EV dispara un pick de run line?) con el mismo rigor que se usó en
  tenis y fútbol — este backtest mide calibración/accuracy del modelo,
  no todavía un criterio de selección de apuestas.
- Revisar si el peso 30/70 sigue siendo el mejor con más datos, o si
  conviene resolverlo con una metodología más formal (ej. regresión
  logística con la probabilidad del modelo y la del mercado como
  variables, en vez de una mezcla lineal de dos pesos) — 30/70 salió de
  un grid search, no de una derivación teórica.

### Paso 5 — Nada en producción

Confirmado: todo este pase vive en `backtest_mlb.py` y en el nuevo
`backtest_mlb_blend_runline.py`, ambos standalone (no importan de
`src/engines/` ni `src/providers/`, no escriben en `apuestas` ni en
ningún JSON de configuración). MLB sigue sin existir en la UI ni en el
backend de producción.

### Qué falta — actualizado (Ronda 3)

1. ~~Rating de abridor~~ — sigue en el estado de la Ronda 2 (validado
   contra resultado real, no contra mercado — el cruce con cuotas no se
   pudo reparar, ver Paso 1 de esta ronda).
2. **Cuotas de over/under separadas** — sigue sin encontrarse (sin
   cambios desde la Ronda 2).
3. **Datos de cuotas 2022-2026** — sigue sin encontrarse gratis (sin
   cambios desde la Ronda 2).
4. **Blend de run line (30/70)** — nuevo candidato serio, el primero
   fuera de tenis. Falta: confirmar con datos más recientes cuando
   existan, y diseñar el criterio de selección de picks (paso pendiente,
   no cubierto por este backtest).
5. Aplicar el mismo tipo de blend (modelo × mercado) a moneyline y a
   over/under, ahora que se probó el mecanismo y funcionó en run line —
   no se hizo en este pase porque no era lo que pedía el prompt, pero es
   una extensión natural y barata (mismo código, otro mercado).
6. **Integridad del dataset de cuotas** — confirmado definitivamente
   irreparable con las heurísticas razonables disponibles (Paso 1 de
   esta ronda). Si se consigue una fuente de cuotas nueva, sigue siendo
   prioritario que traiga un ID de partido.
7. Nada de esto se conecta a producción todavía — el blend de run line es
   un candidato, no una decisión de activación (ver Paso 4).

**Archivo nuevo de este pase**: `backtest_mlb_blend_runline.py` (blend
modelo×mercado con validación calibración/test fuera de muestra, raíz del
repo).

---

## Ronda 4 — Confirmar el blend con datos recientes, seguimiento en vivo, y criterio de selección

El blend de run line (30% modelo Binomial Negativa / 70% mercado) quedó
validado con evidencia sólida de 2011-2021 (Ronda 3). Esta ronda buscó
confirmarlo con datos más recientes (2022+) y, si no aparecían, diseñar un
seguimiento en vivo — y en paralelo definió el criterio de selección de
picks (EV vs. probabilidad) para cuando llegue el momento de mostrarle
picks al usuario.

### Paso 1 — Datos recientes (2022+): no se encontró ninguna fuente gratuita, con un hallazgo adicional

Se buscó de nuevo, más a fondo que en rondas anteriores:

- **Wayback Machine (web.archive.org) del sitio original**: hallazgo
  nuevo — el archivo original de sportsbookreviewsonline.com (los xlsx
  crudos, `mlb-odds-{año}.xlsx`, la fuente de la que parte el mirror de
  GitHub) **sí está preservado en el Wayback Machine, de 2010 a 2021**,
  con snapshots tan recientes como 2025-2026. Se confirmó con la API CDX
  de Wayback (`web.archive.org/cdx/search/cdx`) que **no existe ningún
  snapshot de `mlb-odds-2022.xlsx` ni posterior** bajo ese mismo patrón
  de URL — el sitio dejó de publicar el archivo de MLB en este formato
  después de 2021, no es solo que esté caído ahora. Esto confirma con
  una fuente independiente (no solo "el sitio da 404 hoy") que **el
  límite de 2021 es real, no una limitación del mirror** — la fuente
  original nunca llegó a publicar 2022 en adelante en este formato.
  (Nota aparte, no era el objetivo de este pase pero vale dejarla
  registrada: estos xlsx crudos 2010-2021 podrían, en una ronda futura,
  volver a parsearse desde cero para evitar el bug de emparejamiento del
  mirror — Paso 1 de la Ronda 2/3 — y potencialmente recuperar el
  over/under separado por lado, Paso 3 de la Ronda 2. Es trabajo nuevo,
  no se hizo en este pase.)
- **APIs de cuotas en vivo/recientes con tier gratis**: se revisaron
  varias (The Odds API, SportsGameOdds, RapidOddsAPI, SharpAPI). **The
  Odds API confirma explícitamente que su plan gratis excluye run
  line/spreads** (solo moneyline; spreads es plan pago, "Professional",
  US$29/mes) — descartada para este mercado específico. Las otras
  (SportsGameOdds, RapidOddsAPI, SharpAPI) publicitan run line incluido
  en un tier gratis, pero **no se pudo confirmar sin crear una cuenta** —
  registrarse implica dejar el email/aceptar ToS de un tercero, una
  decisión que le corresponde al usuario, no algo para hacer por cuenta
  propia. Ninguna de estas APIs trae, además, cuotas *históricas* en el
  plan gratis (todas gatean el historial detrás de un plan pago) — como
  mucho servirían para capturar cuotas de partidos de **hoy en
  adelante**, no partidos ya jugados de 2022-2025.

**Conclusión: no hay ninguna fuente gratuita de cuotas de run line (ni
históricas 2022-2025, ni una API en vivo confirmada sin crear cuenta)
para confirmar el blend con una muestra de partidos ya jugados.** Paso 2
(repetir el backtest completo con datos recientes) no aplica por falta de
datos — no se fuerza ni se inventa nada.

### Paso 3 — Seguimiento en vivo: diseño y primera versión funcionando

Se armó el mecanismo propuesto en el pedido: generar predicciones para
partidos reales de acá en adelante, guardarlas sin conectar nada a
producción, y comparar contra el resultado real a medida que se juegan.
**Se construyó y se probó de punta a punta** (`mlb_live_tracking.py`),
con esta arquitectura:

1. **Estado de fuerza de equipos, actualizado a hoy**: en vez de esperar
   a que aparezca una fuente de cuotas reciente, se recalculó el Elo de
   equipo y las tasas de anotación rolling con el mismo mecanismo
   walk-forward de siempre, pero sobre **resultados reales de Retrosheet
   2011-2025** (gratis, sin cuotas — Retrosheet no tiene el problema de
   integridad del Paso 1 de la Ronda 2/3, cada fila ya es un partido real
   consistente). Esto da un punto de partida de "fuerza actual" de cada
   equipo mucho más al día que si se usara el estado congelado a fines
   de 2021. **Confirmado funcionando**: `python mlb_live_tracking.py
   estado` corre sobre los 34,913 partidos de Retrosheet y guarda el
   estado (Elo de 32 códigos de equipo, tasas rolling, dispersión de la
   Binomial Negativa) en `data/mlb_live_state.json`.
2. **Resultados reales del día**: MLB Stats API
   (`statsapi.mlb.com/api/v1/schedule`), gratis, oficial, sin API key —
   **confirmado funcionando en este mismo pase**, se probó contra el
   calendario real del 8 de septiembre de 2026 (ej. Orioles 5 - Guardians
   9, dato real).
3. **Cuotas de run line del día — la única pieza que falta conectar**:
   no se pudo confirmar una fuente gratis (Paso 1). El módulo queda con
   una función `obtener_cuotas_run_line()` sin implementar y con un
   parámetro `cuotas` que se le puede pasar a mano o desde cualquier
   fuente que se decida más adelante — no bloquea el resto del
   mecanismo.
4. **Registro y reconciliación**: `registrar_predicciones()` combina el
   estado (1) con las cuotas del día (3), calcula la predicción del
   blend 30/70 y la guarda en `data/mlb_live_predictions.jsonl` (append
   only, nunca se pisa nada). `reconciliar()` busca, para las
   predicciones pendientes, el resultado real vía MLB Stats API (2) y
   completa el acierto. `resumen()` calcula accuracy acumulada, con aviso
   explícito de que hace falta una muestra de varias docenas/cientos de
   partidos antes de sacar cualquier conclusión.
5. **Prueba de punta a punta**: se corrió el flujo completo (registrar →
   reconciliar → resumen) con un partido real (Orioles-Guardians,
   8-sep-2026) y una cuota **de prueba, inventada** solo para confirmar
   que el mecanismo funciona — **no quedó guardada** (se limpió después
   de la prueba, no es un dato real ni una predicción real).

**Cómo automatizarlo, si se decide seguir**: correr `registrar_predicciones`
una vez por día (por la mañana, antes de que empiecen los partidos, con
las cuotas del día ya conectadas) y `reconciliar` + `resumen` a la noche
o al día siguiente — un cron diario simple. El estado de Retrosheet
(paso 1) conviene recalcularlo una vez por semana o al cierre de cada
mes, no hace falta que sea diario. Nada de esto necesita tocar
`src/engines/`, `apuestas`, ni la UI.

**Lo único que falta para que esto arranque de verdad**: que el usuario
decida un proveedor de cuotas en vivo (o cree una cuenta gratis en alguno
de los candidatos de arriba y comparta la API key) para conectar
`obtener_cuotas_run_line()`. Con eso conectado, el sistema ya está listo
para empezar a acumular partidos reales de acá en adelante.

### Paso 4 — Criterio de selección para run line: probabilidad, no EV

Se auditó el mismo dataset 2011-2021 (peso del blend fijo en 30/70, sin
reajustar) con el mismo tipo de análisis que ya se hizo en tenis
(`tennis_validacion_filtro_ev.md`) y fútbol: ¿la probabilidad del pick
predice mejor el acierto real que el EV del pick, o al revés?
(`backtest_mlb_criterio_runline.py`, n=15,693.)

**Resultado: probabilidad es el criterio útil, EV no aporta nada — el
mismo patrón que ya se vio en tenis.**

| Criterio | Correlación con acierto real |
|---|---|
| Probabilidad del pick | **+0.032** |
| EV del pick | +0.008 (~ruido) |

**Por umbral mínimo de probabilidad**, la accuracy real sube de forma
consistente a medida que se sube el piso — hasta un punto:

| Umbral prob. | Cobertura | Accuracy real |
|---|---|---|
| ≥0.50 (sin filtro) | 100% | 56.23% |
| ≥0.54 | 71.9% | 57.46% |
| ≥0.58 | 43.5% | 57.98% |
| **≥0.60** | **30.3%** | **58.07%** (mejor punto) |
| ≥0.62 | 19.4% | 57.68% (empieza a bajar) |
| ≥0.65 | 7.9% | 56.81% (sigue bajando) |

**Por umbral mínimo de EV**, la accuracy real se queda prácticamente
plana (56.0%-56.8%) sin importar cuán selectivo sea el filtro — EV no
separa los picks buenos de los malos en este modelo, igual que en tenis.

**Matiz nuevo, no visto en tenis (revisado en la Ronda 5 — ver más abajo)**:
en la Ronda 4 se había reportado que la relación probabilidad→accuracy
"no es monótona hasta el final" — mejora hasta p≈0.60 y después empeora
— y se recomendó no premiar probabilidades más extremas. **Ese matiz no
resistió el chequeo de significancia estadística (Ronda 5, Paso 5): la
caída aparente por encima de 0.60 está dentro del ruido muestral, no es
un efecto real confirmado.** Ver el detalle en la Ronda 5. La
recomendación vigente es un piso de probabilidad (≥0.54-0.60) sin techo,
no una banda angosta.

### Paso 5 — Nada en producción

Confirmado: `mlb_live_tracking.py` guarda su estado y sus logs en
archivos propios (`data/mlb_live_state.json`,
`data/mlb_live_predictions.jsonl`), no toca `apuestas` ni ningún JSON de
configuración, no se conecta a `app.py` ni al frontend. Tenis y fútbol no
se tocaron en este pase.

### Qué falta — actualizado (Ronda 4)

1. **Conectar un proveedor de cuotas en vivo** para
   `obtener_cuotas_run_line()` — requiere que el usuario elija uno de los
   candidatos (SportsGameOdds, RapidOddsAPI, SharpAPI — ninguno
   confirmado sin cuenta) y comparta una API key, o decida otra fuente.
   Es el único paso que bloquea que el seguimiento en vivo empiece a
   acumular partidos reales.
2. **Acumular muestra en vivo** — una vez conectado el paso anterior,
   dejar correr `mlb_live_tracking.py` un tiempo (semanas/meses) hasta
   tener una muestra decente (idealmente varios cientos de partidos)
   antes de sacar cualquier conclusión sobre si el blend sigue
   funcionando en el mercado actual.
3. **Cuotas de over/under separadas** — sigue sin resolverse (sin
   cambios desde la Ronda 2), aunque el hallazgo del Paso 1 de esta
   ronda (xlsx crudos en Wayback Machine) abre una vía nueva no
   explorada todavía: re-parsear esos archivos desde cero.
4. **Umbral de probabilidad para run line** — decidido con evidencia
   (Paso 4): ≥0.58-0.60, no más alto. Falta aplicar este filtro si/cuando
   se diseñe la UI de picks de MLB (fuera de alcance de este pase).
5. Nada de esto se conecta a producción todavía.

**Archivos nuevos de este pase**: `mlb_live_tracking.py` (seguimiento en
vivo, funcional salvo la conexión de cuotas) y
`backtest_mlb_criterio_runline.py` (auditoría EV vs. probabilidad).
Datos nuevos: `data/mlb_live_state.json` (estado de Elo/tasas rolling
calculado sobre Retrosheet real, se puede recalcular corriendo `python
mlb_live_tracking.py estado`).

---

## Ronda 5 — Conectar un proveedor de cuotas en vivo, y revisar el umbral de probabilidad

### Paso 5 — Sanity check del umbral de probabilidad: la banda 0.58-0.60 NO estaba bien fundamentada

Se pidió confirmar que el patrón "no monótono" reportado en la Ronda 4
(la accuracy sube con la probabilidad hasta ≈0.60 y después empeora) no
fuera un artefacto de pocas muestras en los extremos. Se recalcularon los
mismos diez deciles con intervalos de confianza 95% (Wilson) por bucket,
más una comparación directa con bootstrap entre el bucket "pico"
(0.601-0.619, 58.89%) y el bucket más extremo (0.644-0.729, 56.93%):

| Bucket | n | Rango de p | Accuracy | IC 95% (Wilson) |
|---|---|---|---|---|
| 5 | 1,569 | 0.556-0.570 | 58.32% | [55.86%, 60.73%] |
| 6 | 1,569 | 0.570-0.585 | 57.74% | [55.28%, 60.17%] |
| 7 | 1,569 | 0.585-0.601 | 57.04% | [54.58%, 59.47%] |
| 8 | 1,569 | 0.601-0.619 | 58.89% | [56.44%, 61.30%] |
| 9 | 1,569 | 0.619-0.644 | 58.25% | [55.80%, 60.67%] |
| 10 | 1,572 | 0.644-0.729 | 56.93% | [54.47%, 59.36%] |

Los tamaños de bucket **no son chicos** (todos ≈1,569-1,572 partidos,
son deciles del total de 15,693) — no es un problema de "pocas muestras
en el extremo" en el sentido literal. El problema es otro: **los
intervalos de confianza son anchos en relación a las diferencias entre
buckets, y se superponen entre sí de forma masiva** — el bucket 8
(58.89%) y el bucket 10 (56.93%) tienen intervalos que se solapan casi
por completo. La comparación directa con bootstrap (5,000 remuestreos)
lo confirma: diferencia bucket 8 − bucket 10 = **+1.96pp, IC 95%
[−1.54pp, +5.33pp]** — cruza cero, **no es estadísticamente
significativa** (P(diferencia ≤ 0) = 0.140).

**Corrección respecto de la Ronda 4: la recomendación de "no premiar
probabilidades por encima de 0.60" no estaba bien fundamentada — era
leer ruido de un decil puntual como si fuera una tendencia real.** La
evidencia que sí se sostiene es la de la tabla acumulativa (umbral
mínimo, no bucket aislado), donde cada escalón tiene más muestra y el
intervalo de confianza no cruza el baseline sin filtrar para p≥0.54 en
adelante:

| Umbral prob. | n | Accuracy | IC 95% (Wilson) |
|---|---|---|---|
| ≥0.50 (sin filtro) | 15,693 | 56.23% | [55.45%, 57.00%] |
| ≥0.54 | 11,278 | 57.46% | [56.54%, 58.37%] |
| ≥0.58 | 6,825 | 57.98% | [56.80%, 59.14%] |
| ≥0.60 | 4,755 | 58.07% | [56.66%, 59.46%] |
| ≥0.62 | 3,039 | 57.68% | [55.92%, 59.43%] |
| ≥0.65 | 1,241 | 56.81% | [54.04%, 59.54%] |

**Recomendación revisada: piso de probabilidad ≥0.54-0.60 para filtrar
picks de run line, sin techo** — no hay evidencia estadística de que
probabilidades más altas sean peores, solo que a partir de p≥0.62 la
muestra se achica (n=3,039 y luego n=1,241) y el intervalo se ensancha
lo suficiente como para no poder distinguir esos buckets del resto. Con
más partidos (por ejemplo, acumulando el seguimiento en vivo del Paso 2)
se podría eventualmente confirmar o descartar si hay un techo real — hoy
no se puede afirmar ni lo uno ni lo otro con este tamaño de muestra en
la cola.

### Paso 1-4 — Conexión con proveedor de cuotas en vivo: pendiente de API key

Se intentó primero con **SportsGameOdds** (elegido por el usuario) y
después con **SharpAPI** (segunda opción, tras confirmarse que
SportsGameOdds pide tarjeta de crédito en el checkout real a pesar de
publicitar "sin tarjeta"). En ambos casos se investigó la documentación
pública de la API (base URL, header de autenticación, forma del
endpoint de cuotas) para dejar la integración lista, pero **no se hizo
ninguna llamada real todavía** — hace falta la API key, que el usuario
va a pasar por fuera del chat (archivo `.env` local, ya en
`.gitignore`, mismo mecanismo que las demás keys del proyecto:
`GROQ_API_KEY`, `SPORTMONKS_TOKEN`, `FOOTBALL_DATA_API_KEY`).

**Importante — no confiar en la documentación pública para confirmar
cobertura**: en los dos proveedores, las páginas de documentación
alcanzables devolvieron información inconsistente o incompleta sobre
detalles técnicos concretos (URL exacta, nombre del header, si el plan
gratis realmente incluye run line) — coherente con el propio pedido del
usuario de "no confiar solo en lo que dice la página de marketing". La
única forma confiable de confirmar cobertura real de run line en el plan
gratis es una llamada de prueba real contra la API con la key — pendiente
de que el usuario la provea.

**Qué queda listo para cuando llegue la key**: `mlb_live_tracking.py` ya
tiene resuelta la parte que no depende del proveedor de cuotas (estado
de Elo desde Retrosheet, reconciliación contra MLB Stats API,
almacenamiento en `data/mlb_live_predictions.jsonl`) — falta conectar
`obtener_cuotas_run_line()` a la API real una vez confirmada la
cobertura, y armar la automatización diaria (cron) respetando el límite
de requests/minuto del plan gratis elegido.

### Qué falta — actualizado (Ronda 5)

1. **API key de SharpAPI** — bloqueando Pasos 1-4 de este pedido. El
   usuario la va a pasar vía `.env` local (fuera del chat).
2. Una vez confirmada la cobertura de run line: conectar
   `obtener_cuotas_run_line()`, armar el cron diario respetando el
   límite de requests/minuto, y empezar a acumular partidos reales.
3. **Umbral de probabilidad para run line, corregido**: ≥0.54-0.60, sin
   techo (Paso 5 de esta ronda) — reemplaza la recomendación de banda
   angosta de la Ronda 4.
4. Nada de esto se conecta a producción todavía.

---

## Ronda 6 — SharpAPI conectado y funcionando, automatización diaria activa

### Paso 1 — Cobertura de run line: confirmada con llamada real, no solo documentación

Con la API key ya en `data/.env` (mismo mecanismo que las otras keys del
proyecto), se hizo la llamada real contra `api.sharpapi.io/api/v1/odds`
(no se confió en la documentación pública, que había dado detalles
inconsistentes con ambos proveedores probados hasta ahora). **Resultado:
sí trae run line real** — se confirmó con la respuesta cruda:

- Mercado `run_line`, línea principal `-1.5`/`+1.5` marcada
  explícitamente (`is_main_line: true`, para distinguirla de líneas
  alternativas como `-7.5` que también trae la API).
- **2 casas de apuestas** en el plan gratis, tal como se prometía:
  `fanduel` y `draftkings`.
- Trae además el abridor de cada equipo por partido (`home_pitcher`,
  `away_pitcher`) — no se usa todavía (el rating de abridor sigue sin
  poder validarse contra mercado, ver Ronda 2/3), pero es un dato
  disponible a futuro sin costo adicional.
- Cada partido tiene un `event_id` único y estable (ej.
  `mlb_tigers_twins_2026-09-09_b2`) — a diferencia del dataset histórico
  de la Ronda 1-3, **acá no hay ningún problema de cruce por fecha**: el
  identificador de partido ya viene resuelto por el proveedor.
- Prueba real hecha hoy (9 de septiembre de 2026): **15 partidos de MLB
  con cuota de run line disponible** para el día — coincide con el
  calendario real de la fecha.

Un detalle a tener en cuenta para no gastar de más el límite de 12
requests/minuto: el endpoint no filtra por línea principal del lado del
servidor (el parámetro `main_line=true` se probó y no tuvo efecto), así
que hay que traer todas las líneas (incluidas las alternativas) y
filtrar del lado nuestro por `is_main_line`. El límite real por página es
200 registros (pedir más devuelve un aviso y lo recorta a 200) — para
una jornada completa de ~15 partidos hacen falta 2-3 páginas, muy por
debajo del límite de 12/min incluso con margen de espera entre páginas.

**Mapeo de equipos**: las abreviaturas de SharpAPI (via su endpoint
`/teams`) no coinciden con las de Retrosheet en varios casos (`CHC` vs.
`CHN`, `CWS` vs. `CHA`, `KC` vs. `KCA`, `LAA` vs. `ANA`, `LAD` vs. `LAN`,
`NYM` vs. `NYN`, `NYY` vs. `NYA`, `SD` vs. `SDN`, `SF` vs. `SFN`, `STL`
vs. `SLN`, `TB` vs. `TBA`) — se armó la tabla de conversión completa
(30 equipos) en `mlb_live_tracking.py`, verificada contra la lista real
que devuelve la API.

### Paso 2 — Seguimiento en vivo: conectado y probado de punta a punta con datos reales

`obtener_cuotas_run_line()` dejó de ser un stub — ahora pagina contra
SharpAPI de verdad, filtra a la línea principal, elige un sportsbook fijo
por partido (`fanduel` si está disponible, si no `draftkings` — un solo
libro por partido, igual que el dataset histórico, no un promedio) y
devuelve el spread + cuotas de cada lado. Se probó el flujo completo con
los partidos reales de hoy:

```
python mlb_live_tracking.py dia
```

registró **15 predicciones reales** (una por cada partido de MLB del 9
de septiembre de 2026 con run line disponible) en
`data/mlb_live_predictions.jsonl`, usando el estado de Elo/tasas
calculado sobre Retrosheet (Ronda 4) blendeado 30/70 con la cuota real de
SharpAPI. Es idempotente — correrlo de nuevo el mismo día no duplica
nada (ya se probó).

### Paso 3 — Automatización diaria: tarea programada de Windows activa

Se armó `run_mlb_live_tracking.bat` (corre `mlb_live_tracking.py dia` y
loguea todo en `data/mlb_live_tracking.log`) y se registró una **tarea
programada de Windows** (`schtasks`) llamada `MLB_Live_Tracking_Diario`,
que corre **todos los días a las 11:00 AM** (hora en la que ya suele
estar publicada la cuota de la mayoría de los partidos del día, y bien
antes de que empiece el primer partido). Se probó disparándola a mano
(`schtasks /run`) y corrió correctamente de punta a punta.

**Esta tarea programada corre en la máquina de Windows del usuario, no
depende de que haya una sesión de Claude Code abierta** — sigue
funcionando sola aunque se cierre esta conversación. Para revisarla o
desactivarla:

```
schtasks /query /tn "MLB_Live_Tracking_Diario" /v
schtasks /delete /tn "MLB_Live_Tracking_Diario" /f
```

**Límite real, importante de decir con claridad**: se evaluó usar un
cron de Claude (`CronCreate`) para que este mismo asistente avisara
automáticamente al llegar a la masa crítica del Paso 4 — **no es viable
para este caso**: esos jobs viven solo dentro de la sesión actual de
Claude Code (se borran si la sesión se cierra) y expiran solos a los 7
días, mientras que quedan varias semanas de temporada regular. La tarea
de Windows sí sigue corriendo sola sin límite de tiempo, pero **el aviso
proactivo de "ya hay masa crítica" no puede automatizarse con las
herramientas disponibles ahora** — hace falta que el usuario pregunte en
una futura conversación (o pida explícitamente `python
mlb_live_tracking.py resumen`) para que se chequee el estado acumulado.

### Paso 4 — Qué es "masa crítica" para este caso

Quedan **~18-19 días de temporada regular 2026** (el cierre de temporada
suele ser a fines de septiembre). Con ~15 partidos de MLB por día en
promedio, y run line disponible para la gran mayoría, se puede esperar
acumular entre **150 y 270 partidos reconciliados** de acá al final de
la temporada regular, si la tarea programada corre sin interrupciones.

**Propuesta concreta de checkpoints** (no es necesario avisar antes de
esto, tal como pidió el usuario):

- **Primer chequeo informal, ~150 partidos** (unos 10-12 días de
  temporada corriendo sin problemas): ya alcanza para una lectura
  direccional con intervalo de confianza ancho pero informativo — sirve
  para detectar si algo está muy roto (por ejemplo, si la accuracy
  cae cerca de 50%, señal de que el mercado actual se ajustó y la
  ventaja de la Ronda 3 ya no está, o de que hay un bug de integración).
- **Chequeo definitivo, al cierre de la temporada regular** (~fines de
  septiembre 2026, con los ~250-270 partidos esperados): ahí sí se puede
  correr el mismo criterio bidireccional de siempre (accuracy Y Brier)
  con algo más de solidez estadística, aunque **todavía muy por debajo**
  de los 15,693 partidos de la validación histórica — cualquier
  resultado con esta muestra hay que tratarlo como una primera señal,
  no como confirmación definitiva.

### Paso 5 — Nada en producción

Confirmado: la tarea programada solo escribe en
`data/mlb_live_predictions.jsonl` y `data/mlb_live_tracking.log`, no
toca `apuestas`, no se conecta a `app.py` ni al frontend.

### Qué falta — actualizado (Ronda 6)

1. **Dejar correr la tarea programada** — ya está activa, no requiere
   intervención mientras SharpAPI siga respondiendo.
2. **Revisar manualmente en algún momento cercano a los checkpoints
   propuestos** (Paso 4) — no hay forma de que esto se avise solo, hay
   que preguntar o pedir `python mlb_live_tracking.py resumen` en una
   futura conversación.
3. El resto de los puntos pendientes de rondas anteriores (cuotas de
   over/under separadas, datos históricos 2022-2026, re-parsear los
   xlsx crudos de Wayback Machine) sigue igual, sin cambios en esta
   ronda.
4. Nada de esto se conecta a producción todavía.

**Archivos nuevos de este pase**: `run_mlb_live_tracking.bat` (wrapper
para la tarea programada). Cambios: `mlb_live_tracking.py` (SharpAPI
conectado de verdad, ya no es un stub). Datos nuevos (no comiteados,
crecen día a día): `data/mlb_live_predictions.jsonl`,
`data/mlb_live_tracking.log`. Tarea de Windows nueva:
`MLB_Live_Tracking_Diario` (diaria, 11:00 AM).

---

## Ronda 7 — Hallazgo importante: el blend de la Ronda 3 NO se sostiene contra 2022-2025

En vez de esperar semanas a que el seguimiento en vivo acumule partido
por partido, se buscó una fuente real de datos ya jugados de 2022-2025.
**Se encontró una fuente nueva, gratuita y verificada — y el resultado
contra ella es contrario al de la Ronda 3: el blend 30/70 no se sostiene.**
Esto hay que decirlo con toda claridad porque revierte la conclusión de
la Ronda 3/4 ("primer candidato serio fuera de tenis").

### Paso 1 — SharpAPI sí tiene histórico, pero es plan Enterprise (precio no publicado)

Se probó directamente contra la API real (no solo la documentación):
`/api/v1/odds/historical` y `/api/v1/historical/*` existen (no dan 404),
pero devuelven explícitamente:

```
{"error":{"code":"tier_restricted","message":"This endpoint requires
Enterprise tier or higher","required_tier":"enterprise","tier":"free"}}
```

La página de precios (`sharpapi.io/pricing`) confirma los planes: Free
($0), Hobby ($79/mes), Pro ($229/mes), Sharp ($399/mes) y **Enterprise
— "contactar a ventas", sin precio publicado**. El histórico está
exclusivamente en Enterprise. Como pediste ("si requiere pago, decime
el costo antes de asumir que lo vamos a pagar"): **no hay un costo
concreto para decidir** — es una cotización a medida, no un plan con
precio fijo. No se avanzó con esto.

También se confirmó que el parámetro `date` del endpoint **en vivo**
(`/api/v1/odds`) no tiene ningún efecto real hacia atrás — siempre
devuelve los partidos de hoy, sin importar qué fecha pasada se pida. No
hay ningún atajo gratuito dentro de SharpAPI para esto.

### Paso 2 — Fuente nueva encontrada: `ArnavSaraogi/mlb-odds-scraper` (GitHub)

Buscando más allá de lo ya revisado en rondas anteriores, apareció un
repositorio de GitHub actualizado recientemente (último push: agosto de
2026) que scrapea **`sportsbookreview.com`** — el sitio **activo**
(distinto de `sportsbookreviewsonline.com`, el archivo viejo y caído que
causó todos los problemas de integridad de la Ronda 2/3/5). El repo
publica un dataset ya armado como GitHub Release:

- **13,121 partidos, 2021-04-01 a 2025-08-16** — cubre exactamente el
  hueco que faltaba (2022-2025).
- **6 casas de apuestas** (Caesars, DraftKings, bet365, FanDuel, BetMGM,
  bet_rivers_ny), cada una con línea de **apertura Y cierre**, tanto de
  moneyline como de run line (pointspread), **con home y away
  separados** — mejor que el dataset 2011-2021 original en varios
  sentidos.
- Formato limpio: cada partido es un único registro JSON con equipos,
  marcador final y todas las cuotas juntas — **no hay el problema de
  emparejamiento roto de fila-visitante/fila-local** que tenía el mirror
  viejo (Ronda 2), porque la estructura de origen es distinta.

**Verificación de integridad, antes de confiar en la fuente** (mismo
tipo de auditoría que destapó el problema del mirror viejo en la Ronda
2 — no se asumió que por ser una fuente nueva iba a estar bien): se
cruzó cada partido de temporada regular (`gameType == "R"`, 11,040
partidos) contra Retrosheet por fecha+equipos+marcador exacto.

| Resultado del cruce | n | % |
|---|---|---|
| Coincide exacto con Retrosheet | 10,810 | **97.92%** |
| Marcador no coincide (descartado, no se adivina cuál tiene razón) | 225 | 2.04% |
| Sin partido de Retrosheet esa fecha (raro, doubleheaders) | 5 | 0.05% |

El 2.04% de discrepancias está distribuido pareja entre 2021 y 2025
(1.3%-2.9% por año, sin concentrarse en ningún período) — consistente
con ruido normal de scraping, no con la corrupción sistemática del
mirror viejo (que daba ~0% de coincidencia). **Esta fuente es
confiable** — muy por encima del piso que se hubiera necesitado para
usarla.

(Nota: los partidos con `gameType` distinto de "R" -- 1,604 de spring
training, 165 de postemporada, 312 "Unknown" -- no se compararon contra
Retrosheet porque los game logs estándar de Retrosheet no incluyen
esos partidos; no es una falla de la fuente nueva.)

### Paso 3 — Backtest inmediato sobre 2022-2025: el blend pierde contra el mercado actual

Se corrió el mismo blend 30/70 (peso **fijo**, sin reajustar, tal como
pediste) continuando el walk-forward de Elo/tasas de anotación
directamente desde donde había quedado calentado con 2011-2021 (mismo
estado, sin reiniciar nada) — `backtest_mlb_confirmar_reciente.py`.
Se usó la cuota de cierre de **FanDuel** (elegida automáticamente en
99.99% de los partidos, el único libro disponible en casi todos —
comparación limpia con un solo libro, igual criterio que el dataset
2011-2021).

**Resultado sobre 8,647 partidos de temporada regular 2022-2025:**

| Fuente | Accuracy | Brier |
|---|---|---|
| Modelo puro (Binomial Negativa) | 55.49% | 0.2552 |
| **Mercado real (FanDuel, vig-removed)** | **58.52%** | **0.2408** |
| Blend 30/70 (peso fijo de la Ronda 3) | 57.88% | 0.2421 |

**El blend pierde contra el mercado en las dos métricas, con
significancia estadística**: accuracy −0.64pp (IC 95% bootstrap
[−1.23pp, −0.03pp], no cruza cero) y Brier +0.0013 (IC 95%
[+0.0006, +0.0020], no cruza cero). Esto es lo opuesto de lo que se
encontró en 2011-2021 (Ronda 3).

**Por qué — el mercado se volvió mucho más eficiente, año a año, de
forma clara y consistente:**

| Temporada | n | Accuracy mercado | Accuracy blend | Brier mercado | Brier blend |
|---|---|---|---|---|---|
| 2022 | 2,279 | 56.74% | 56.30% | 0.2441 | 0.2457 |
| 2023 | 2,348 | 57.07% | 55.79% | 0.2432 | 0.2447 |
| 2024 | 2,357 | 59.06% | 58.17% | 0.2399 | 0.2414 |
| 2025 (parcial, hasta agosto) | 1,663 | 62.24% | 62.60% | 0.2344 | 0.2346 |

La accuracy del mercado sube de forma **monótona y marcada** de 56.74%
en 2022 a 62.24% en 2025 (+5.5 puntos porcentuales en 4 temporadas) —
consistente con la hipótesis de partida de esta ronda ("los mercados de
apuestas se ajustan con el tiempo"). El modelo/blend, en cambio, se
mantiene relativamente estable (~55-58%) — no mejora al mismo ritmo.
**Para 2025 en particular, la brecha ya no es significativa** (accuracy
+0.36pp, IC 95% [−0.84pp, +1.56pp]; Brier +0.0002, IC 95%
[−0.0016, +0.0019] — ambos cruzan cero): en los datos más recientes el
blend está a la par del mercado, ni mejor ni peor con certeza
estadística, pero **ya no le gana** como sí parecía en 2011-2021.

### Paso 4 — No hizo falta el plan de respaldo (seguimiento en vivo), pero sigue siendo valioso

Se encontró una fuente real, así que no fue necesario apoyarse
únicamente en el seguimiento en vivo de la Ronda 6. **El seguimiento en
vivo sigue corriendo solo y sigue teniendo valor** — esta fuente nueva
termina el 16 de agosto de 2025, así que el seguimiento en vivo (que
arrancó a registrar partidos reales el 9 de septiembre de 2026) es la
única forma de saber qué pasó entre esas dos fechas y qué está pasando
ahora mismo.

### Paso 6 — Decisión, con el mismo criterio de siempre

**Se retracta la conclusión de la Ronda 3/4**: el blend 30/70 de run
line **no califica más como candidato serio** — perdía contra el
mercado real 2022-2025 en accuracy Y Brier a la vez, con significancia
estadística. La ventaja de 2011-2021 no se sostiene con datos más
recientes y verificados. **No se activa nada en producción** (tampoco
se iba a hacer, pero ahora la razón es más fuerte: el hallazgo de la
Ronda 3 ya no tiene el respaldo que parecía tener).

**Lectura constructiva, no solo negativa**: el patrón año a año sugiere
que el mercado de run line se volvió sustancialmente más eficiente
entre 2022 y 2025 (muy plausible: consolidación de casas de apuestas
legales en EE.UU. post-2018, más liquidez, más apostadores
sofisticados) — no que el modelo haya empeorado. Para 2025, el blend ya
no pierde con significancia, lo cual deja abierta la pregunta de si
hay margen real hoy (ni se confirma ni se descarta con la muestra
parcial de 2025). El seguimiento en vivo (Ronda 6) es el que va a
poder contestar esto con datos genuinamente actuales, mes a mes.

### Qué falta — actualizado (Ronda 7)

1. **El blend de run line ya NO es un candidato para activar** — se
   retracta la Ronda 3/4. Sigue siendo la variante más prometedora de
   todo este proceso, pero no hay evidencia reciente que la respalde.
2. **Fuente nueva de calidad para futuros backtests de MLB**:
   `ArnavSaraogi/mlb-odds-scraper` (GitHub release, 2021-2025,
   verificada 97.92% contra Retrosheet) es muy superior al mirror viejo
   de la Ronda 1 — vale la pena usarla como base si se retoma cualquier
   backtest de MLB en el futuro, incluyendo una nueva oportunidad de
   revisar el rating de abridor (Paso 1 de la Ronda 2) con datos
   confiables de mercado 2022-2025, algo que no se pudo hacer antes por
   el problema de integridad del mirror viejo. No se hizo en este pase
   (fuera de alcance de lo pedido).
3. **El seguimiento en vivo (Ronda 6) sigue corriendo y ahora es más
   importante que antes** — es la única fuente de datos posteriores a
   agosto de 2025, justo el período más relevante para saber si hay
   ventaja real *hoy*.
4. Nada se conecta a producción.

**Archivo nuevo de este pase**: `backtest_mlb_confirmar_reciente.py`.
Dato nuevo: `data/raw/mlb_odds_dataset_2021_2025.json` (~80MB, descargado
del release de GitHub citado arriba — no comiteado, mismo criterio que
los demás archivos de terceros pesados).

---

## Ronda 8 — Panorama completo y definitivo de los tres mercados

Con la fuente nueva de la Ronda 7 ya verificada (97.92% contra
Retrosheet), quedaban dos cosas pendientes desde hace varias rondas que
esa misma fuente podía desbloquear: moneyline con rating de abridor
contra mercado real (Ronda 2, nunca se pudo por el cruce roto del
dataset viejo) y over/under contra mercado real de verdad (Ronda 2,
nunca se pudo porque el dataset viejo solo traía una cuota combinada).
Se resolvieron los dos en este pase.

### Paso 1 — El cruce con abridores es confiable, sin research adicional

Retrosheet ya trae el abridor de cada equipo en la misma fila que el
resultado (no hace falta cruzar nada para eso, igual que en la Ronda 2)
— **cobertura 100% de abridores identificados en las cuatro temporadas
2022-2025** (2,430/2,430/2,429/2,430 partidos, respectivamente). Lo
único que había que cruzar era la cuota real de mercado con el partido
de Retrosheet correspondiente, y eso ya se verificó al 97.92% en la
Ronda 7. Conclusión: **no hace falta ningún research nuevo — el cruce
ya estaba resuelto**, solo había que usarlo para moneyline en vez de
(o además de) run line.

### Paso 2 — Moneyline con abridor contra mercado real (primera vez)

`backtest_mlb_moneyline_pitcher_confirmar.py`: mismo Elo de equipo +
abridor de la Ronda 2 (constantes fijas, sin reajustar: `K_abridor=3.0`,
peso `0.30`), calculado puramente sobre Retrosheet 2011-2025 walk-forward
(sin depender de ningún dataset de cuotas para el estado), evaluado
contra la cuota real de moneyline de la fuente nueva para 2022-2025
(8,797 partidos con marcador verificado — 151 descartados por no
coincidir el marcador entre las dos fuentes, 771 sin cuota de moneyline
disponible en el dataset nuevo).

| Variante | Accuracy | Brier |
|---|---|---|
| Solo equipo (Elo) | 56.63% | 0.2435 |
| Equipo + abridor (Elo) | 57.16% | 0.2435 |
| **Mercado real (vig-removed)** | **58.08%** | **0.2405** |

**Las dos variantes pierden contra el mercado real, con significancia
estadística en ambas métricas:**

- Solo equipo: accuracy −1.44pp (IC 95% [−2.38, −0.53]pp), Brier +0.0031
  (IC 95% [+0.0017, +0.0045]) — pierde claro en las dos.
- Equipo + abridor: accuracy −0.92pp (IC 95% [−1.86, −0.01]pp, apenas no
  cruza cero), Brier +0.0030 (IC 95% [+0.0016, +0.0044]) — sigue
  perdiendo en las dos, aunque la brecha de accuracy es visiblemente más
  chica que la de solo equipo (−0.92pp vs. −1.44pp).

**El abridor sí ayuda** (mismo hallazgo direccional que la Ronda 2, ahora
confirmado contra mercado real en vez de solo contra resultado real) —
mejora accuracy +0.53pp sobre el equipo solo, y acorta a más de la mitad
la brecha de accuracy contra el mercado. **Pero no alcanza para
ganarle al mercado** — con este diseño de rating de abridor (Elo simple
por resultado del partido, no por carreras permitidas atribuidas), la
brecha se achica pero no se cierra.

### Paso 3 — Decisión: moneyline, ni con abridor, no califica

Por el mismo criterio bidireccional de siempre: ninguna variante de
moneyline le gana al mercado real en accuracy Y Brier a la vez. **No hay
nada más para investigar en moneyline con los datos actuales** — como
anticipaste, sin una fuente de datos de pitcheo genuinamente más rica
(carreras permitidas reales por abridor, no solo Elo por resultado del
partido) no hay margen adicional que explorar con lo que tenemos.

### Paso 4 — Over/Under contra mercado real (primera vez en todo el proyecto)

La fuente nueva **sí trae `overOdds`/`underOdds` separados** por casa de
apuestas (con apertura y cierre) — se pudo validar Over/Under contra un
mercado real de verdad por primera vez desde que arrancó esta
investigación de MLB. `backtest_mlb_over_under_confirmar.py`: continúa
el mismo estado de tasas de anotación rolling / dispersión de la
Binomial Negativa de la Ronda 7, evaluando Over/Under en vez de run
line para 2022-2025 (n=8,392, después de descartar los partidos con
`push` exacto en la línea, que no se pueden clasificar como acierto o
error).

| Variante | Accuracy | Brier |
|---|---|---|
| Poisson | 50.38% | 0.2851 |
| Binomial Negativa | 50.70% | 0.2674 |
| **Mercado real (vig-removed)** | **51.82%** | **0.2492** |

**Ninguna de las dos distribuciones le gana al mercado real:**

- Poisson: accuracy −1.44pp (IC 95% [−2.90, +0.00]pp, prácticamente toca
  cero) — no significativo; Brier +0.0359 (IC 95% [+0.0317, +0.0402]) —
  significativamente peor.
- Binomial Negativa: accuracy −1.12pp (IC 95% [−2.61, +0.36]pp) — **no
  significativo** (cruza cero); Brier +0.0182 (IC 95% [+0.0152,
  +0.0214]) — significativamente peor, aunque **mucho mejor que
  Poisson** (0.2674 vs. 0.2851, la misma ventaja de calibración que ya
  se venía viendo desde la Ronda 2).

**Lectura**: en accuracy el modelo no se distingue claramente del
mercado (la diferencia no es significativa con ninguna de las dos
distribuciones) — pero el mercado tiene una calibración marcadamente
mejor en los dos casos. Coherente con la teoría de mercados de apuestas:
el over/under es notoriamente difícil de predecir en dirección
(accuracy cerca de 50-52% es normal, incluso para un mercado bien
calibrado — el número interesante ahí es el Brier, no la accuracy), y en
eso el mercado sigue siendo mejor que el modelo. Sí queda confirmado con
evidencia real, por primera vez, que **Binomial Negativa es la
distribución correcta para carreras de MLB** (mejor Brier que Poisson,
de forma consistente y grande, en dos datasets independientes ahora:
2011-2021 en la Ronda 2 y 2022-2025 en este pase).

### Paso 5 — Nada en producción

Confirmado: los dos scripts nuevos son standalone, no tocan
`src/engines/` ni ningún JSON de configuración, no se conectan a la UI.

### Panorama completo y definitivo de los tres mercados de MLB

| Mercado | Mejor variante encontrada | ¿Le gana al mercado real? |
|---|---|---|
| Moneyline | Equipo + abridor (Elo) | **No** — pierde en accuracy y Brier (2011-2021 y 2022-2025) |
| Run line | Blend 30% modelo Bin.Neg. / 70% mercado | **No** — ganaba en 2011-2021 (Ronda 3), pierde en 2022-2025 (Ronda 7); el mercado se volvió más eficiente con el tiempo |
| Over/Under | Binomial Negativa | **No** — mejor Brier que Poisson, pero ninguna de las dos le gana al mercado real (primera validación real de este mercado, Ronda 8) |

**Con esto, la investigación de MLB llega a un panorama completo y
consistente en los tres mercados: ninguna variante probada hasta ahora
le gana al mercado real de forma sólida y sostenida.** El seguimiento en
vivo (Ronda 6) sigue corriendo solo y sigue siendo la única fuente que
puede confirmar si algo cambia con datos genuinamente actuales
(posteriores a agosto de 2025). Fuera de eso, no queda evidencia
pendiente de investigar con los datos disponibles hoy — cualquier
avance futuro necesitaría una fuente de datos nueva (pitcheo más rico
para moneyline, o cuotas más recientes que agosto de 2025 para
cualquiera de los tres mercados), no solo mejor procesamiento de lo que
ya se tiene.

**Archivos nuevos de este pase**: `backtest_mlb_moneyline_pitcher_confirmar.py`,
`backtest_mlb_over_under_confirmar.py`.

---

## Ronda 9 — ¿Hay un subgrupo de alta confianza que le gane al mercado? No, en ningún mercado

Última pregunta antes de cerrar el tema: aunque en promedio ningún
mercado le gana al mercado real, ¿existe un umbral de probabilidad
("el modelo está muy seguro, sin importar el lado") donde sí le gane,
igual que pasa con tenis? Se auditó con la misma disciplina train/test
que ya se usó para encontrar (y después descartar) el blend de run line.

### Paso 1-2 — Metodología

`backtest_mlb_umbral_confianza.py` reusa los tres backtests ya
verificados de la Ronda 7/8 (mismos datos, mismo estado, nada nuevo que
levantar). Para cada mercado, se usa el **modelo puro** (no el blend
30/70 de run line, que ya se descartó en la Ronda 7 — acá interesa la
confianza del modelo en sí mismo): equipo+abridor para moneyline,
Binomial Negativa para run line y para over/under.

Se probó cada umbral (0.50 a 0.75) filtrando a "probabilidad del pick
≥ umbral, sin importar de qué lado" y comparando accuracy/Brier del
modelo contra el mercado real **dentro de ese mismo subgrupo**. Para
evitar repetir el error de la Ronda 3 (elegir el umbral ganador mirando
los mismos datos que después "confirman" el resultado), el umbral solo
se elige mirando **calibración (temporadas 2022-2023)**, y recién ahí se
confirma contra **test (temporadas 2024-2025, nunca vistas durante la
elección)**. Un umbral con menos de 100 partidos en cualquiera de los
dos tramos se marca explícitamente como muestra chica, poco confiable,
aunque el intervalo de confianza no cruce cero.

### Paso 3 — Resultado: ningún umbral pasa ni la primera etapa (calibración)

**En los tres mercados, ningún umbral de probabilidad le gana al
mercado real en accuracy Y Brier a la vez, ni siquiera en la muestra de
calibración** — no hizo falta llegar a la etapa de test porque no hubo
ningún candidato que confirmar:

| Mercado | Umbral | n (calibración) | Accuracy modelo | Accuracy mercado | Brier modelo | Brier mercado |
|---|---|---|---|---|---|---|
| Moneyline (equipo+abridor) | ≥0.50 | 4,725 | 57.08% | 58.79% | 0.2433 | 0.2398 |
| Moneyline | ≥0.65 | 819 | 65.81% | 66.06% | 0.2269 | 0.2224 |
| Run line (modelo puro) | ≥0.50 | 4,627 | 54.40% | 56.91% | 0.2588 | 0.2436 |
| Run line | ≥0.70 | 913 | 57.28% | 58.60% | 0.2803 | 0.2422 |
| Over/Under (Bin. Neg.) | ≥0.50 | 4,471 | 49.36% | 51.62% | 0.2695 | 0.2495 |
| Over/Under | ≥0.75 | 311 | 47.59% | 54.34% | 0.3571 | 0.2484 |

(tabla resumida — el barrido completo probó 6 umbrales por mercado,
0.50/0.55/0.60/0.65/0.70/0.75; el patrón es el mismo en todos los
puntos intermedios, ver salida completa del script para el detalle).

**Hallazgo adicional, más interesante que un simple "no hay nada"**: en
run line y over/under, el **Brier del modelo empeora a medida que sube
el umbral** (run line: 0.2436→0.2954 de umbral 0.50 a 0.75; over/under:
0.2495→0.3571) — mientras que el Brier del mercado se mantiene
prácticamente constante en los dos casos. Es decir, **el modelo está
más sobre-confiado justo en los partidos donde dice estar más seguro**
— lo opuesto de lo que se esperaría de un modelo bien calibrado, y
coherente con el patrón de calibración pobre ya documentado en Brier a
lo largo de todo este proyecto de MLB. En moneyline el Brier del modelo
sí mejora con el umbral (igual que el del mercado), pero el mercado
mejora al mismo ritmo o más, así que la brecha nunca se cierra.

### Paso 4 — Decisión: confirmado, no hay ninguna ventaja real en MLB hoy

**No se encontró ningún umbral, en ningún mercado, que le gane al
mercado real en accuracy Y Brier a la vez, ni en calibración — por lo
tanto no hay nada que confirmar en test, y no hay ningún candidato
serio de este tipo.** Con esto, y sumado a lo ya investigado en rondas
anteriores (EV auditado y descartado como criterio en general; blend de
run line encontrado y después descartado con datos más recientes;
moneyline y over/under sin ventaja ni en promedio ni por subgrupo de
confianza), **queda confirmado con evidencia exhaustiva que no existe
ninguna versión de MLB — ni por mercado, ni por EV, ni por probabilidad,
ni por subgrupos de alta confianza — con ventaja real sobre el mercado
actual (2022-2025).**

### Paso 5 — Nada en producción

Confirmado: `backtest_mlb_umbral_confianza.py` es standalone, solo
reusa los backtests ya existentes, no toca nada de producción.

### Cierre de la investigación de MLB (por ahora)

La investigación de MLB queda en un estado honesto y completo: **ningún
enfoque probado hasta ahora (moneyline con o sin abridor, run line con
Poisson o Binomial Negativa con o sin blend, over/under, ni ningún
subgrupo de EV o de confianza en ninguno de los tres mercados) le gana
al mercado real de forma sólida y sostenida con los datos disponibles
hoy.** El único camino con evidencia real de mejora (el abridor en
moneyline, +0.53pp de accuracy sobre el equipo solo) no alcanza para
cerrar la brecha. El seguimiento en vivo (Ronda 6) sigue corriendo solo
y es la única fuente que puede aportar evidencia genuinamente nueva
(posterior a agosto de 2025) sin necesitar otra fuente de datos.
Cualquier avance futuro real necesitaría, como mínimo, una de estas dos
cosas: una fuente de datos de pitcheo más rica que Retrosheet (carreras
permitidas reales, no solo Elo por resultado), o suficiente acumulación
del seguimiento en vivo para saber si algo cambió después de agosto de
2025.

**Archivo nuevo de este pase**: `backtest_mlb_umbral_confianza.py`.

---

## Ronda 10 — Park factor, forma reciente con decay y H2H: tampoco cierran la brecha

Última línea de investigación antes de dar por cerrado el tema (por
ahora): ¿ayuda sumar variables que el modelo hoy no usa — efecto de
estadio, forma reciente ponderada, historial de enfrentamientos
directos?

### Paso 1 — Estado real del modelo, confirmado en el código (no asumido)

MLB **no tiene motor en `src/engines/`** — se confirmó de nuevo
revisando el directorio (`football.py`, `tennis_improved.py`,
`tennis_validator.py`, nada de MLB). El "modelo de run line" vive
enteramente en los scripts de investigación (`backtest_mlb.py`,
`mlb_live_tracking.py`). Revisando el código línea por línea:

- **Forma reciente**: SÍ hay algo, pero es más simple de lo que
  parecía. `anotadas`/`permitidas` son `deque(maxlen=ROLLING_N)` con
  `ROLLING_N=20` — un **rolling window plano de los últimos 20
  partidos**, con **el mismo peso** para el partido de hace 20 fechas
  que para el de ayer (no hay decay, no hay ponderación exponencial
  como en tenis/fútbol). Antes de tener 10 partidos acumulados
  (`MIN_ROLLING_PARA_CONFIAR=10`) el modelo directamente no evalúa ese
  partido.
- **Park factor**: **NO existe** — el promedio de liga (`liga_avg`) es
  un único número walk-forward para toda la liga, sin ningún ajuste
  por estadio. Confirmado revisando `backtest_mlb.py` y
  `mlb_live_tracking.py` completos: no hay ninguna referencia a
  `park_id`, `venue`, ni nada de estadio.
- **H2H**: **NO existe** — no hay ninguna estructura que agrupe
  partidos por par de equipos específico; el modelo trata cada partido
  como equipo-vs-liga, nunca equipo-vs-este-rival-en-particular.

### Paso 2 — Park factor: se pudo construir, no ayuda

Retrosheet trae el ID del estadio en cada partido (campo 17 del game
log, ej. `CHI11` = Wrigley Field) — se construyó un park factor simple
con shrinkage hacia 1.0 (neutro) cuando hay pocos partidos observados
en ese estadio todavía (`PF = (suma_carreras_park + K×liga_avg) /
((n_park + K) × liga_avg)`, con `K=150` partidos de prior — no se
ajustó, es una constante razonable de sentido común: ~2 temporadas de
partidos de local). Se multiplica por `lh`/`la` (ambos equipos, ya que
el efecto de estadio aplica a las dos ofensas por igual).

### Paso 3 — Forma reciente con decay: mejora la calibración, no cierra la brecha

Se reemplazó el rolling plano por un promedio exponencial (EWMA), con
el half-life (en partidos) elegido **solo con datos de calibración**
(2022-2023), probando 10/15/20/30/50 partidos. Ganador en calibración:
**30 partidos**.

### Paso 4 — H2H: descartado con evidencia, no se forzó

Antes de construir un backtest completo, se hizo un chequeo más
económico: para los 8,568 partidos 2022-2025 con al menos 3
enfrentamientos previos entre ese par específico de equipos disponibles
(walk-forward, nunca mirando el futuro), se calculó la correlación
entre (a) cuánto se desvía el promedio de carreras de esos
enfrentamientos previos respecto del promedio de liga, y (b) el
residuo real del modelo actual (carreras reales menos carreras
predichas) en el partido de hoy. **Correlación: −0.04** — sobre 8,568
casos eso es estadísticamente distinto de cero, pero la magnitud es
despreciable (explica bien por debajo del 1% de la varianza del
residuo) y además tiene el signo contrario al esperado. Coherente con
la sospecha de partida: como los planteles cambian año a año, un
historial de enfrentamientos que mezcla partidos de hace 10 años con
partidos recientes no aporta señal real una vez que ya se tiene en
cuenta la fuerza actual de cada equipo. **No se construyó un backtest
completo para H2H — la señal ya se había descartado en este paso
previo, tal como pediste ("si la muestra es muy chica... decilo con
claridad en vez de forzarlo").**

### Paso 5 — Backtest de cada variante, con la misma disciplina de siempre

`backtest_mlb_variables_adicionales.py`, continuando el mismo estado
walk-forward ya validado (2011-2021 con el dataset viejo, 2022-2025 con
la fuente nueva verificada), calibración 2022-2023 / test 2024-2025:

| Variante | Brier calibración | Brier test | Accuracy test | ¿Gana al mercado (test, IC95)? |
|---|---|---|---|---|
| Baseline (actual) | 0.2677 | 0.2592 | 59.13% (mkt 60.37%) | No — IC acc [−2.34,−0.12]pp, IC brier [+0.0166,+0.0267] |
| +Park factor | 0.2682 | 0.2592 | 58.88% (mkt 60.37%) | No — prácticamente igual al baseline |
| +Decay (half-life=30) | 0.2619 | 0.2524 | 58.83% (mkt 60.37%) | No — mejora Brier sobre el baseline, pero sigue perdiendo contra el mercado |
| +Park+Decay | 0.2624 | 0.2524 | 59.05% (mkt 60.37%) | No |

### Paso 6 — Decisión: ninguna variable adicional califica

**Ninguna de las cuatro variantes le gana al mercado real en accuracy Y
Brier a la vez — ninguna pasó siquiera la etapa de calibración**, así
que no hizo falta llegar a la confirmación en test para descartarlas.
Un detalle que vale la pena guardar para el futuro: **decay sí mejora
la calibración del modelo de forma consistente** (Brier de
calibración 0.2677→0.2619, de test 0.2592→0.2524) — no alcanza para
cerrar la brecha contra el mercado, pero si alguna vez se retoma el
diseño del modelo de carreras (por ejemplo junto con una fuente de
pitcheo más rica), reemplazar el rolling plano por un EWMA con
half-life ~30 partidos es una mejora de calibración real y barata de
sumar. Park factor, en cambio, no mostró ninguna mejora medible con
este diseño simple.

**Confirmación adicional de lo que ya se sabía**: con esto, park
factor, forma reciente con decay y H2H se suman a la lista de cosas
investigadas y descartadas (junto con EV, umbrales de probabilidad y
subgrupos de confianza de la Ronda 9) — la conclusión sigue siendo la
misma: **hace falta información genuinamente nueva (tipo Statcast:
velocidad de bateo, ángulo de lanzamiento, alineaciones reales del día,
clima) para tener una chance real, no más ajustes sobre las mismas
variables que ya se vienen probando.**

### Paso 7 — Nada en producción

Confirmado: `backtest_mlb_variables_adicionales.py` es standalone, no
toca nada de producción.

### Paso 8 — Partidos de hoy en los tres mercados (solo observación)

**Aclaración importante antes de la tabla**: como ya se confirmó en
las Rondas 8 y 9 que ningún mercado le gana al mercado real en
promedio, y en esta ronda que tampoco lo logra ninguna variante nueva,
**esta tabla es pura observación — no es una recomendación de apuesta
ni algo para actuar con dinero real.** El modelo usado es el mismo que
ya corre en `mlb_live_tracking.py` (equipo con Elo para moneyline, sin
abridor por simplicidad de este cálculo puntual — mapear el nombre
corto del abridor de SharpAPI a un ID de Retrosheet de forma confiable
no se justifica para una foto de un solo día; Binomial Negativa con
rolling plano para run line y over/under, la misma variante "baseline"
que siguió sin ganarle al mercado en esta ronda). Cuotas reales de
SharpAPI, tomadas hoy 9 de septiembre de 2026 (dos partidos ya en curso
al momento de la consulta y no tienen cuota pregame disponible: Tigers
vs. Twins, y Blue Jays @ Athletics solo con moneyline).

Ver la tabla completa en la respuesta de la terminal.

**Archivo nuevo de este pase**: `backtest_mlb_variables_adicionales.py`.

## Ronda 11 — Bullpen aislado con boxscores reales: tampoco cierra la brecha

A pedido del usuario (quería que el motor tomara en cuenta abridor,
localía y bullpen), se revisó qué de eso ya se había probado. Abridor
(Ronda 2/8) y localía/park factor (Ronda 10) ya estaban investigados y
descartados. **Bullpen nunca se había aislado como variable propia** — el
Elo de equipo mezcla abridor+bullpen+ofensiva por igual (Ronda 2, Paso 1b)
y los game logs de Retrosheet no traen ningún desglose de bullpen (solo
marcador total y el ID del abridor). Esta ronda cierra ese hueco.

### Paso 1 — Fuente de datos nueva y gratis: boxscores de la MLB Stats API

La misma MLB Stats API que ya usa `mlb_live_tracking.py` para resultados en
vivo (gratis, sin API key) trae el boxscore completo de cada partido, con
línea individual por pitcher y un flag `gamesStarted` que distingue
abridor de relevista. Confirmado con una llamada real (Rays @ Tigers, 1 de
junio 2026): 4 pitchers, el primero con `gamesStarted=1` (abridor) y los
otros 3 con `gamesStarted=0` (bullpen), cada uno con sus propias entradas
lanzadas y carreras limpias permitidas. Con eso se puede calcular, partido
por partido, cuántas carreras/entradas le tocaron **solo al bullpen** de
cada equipo — algo que no existía en ninguna fuente ya cacheada del
proyecto.

**Descarga**: `mlb_bullpen_data.py`, nuevo. Por temporada, pide el
calendario completo (`/api/v1/schedule?sportId=1&season=X&gameType=R`) y
después el boxscore de cada partido finalizado
(`/api/v1/game/{gamePk}/boxscore`), con 8 hilos en paralelo y caché
resumible en `data/raw/mlb_boxscores/{season}.jsonl` (si se corta a
mitad de camino, la próxima corrida no vuelve a pedir los partidos ya
guardados). Cubre 2022-2025 (mismo rango que el dataset de cuotas reales
verificado en la Ronda 7/8) — **9,712 de 9,722 partidos de temporada
regular** quedaron con boxscore utilizable (99.9%; el resto sin datos de
pitcheo disponibles en la API para ese partido puntual).

### Paso 2 — Diseño del rating de bullpen aislado

En vez de reemplazar `defensa_equipo` (carreras permitidas rolling, que ya
mezcla abridor+bullpen sin distinguir) por un número nuevo de la nada, se
lo separó en dos componentes rolling — ERA de abridores del equipo y ERA
de bullpen del equipo, ambos por partido, ventana de 20 partidos igual que
el resto del modelo — y se los recombinó ponderando por la fracción de
entradas que ese equipo le da típicamente a cada uno (también rolling,
específica de cada equipo, no una constante fija liga-completa):

```
defensa_combinada_X = frac_abridor_X * (ERA_abridor_X / liga_ERA_abridor)
                     + frac_bullpen_X * (ERA_bullpen_X / liga_ERA_bullpen)
```

Todo lo demás (ataque, dispersión Binomial Negativa, matriz conjunta de
carreras, blend con mercado) es exactamente el mismo mecanismo ya
validado — el único cambio es cómo se calcula `defensa_home`/`defensa_away`
antes de armar la matriz. El bullpen recién puede empezar a calentar en
2022 (no hay boxscores de temporadas anteriores), así que usa el mismo
umbral `MIN_ROLLING_PARA_CONFIAR=10` antes de confiar en el rolling de un
equipo — los primeros partidos de 2022 de cada equipo quedan fuera de la
evaluación de esta variante por eso, igual que le pasa al resto del modelo
al arrancar cualquier temporada nueva.

### Paso 3 — Backtest walk-forward 2022-2025, mismo criterio de siempre

`backtest_mlb_bullpen.py`: continúa el mismo estado 2011-2021 ya validado
(ataque/permitidas/dispersión), evalúa 2022-2025 con cuota real
(run line, moneyline, totales, mismos datasets ya verificados de las
Rondas 7/8), bootstrap de 5,000 muestras para el intervalo de confianza de
la diferencia contra mercado:

| Mercado | Variante | Accuracy | Brier | ¿Gana al mercado? |
|---|---|---|---|---|
| Run line (n=8,481) | Solo equipo (baseline) | 55.57% | 0.2552 | No |
| Run line | **+ bullpen aislado** | **55.06%** | **0.2569** | No — peor que el baseline en las dos métricas |
| Run line | Mercado real | 58.59% | 0.2407 | — |
| Moneyline (n=8,481) | Solo equipo (baseline) | 53.21% | 0.2595 | No |
| Moneyline | **+ bullpen aislado** | **53.40%** | **0.2610** | No — accuracy +0.19pp pero Brier peor |
| Moneyline | Mercado real | 58.21% | 0.2402 | — |
| Totales (n=8,236) | Solo equipo (baseline) | 50.63% | 0.2678 | No |
| Totales | **+ bullpen aislado** | **50.13%** | **0.2674** | No — accuracy peor, Brier casi igual |
| Totales | Mercado real | 51.87% | 0.2491 | — |

**El bullpen aislado no mejora el baseline en ningún mercado** — en run
line y totales queda peor en accuracy Y Brier a la vez; en moneyline hay
una mejora mínima de accuracy (+0.19pp) pero con Brier peor, así que no
pasa el criterio bidireccional. Ninguna de las dos variantes se acerca a
cerrarle la brecha al mercado real, que sigue ganando por 3-5 puntos de
accuracy en los tres mercados, igual que en todas las rondas anteriores.

### Paso 4 — Decisión: bullpen aislado tampoco califica

Mismo criterio de siempre (accuracy Y Brier a la vez, contra mercado real,
con bootstrap): **el bullpen aislado no pasa, ni siquiera le gana de forma
consistente al baseline de solo equipo.** Con esto se cierra el trío
completo que pidió el usuario — abridor (Ronda 2/8), localía/park factor
(Ronda 10) y bullpen (esta ronda) — y ninguno de los tres, solo ni
combinado, le gana al mercado real de MLB con los datos disponibles hoy.
Lectura consistente con la de la Ronda 10: la señal que ya usa el modelo
(carreras permitidas/anotadas rolling del equipo completo) ya captura la
mayor parte de lo que abridor/bullpen/localía aportan por separado —
separarlos no agrega información nueva, solo la reparte de otra forma. La
brecha contra el mercado sigue necesitando información genuinamente nueva
(Statcast, alineaciones reales del día, clima), no más reparticiones de
las mismas señales.

### Paso 5 — Nada en producción

Confirmado: `mlb_bullpen_data.py` y `backtest_mlb_bullpen.py` son
standalone, no tocan `mlb_live_tracking.py` ni ningún JSON de
configuración de producción. El motor que corre a diario sigue siendo el
mismo de siempre (Elo de equipo + Binomial Negativa sobre carreras
rolling, sin abridor/localía/bullpen).

**Archivos nuevos de este pase**: `mlb_bullpen_data.py` (descarga y caché
de boxscores), `backtest_mlb_bullpen.py` (backtest). Caché de datos:
`data/raw/mlb_boxscores/{2022..2025}.jsonl`.

## Ronda 12 — ¿Y si se suman localía + bullpen en el mismo modelo?

Pregunta directa del usuario tras la Ronda 11: si ninguno de los tres
factores (abridor, localía, bullpen) gana por separado, ¿sumarlos no
cerraría la brecha? Nunca se había probado la combinación en un solo
modelo -- cada ronda evaluó su variable de forma aislada. `backtest_mlb_combinado.py`
combina localía (Ronda 10) + split abridor/bullpen (Ronda 11) dentro del
mismo modelo de carreras (park factor multiplica `lh`/`la`, el split de
bullpen reemplaza `defensa_home`/`defensa_away`, ambos ajustes conviven
sin conflicto porque operan en el mismo framework Binomial Negativa).

El abridor-Elo de la Ronda 2/8 **no entra en esta combinación** porque
vive en un modelo distinto (clasificación binaria Elo -> probabilidad de
ganar, no un modelo de carreras) -- sumarlo requeriría inventar una
conversión Elo-a-carreras nunca validada, que sería una variable nueva sin
respaldo, no una combinación de las ya probadas.

| Mercado (n=8,481 / 8,236) | Baseline | +localía | +bullpen | +localía+bullpen |
|---|---|---|---|---|
| Run line | 55.57% / 0.2552 | 55.43% / 0.2552 | 55.06% / 0.2569 | 55.08% / 0.2568 |
| Moneyline | 53.21% / 0.2595 | 53.24% / 0.2595 | 53.40% / 0.2610 | 53.37% / 0.2610 |
| Totales | 50.63% / 0.2678 | 50.55% / 0.2680 | 50.13% / 0.2674 | 50.62% / 0.2677 |

**Combinados, quedan en un punto intermedio entre las dos variantes
individuales -- no mejor que la mejor de las dos, y siempre peor que el
mercado real por 3-5pp de accuracy en los tres mercados.** Confirma con
evidencia directa (no solo con la intuición de rondas anteriores) que
sumar variables redundantes no produce una mejora nueva: cada variable
describe una porción de la misma señal que ya captura `defensa_home`
(carreras permitidas rolling del equipo completo), así que separarla en
partes y recombinarla no agrega información que no estuviera ya ahí --
solo la reparte de otra forma, con algo de ruido extra por el camino.
**Nada en producción.** Archivo nuevo: `backtest_mlb_combinado.py`.

## Ronda 13 — Primer resultado que mejora el baseline en las dos métricas a la vez: xERA de Statcast

A pedido del usuario de investigar clima, alineación, Statcast y fatiga de
bullpen de corto plazo. Los 4 son técnicamente viables con fuentes
gratis (ver detalle abajo), pero se decidió arrancar por Statcast porque
es la única que trae información genuinamente nueva (calidad de contacto
real, no otra forma de repartir ERA/Elo ya conocidos).

### Paso 1 — Piloto barato antes de la descarga pesada

Statcast pitch-por-pitch completo (2022-2025) son ~2GB -- el endpoint de
Baseball Savant corta en 25,000 filas por consulta, así que hay que
pedirlo día por día (~740 llamadas). Antes de esa inversión se probó un
piloto barato: el **xERA de temporada anterior** de cada abridor (ya
agregado por Baseball Savant, gratis, CSV liviano de ~900 filas por
temporada vía `/leaderboard/expected_statistics?...&csv=true`), usado
como componente-abridor en vez del ERA rolling genérico del equipo. Sin
lookahead: se usa el xERA de la temporada ANTERIOR (conocido antes de que
arranque la temporada evaluada). Cruce de IDs sin fricción: Baseball
Savant y la MLB Stats API comparten el mismo esquema de `player_id`
(confirmado con una llamada real, id 657277 = Logan Webb en ambas).

`mlb_bullpen_data.py` se extendió para capturar también el ID de
abridor de cada equipo (`home_starter_id`/`away_starter_id`) en el
boxscore ya descargado en la Ronda 11.

### Paso 2 — Resultado: mejora el baseline en accuracy Y Brier a la vez (primera vez en todo el proyecto)

`backtest_mlb_statcast.py`, n=6,246 (partidos 2022-2025 con bullpen
rolling caliente Y xERA de temporada anterior del abridor disponible --
2,249 quedaron afuera por ser el primer año de ese pitcher en las
mayores o muy pocas entradas la temporada anterior):

| Mercado | Baseline | + xERA de abridor | Mercado real |
|---|---|---|---|
| Run line | 55.11% / 0.2573 | **55.57% / 0.2563** | 58.29% / 0.2416 |
| Moneyline | 52.61% / 0.2614 | **53.36% / 0.2599** | 58.29% / 0.2405 |
| Totales | 50.47% / 0.2679 | 51.31% / 0.2780 | 51.84% / 0.2492 |

**En run line y moneyline, +xERA mejora accuracy Y Brier a la vez sobre
el baseline** -- la primera variable de toda la investigación (Rondas
2-13) que lo logra en las dos métricas simultáneamente, no solo una.
Sigue sin ganarle al mercado real (gana_ambas=False todavía en los tres),
pero la brecha se achica de forma consistente: run line de −3.19pp a
−2.72pp de accuracy contra mercado, moneyline de −5.68pp a −4.93pp. En
totales el resultado es mixto (mejor accuracy, peor Brier) -- tiene
sentido, xERA describe calidad de pitcheo (para quién gana), no
predice bien la dirección de un mercado ya muy eficiente en total de
carreras.

### Paso 3 — Decisión: primera señal real, justifica escalar a la versión completa

Con la misma disciplina de "solo escalar si el piloto barato muestra
algo": **este es el primer indicio real de que hay información genuina
en Statcast que el modelo actual no captura.** Nada entra en producción
todavía (sigue sin ganarle al mercado), pero justifica el próximo paso:
descargar Statcast pitch-por-pitch completo (2022-2025, ~2GB, walk-forward
real por partido en vez de un solo número fijo por temporada) para ver si
la versión completa cierra la brecha que quedó, en vez de solo achicarla.

### Otras 3 líneas pendientes del pedido del usuario (investigadas, no construidas)

- **Clima**: clima real post-partido ya está gratis en la MLB Stats API
  (`gameData.weather` del game feed). Pronóstico pre-partido: Open-Meteo,
  gratis, sin API key, por hora, varios días de anticipación -- falta
  mapear los 30 estadios a coordenadas + techo abierto/domo.
- **Alineación real**: abridor probable disponible con días de
  anticipación; lineup completo de bateadores recién se publica 1-3
  horas antes del partido (limitación real de la fuente, no nuestra);
  zurdo/derecho de cada jugador vía `/people/{id}`, cacheable para
  siempre.
- **Fatiga de bullpen de corto plazo**: no requiere ninguna fuente nueva
  -- ya está en `data/raw/mlb_boxscores/`: falta construir la variable
  (entradas lanzadas por el bullpen en el/los partidos más recientes),
  no conseguir datos.

**Archivos de este pase**: `backtest_mlb_statcast.py` (backtest),
`mlb_bullpen_data.py` extendido con `home_starter_id`/`away_starter_id`,
`data/raw/statcast_xera_pitcher_{2021..2025}.csv` (xERA por temporada).
Nada en producción.

## Ronda 14 — Version completa de Statcast (walk-forward por pitcher): peor que el piloto, no gana

Escalando la Ronda 13 como se dejo planteado: en vez de un xERA fijo de
temporada anterior, usar Statcast pitch-por-pitch real dentro de la misma
temporada, actualizado partido a partido.

### Paso 1 — Descarga completa y diseño del rating

`statcast_pitch_data.py` descarga Statcast dia por dia (el endpoint corta
en 25,000 filas por consulta) para 2022-2025 y agrega de inmediato a
nivel (fecha, gamePk, pitcher_id) -- no se guarda el crudo (~2GB), solo el
agregado. Metrica clave: `delta_pitcher_run_exp` (carreras esperadas
ganadas/perdidas por ese lanzamiento puntual). Cache resumible en
`data/raw/statcast_pitcher_game/{season}.jsonl`.

Para completar el cruce tambien hizo falta terminar la descarga de
boxscores que habia quedado a medias (`mlb_bullpen_data.py`): 2024 le
faltaban 228 partidos y 2025 no se habia empezado. Se retomo sin volver a
pedir lo ya cacheado y quedo completa (2022: 2,422 partidos, 2023: 2,433,
2024: 2,428, 2025: 2,429 -- 0 fallos en los ~2,650 partidos nuevos).

`backtest_mlb_statcast_full.py` construye el rating con la misma
estructura de siempre (defensa_combinada = frac_abridor*componente +
frac_bullpen*componente) pero con dos cambios frente a la Ronda 13:

  1. Componente abridor por IDENTIDAD del pitcher especifico de hoy
     (no promedio de equipo), rolling sobre sus ultimos 5 arranques
     (`N_STARTS_ROLLING`), minimo 3 arranques con datos para confiar
     (`MIN_STARTS_PITCHER`).
  2. Componente bullpen: rolling de equipo sobre `ROLLING_N`=20 partidos
     (mismo criterio de siempre), pero con la tasa de Statcast en vez de
     ERA real.
  3. Conversion a escala ERA equivalente igual que el piloto (constante
     PITCHES_POR_ENTRADA=16.5) para que el factor sea comparable al resto
     del modelo.

### Paso 2 — Resultado: peor que el piloto de la Ronda 13, no pasa el criterio en ningun mercado

`backtest_mlb_statcast_full.py`, n=7,174 (run line/moneyline) / 6,966
(totales) -- de 8,657 partidos limpios 2022-2025, 1,464 quedaron afuera
por rolling del pitcher especifico aun no caliente (menos de 3 arranques
con datos):

| Mercado | Baseline | + Statcast walk-forward | Mercado real |
|---|---|---|---|
| Run line | 55.44% / 0.2561 | 54.29% / 0.2612 | 58.52% / 0.2408 |
| Moneyline | 52.84% / 0.2603 | 53.96% / 0.2663 | 58.03% / 0.2407 |
| Totales | 50.69% / 0.2676 | 50.23% / 0.2729 | 52.01% / 0.2491 |

**Peor que el baseline en run line y totales (accuracy Y Brier a la vez);
en moneyline mejora accuracy pero empeora Brier, asi que tampoco pasa el
criterio bidireccional.** Es una regresion frente al piloto de la Ronda
13 (que si mejoraba baseline en run line y moneyline con el xERA fijo de
temporada anterior) -- la version "con mas jugo" que se esperaba termino
siendo peor que la barata. Contra el mercado real la brecha sigue en
4-5pp de accuracy en los tres mercados, igual o peor que en rondas
anteriores.

### Paso 3 — Decision: el walk-forward por pitcher especifico no califica

Mismo criterio de siempre: no pasa. Lectura mas probable: el rolling de
solo 5 arranques por pitcher especifico es una muestra muy chica para
estabilizar una tasa por lanzamiento (`delta_pitcher_run_exp` tiene alta
varianza partido a partido), asi que el ruido de esa muestra chica pesa
mas que la ganancia de precision por partido que se esperaba de tener el
dato mas fresco. El xERA agregado de toda la temporada anterior (Ronda
13) promedia sobre ~30 arranques y por eso queda mas estable, aunque sea
menos "actual". Con esto se cierra la linea de Statcast en su forma
actual -- no porque falte informacion (la fuente es genuinamente nueva),
sino porque la forma de agregarla dia a dia no encontro una ventana de
rolling que la aproveche mejor que un promedio de temporada completa.

**Nada en produccion.** Archivos nuevos: `statcast_pitch_data.py`
(descarga y agregado de Statcast pitch-por-pitch),
`backtest_mlb_statcast_full.py` (backtest walk-forward). Cache de datos:
`data/raw/statcast_pitcher_game/{2022..2025}.jsonl`,
`data/raw/mlb_boxscores/{2022..2025}.jsonl` (ahora completo).

## Ronda 15 — ¿Una ventana rolling mas ancha arregla el ruido de la Ronda 14?

Pregunta directa del usuario tras la Ronda 14: si el problema es que 5
arranques por pitcher es poca muestra, ¿una ventana mas ancha (10-15
arranques) no reduciria el ruido? `backtest_mlb_statcast_full.py` se
parametrizo (`N_STARTS_ROLLING` ahora es un argumento de linea de
comandos, con `MIN_STARTS_PITCHER` escalando junto -- 6 para ventana 10,
9 para ventana 15) para correr la misma variante con distintos anchos de
ventana sin duplicar el script.

### Paso 1 — Resultado por ventana

| Mercado | Ventana | n | Baseline | + Statcast | Mercado real |
|---|---|---|---|---|---|
| Run line | 5 (Ronda 14) | 7,174 | 55.44% / 0.2561 | 54.29% / 0.2612 | 58.52% / 0.2408 |
| | 10 | 6,164 | 55.65% / 0.2560 | 54.82% / 0.2563 | 58.24% / 0.2410 |
| | 15 | 5,353 | 56.16% / 0.2546 | 55.22% / 0.2529 | 58.55% / 0.2403 |
| Moneyline | 5 | 7,174 | 52.84% / 0.2603 | 53.96% / 0.2663 | 58.03% / 0.2407 |
| | 10 | 6,164 | 52.99% / 0.2602 | 53.33% / 0.2603 | 58.06% / 0.2408 |
| | 15 | 5,353 | 52.61% / 0.2608 | 53.45% / 0.2586 | 57.86% / 0.2414 |
| Totales | 5 | 7,174 / 6,966 | 50.69% / 0.2676 | 50.23% / 0.2729 | 52.01% / 0.2491 |
| | 10 | 6,164 / 5,988 | 50.77% / 0.2669 | 51.59% / 0.2679 | 51.77% / 0.2491 |
| | 15 | 5,353 / 5,207 | 51.12% / 0.2653 | 51.07% / 0.2651 | 52.16% / 0.2489 |

(La ventana mas ancha exige mas arranques previos del pitcher para
confiar en su rating, asi que la muestra se achica de 7,174 a 5,353
partidos en cada paso -- el baseline tampoco es idéntico entre filas por
eso, cambia el subconjunto evaluado.)

En el punto estimado, la ventana=15 en moneyline es la unica celda que
mejora el baseline en accuracy Y Brier a la vez (+0.84pp accuracy, Brier
0.0022 mejor) -- exactamente la mejora bidireccional que ninguna variante
de Statcast walk-forward habia logrado en la Ronda 14.

### Paso 2 — El bootstrap descarta que sea señal real

Se agrego al script un bootstrap +Statcast-vs-baseline (ademas del que ya
existia vs mercado). Para moneyline ventana=15: acc +0.84pp **[-0.34,
+2.05]**, brier -0.0022 **[-0.0046, +0.0002]** -- los dos intervalos de
confianza cruzan cero, asi que `gana_ambas=False` incluso contra el
baseline (no solo contra el mercado). El resto de las celdas de la tabla
tienen el mismo problema o peor (run line ventana=15 ni siquiera mejora
accuracy). **La mejora que se veia en el punto estimado es ruido de la
muestra mas chica, no una señal real.**

### Paso 3 — Decision: ventanas mas anchas no resuelven nada, se cierra la linea de Statcast walk-forward

Ensanchar la ventana de 5 a 15 arranques no logro una mejora
estadisticamente solida en ningun mercado -- ni contra el baseline ni
contra el mercado real. Confirma la lectura de la Ronda 14 con mas
evidencia: el problema no es solo el tamaño de la ventana walk-forward,
sino que un rating por pitcher especifico actualizado dentro de temporada
no le gana al xERA agregado de toda la temporada anterior (Ronda 13) con
los datos disponibles hoy. Se cierra la linea de Statcast walk-forward
por identidad de pitcher en su forma actual -- la señal que si funciono
(Ronda 13) sigue siendo la de mas jugo real: un numero agregado y estable
por temporada, no un rolling fino dentro de la temporada.

**Nada en produccion.** Archivo modificado: `backtest_mlb_statcast_full.py`
(parametrizado por ventana + bootstrap directo vs baseline). No hay
archivos ni cache nuevos -- misma fuente de datos que la Ronda 14.

## Ronda 16 — Combinar TODO (localia + bullpen + xERA) en un solo modelo, y desarmarlo pieza por pieza

Pregunta directa del usuario: si ninguna pieza gana sola, ¿combinarlas
TODAS -- localia (Ronda 10), split abridor/bullpen (Ronda 11) y xERA de
abridor (Ronda 13, la unica que mejoro el baseline sola) -- no cierra la
brecha? Y si no, ir sacando piezas una por una para ver cual ayuda y cual
resta.

### Paso 1 — Diseño: misma muestra para las 6 variantes, comparacion justa

Problema con comparar directamente los numeros de rondas anteriores: cada
ronda exigia que solo SUS propios datos estuvieran disponibles (Ronda 10
exigia park_id, Ronda 11 exigia bullpen rolling, Ronda 13 exigia xERA),
asi que cada backtest corria sobre un subconjunto distinto de partidos --
comparar sus resultados directamente no es un ablation justo.
`backtest_mlb_combinado_total.py` filtra a la INTERSECCION de todos los
requisitos (rolling de equipo, bullpen rolling, park_id, xERA de
temporada anterior de ambos abridores) y calcula las 6 variantes sobre
exactamente el mismo conjunto de 6,246 partidos (6,049 para totales):

`base` (solo equipo) -- `park` (+localia) -- `bullpen` (+split ERA
generico, sin xERA) -- `xera` (+split con xERA de abridor) --
`park_bullpen` (+localia+bullpen) -- `full` (+localia+bullpen+xERA, TODO
junto, nunca probado antes).

Se agrego tambien un bootstrap +variante-vs-BASELINE (no solo vs mercado,
como en rondas anteriores) para poder afirmar con confianza estadistica
si cada pieza ayuda, perjudica, o no hace nada -- no solo mirar el punto
estimado.

### Paso 2 — Resultado: ninguna combinacion gana limpio, y algunas empeoran con significancia estadistica

| Mercado | Variante | acc vs baseline | Brier vs baseline | Significativo (CI no cruza 0) |
|---|---|---|---|---|
| Run line | +localia | +0.00pp | ~0.0000 | No |
| | +bullpen (sin xERA) | -0.61pp | +0.0020 | **Si, empeora en ambas** |
| | +xERA+bullpen | +0.46pp | -0.0010 | No |
| | +localia+bullpen | -0.43pp | +0.0019 | **Si, Brier empeora** |
| | **TODO junto** | +0.34pp | -0.0009 | No |
| Moneyline | +localia | +0.00pp | ~0.0000 | No |
| | +bullpen (sin xERA) | +0.37pp | +0.0018 | **Si, Brier empeora** |
| | +xERA+bullpen | +0.75pp | -0.0015 | No |
| | +localia+bullpen | +0.35pp | +0.0017 | **Si, Brier empeora** |
| | **TODO junto** | +0.66pp | -0.0015 | No |
| Totales | +localia | +0.05pp | ~0.0000 | No |
| | +bullpen (sin xERA) | -0.38pp | -0.0005 | No |
| | +xERA+bullpen | +0.84pp | +0.0100 | **Si, Brier empeora fuerte** |
| | +localia+bullpen | +0.15pp | -0.0005 | No |
| | **TODO junto** | +1.04pp | +0.0104 | **Si, Brier empeora fuerte** |

(Contra el mercado real, como siempre, `gana_ambas=False` en las 6
variantes y los 3 mercados -- la tabla de arriba es especificamente el
ablation vs baseline, que es lo nuevo de esta ronda.)

Lecturas concretas:

- **La localia sola no hace absolutamente nada** en esta muestra -- ni
  ayuda ni perjudica, en ningun mercado. Confirma la Ronda 10 con mas
  fuerza (antes solo se sabia que no le ganaba al mercado; ahora se sabe
  que tampoco cambia nada respecto al baseline).
- **El split de bullpen generico (ERA, sin xERA) perjudica de forma
  estadisticamente significativa** en run line (accuracy Y Brier a la
  vez) y en moneyline (Brier) -- no es un empate dentro del ruido, el
  bootstrap confirma que es una perdida real. Combinarlo con localia
  (`park_bullpen`) hereda el mismo problema.
- **Meter xERA (sola o en el combo completo) mejora accuracy en el punto
  estimado pero a costa de un Brier significativamente peor en
  totales** -- el modelo se pone mas "seguro" de sus aciertos pero
  tambien mas seguro de sus errores, y el segundo efecto pesa mas en la
  metrica de calibracion.
- **"TODO junto" nunca gana de forma limpia en ningun mercado** -- o el
  intervalo de confianza cruza cero (sin evidencia de mejora) o empeora
  con significancia estadistica (Brier en totales, heredado de xERA).

### Paso 3 — Decision: ninguna combinacion califica, se identifica una regla practica

Mismo criterio de siempre (debe ganarle al mercado en accuracy Y Brier a
la vez): ninguna de las 6 variantes pasa. Con este ablation ademas queda
una regla practica para el resto del proyecto: **el split de bullpen ERA
generico (sin identidad de abridor) resta valor de forma comprobada, no
solo neutral** -- si en el futuro se vuelve a considerar separar
abridor/bullpen, debe ser con xERA (identidad del abridor) o no hacerse,
nunca con el ERA rolling generico de equipo que uso la Ronda 11 en
solitario. Con esto se cierra la pregunta de "combinar todo" con
evidencia directa en vez de intuicion -- ninguna combinacion de las
piezas ya probadas cierra la brecha contra el mercado, y la unica pieza
que aporta señal real (xERA) sigue funcionando mejor sola que mezclada.

**Nada en produccion.** Archivo nuevo: `backtest_mlb_combinado_total.py`
(ablation de las 6 variantes sobre muestra unica + bootstrap vs baseline
y vs mercado). No hay cache nueva -- reusa toda la data ya descargada.

## Ronda 17 — Fatiga de bullpen de corto plazo: sin señal real

De las 3 lineas pendientes identificadas en la Ronda 13 (clima,
alineacion real, fatiga de bullpen de corto plazo), esta ronda prueba la
fatiga -- la unica de las tres que no requiere ninguna fuente nueva (ya
esta en `data/raw/mlb_boxscores/`, Ronda 11). Hipotesis: un bullpen que
tiro muchas entradas en sus ultimos partidos deberia rendir peor hoy
(brazos cansados), independientemente de su calidad de base.

### Paso 1 — Piloto 1: señal casi nula contra el ERA del propio bullpen

`bullpen_fatiga_piloto.py` mide, para cada partido con historial
suficiente, cuanto se desvia el ERA REAL del bullpen de hoy respecto a su
propio ERA rolling de calidad (residual = era_hoy - era_rolling_previo),
y correlaciona ese residual con la carga reciente (outs de bullpen en el
ultimo partido / ultimos 2 partidos) y con los dias de descanso.
Resultado (n=18,956 partidos-equipo): correlaciones directas
practicamente nulas (r=+0.011 a +0.016), sin diferencia significativa
entre back-to-back y con descanso. Solo el contraste de terciles extremos
de carga mostro una diferencia apenas significativa (+0.185 ERA,
IC[+0.008, +0.360] -- el limite inferior casi toca cero).

### Paso 2 — Piloto 2: contra el target real (carreras permitidas), la señal desaparece y se invierte

Una señal marginal contra el ERA del propio partido de bullpen no es lo
mismo que señal util para el modelo -- lo que de verdad importa es si
predice CARRERAS PERMITIDAS reales del equipo completo (abridor+bullpen),
el mismo target de `backtest_mlb.py`. `backtest_mlb_fatiga_bullpen.py`
repite el chequeo contra ese target (n=17,266 lado-partido): correlacion
r=-0.013 (nula, y en la direccion CONTRARIA a la hipotesis de fatiga). El
contraste de terciles tambien se invierte: los equipos con carga reciente
ALTA permitieron MENOS carreras de lo esperado que los de carga baja
(residual -0.025 vs +0.054), diferencia no significativa
(IC[-0.190,+0.035]). El hallazgo marginal del Paso 1 no sobrevive el
cambio a un target mas relevante.

### Paso 3 — Modelo completo integrado: no mueve nada

Aun con la señal ya descartada en el Paso 2, se integro el ajuste
(`defensa_fatiga = defensa_base + BETA*(carga - liga_avg_carga)/liga_avg`,
BETA de la regresion del Paso 2) como capa aditiva sobre el baseline de
equipo, para confirmar con el backtest completo (n=8,633/8,380):

| Mercado | Baseline | + Fatiga bullpen | vs baseline |
|---|---|---|---|
| Run line | 55.48% / 0.2553 | 55.46% / 0.2552 | acc -0.02pp [-0.22,+0.17] (nulo) |
| Moneyline | 53.27% / 0.2593 | 53.27% / 0.2591 | acc +0.00pp [-0.21,+0.21] (nulo) |
| Totales | 50.69% / 0.2675 | 50.82% / 0.2673 | acc +0.13pp [-0.08,+0.35] (nulo) |

Accuracy no se mueve de forma significativa en ningun mercado (los tres
intervalos de confianza cruzan cero). El Brier "mejora" con significancia
estadistica en moneyline y totales, pero la magnitud es insignificante
(-0.0001 a -0.0002 puntos) -- ruido de escala minuscula, no una mejora
real. Ninguna variante le gana al mercado (`gana_ambas=False` en los 3
mercados, igual que siempre).

### Paso 4 — Decision: la fatiga de bullpen de corto plazo no tiene jugo, al menos medida asi

Se cierra esta linea. A diferencia de otras rondas (donde la señal
directamente no existia desde el principio), aca hubo un hallazgo
marginal en el Paso 1 que **no sobrevivio** el cambio a un target mas
relevante (Paso 2) -- leccion metodologica util para el resto del
proyecto: medir contra un proxy (ERA del propio bullpen) en vez del
target real (carreras permitidas del equipo) puede mostrar señal
espuria que desaparece al validar contra lo que de verdad importa.
Posible razon de fondo: con 12 pitchers de bullpen disponibles y rotacion
diaria, un plantel de MLB tiene suficiente profundidad para que 2-3 dias
de uso pesado del bullpen no se traduzcan en fatiga medible a nivel de
equipo (a diferencia de, por ejemplo, un abridor especifico lanzando con
poco descanso, que no se probo aca).

**Nada en produccion.** Archivos nuevos: `bullpen_fatiga_piloto.py`
(piloto 1), `backtest_mlb_fatiga_bullpen.py` (piloto 2 + modelo
completo). No hay cache nueva -- reusa `data/raw/mlb_boxscores/`. Quedan
pendientes de las 3 lineas de la Ronda 13: clima y alineacion real.

## Ronda 18 — Clima real: la señal mas fuerte del proyecto, pero no alcanza a ser significativa en el modelo completo

Segunda de las 3 lineas pendientes de la Ronda 13. A diferencia de la
fatiga de bullpen (Ronda 17), el clima resulto tener la correlacion mas
fuerte y limpia de las 18 rondas -- aun asi, no califica.

### Paso 1 — Fuente: ya estaba descargada, solo faltaba guardarla

Confirmado con una llamada real al mismo endpoint de boxscore que ya usa
`mlb_bullpen_data.py` (Ronda 11): el campo `info` trae clima y viento
reales post-partido (`{"label": "Weather", "value": "85 degrees,
Clear."}`, `{"label": "Wind", "value": "3 mph, Out To LF."}`) -- nunca se
habia guardado porque esa ronda solo extraia pitcheo. `mlb_weather_data.py`
vuelve a pedir el boxscore de cada uno de los ~9,700 gamePks ya
cacheados (reusando el calendario de `mlb_bullpen_data`, sin volver a
pedirlo) y guarda clima/viento/venue crudos en
`data/raw/mlb_weather/{season}.jsonl`. 0 fallos en 9,712 partidos.

### Paso 2 — Piloto: la correlacion mas fuerte y limpia de todo el proyecto

`clima_piloto.py` cruza el clima por `gamePk` con los boxscores (que ya
traen el marcador) y compara contra CARRERAS TOTALES reales del partido
(n=9,712, de los cuales 7,998 outdoor y 1,714 indoor con domo o techo
cerrado):

- **Temperatura** (solo outdoor): r=+0.10, pendiente +0.041
  carreras/grado F. Tercil frio (<=70F, prom=8.41) vs tercil calor
  (>=79F, prom=9.38): diferencia +0.96 carreras,
  **IC[+0.74,+1.19]** -- muy lejos de cero, la señal mas limpia de las 18
  rondas.
- **Viento**: saliendo del estadio (prom=9.12) vs entrando (prom=8.73):
  diferencia +0.39 carreras, IC[+0.13,+0.66] -- tambien significativo.
- **Indoor vs outdoor**: +0.25 carreras a favor de outdoor,
  IC[+0.02,+0.48] -- significativo pero mas debil, y probablemente
  confundido con que estadios domo especificos (ej. Tropicana Field) son
  friendly al pitcheo por diseño, no solo por controlar el clima.

### Paso 3 — Integrado al modelo completo: la señal se diluye, no alcanza significancia

`backtest_mlb_clima.py` aplica un factor multiplicativo sobre
`lh`/`la` (mismo tratamiento que ParkFactor en la Ronda 10) derivado de
una regresion `total_runs ~ a + b_temp*temp + b_viento*viento_signed`
sobre partidos outdoor (n=7,039): `total_runs = 5.614 + 0.044*temp +
0.020*viento_signed`. Partidos indoor usan factor=1.0 (neutro).

| Mercado | Baseline | + Clima real | vs baseline |
|---|---|---|---|
| Run line | 55.48% / 0.2553 | 55.54% / 0.2553 | acc +0.06pp [-0.17,+0.28] (nulo, esperado) |
| Moneyline | 53.25% / 0.2593 | 53.26% / 0.2594 | acc +0.01pp (nulo, esperado) |
| Totales | 50.72% / 0.2674 | 51.03% / 0.2666 | acc +0.31pp [-0.26,+0.87]; brier -0.0008 **[-0.0015,+0.0000]** |

Run line y moneyline no se mueven, como es esperable (el factor
multiplica `lh`/`la` por igual, no cambia quien gana). En totales, el
Brier casi cruza a significativo -- el limite superior del intervalo de
confianza toca exactamente cero, el resultado mas cerca de una mejora
real de todo el proyecto -- pero formalmente no pasa el criterio (ni
contra baseline ni contra mercado, `gana_ambas=False` en los tres).

### Paso 4 — Decision: la correlacion es real, pero no alcanza a moverse con significancia al nivel de un partido

El clima es la primera variable de las 18 rondas con una correlacion
agregada limpia e inequivoca (n grande, IC lejos de cero en el piloto).
Aun asi, al bajar a la escala de un partido individual la mejora se
diluye por la varianza enorme del resultado de un juego de beisbol -- un
ajuste de ~1 carrera en los casos mas extremos de calor/viento no alcanza
a moverse con significancia estadistica en la muestra de totales
disponible (n=8,374). Se documenta como el resultado mas prometedor del
proyecto sin declarar victoria: no califica todavia. Posibles refinamientos
para otra ronda si se quiere seguir esta linea (no se probaron aca):
separar por estadio en vez de un coeficiente unico de liga, agregar
humedad/presion, o restringir a los dias mas extremos en vez de un ajuste
lineal continuo.

**Nada en produccion.** Archivos nuevos: `mlb_weather_data.py`
(descarga y cache de clima por gamePk), `clima_piloto.py` (piloto),
`backtest_mlb_clima.py` (modelo completo). Cache de datos:
`data/raw/mlb_weather/{2022..2025}.jsonl`. Queda pendiente la ultima
linea de la Ronda 13: alineacion real.

## Ronda 19 — Alineacion real (version acotada): mejora de calibracion consistente, pero no pasa el criterio

Ultima de las 3 lineas pendientes de la Ronda 13. En vez de la alineacion
completa de bateadores (requeriria re-descargar cada boxscore para
`battingOrder` + handedness de cada bateador, disponible recien 1-3 horas
antes del partido en produccion -- mucho mas pesado), se prueba primero
el proxy mas barato y bien establecido en sabermetria: **split ofensivo
de EQUIPO segun la mano del abridor rival** (zurdo/derecho).

### Paso 1 — Fuente: mano de cada abridor, cacheable para siempre

`mlb_pitcher_hand_data.py` cruza los `home_starter_id`/`away_starter_id`
ya identificados (Ronda 11/13) contra `/api/v1/people?personIds=...`
(gratis, sin API key, admite muchos IDs por llamada). 730 abridores
unicos en 2022-2025, mano cacheada de una sola vez (no cambia nunca) en
`data/raw/mlb_pitcher_hand.json`.

### Paso 2 — Diseño: reemplaza el ataque generico por el ataque especifico contra esa mano

`backtest_mlb_alineacion.py` reemplaza `ataque_home_base` (promedio
rolling de carreras anotadas sin distinguir la mano del abridor rival)
por `ataque_home_split` -- promedio rolling de carreras anotadas
ESPECIFICAMENTE contra abridores de la misma mano que el abridor de hoy
(ventana de 25 partidos, minimo 8 para confiar -- las ventanas contra
zurdos tardan mas en calentar, solo ~30% de los abridores son zurdos),
normalizado por el promedio de liga contra esa mano especifica (no el
promedio general, para no mezclar escalas). `defensa_home/away` queda
sin cambios.

### Paso 3 — Resultado: el Brier mejora con significancia en los TRES mercados a la vez, algo que no habia pasado en 18 rondas

n=8,335 (run line/moneyline) / 8,095 (totales), de 8,657 partidos limpios
(293 quedaron afuera por split aun no calentado, 19 sin boxscore):

| Mercado | Baseline | + Split plataforma | vs baseline |
|---|---|---|---|
| Run line | 55.63% / 0.2550 | 56.03% / 0.2525 | acc +0.40pp [-0.44,+1.24] (no sig.) -- brier -0.0025 **[-0.0041,-0.0009]** |
| Moneyline | 53.17% / 0.2595 | 53.51% / 0.2579 | acc +0.34pp [-0.50,+1.20] (no sig.) -- brier -0.0016 **[-0.0032,-0.0000]** |
| Totales | 50.55% / 0.2679 | 50.88% / 0.2654 | acc +0.33pp [-0.58,+1.25] (no sig.) -- brier -0.0025 **[-0.0042,-0.0007]** |

**El Brier mejora con significancia estadistica en los tres mercados a la
vez** -- primera vez en 19 rondas que una variable logra eso de forma
consistente en todos los mercados (xERA en la Ronda 13 y clima en la
Ronda 18 solo se acercaron en uno). La accuracy mejora en el punto
estimado en los tres pero ningun intervalo excluye cero, asi que no pasa
el criterio bidireccional oficial (`gana_ambas=False` vs baseline y vs
mercado en los tres, como siempre).

### Paso 4 — Decision: mejora de calibracion real, documentada sin escalar

A diferencia de la fatiga de bullpen (Ronda 17, señal que desaparecia al
validar contra el target correcto), esta señal es consistente y
sobrevive: el modelo se vuelve mejor calibrado (probabilidades mas
realistas) sin necesariamente voltear mas apuestas ganadoras. Es la
mejora de calibracion mas solida y pareja de todo el proyecto. A pedido
del usuario, se documenta tal como quedo (proxy de equipo, no escalado a
bateador-por-bateador) en vez de invertir en la alineacion completa --
queda como candidato natural si en el futuro se quiere retomar esta
linea con mas profundidad (split por bateador especifico, no solo
promedio de equipo). **Nada en produccion.**

Con esto se cierran las 3 lineas pendientes que identifico la Ronda 13
(Statcast ya cerrado en Rondas 13-16, fatiga de bullpen en la Ronda 17,
clima en la Ronda 18, alineacion aca) -- 19 rondas de investigacion sobre
MLB, ninguna variable ni combinacion le gana al mercado real, y la
mejora de calibracion mas consistente encontrada (esta ronda) tampoco
alcanza el criterio bidireccional completo.

**Archivos nuevos**: `mlb_pitcher_hand_data.py` (descarga y cache de
mano de abridores), `backtest_mlb_alineacion.py` (modelo completo). Cache
de datos: `data/raw/mlb_pitcher_hand.json`.

## Ronda 20 — Escalar a lineup real bateador-por-bateador: no agrega nada sobre el proxy de equipo

A pedido del usuario, escala la Ronda 19 (split de plataforma a nivel de
EQUIPO, promedio de todo el roster) a la alineacion REAL -- los 9
bateadores especificos que arrancaron cada partido, no el promedio del
roster completo.

### Paso 1 — Fuentes nuevas: lineup titular real + mano de cada bateador

`mlb_lineup_data.py` re-pide el mismo boxscore que ya usan bullpen (Ronda
11) y clima (Ronda 18) y extrae los 9 titulares de cada equipo via el
campo `battingOrder` (valores "100".."900" exactos = titular que arranca;
sufijos como "101" son sustitutos que entraron despues, se ignoran a
proposito). 9,698 partidos con lineup completo, 0 fallos.
`mlb_batter_hand_data.py` cachea la mano de bateo (`batSide`) de los
1,022 bateadores unicos que aparecen en esos lineups, mismo patron que
la mano de abridores de la Ronda 19 (cacheable para siempre).

### Paso 2 — Diseño: score de plataforma del lineup especifico de hoy

`backtest_mlb_lineup_completo.py` calcula, para cada equipo cada partido,
`lineup_score = fraccion de los 9 titulares de HOY con matchup favorable
contra la mano del abridor rival` (switch-hitter = siempre favorable;
mano opuesta al abridor = favorable; misma mano = desfavorable). Piloto:
se corre el modelo de la Ronda 19 (split de equipo) y se mide si el
RESIDUAL (carreras reales menos las predichas por Ronda 19) correlaciona
con `lineup_score` -- si el lineup especifico de hoy agrega señal mas
alla del promedio de equipo, deberia verse ahi.

### Paso 3 — Resultado: la correlacion es nula, y el modelo completo confirma que no hay diferencia

Piloto (n=16,670 lado-partido): correlacion r=-0.0035 (nula). Contraste
de terciles: diferencia +0.0136, **IC[-0.0978,+0.1234]** -- cruza cero
ampliamente. El modelo completo (n=8,335/8,095) compara directamente
`lineup` (Ronda 20) contra `split` (Ronda 19) en los tres mercados:

| Mercado | lineup vs split (accuracy) | lineup vs split (Brier) |
|---|---|---|
| Run line | +0.02pp [-0.07,+0.12] | -0.0000 [-0.0000,+0.0000] |
| Moneyline | +0.07pp [-0.04,+0.18] | -0.0000 [-0.0001,+0.0000] |
| Totales | +0.11pp [-0.01,+0.25] | +0.0000 [-0.0000,+0.0000] |

**Indistinguible de "sin cambio" en los tres mercados** -- los
intervalos de confianza estan pegados a cero en ambas metricas. La
mejora de calibracion de la Ronda 19 (Brier significativo vs baseline en
los 3 mercados) se mantiene identica con el lineup real, ni mejora ni
empeora.

### Paso 4 — Decision: el promedio de equipo ya capturaba todo lo util, la escalada no hacia falta

A diferencia de Statcast (Ronda 13->14, donde escalar SI cambiaba el
resultado, aunque para peor), aca escalar a datos mas finos
(bateador especifico en vez de promedio de equipo) simplemente no cambia
nada. Lectura mas probable: los cambios de lineup dia a dia son
marginales (se banca a un suplente o un bateador en slump, no se
reconstruye la alineacion completa) y no mueven lo suficiente el score
de plataforma del equipo como para separarse de lo que ya predice el
promedio rolling de la Ronda 19 -- el roster de un equipo de MLB es lo
bastante estable partido a partido como para que "quien esta en el
lineup hoy" y "como rinde el equipo en general contra esta mano" sean,
en la practica, casi la misma pregunta. **Nada en produccion** (la Ronda
19 sigue siendo la mejora de calibracion de referencia si se retoma esta
linea).

**Archivos nuevos**: `mlb_lineup_data.py` (descarga de lineups
titulares), `mlb_batter_hand_data.py` (mano de bateadores),
`backtest_mlb_lineup_completo.py` (piloto + modelo completo). Cache de
datos: `data/raw/mlb_lineups/{2022..2025}.jsonl`,
`data/raw/mlb_batter_hand.json`.

## Ronda 21 — Humedad real: la correlacion mas limpia del proyecto, pero el ajuste fino no cambia el veredicto de la Ronda 18

A pedido del usuario ("deja el clima como esta y prueba con humedad"),
extiende el modelo de clima de la Ronda 18 (temperatura + viento) con
humedad real -- variable que el boxscore de la MLB Stats API no reporta,
asi que hizo falta una fuente nueva.

### Paso 1 — Fuente: Open-Meteo Historical Weather API + coordenadas de 33 sedes

`mlb_humedad_data.py` pide humedad relativa horaria historica a
`archive-api.open-meteo.com` (gratis, sin API key, la misma fuente que la
Ronda 13 identifico para pronostico de produccion) para 33 sedes de MLB
mapeadas por coordenadas -- los 30 estadios activos mas las variantes con
nombre nuevo que aparecieron en `data/raw/mlb_weather/` por remodelacion o
sede temporal (Daikin Park, Rate Field, Sutter Health Park, George M.
Steinbrenner Field). `timezone=auto` devuelve el horario ya en hora local
del estadio, sin conversion manual. Se promedia la humedad de 14:00 a
21:00 hora local (ventana que cubre la gran mayoria de partidos) por
fecha. Sedes internacionales/exhibicion de pocos partidos (Mexico City,
Londres, Tokio, Seul) se dejan fuera -- n muy chico para justificar el
mapeo. Cache: `data/raw/mlb_humidity/{estadio}.json`, 1,461 fechas por
sede (2022-2025 completo).

### Paso 2 — Piloto: la correlacion mas limpia de todo el proyecto, y sobrevive controlando temperatura

`humedad_piloto.py` (n=7,982 partidos outdoor con humedad cruzada):
correlacion simple r=-0.092 (mas fuerte que la de temperatura en la Ronda
18, r=+0.10 en magnitud similar pero mas limpia en n efectivo). Controlando
por temperatura (regresion multivariable, para descartar que sea solo
"los dias calidos son mas secos"): el coeficiente de humedad se mantiene
practicamente igual (-0.0186 carreras/%humedad) -- **efecto independiente
real**, no confundido. Contraste de terciles: tercil humedo (prom=8.51)
vs tercil seco (prom=9.33), diferencia -0.82 carreras,
**IC[-1.07,-0.58]** -- muy lejos de cero, consistente con la fisica
esperada (aire humedo es mas denso, la pelota viaja menos).

### Paso 3 — Integrado al modelo completo: empuja el resultado de la Ronda 18 justo al borde de la significancia, sin cambiar el veredicto

`backtest_mlb_clima_humedad.py` extiende la regresion de la Ronda 18 a 3
variables: `total_runs = 7.354 + 0.035*temp + 0.021*viento_signed -
0.019*humedad` (n=7,026). Resultado (n=8,628/8,374):

| Mercado | Baseline | + Clima+Humedad | vs baseline |
|---|---|---|---|
| Run line | 55.48% / 0.2553 | 55.60% / 0.2553 | acc +0.12pp (nulo) |
| Moneyline | 53.25% / 0.2593 | 53.30% / 0.2593 | acc +0.06pp (nulo) |
| Totales | 50.72% / 0.2674 | 51.04% / 0.2665 | acc +0.32pp (no sig.); brier -0.0009 **[-0.0018,-0.0000]** |

En totales, el Brier ahora SI cruza (por muy poco, el limite superior del
IC roza cero) el umbral de significancia contra el baseline -- una mejora
marginal sobre la Ronda 18 (donde el limite tocaba exactamente cero sin
cruzarlo). Sigue sin ganarle al mercado real (`gana_ambas=False` en los
tres, acc -0.76pp y brier +0.0173 peor que el mercado en totales).

### Paso 4 — Decision: humedad es la señal fisica mas limpia del proyecto, pero el ajuste fino no cambia el veredicto

La correlacion de humedad es la mas fuerte y mejor fundamentada
fisicamente de las 21 rondas (aire mas denso = menos alcance de la
pelota, mecanismo conocido e independiente de temperatura). Aun asi,
igual que con temperatura sola (Ronda 18), el efecto se diluye demasiado
a nivel de un partido individual para pasar el criterio bidireccional
contra el mercado -- la humedad suma un empujon marginal sobre el modelo
de clima ya existente, no un cambio de fondo. Se documenta como
refinamiento de la Ronda 18, no como hallazgo nuevo independiente.
**Nada en produccion.**

**Archivos nuevos**: `mlb_humedad_data.py` (coordenadas de 33 sedes +
descarga de humedad historica), `humedad_piloto.py` (piloto),
`backtest_mlb_clima_humedad.py` (modelo completo con clima+humedad).
Cache de datos: `data/raw/mlb_humidity/{estadio}.json`.

## Ronda 22 — Dias de descanso del abridor especifico: mejora el Brier con significancia, patron similar a la Ronda 19

A pedido del usuario, prueba una variable nueva: cuantos dias pasaron
desde el arranque ANTERIOR del abridor especifico de hoy (rastreado por
`pitcher_id`, no por equipo -- distinto de la fatiga de BULLPEN de la
Ronda 17, que no tenia señal). No requiere ninguna fuente nueva -- ya
esta en `data/raw/mlb_boxscores/` (Ronda 11/13).

### Paso 1 — Piloto 1: descanso largo (>=7 dias) rinde peor, descanso corto casi no existe

`abridor_descanso_piloto.py` (n=16,591 arranques) mide el ERA real del
abridor en su arranque de hoy contra sus dias de descanso. Hallazgo
clave: la rotacion moderna de 5 hombres practicamente elimino el
descanso corto (<=3 dias: solo 22 arranques en 4 temporadas completas,
sin señal aprovechable ahi). La señal real esta en el otro extremo:
**descanso largo (>=7 dias, tipicamente regreso de lesion/IL, receso de
All-Star o rotacion saltada) rinde peor que el estandar de 4-6 dias**
(+0.32 ERA, IC[+0.14,+0.51]) -- el "oxido" por inactividad es real y
medible.

### Paso 2 — Piloto 2: sobrevive contra el target real (leccion de la Ronda 17 aplicada)

`backtest_mlb_descanso_abridor.py` repite la validacion contra CARRERAS
PERMITIDAS reales del equipo (no el ERA del propio abridor, que podria
ser un proxy enganoso como en la Ronda 17). Sobrevive: n=15,475
lado-partido, descanso estandar (4-6d) resid_prom=-0.004, descanso largo
(>=7d) resid_prom=+0.210, diferencia **+0.213 [+0.090,+0.340]** -- lejos
de cero, misma magnitud que el piloto 1.

### Paso 3 — Correccion de diseño: la señal es un SALTO, no una rampa lineal

Primer intento de integracion (rampa lineal continua a partir del dia 6)
dio un ajuste practicamente nulo en el modelo completo -- error de
diseño, no ausencia de señal: la relacion no es lineal, es un escalon
(ERA/carreras permitidas planas entre 4-6 dias, saltan recien en 7+).
Corregido a un ajuste tipo escalon (`+DELTA carreras si dias_descanso>=7,
0 si no`, `DELTA=+0.213` calibrado en el Paso 2) sobre `defensa_home/away`,
mismo patron aditivo que la Ronda 17/18.

### Paso 4 — Resultado: Brier mejora con significancia en los 3 mercados, igual patron que la Ronda 19

n=8,647/8,392:

| Mercado | Baseline | + Descanso abridor | vs baseline |
|---|---|---|---|
| Run line | 55.49% / 0.2552 | 55.53% / 0.2548 | acc +0.05pp (no sig.) -- brier -0.0004 **[-0.0006,-0.0003]** |
| Moneyline | 53.28% / 0.2592 | 53.41% / 0.2589 | acc +0.13pp (no sig.) -- brier -0.0003 **[-0.0005,-0.0001]** |
| Totales | 50.70% / 0.2674 | 50.99% / 0.2666 | acc +0.29pp [-0.01,+0.60] (al borde) -- brier -0.0008 **[-0.0011,-0.0005]** |

El Brier mejora con significancia estadistica en los tres mercados a la
vez -- tercera vez que pasa esto en 22 rondas (Ronda 19 y esta), siempre
en Brier, nunca en accuracy lo suficiente para pasar el criterio
bidireccional. En totales la accuracy queda al borde (limite inferior del
IC en -0.01, casi tocando cero). Sigue sin ganarle al mercado real
(`gana_ambas=False` en los tres, como siempre).

### Paso 5 — Decision: mejora de calibracion real y barata, mismo techo que las demas

Señal fisicamente intuitiva (oxido por inactividad), barata de calcular
(sin descarga nueva), y que sobrevive la validacion contra el target
real -- pero con el mismo techo que xERA (Ronda 13), clima (Ronda 18),
humedad (Ronda 21) y plataforma (Ronda 19): mejora la calibracion del
modelo sin cerrar la brecha contra el mercado. **Nada en produccion.**

**Archivos nuevos**: `abridor_descanso_piloto.py` (piloto 1),
`backtest_mlb_descanso_abridor.py` (piloto 2 + modelo completo). No hay
cache nueva -- reusa `data/raw/mlb_boxscores/`.

## Ronda 23 — Combinar split de plataforma (Ronda 19) + descanso de abridor (Ronda 22): la mejor calibracion del proyecto, pero la accuracy sigue sin moverse

Las dos unicas variables que hasta ahora mejoraron el Brier con
significancia en los 3 mercados a la vez (Rondas 19 y 22) se combinan en
un solo modelo, con el mismo ablation de 4 variantes sobre una unica
muestra exacta (la de la Ronda 19, la mas restrictiva) que uso la Ronda
16.

### Diseño

`backtest_mlb_split_descanso.py`: `ataque_home/away` usa el split de
plataforma (Ronda 19, sin cambios) y se le suma el ajuste aditivo de
descanso (Ronda 22, `DELTA=+0.2133` reusado sin recalibrar -- es la misma
constante fisica) sobre `defensa_home/away`. Las dos variables operan en
partes distintas de la formula (ataque vs defensa) asi que conviven sin
conflicto, igual razonamiento que la Ronda 12.

### Resultado: el Brier de la combinacion es mejor que cada pieza por separado, en los 3 mercados

n=8,335/8,095 (misma muestra que la Ronda 19):

| Mercado | Baseline | Split solo | Descanso solo | Split+Descanso |
|---|---|---|---|---|
| Run line | 55.63% / 0.2550 | 56.03% / 0.2525 | 55.68% / 0.2546 | **56.04% / 0.2521** |
| Moneyline | 53.17% / 0.2595 | 53.51% / 0.2579 | 53.33% / 0.2592 | **53.57% / 0.2576** |
| Totales | 50.55% / 0.2679 | 50.88% / 0.2654 | 50.85% / 0.2671 | **50.86% / 0.2648** |

Brier de la combinacion vs baseline (el mejor del proyecto hasta ahora):
run line -0.0029 [-0.0044,-0.0013], moneyline -0.0019 [-0.0035,-0.0003],
totales -0.0031 [-0.0048,-0.0014] -- los tres significativos y mas
fuertes que cualquiera de las dos piezas solas. Comparacion directa
combo-vs-split y combo-vs-descanso confirma que la combinacion mejora
sobre CADA pieza individual con significancia en Brier en la mayoria de
los casos (unica excepcion: combo vs descanso en moneyline, borderline
con el limite superior del IC tocando cero) -- **las dos variables
capturan informacion genuinamente distinta, no redundante, por eso se
suman en vez de pisarse** (a diferencia de la Ronda 16, donde combinar
piezas ya probadas no sumaba nada nuevo).

**La accuracy sigue sin moverse con significancia en ningun mercado**
(todos los IC cruzan cero vs baseline), y contra el mercado real sigue
perdiendo por 2.6-5pp en los tres (`gana_ambas=False` siempre). Sumar dos
mejoras de calibracion reales sigue sin traducirse en acertar mas
ganadores.

### Decision

Confirma con evidencia directa que estas dos variables son
complementarias -- vale la pena mantenerlas juntas si en el futuro se
retoma esta linea -- pero el techo sigue siendo el mismo: mejoran
calibracion, no la capacidad de vencer al mercado. **Nada en produccion.**

**Archivo nuevo**: `backtest_mlb_split_descanso.py` (ablation de 4
variantes). No hay cache nueva -- reusa datos de las Rondas 19 y 22.

## Ronda 24 — Bateador vs abridor especifico (BvP): la correlacion mas fuerte del piloto no sobrevivio la escala completa

A pedido del usuario, prueba el historial especifico de cada bateador
titular contra el abridor de HOY (no solo su mano, como la Ronda 19/20 --
la identidad completa del pitcher, "Fulano esta 3-de-10 de por vida
contra este abridor"). Esta ronda termina siendo la leccion metodologica
mas importante del proyecto: una señal que parecia solida en un piloto
chico, con control de confusion incluido, no replico al escalar.

### Paso 1 — Fuente: `vsPlayer` de la MLB Stats API, sin reconstruir play-by-play

Confirmado con una llamada real: `/api/v1/people/{batterId}/stats?
stats=vsPlayer&opposingPlayerId={pitcherId}&group=hitting` devuelve el
desglose COMPLETO por temporada de cada enfrentamiento historico --
permite reconstruir el historial SIN lookahead (filtrando solo
temporadas anteriores a la evaluada, mismo criterio que el xERA de la
Ronda 13) sin necesitar procesar play-by-play crudo. 106,538 pares
bateador-abridor unicos en los lineups reales de 2022-2025 (Ronda 20).

### Paso 2 — Piloto (n=83-140): la correlacion mas fuerte del proyecto, y sobrevive un control de confusion serio

`bvp_piloto.py` sobre una muestra de 400 partidos de 2023: r=+0.28 a
+0.33 segun la corrida (dos corridas distintas por fallas intermitentes
de red, ambas fuertes), tercil alto vs bajo +2.00 carreras,
IC[+0.70,+3.33]. `bvp_control_confusion.py` verifico que NO fuera solo
"este equipo batea bien en general": el OPS_bvp casi no correlaciona con
la calidad ofensiva general del equipo (r=-0.17) y, controlando por esa
calidad en una regresion multivariable, el coeficiente de OPS_bvp
seguia siendo fuerte: +6.52, IC[+3.29,+9.68]. Con esta evidencia se
decidio escalar a la descarga completa.

### Paso 3 — Descarga completa: 106,538 pares, ~3.5 horas

`mlb_bvp_data.py` descarga los 106,538 pares unicos (1,022 bateadores),
cache resumible por bateador. 0 fallos, ~12.5s/bateador,
completada en ~3.47 horas.

### Paso 4 — El modelo completo (n=2,237): la señal se desvanece casi por completo

`backtest_mlb_bvp.py` repite exactamente el mismo diseño del piloto
(OPS_bvp promedio de los 9 titulares contra el abridor rival, minimo 5
de 9 con >=5 PA de historial, sin lookahead) pero sobre TODO el dataset
2022-2025 en vez de una muestra de 400 partidos:

- Solo 2,237 de 17,256 lados de partido posibles (13%) tuvieron
  historial suficiente -- la escasez real de enfrentamientos
  bateador-pitcher especificos limita mucho la cobertura.
- **Correlacion: r=+0.0219** (vs +0.28/+0.33 en el piloto) --
  practicamente nula.
- Contraste de terciles: +0.1457 carreras, **IC[-0.1821,+0.4695]** --
  cruza cero ampliamente (vs IC[+0.70,+3.33] del piloto).
- Modelo completo integrado (n=8,628/8,374): accuracy y Brier no se
  mueven en ningun mercado -- todos los deltas practicamente cero
  (ej. run line acc +0.06pp, brier -0.0000; los otros dos mercados
  similares o directamente negativos).

### Paso 5 — Decision y leccion metodologica

La señal del piloto no replico -- ni siquiera de forma parcial o
debilitada, se desvanecio casi por completo. **Esto es mas importante
que un resultado negativo mas: demuestra que ni el bootstrap ni el
control de confusion protegen contra un piloto que fue, por azar, una
muestra afortunada.** Ambos chequeos operan DENTRO de la misma muestra
chica (400 partidos de una sola temporada) -- si esa muestra en si misma
no es representativa, cualquier analisis estadistico hecho sobre ella
hereda el sesgo, por mas riguroso que sea el chequeo. La unica proteccion
real fue escalar a un n mucho mas grande antes de confiar en el
resultado -- exactamente la disciplina que este proyecto viene aplicando
desde la Ronda 13, y que aca demostro su valor de la forma mas concreta
posible: sin la escalada, este hallazgo se hubiera documentado
incorrectamente como una señal real. **Nada en produccion.**

**Archivos nuevos**: `bvp_piloto.py` (piloto sobre muestra chica),
`bvp_control_confusion.py` (control de confusion), `mlb_bvp_data.py`
(descarga completa + funcion `ops_previo` sin lookahead),
`backtest_mlb_bvp.py` (modelo completo), `bvp_hoy.py` (reporte
exploratorio en vivo, no validado, usado para los partidos del
2026-09-14). Cache de datos: `data/raw/mlb_bvp/{batter_id}.json`
(1,022 archivos), `data/raw/bvp_piloto_crudo.json` (cache del piloto).
