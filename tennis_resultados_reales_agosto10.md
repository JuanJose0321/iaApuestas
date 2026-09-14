# Cruce de resultados reales vs Supabase — tenis, 10 ago 2026

Comparación de 35 resultados reales (fuente externa, confirmados por el usuario) contra lo
registrado en las tablas `apuestas` y `predicciones_tenis` de Supabase. El campo `resultado`
que ya trae Supabase **no se usó** — la fuente de verdad para "quién ganó" fue exclusivamente
la lista de 35 partidos provista por el usuario. Cruce hecho por apellido (normalizado, sin
acentos/mayúsculas/puntuación), no por ID.

Metodología y alcance:
- Se revisaron las 56 filas de `apuestas` con `liga = "Tenis"` (fechas de registro entre el
  09/08 y el 11/08/2026) y las 49 filas de `predicciones_tenis` (todas del 11/08/2026 UTC,
  que corresponden al slate jugado el 10/08 en horario del usuario).
- De esas 56 filas de `apuestas`, **35 hicieron match** con uno de los 35 partidos de la
  lista real (match 1 a 1, sin duplicados). Las 21 filas restantes corresponden a partidos
  que no están en la lista de 35 (no se pudieron verificar y quedaron fuera del análisis).
- Los 35 partidos matcheados en `apuestas` fueron **todos de tipo "Ganador de partido"**
  (`pick_descripcion` con formato "Jugador gana"). No hubo ningún pick de "Total Games" entre
  los partidos de la lista de 35, así que la categoría "no verificable con esta lista" no
  aplica a este batch — no hay datos que reportar ahí.
- `predicciones_tenis` también tuvo match 1 a 1 con los 35 partidos (0 sin match).

## Tabla partido por partido

Ganancia real = `stake * (cuota - 1)` si acertó, `-stake` si no. Calculada con la `cuota` y
`stake` que ya estaban guardadas en cada fila de `apuestas` (no se inventaron cuotas).

| # | Partido (fuente externa) | ID apuesta | Jugador pickeado | Prob. | EV | Cuota | Stake | Badge | Acierto | Ganancia real |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A. Shevchenko d. P. Llamas Ruiz | 14 | Alexander Shevchenko | 0.5701 | 0.0262 | 1.80 | 20.0 | manual | ✓ | +16.00 |
| 2 | C. Wong d. S. Hong | 15 | Coleman Wong | 0.6035 | -0.3060 | 1.15 | 20.0 | manual | ✓ | +3.00 |
| 3 | L. Tararudee d. E. Jones | 19 | Lanlana Tararudee | 0.5377 | -0.1827 | 1.52 | 20.0 | manual | ✓ | +10.40 |
| 4 | K. Day d. T. Preston | 20 | Taylah Preston | 0.6584 | 0.1720 | 1.78 | 20.0 | manual | ✗ | -20.00 |
| 5 | C. O'Connell d. D. Sweeny | 13 | Christopher Oconnell | 0.5112 | -0.2025 | 1.56 | 20.0 | manual | ✓ | +11.20 |
| 6 | S. Kraus d. M. Bassols Ribera | 29 | Marina Bassols Ribera | 0.5188 | 0.2659 | 2.44 | 20.0 | manual | ✗ | -20.00 |
| 7 | T. Svajda d. G. Mpetshi Perricard | 23 | Giovanni Mpetshi Perricard | 0.5785 | -0.2075 | 1.37 | 20.0 | manual | ✗ | -20.00 |
| 8 | D. Lajovic d. B. Bonzi | 24 | Benjamin Bonzi | 0.6467 | -0.0105 | 1.53 | 20.0 | manual | ✗ | -20.00 |
| 9 | L. van Assche d. G. Heide | 25 | Luca Van Assche | 0.5899 | -0.1918 | 1.37 | 20.0 | manual | ✓ | +7.40 |
| 10 | L. Jeanjean d. H. Sakatsume | 26 | Himeno Sakatsume | 0.5787 | 0.6435 | 2.84 | 20.0 | manual | ✗ | -20.00 |
| 11 | Q. Halys d. S. Kwon | 22 | Quentin Halys | 0.6910 | 0.1263 | 1.63 | 20.0 | manual | ✓ | +12.60 |
| 12 | L. Stefanini d. A. Zakharova | 30 | Anastasia Zakharova | 0.5917 | -0.1775 | 1.39 | 20.0 | manual | ✗ | -20.00 |
| 13 | Y. Yuan d. R. Zarazua | 17 | Yue Yuan | 0.5878 | 0.2990 | 2.21 | 20.0 | manual | ✓ | +24.20 |
| 14 | R. Montgomery d. J. Grabher | 21 | Robin Montgomery | 0.5861 | -0.2029 | 1.36 | 20.0 | manual | ✓ | +7.20 |
| 15 | L. Tagger d. L. Zhu | 18 | Lilli Tagger | 0.6024 | -0.1145 | 1.47 | 20.0 | manual | ✓ | +9.40 |
| 16 | M. Sawangkaew d. V. Jimenez Kasintseva | 16 | Mananchaya Sawangkaew | 0.6555 | -0.0495 | 1.45 | 20.0 | manual | ✓ | +9.00 |
| 17 | E. Lys d. K. Kawa | 48 | Eva Lys | 0.6115 | -0.1133 | 1.45 | 20.0 | manual | ✓ | +9.00 |
| 18 | T. Droguet d. A. Popyrin | 41 | Alexei Popyrin | 0.5434 | -0.0436 | 1.76 | 20.0 | manual | ✗ | -20.00 |
| 19 | A. Korneeva d. V. Lepchenko | 39 | Alina Korneeva | 0.6269 | -0.2477 | 1.20 | 20.0 | manual | ✓ | +4.00 |
| 20 | A. Charaeva d. R. Marino | 38 | Rebecca Marino | 0.5285 | 0.5221 | 2.88 | 20.0 | manual | ✗ | -20.00 |
| 21 | M. Trungelliti d. S. Ofner | 34 | Sebastian Ofner | 0.5931 | 0.0142 | 1.71 | 20.0 | manual | ✗ | -20.00 |
| 22 | S. Sakellaridis d. M. Damm Jr | 45 | Martin Damm | 0.5665 | -0.2579 | 1.31 | 20.0 | manual | ✗ | -20.00 |
| 23 | A. Ito d. S. Sierra | 46 | Solana Sierra | 0.6141 | -0.2508 | 1.22 | 20.0 | manual | ✗ | -20.00 |
| 24 | J. Faria d. N. Basilashvili | 35 | Jaime Faria | 0.5912 | -0.1546 | 1.43 | 20.0 | manual | ✓ | +8.60 |
| 25 | Y. Wu d. M. McDonald | 36 | Yibing Wu | 0.5987 | -0.2337 | 1.28 | 20.0 | manual | ✓ | +5.60 |
| 26 | B. Yunchaokete d. F. Maestrelli | 32 | Bu Yunchaokete | 0.5075 | -0.3555 | 1.27 | 20.0 | manual | ✓ | +5.40 |
| 27 | N. Budkov Kjaer d. H. Gaston | 40 | Nicolai Budkov Kjaer | 0.5208 | -0.0157 | 1.89 | 20.0 | manual | ✓ | +17.80 |
| 28 | H. Dart d. M. Uchijima | 49 | Harriet Dart | 0.5670 | 0.4402 | 2.54 | 20.0 | manual | ✓ | +30.80 |
| 29 | A. Blinkova d. D. Salkova | 47 | Dominika Salkova | 0.5725 | 0.0420 | 1.82 | 20.0 | manual | ✗ | -20.00 |
| 30 | K. Jacquet d. B. Harris | 42 | Kyrian Jacquet | 0.5016 | -0.2727 | 1.45 | 20.0 | manual | ✓ | +9.00 |
| 31 | O. Selekhmeteva d. E. Mandlik | 28 | Elizabeth Mandlik | 0.5194 | 0.1998 | 2.31 | 20.0 | manual | ✗ | -20.00 |
| 32 | M. Stoiana d. V. Erjavec | 27 | Mary Stoiana | 0.5233 | -0.1261 | 1.67 | 20.0 | manual | ✓ | +13.40 |
| 33 | K. Nishikori d. F. Comesana | 33 | Kei Nishikori | 0.6767 | 0.4008 | 2.07 | **76.87** | amarillo | ✓ | **+82.25** |
| 34 | M. Zheng d. M. Echargui | 31 | Michael Zheng | 0.5537 | -0.3688 | 1.14 | 20.0 | manual | ✓ | +2.80 |
| 35 | S. Shimabukuro d. H. Dellien | 44 | Sho Shimabukuro | 0.5579 | -0.3807 | 1.11 | 20.0 | manual | ✓ | +2.20 |

**Total: 22 aciertos / 35 verificables (Ganador de partido) = 62.86%.**
Sin match: 0. No verificable (Total Games): 0 (ningún pick de este tipo cayó dentro de los 35 partidos de la lista).

Nota sobre el stake: 34 de las 35 filas usaron el mismo stake fijo de 20.00 (picks manuales).
La única excepción es la fila #33 (Nishikori, el único pick generado automáticamente por el
motor, badge `amarillo`), con stake de 76.87 — casi 4x el resto. Esa fila acertó y aporta ella
sola +82.25 de ganancia, casi el doble del total neto de las otras 34 filas juntas. Se marca en
**negrita** en la tabla porque distorsiona fuerte el ROI agregado (ver sección siguiente).

## Resumen por estrategia (ROI real)

Calculado solo sobre las 35 filas de tipo "Ganador de partido" que hicieron match con la lista
real. Stake total = suma de `stake` de las filas incluidas. Ganancia neta = suma de
`stake*(cuota-1)` en aciertos menos `stake` en fallos. ROI = ganancia neta / stake total.

| Estrategia | Filtro aplicado | Picks | Aciertos | % Acierto | Stake total | Ganancia neta | ROI |
|---|---|---|---|---|---|---|---|
| 1. Todos los picks | ninguno | 35 | 22 | 62.86% | 756.87 | +41.25 | **+5.45%** |
| 2. Probabilidad ≥ 55% | `prob_predicha >= 0.55` | 25 | 16 | 64.00% | 556.87 | +54.05 | **+9.71%** |
| 3. Probabilidad ≥ 60% | `prob_predicha >= 0.60` | 10 | 7 | 70.00% | 256.87 | +69.25 | **+26.96%** |
| 4. EV positivo | `ev_predicho > 0` | 12 | 5 | 41.67% | 296.87 | +25.85 | **+8.71%** |

### La misma tabla sin la fila #33 (Nishikori, stake atípico de 76.87)

Las 4 estrategias incluyen la fila #33 porque cumple todos los filtros (prob 0.6767, EV
0.4008). Repitiendo el cálculo sin esa fila para ver cuánto del ROI depende de un solo stake
fuera de lo normal:

| Estrategia | Picks | Aciertos | % Acierto | Stake total | Ganancia neta | ROI |
|---|---|---|---|---|---|---|
| 1. Todos los picks | 34 | 21 | 61.76% | 680.00 | -41.00 | **-6.03%** |
| 2. Probabilidad ≥ 55% | 24 | 15 | 62.50% | 480.00 | -28.20 | **-5.88%** |
| 3. Probabilidad ≥ 60% | 9 | 6 | 66.67% | 180.00 | -13.00 | **-7.22%** |
| 4. EV positivo | 11 | 4 | 36.36% | 220.00 | -56.40 | **-25.64%** |

**Las 4 estrategias tienen ROI positivo solo por la fila #33.** Sin ese pick, las 4 quedan en
negativo — incluida la estrategia "EV positivo", que cae a -25.64%. No es que el resto de los
picks tenga mal % de acierto (61.76% globalmente sin esa fila sigue siendo mayoría de aciertos);
lo que pasa es que el stake fijo de 20 en fallos consume más de lo que las cuotas bajas típicas
de favoritos (la mayoría entre 1.1 y 1.9) devuelven en los aciertos.

## Resumen por estrategia (ROI con Kelly parejo, sin stake fijo)

Recálculo del ROI reemplazando el stake real guardado en `apuestas` (fijo de 20 en 34 de las
35 filas) por el stake que la fórmula de Kelly fraccional del propio proyecto (`kelly_frac`,
25% del Kelly completo — `src/services/bankroll.py` y `TennisEngine.stake_recomendado` en
`src/engines/tennis_improved.py`) le habría dado a **cada una de las 35 filas por igual**,
no solo a la que generó el motor automáticamente:

```
b = cuota - 1
kelly_full = (prob_predicha * b - (1 - prob_predicha)) / b
stake = bankroll_antes * max(0, kelly_full * 0.25)
```

`bankroll_antes` es el mismo para las 35 filas (820.89 — todas se registraron contra el
mismo snapshot de bankroll, sin liquidar apuestas previas entre medio). Con esta fórmula, el
stake calculado para la fila #33 (Nishikori) da exactamente 76.87 — el mismo valor que ya
tenía guardado en Supabase — lo que confirma que el cálculo replica el mismo Kelly que usa el
motor, aplicado ahora parejo a las 35 filas.

**Un efecto matemático directo de Kelly: el numerador de la fórmula (`prob*b - q`) es
exactamente el EV predicho de la fila.** Por eso, con Kelly puro, toda fila con
`ev_predicho <= 0` recibe stake = 0 (Kelly nunca apuesta a favor de EV negativo). En este
lote, **23 de las 35 filas tienen EV negativo y quedan con stake 0** — solo se apostaría
plata real en las 12 filas de EV positivo. Como consecuencia, bajo Kelly parejo la estrategia
"Todos los picks" y la estrategia "EV positivo" dan **el mismo resultado numérico** (mismas
12 filas activas).

| Estrategia | Picks (filas) | Filas con stake > 0 | Stake total apostado | Ganancia neta | ROI |
|---|---|---|---|---|---|
| 1. Todos los picks | 35 | 12 | 491.91 | +7.47 | **+1.52%** |
| 2. Probabilidad ≥ 55% | 25 | 9 | 365.73 | +133.65 | **+36.54%** |
| 3. Probabilidad ≥ 60% | 10 | 3 | 163.26 | +62.93 | **+38.55%** |
| 4. EV positivo | 12 | 12 | 491.91 | +7.47 | **+1.52%** |

Detalle de las 12 filas que reciben stake bajo Kelly (todas con EV positivo; son las únicas
con plata en juego en esta forma de calcular):

| ID | Jugador pickeado | Prob. | Cuota | EV | Stake Kelly | Acierto | Ganancia Kelly |
|---|---|---|---|---|---|---|---|
| 14 | Alexander Shevchenko | 0.5701 | 1.80 | 0.0262 | 6.72 | ✓ | +5.38 |
| 17 | Yue Yuan | 0.5878 | 2.21 | 0.2990 | 50.72 | ✓ | +61.37 |
| 20 | Taylah Preston | 0.6584 | 1.78 | 0.1720 | 45.24 | ✗ | -45.24 |
| 22 | Quentin Halys | 0.6910 | 1.63 | 0.1263 | 41.15 | ✓ | +25.92 |
| 26 | Himeno Sakatsume | 0.5787 | 2.84 | 0.6435 | 71.77 | ✗ | -71.77 |
| 28 | Elizabeth Mandlik | 0.5194 | 2.31 | 0.1998 | 31.30 | ✗ | -31.30 |
| 29 | Marina Bassols Ribera | 0.5188 | 2.44 | 0.2659 | 37.89 | ✗ | -37.89 |
| 33 | Kei Nishikori | 0.6767 | 2.07 | 0.4008 | 76.87 | ✓ | +82.25 |
| 34 | Sebastian Ofner | 0.5931 | 1.71 | 0.0142 | 4.10 | ✗ | -4.10 |
| 38 | Rebecca Marino | 0.5285 | 2.88 | 0.5221 | 56.99 | ✗ | -56.99 |
| 47 | Dominika Salkova | 0.5725 | 1.82 | 0.0420 | 10.50 | ✗ | -10.50 |
| 49 | Harriet Dart | 0.5670 | 2.54 | 0.4402 | 58.66 | ✓ | +90.34 |

**Otra vez sin la fila #33**, para aislar cuánto pesa ese pick incluso bajo staking parejo:

| Estrategia | Stake total | Ganancia neta | ROI |
|---|---|---|---|
| 1. Todos los picks | 415.04 | -74.78 | **-18.02%** |
| 2. Probabilidad ≥ 55% | 288.86 | +51.40 | **+17.79%** |
| 3. Probabilidad ≥ 60% | 86.39 | -19.32 | **-22.36%** |
| 4. EV positivo | 415.04 | -74.78 | **-18.02%** |

Con Kelly parejo, la fila #33 sigue siendo la más grande del lote (stake 76.87, el segundo
más grande es 71.77), así que sigue pesando fuerte — "Todos" y "EV positivo" pasan de
+1.52% a -18.02% sin ella, y "Prob ≥ 60%" pasa de +38.55% a -22.36% (ahí solo quedan 2 filas
con stake). La única estrategia que se mantiene en positivo sin la fila #33 es "Prob ≥ 55%"
(+17.79%), con 8 filas activas repartiendo el peso.

## Patrones encontrados (Paso 5, solo datos)

**¿Alguna estrategia rindió claramente mejor?**
- La estrategia 3 (Prob ≥ 60%) tuvo el % de acierto más alto: 70.00% (7/10), pero es la
  muestra más chica de las cuatro.
- La estrategia 4 (EV positivo) tuvo el % de acierto más bajo, y por lejos: 41.67% (5/12) —
  más de 20 puntos por debajo de "Todos los picks" (62.86%).
- Las estrategias 1 y 2 quedaron parecidas entre sí (62.86% vs 64.00%).

**¿Los picks favoritos acertaron más que los no favoritos?**
- No se puede responder con este batch: de las 35 filas verificadas, `prob_predicha` fue
  ≥ 0.50 en las 35 (mínimo observado: 0.5016, en el pick #30 Kyrian Jacquet). Es decir, en
  este lote **el usuario apostó siempre al lado que el modelo consideraba favorito**
  (`prob_predicha` es la probabilidad del jugador pickeado, no del favorito genérico) — no
  hubo ningún pick "contra el modelo" para comparar.

**¿El badge de confianza (`confianza_badge`) tuvo distinto % de acierto?**
- De los 35 picks verificados, 34 tienen badge `manual` y 1 tiene badge `amarillo`. No
  aparece ningún badge `verde` en este batch.
  - `manual`: 21/34 aciertos = 61.76%
  - `amarillo`: 1/1 acierto = 100.00% (muestra de un solo pick, no concluyente)
- Con solo 1 caso fuera de "manual", no hay base para comparar badges entre sí en este lote.

**ROI real, no solo % de acierto:**
- Con cuota y stake reales, las 4 estrategias muestran ROI positivo (+5.45% a +26.96%), pero
  **ese resultado depende casi por completo de una sola fila** (#33, Nishikori, el único
  pick automático del motor con stake de 76.87 en vez del stake fijo de 20 usado en los
  otros 34 picks manuales). Sacando esa fila, las 4 estrategias caen a ROI negativo (-5.88%
  a -25.64%), pese a que el % de acierto se mantiene mayoritario (61.76% sin esa fila). Esto
  es un patrón de tamaño de stake, no de acierto del modelo — con stake parejo (20 fijo en
  todo el lote), el 62.86% de acierto observado no alcanzó para cubrir el costo de los
  fallos dado el nivel de cuotas apostadas (mayoría entre 1.1 y 1.9, ganancia chica en
  aciertos vs. pérdida completa del stake en fallos).
- La estrategia "EV positivo" es la que más se resiente sin la fila #33: pasa de +8.71% a
  -25.64%, el peor ROI de las cuatro sin ese pick.
- Con Kelly parejo (staking uniforme, ver sección dedicada) el panorama cambia: "Prob ≥ 55%"
  y "Prob ≥ 60%" saltan a +36.54% y +38.55% respectivamente, muy por encima de "Todos" y "EV
  positivo" (+1.52% ambas, ya que bajo Kelly puro solo se apuesta en filas de EV positivo —
  las 23 filas de EV negativo reciben stake 0 por construcción de la fórmula). "Prob ≥ 55%"
  es además la única de las cuatro que se mantiene en ROI positivo si se excluye la fila #33.

**Cosas raras para revisar con más partidos a futuro:**
- Picks que acertaron con probabilidad baja (cerca de 50%): #30 Kyrian Jacquet (prob
  0.5016, EV -0.2727) y #26 Bu Yunchaokete (prob 0.5075, EV -0.3555) — ambos ganaron pese a
  probabilidad casi de moneda al aire y EV muy negativo.
- Picks que fallaron con probabilidad alta: #4 Taylah Preston (prob 0.6584) y #8 Benjamin
  Bonzi (prob 0.6467) fueron los dos fallos con mayor probabilidad predicha del lote.
- El fallo con mayor EV predicho fue #10 Himeno Sakatsume (EV 0.6435, prob 0.5787) — el pick
  de mayor EV de las 35 filas terminó siendo un fallo.
- En general, 7 de los 12 picks con EV positivo (58%) resultaron en fallo, mientras que de
  los 23 picks con EV negativo, solo 6 fallaron (26%) — el signo del EV predicho, en este
  lote puntual, no se alinea con el acierto real observado.

## Cruce contra `predicciones_tenis` (incluye partidos sin pick del motor)

`predicciones_tenis` registra CADA análisis corrido, tenga o no `pick`. Los 35 partidos de
la lista real también hicieron match 1 a 1 acá (0 sin match). La columna clave es
`tuvo_pick`: indica si el motor automático encontró valor (EV) suficiente para generar un
pick por su cuenta — independiente de si el usuario después apostó manualmente.

**Hallazgo principal: de los 35 partidos, el motor solo marcó `tuvo_pick = true` en 1**
(Nishikori vs Comesaña, tipo "Match Winner"). Los otros 34 partidos **no tuvieron pick
automático** — el motor no vio valor ahí — pero en los 35 casos el usuario terminó
apostando manualmente de todos modos (ver tabla de `apuestas` más arriba: 34 filas con
badge `manual` + 1 con `amarillo`, ese único caso justamente siendo Nishikori-Comesaña).

En todos los 35 partidos, el `favorito` que registró el modelo en `predicciones_tenis`
coincide exactamente con el jugador que el usuario terminó pickeando en `apuestas` — es
decir, el usuario siempre apostó al lado que el modelo marcaba como favorito, tuviera o no
pick automático generado.

| # | Partido | ID pred. | Favorito (modelo) | Prob. favorito | ¿Tuvo pick auto? | Ganador real | Acierto favorito |
|---|---|---|---|---|---|---|---|
| 1 | A. Shevchenko d. P. Llamas Ruiz | 5 | Alexander Shevchenko | 0.5701 | NO | A. Shevchenko | ✓ |
| 2 | C. Wong d. S. Hong | 6 | Coleman Wong | 0.6035 | NO | C. Wong | ✓ |
| 3 | L. Tararudee d. E. Jones | 10 | Lanlana Tararudee | 0.5377 | NO | L. Tararudee | ✓ |
| 4 | K. Day d. T. Preston | 11 | Taylah Preston | 0.6584 | NO | K. Day | ✗ |
| 5 | C. O'Connell d. D. Sweeny | 4 | Christopher Oconnell | 0.5112 | NO | C. O'Connell | ✓ |
| 6 | S. Kraus d. M. Bassols Ribera | 20 | Marina Bassols Ribera | 0.5188 | NO | S. Kraus | ✗ |
| 7 | T. Svajda d. G. Mpetshi Perricard | 14 | Giovanni Mpetshi Perricard | 0.5785 | NO | T. Svajda | ✗ |
| 8 | D. Lajovic d. B. Bonzi | 15 | Benjamin Bonzi | 0.6467 | NO | D. Lajovic | ✗ |
| 9 | L. van Assche d. G. Heide | 16 | Luca Van Assche | 0.5899 | NO | L. van Assche | ✓ |
| 10 | L. Jeanjean d. H. Sakatsume | 17 | Himeno Sakatsume | 0.5787 | NO | L. Jeanjean | ✗ |
| 11 | Q. Halys d. S. Kwon | 13 | Quentin Halys | 0.6910 | NO | Q. Halys | ✓ |
| 12 | L. Stefanini d. A. Zakharova | 21 | Anastasia Zakharova | 0.5917 | NO | L. Stefanini | ✗ |
| 13 | Y. Yuan d. R. Zarazua | 8 | Yue Yuan | 0.5878 | NO | Y. Yuan | ✓ |
| 14 | R. Montgomery d. J. Grabher | 12 | Robin Montgomery | 0.5861 | NO | R. Montgomery | ✓ |
| 15 | L. Tagger d. L. Zhu | 9 | Lilli Tagger | 0.6024 | NO | L. Tagger | ✓ |
| 16 | M. Sawangkaew d. V. Jimenez Kasintseva | 7 | Mananchaya Sawangkaew | 0.6555 | NO | M. Sawangkaew | ✓ |
| 17 | E. Lys d. K. Kawa | 39 | Eva Lys | 0.6115 | NO | E. Lys | ✓ |
| 18 | T. Droguet d. A. Popyrin | 32 | Alexei Popyrin | 0.5434 | NO | T. Droguet | ✗ |
| 19 | A. Korneeva d. V. Lepchenko | 30 | Alina Korneeva | 0.6269 | NO | A. Korneeva | ✓ |
| 20 | A. Charaeva d. R. Marino | 29 | Rebecca Marino | 0.5285 | NO | A. Charaeva | ✗ |
| 21 | M. Trungelliti d. S. Ofner | 25 | Sebastian Ofner | 0.5931 | NO | M. Trungelliti | ✗ |
| 22 | S. Sakellaridis d. M. Damm Jr | 36 | Martin Damm | 0.5665 | NO | S. Sakellaridis | ✗ |
| 23 | A. Ito d. S. Sierra | 37 | Solana Sierra | 0.6141 | NO | A. Ito | ✗ |
| 24 | J. Faria d. N. Basilashvili | 26 | Jaime Faria | 0.5912 | NO | J. Faria | ✓ |
| 25 | Y. Wu d. M. McDonald | 27 | Yibing Wu | 0.5987 | NO | Y. Wu | ✓ |
| 26 | B. Yunchaokete d. F. Maestrelli | 23 | Bu Yunchaokete | 0.5075 | NO | B. Yunchaokete | ✓ |
| 27 | N. Budkov Kjaer d. H. Gaston | 31 | Nicolai Budkov Kjaer | 0.5208 | NO | N. Budkov Kjaer | ✓ |
| 28 | H. Dart d. M. Uchijima | 40 | Harriet Dart | 0.5670 | NO | H. Dart | ✓ |
| 29 | A. Blinkova d. D. Salkova | 38 | Dominika Salkova | 0.5725 | NO | A. Blinkova | ✗ |
| 30 | K. Jacquet d. B. Harris | 33 | Kyrian Jacquet | 0.5016 | NO | K. Jacquet | ✓ |
| 31 | O. Selekhmeteva d. E. Mandlik | 19 | Elizabeth Mandlik | 0.5194 | NO | O. Selekhmeteva | ✗ |
| 32 | M. Stoiana d. V. Erjavec | 18 | Mary Stoiana | 0.5233 | NO | M. Stoiana | ✓ |
| 33 | K. Nishikori d. F. Comesana | 24 | Kei Nishikori | 0.6767 | SI (Match Winner) | K. Nishikori | ✓ |
| 34 | M. Zheng d. M. Echargui | 22 | Michael Zheng | 0.5537 | NO | M. Zheng | ✓ |
| 35 | S. Shimabukuro d. H. Dellien | 35 | Sho Shimabukuro | 0.5579 | NO | S. Shimabukuro | ✓ |

### Acierto del favorito del modelo, separado por `tuvo_pick`

| Grupo | Partidos | Aciertos | % Acierto |
|---|---|---|---|
| Con pick automático (`tuvo_pick = true`) | 1 | 1 | 100.00% |
| Sin pick automático (`tuvo_pick = false`) | 34 | 21 | 61.76% |
| Total | 35 | 22 | 62.86% |

Con un solo caso en el grupo "con pick automático", no hay base estadística para afirmar
que el filtro de valor del motor (`tuvo_pick`) mejora el acierto — el dato disponible por
ahora solo muestra que, de los 35 partidos analizados, el motor fue muy selectivo (2.9% de
los partidos generaron pick propio) y que el resto de las apuestas del período se armaron
manualmente, siguiendo igual al favorito del modelo.

---
*Nota: todo lo anterior es descriptivo sobre 35 partidos de un solo día. No se hicieron
cambios al motor de tenis (`tennis_improved.py`) ni se corrió ningún backtest — es solo
comparación de resultados ya jugados contra lo registrado en Supabase.*
