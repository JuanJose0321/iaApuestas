# Patrones de acierto — tenis, 10 y 11 de agosto 2026 (combinado)

Análisis descriptivo puro sobre picks ya registrados y ya resueltos en Supabase. No se corrió
ningún backtest nuevo ni se tocó `tennis_improved.py` — todo lo que sigue son los datos que ya
existían, cruzados y agrupados de distintas formas.

## Metodología y alcance

- **10 de agosto (35 filas):** tomadas tal cual del cruce ya hecho en
  `tennis_resultados_reales_agosto10.md` (fuente de verdad = lista externa de 35 resultados
  reales confirmados por el usuario, no el campo `resultado` de Supabase).
- **11 de agosto (13 filas):** filas de `apuestas` con `liga="Tenis"`, IDs 37 y 50–61, con
  `resultado` ya marcado a mano por el usuario como `ganada`/`perdida` en Supabase. Acá sí se
  usó el campo `resultado` directamente, tal como pidió el usuario para este día.
- **Total combinado: 48 partidos** (35 + 13).
- **7 filas quedaron excluidas** por no pertenecer a ninguno de los dos días de interés — son
  de una sesión de registro distinta (IDs 1, 2, 5, 7, 8, 11, 12; `fecha_registro` 09/08 o
  10/08 por la tarde/noche, no la sesión de 11/08 07:41–07:46 donde se registraron los 48
  partidos analizados). Entre ellas hay además un duplicado evidente: el partido Alexandrova
  vs Svitolina aparece registrado dos veces (IDs 7 y 12) con el mismo resultado. Se dejaron
  fuera para no mezclar datos de otra tanda ni contar un partido dos veces.
- **Género del pick:** se buscó el jugador pickeado en `src/data/jugadores_por_genero.json`
  (2,467 jugadores, derivado de `tennis_elo_ratings.json`) por nombre completo normalizado, y
  si no hubo match exacto, por apellido. **Las 48 filas matchearon** (0 "género desconocido").
- **Superficie y formato:** se tomaron de `predicciones_tenis`, cruzando por apellido. Las 48
  filas dieron **`hard` / `best_of_3` sin ninguna excepción** — no hay variación en la muestra
  para estos dos cortes (ver Paso 3.4 y 3.5 más abajo).

## Tabla combinada partido por partido

| Día | ID | Partido | Jugador pickeado | Género | Prob. | EV | Badge | Acierto |
|---|---|---|---|---|---|---|---|---|
| 10-ago | 13 | Christopher Oconnell vs Dane Sweeny | Christopher Oconnell | M | 0.5112 | -0.2025 | manual | Sí |
| 10-ago | 14 | Alexander Shevchenko vs Pablo Llamas Ruiz | Alexander Shevchenko | M | 0.5701 | 0.0262 | manual | Sí |
| 10-ago | 15 | Coleman Wong vs Seong Chan Hong | Coleman Wong | M | 0.6035 | -0.3060 | manual | Sí |
| 10-ago | 16 | Victoria Jimenez Kasintseva vs Mananchaya Sawangkaew | Mananchaya Sawangkaew | F | 0.6555 | -0.0495 | manual | Sí |
| 10-ago | 17 | Renata Zarazua vs Yue Yuan | Yue Yuan | F | 0.5878 | 0.2990 | manual | Sí |
| 10-ago | 18 | Lilli Tagger vs Lin Zhu | Lilli Tagger | F | 0.6024 | -0.1145 | manual | Sí |
| 10-ago | 19 | Lanlana Tararudee vs Emerson Jones | Lanlana Tararudee | F | 0.5377 | -0.1827 | manual | Sí |
| 10-ago | 20 | Kayla Day vs Taylah Preston | Taylah Preston | F | 0.6584 | 0.1720 | manual | No |
| 10-ago | 21 | Robin Montgomery vs Julia Grabher | Robin Montgomery | F | 0.5861 | -0.2029 | manual | Sí |
| 10-ago | 22 | Quentin Halys vs Soon Woo Kwon | Quentin Halys | M | 0.6910 | 0.1263 | manual | Sí |
| 10-ago | 23 | Giovanni Mpetshi Perricard vs Trevor Svajda | Giovanni Mpetshi Perricard | M | 0.5785 | -0.2075 | manual | No |
| 10-ago | 24 | Dusan Lajovic vs Benjamin Bonzi | Benjamin Bonzi | M | 0.6467 | -0.0105 | manual | No |
| 10-ago | 25 | Luca Van Assche vs Gustavo Heide | Luca Van Assche | M | 0.5899 | -0.1918 | manual | Sí |
| 10-ago | 26 | Himeno Sakatsume vs Leolia Jeanjean | Himeno Sakatsume | F | 0.5787 | 0.6435 | manual | No |
| 10-ago | 27 | Mary Stoiana vs Veronika Erjavec | Mary Stoiana | F | 0.5233 | -0.1261 | manual | Sí |
| 10-ago | 28 | Oksana Selekhmeteva vs Elizabeth Mandlik | Elizabeth Mandlik | F | 0.5194 | 0.1998 | manual | No |
| 10-ago | 29 | Sinja Kraus vs Marina Bassols Ribera | Marina Bassols Ribera | F | 0.5188 | 0.2659 | manual | No |
| 10-ago | 30 | Anastasia Zakharova vs Lucrezia Stefanini | Anastasia Zakharova | F | 0.5917 | -0.1775 | manual | No |
| 10-ago | 31 | Moez Echargui vs Michael Zheng | Michael Zheng | M | 0.5537 | -0.3688 | manual | Sí |
| 10-ago | 32 | Francesco Maestrelli vs Bu Yunchaokete | Bu Yunchaokete | M | 0.5075 | -0.3555 | manual | Sí |
| 10-ago | 33 | Kei Nishikori vs Francisco Comesana | Kei Nishikori | M | 0.6767 | 0.4008 | amarillo | Sí |
| 10-ago | 34 | Marco Trungelliti vs Sebastian Ofner | Sebastian Ofner | M | 0.5931 | 0.0142 | manual | No |
| 10-ago | 35 | Jaime Faria vs Nikoloz Basilashvili | Jaime Faria | M | 0.5912 | -0.1546 | manual | Sí |
| 10-ago | 36 | Mackenzie Mcdonald vs Yibing Wu | Yibing Wu | M | 0.5987 | -0.2337 | manual | Sí |
| 10-ago | 38 | Rebecca Marino vs Alina Charaeva | Rebecca Marino | F | 0.5285 | 0.5221 | manual | No |
| 10-ago | 39 | Alina Korneeva vs Varvara Lepchenko | Alina Korneeva | F | 0.6269 | -0.2477 | manual | Sí |
| 10-ago | 40 | Hugo Gaston vs Nicolai Budkov Kjaer | Nicolai Budkov Kjaer | M | 0.5208 | -0.0157 | manual | Sí |
| 10-ago | 41 | Alexei Popyrin vs Titouan Droguet | Alexei Popyrin | M | 0.5434 | -0.0436 | manual | No |
| 10-ago | 42 | Billy Harris vs Kyrian Jacquet | Kyrian Jacquet | M | 0.5016 | -0.2727 | manual | Sí |
| 10-ago | 44 | Sho Shimabukuro vs Hugo Dellien | Sho Shimabukuro | M | 0.5579 | -0.3807 | manual | Sí |
| 10-ago | 45 | Martin Damm vs Stefanos Sakellaridis | Martin Damm | M | 0.5665 | -0.2579 | manual | No |
| 10-ago | 46 | Solana Sierra vs Aoi Ito | Solana Sierra | F | 0.6141 | -0.2508 | manual | No |
| 10-ago | 47 | Dominika Salkova vs Anna Blinkova | Dominika Salkova | F | 0.5725 | 0.0420 | manual | No |
| 10-ago | 48 | Eva Lys vs Katarzyna Kawa | Eva Lys | F | 0.6115 | -0.1133 | manual | Sí |
| 10-ago | 49 | Harriet Dart vs Moyuka Uchijima | Harriet Dart | F | 0.5670 | 0.4402 | manual | Sí |
| 11-ago | 37 | Rebecca Sramkova vs Elsa Jacquemot | Elsa Jacquemot | F | 0.5082 | 0.3162 | manual | No |
| 11-ago | 50 | Marcos Giron vs Henrique Rocha | Marcos Giron | M | 0.5298 | -0.2265 | manual | No |
| 11-ago | 51 | Mark Lajal vs Dalibor Svrcina | Dalibor Svrcina | M | 0.5214 | -0.0719 | manual | No |
| 11-ago | 52 | Aleksandar Vukic vs Darwin Blanch | Aleksandar Vukic | M | 0.5026 | -0.1506 | manual | Sí |
| 11-ago | 53 | Nicolas Mejia vs Jacob Fearnley | Jacob Fearnley | M | 0.5605 | -0.2770 | manual | No |
| 11-ago | 54 | Xiyu Wang vs Bianca Andreescu | Xiyu Wang | F | 0.5156 | -0.1389 | manual | Sí |
| 11-ago | 55 | Carol Young Suh Lee vs Polina Kudermetova | Carol Young Suh Lee | F | 0.5916 | -0.0357 | manual | No |
| 11-ago | 56 | Nadia Podoroska vs Ella Seidel | Nadia Podoroska | F | 0.5039 | 0.4311 | manual | Sí |
| 11-ago | 57 | Emiliana Arango vs Aliaksandra Sasnovich | Aliaksandra Sasnovich | F | 0.5749 | -0.0687 | manual | No |
| 11-ago | 58 | Jakub Mensik vs Ben Shelton | Jakub Mensik | M | 0.5072 | 0.0448 | manual | No |
| 11-ago | 59 | Belinda Bencic vs Coco Gauff | Coco Gauff | F | 0.6261 | -0.0045 | manual | Sí |
| 11-ago | 60 | Daniel Merida Aguilar vs Learner Tien | Learner Tien | M | 0.6971 | 0.0108 | manual | Sí |
| 11-ago | 61 | Naomi Osaka vs Elena Rybakina | Naomi Osaka | F | 0.5896 | 0.1143 | manual | No |

## Resumen por día

| Día | Picks | Aciertos | % Acierto |
|---|---|---|---|
| 10 de agosto | 35 | 22 | 62.86% |
| 11 de agosto | 13 | 5 | 38.46% |
| **Combinado** | **48** | **27** | **56.25%** |

## Cortes del Paso 3

### 1. Género del jugador pickeado (ATP vs WTA)

| Grupo | Picks | Aciertos | % Acierto |
|---|---|---|---|
| ATP (M) | 24 | 15 | 62.50% |
| WTA (F) | 24 | 12 | 50.00% |

Desglose por día (para ver si el patrón se sostiene):

| Día | ATP (M) | WTA (F) |
|---|---|---|
| 10-ago | 18 picks, 13 aciertos = **72.22%** | 17 picks, 9 aciertos = **52.94%** |
| 11-ago | 6 picks, 2 aciertos = **33.33%** ⚠️ muestra muy chica | 7 picks, 3 aciertos = **42.86%** ⚠️ muestra muy chica |

### 2. Umbral de probabilidad

| Estrategia | Picks | Aciertos | % Acierto |
|---|---|---|---|
| Todos los picks | 48 | 27 | 56.25% |
| Prob ≥ 55% | 31 | 18 | 58.06% |
| Prob ≥ 60% | 12 | 9 | 75.00% |

### 3. EV predicho

| Grupo | Picks | Aciertos | % Acierto |
|---|---|---|---|
| EV positivo | 17 | 7 | 41.18% |
| EV negativo o cero | 31 | 20 | 64.52% |

### 4. Superficie de la cancha

Sin variación: **las 48 filas son `hard`**. No hay otra superficie en la muestra combinada —
no se puede armar este corte.

### 5. Formato del partido

Sin variación: **las 48 filas son `best_of_3`**. No hay ningún partido al mejor de 5 en la
muestra — no se puede armar este corte.

### 6. Badge de confianza

| Badge | Picks | Aciertos | % Acierto |
|---|---|---|---|
| manual | 47 | 26 | 55.32% |
| amarillo | 1 | 1 | 100.00% ⚠️ muestra muy chica, no sacar conclusiones todavía |

No aparece ningún badge `verde` en la muestra combinada. Con 47 de 48 filas en `manual`, este
corte no aporta comparación real — casi toda la muestra es un solo grupo.

### 7. Favorito vs no favorito

Sin variación: **las 48 filas tienen `prob_predicha ≥ 0.50`**, es decir, en el 100% de los
casos se pickeó al jugador que el modelo consideraba favorito. No hubo ningún pick "contra el
modelo" en ninguno de los dos días — no se puede armar este corte.

### 8. Cruces combinados (mínimo 8-10 partidos por celda)

**Género × umbral de probabilidad** — solo se reportan las celdas con ≥ 8 partidos:

| | Todos | Prob ≥ 55% |
|---|---|---|
| ATP (M) | 24 picks, 62.50% | 15 picks, 66.67% |
| WTA (F) | 24 picks, 50.00% | 16 picks, 50.00% |

El cruce género × Prob ≥ 60% **no se reporta**: quedaría con 5 partidos en ATP y 7 en WTA,
por debajo del mínimo de 8-10 que pidió el usuario para no inventar un patrón con muestra
insuficiente.

El cruce género × EV **tampoco se reporta**: la celda "ATP con EV positivo" queda en apenas 6
partidos, por debajo del mínimo.

## Contexto aparte: comparación con el backtest histórico (sin mezclar números)

Esto es solo para dar contexto — son fuentes completamente distintas (backtest sobre miles de
partidos históricos reales vs. esta muestra de 48 picks propios) y los números **no se
combinan entre sí**:

- **Género:** `report_tennis_audit.md` (sección 13.3) ya reportó un desglose por género sobre
  el baseline de producción (n=14,320 partidos reales 2024-2026, con decay+H2H activos):
  **femenino 64.43% de accuracy, masculino 64.01%** — diferencia de 0.4 puntos porcentuales,
  descrita ahí mismo como "dentro de ruido, sin sesgo de género que corregir". La brecha de
  12.5 puntos que aparece en esta muestra combinada (ATP 62.50% vs WTA 50.00%) es mucho más
  grande que lo que el backtest histórico encontró con una muestra miles de veces más grande
  — es coherente con que la diferencia de este batch de 48 partidos sea ruido de muestra
  chica más que una asimetría real del modelo por género.
- **Superficie:** `tennis_backtest_results.md` reportó accuracy por superficie sobre 14,320
  partidos: Clay 61.32% (n=4,409), Grass 62.23% (n=1,828), **Hard 60.60% (n=8,083)** — descrito
  como "similar en las tres, sin sorpresas". Dato relevante nada más como contexto: el
  backtest ya mostraba que `hard` era la superficie con *menor* accuracy relativa de las tres,
  y esta muestra combinada de 48 partidos es 100% `hard` — no hay forma de comparar el
  patrón de superficie en esta muestra chica (no hay otra superficie presente), pero vale la
  nota de que toda la muestra actual cae justo en la superficie que el backtest histórico
  marcaba como la de menor accuracy relativa.

## Patrones más confiables

(Con muestra razonable para el tamaño de este análisis — sin ser un n grande, no dependen de
un solo partido ni de un solo día)

- **El accuracy sube con el umbral de probabilidad de forma consistente:** 56.25% (todos) →
  58.06% (Prob≥55%) → 75.00% (Prob≥60%), combinando los dos días. Esta misma dirección ya
  había aparecido en el análisis de Aug10 solo (62.86% → 64.00% → 70.00%), así que se repite
  en dos cortes de datos distintos.
- **El EV predicho sigue yendo en la dirección contraria a la esperada:** EV positivo
  acertó menos (41.18%, n=17) que EV negativo/cero (64.52%, n=31), combinando los dos días.
  Ya había aparecido en Aug10 solo (EV+ 41.67% vs EV- 73.91%) y se sostiene con Aug11 sumado,
  aunque el tamaño de la brecha varía bastante entre días (ver "Señales a vigilar").

## Señales a vigilar

(Diferencias grandes, pero con muestra insuficiente para sacar conclusiones — o con
comportamiento inconsistente entre los dos días)

- **Género (ATP vs WTA): la muestra combinada oculta que los dos días van en direcciones
  opuestas.** Aug10 solo: ATP 72.22% vs WTA 52.94% (ATP mucho mejor). Aug11 solo: ATP 33.33%
  vs WTA 42.86% (WTA mejor, se invierte). El combinado (ATP 62.50% vs WTA 50.00%) sigue la
  dirección de Aug10 porque ese día pesa más en la muestra (35 vs 13), pero un día por
  separado no confirma al otro — es la señal más clara de que hay que mirar esto con más
  partidos antes de asumir que hay una asimetría real por género.
- **Badge `amarillo`:** un solo pick (100% de acierto) — diferencia grande contra `manual`
  (55.32%) pero con una sola fila no dice nada todavía.
- **Umbral de probabilidad en Aug11 solo, no confirma la tendencia de Aug10:** en Aug10 el
  accuracy sube en cada escalón de probabilidad. En Aug11 solo, Prob≥55% (33.33%, n=6) fue
  *peor* que "todos los picks" (38.46%, n=13), y Prob≥60% dio 100% pero con apenas 2 picks.
  El combinado (que sube monótono) se sostiene sobre todo por el peso de Aug10 — Aug11 por sí
  solo no repite el patrón, aunque con 6 y 2 partidos tampoco alcanza para decir que lo
  contradice en serio.
- **EV positivo, tamaño de la brecha inconsistente entre días:** Aug10 solo mostró una brecha
  grande (EV+ 41.67% vs EV- 73.91%, ~32 puntos). Aug11 solo casi no mostró brecha (EV+ 40.00%
  vs EV- 37.50%, ~2 puntos, n=5 y n=8). La dirección se mantiene (EV+ nunca superó a EV- ni en Aug11)
  pero el tamaño del efecto varía mucho día a día — con este volumen de datos no se puede
  saber si la brecha real es grande (como en Aug10) o casi nula (como en Aug11).

---
*Nota: no se recomienda ningún umbral nuevo ni ninguna forma de apostar — todo lo anterior es
descriptivo, sobre 48 partidos de dos días. No se modificó `tennis_improved.py` ni se corrió
ningún backtest nuevo.*
