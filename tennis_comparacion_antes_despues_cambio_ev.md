# Comparación antes/después del cambio de filtro (EV → probabilidad) — tenis

Análisis puramente descriptivo sobre `apuestas` (Supabase, `liga = "Tenis"`). No se corrió
ningún backtest nuevo ni se tocó `tennis_improved.py` — son los datos ya registrados en
producción, cortados por fecha de registro alrededor del commit
[`6aea882`](../6aea882) ("fix: reemplazar el filtro de EV por probabilidad para decidir
picks de tenis", autor 2026-08-25 11:11:14 -0600 = 17:11:14 UTC).

## Metodología y criterio de corte

- **Fuente:** tabla `apuestas`, `liga = "Tenis"`, 206 filas totales (consultado 2026-09-01).
- **Corte:** por `fecha_registro` (día de carga del pick, no de juego — `fecha_partido`
  sigue vacío en el 100% de las filas, igual que en el análisis anterior).
  - **Antes:** `fecha_registro` < 25/08/2026 → **133 filas**.
  - **Después:** `fecha_registro` ≥ 25/08/2026 → **73 filas** (64 tras deduplicar, ver
    Paso 5).
- **Chequeo de ambigüedad (lo que pedía el Paso 1):** el commit quedó registrado a las
  17:11:14 UTC del 25/08. La fila más temprana del 25/08 en `apuestas` tiene
  `created_at = 2026-08-25T17:49:09 UTC` (id 150) — **38 minutos después** del commit, y
  no hay ninguna fila entre las 17:11 y las 17:49. No se usó la hora de deploy real de
  Vercel (no está disponible), así que esto es una aproximación con el commit como proxy;
  pero como todas las filas del 25/08 caen claramente después y ninguna está "pegada" al
  minuto del commit, no hay filas ambiguas que requieran un criterio aparte — **se asignó
  el 25/08 completo al grupo "después" sin necesidad de resolver casos límite.**
- **Deduplicación (hallazgo del Paso 5, aplicado antes de todo lo demás):** se encontraron
  9 filas duplicadas exactas (mismo `local`, `visitante`, `pick_descripcion`, `cuota`,
  `prob_predicha`, `ev_predicho`) — ver detalle en Paso 5. Todos los resultados de este
  documento usan el grupo "después" **ya deduplicado** (64 filas, 50 resueltas), salvo que
  se aclare lo contrario.
- **Resueltas:** solo `resultado` en `('ganada', 'perdida')` cuenta para accuracy; se
  ignoran `pendiente` y `void`/`cashout`.

---

## Paso 1 — Consistencia con el análisis anterior (117 picks)

El análisis del 24/08 (`tennis_analisis_completo_2026-08-24.md`) reportaba **117 filas
resueltas** de un total de 133 registradas hasta esa fecha (16 seguían `pendiente`, todas
del propio 24/08). Hoy, con más tiempo pasado, esas 16 ya se resolvieron:

| Corte temporal | Filas totales (grupo "antes") | Resueltas | Accuracy |
|---|---|---|---|
| Al 24/08/2026 (snapshot anterior) | 133 | 117 | 55.56% (65/117) |
| Hoy, 01/09/2026 (mismo grupo, más resuelto) | 133 | **133** | **57.14%** (76/133) |

**Chequeo OK:** es el mismo cohorte de 133 filas (mismo corte por `fecha_registro`); lo
único que cambió es que las 16 que faltaban por resolver ya tienen resultado (11 ganadas,
5 perdidas — 68.75% esas 16, lo cual empuja la accuracy acumulada de 55.56% a 57.14%).
**El número de referencia "antes" que se usa en el resto de este documento es 133
resueltas / 57.14%, no 117/55.56%**, porque ahora hay más información sobre ese mismo
período.

---

## Paso 2 — Accuracy global: antes vs después

| Grupo | Resueltas (n) | Aciertos | Accuracy |
|---|---|---|---|
| **Antes** (< 25/08) | 133 | 76 | **57.14%** |
| **Después** (≥ 25/08, deduplicado) | 50 | 26 | **52.00%** |

Diferencia: **-5.14 puntos porcentuales** (después rindió peor, no mejor).

**¿Es esto ruido?** Sí, con alta probabilidad:

- Test de dos proporciones (z): z = 0.62, p ≈ 0.53 (dos colas) — muy lejos de cualquier
  umbral convencional de significancia. Con esta diferencia y estos tamaños de muestra, el
  resultado es plenamente compatible con que ambos grupos tengan la misma accuracy real y
  la diferencia observada sea pura variación muestral.
- Intervalos de confianza (Wilson 95%) se superponen casi por completo:
  - Antes: [48.6%, 65.2%]
  - Después: [38.5%, 65.2%]
- Con n=50 en "después", una sola racha de 3-4 resultados en cualquier dirección mueve la
  accuracy varios puntos — no hay volumen todavía para distinguir una mejora/empeoramiento
  real de la volatilidad normal de una muestra chica.

**Lectura honesta:** con los datos actuales, **no se puede afirmar que el cambio haya
mejorado ni empeorado la accuracy global** — la dirección cruda es levemente negativa, pero
no es estadísticamente distinguible de "sin cambio".

---

## Paso 3 — Desglose por badge (después del cambio)

Como `UMBRAL_VERDE`/`UMBRAL_AMARILLO` se recalibraron en el mismo commit (a la escala de
certeza, equivalentes a prob≥0.75 y prob≥0.60 respectivamente), **estos badges no son
comparables 1:1 contra los badges "antes"** (que usaban confianza = certeza + ev_bonus, con
umbrales distintos). Por eso el desglose de "antes" se muestra solo como referencia de
contexto, no como comparación directa.

### Después del cambio (n=50 resueltas)

| Badge | n | Aciertos | Accuracy | Predicho por backtest (`tennis_validacion_filtro_ev.md`) | ¿En línea? |
|---|---|---|---|---|---|
| verde | 3 | 1 | 33.33% | ~71%+ | ⚠️ **n=3, no evaluable** — una sola apuesta más en cualquier sentido cambia el % en >30pp |
| amarillo | 13 | 8 | 61.54% | ~60-67% | ✅ **cae justo dentro del rango predicho** |
| manual (prob < 0.60, informativo) | 34 | 17 | 50.00% | — (no es un "pick" filtrado, es la banda 0.50-0.60) | esperable: es la zona que el cambio decidió *no* mostrar como pick real |

Recordatorio de tamaño: verde+amarillo juntos (los picks "reales" bajo el nuevo criterio,
prob≥60%) dan n=16, 9 aciertos, **56.25%** — coincide, como debía, con la fila "Prob ≥ 60%"
del Paso 4.

*Contexto "antes" (badges viejos, no comparable directamente — solo para no perder el
dato):* manual 57.72% (n=123), amarillo 50.00% (n=6), verde 50.00% (n=4). Los badges viejos
tenían muestras verde/amarillo tan chicas (4 y 6) que tampoco eran informativos por sí
solos.

**Lectura:** el único badge con muestra mínimamente razonable (`amarillo`, n=13) **cae
dentro de lo que predijo el backtest** (60-67%) — es la evidencia más alentadora de este
documento. `verde` con n=3 no permite decir nada todavía; una racha corta de partidos
favorables en las próximas semanas lo pondría cerca del 71%+ esperado, y una racha
desfavorable lo mantendría bajo — hoy no hay muestra para diferenciar ambos escenarios.

---

## Paso 4 — Las 4 estrategias, solo sobre "después" (deduplicado, n=50 resueltas)

| Estrategia | n | Aciertos | Accuracy |
|---|---|---|---|
| Todos los picks | 50 | 26 | 52.00% |
| Prob ≥ 55% | 32 | 17 | 53.13% |
| Prob ≥ 60% | 16 | 9 | 56.25% |
| EV positivo | 27 | 10 | 37.04% |
| EV negativo o cero (referencia) | 23 | 16 | 69.57% |

**Dos observaciones:**

1. **El escalón por probabilidad sigue subiendo (52.00% → 53.13% → 56.25%), igual que en
   el histórico y en el "antes"**, aunque mucho más plano que antes (donde subía
   57.14%→64.04%→68.89%, ver tabla de referencia abajo) — compatible, otra vez, con que
   n=16 en el escalón más alto es chico y con mucho ruido.
2. **El patrón "raro" del EV se sigue sosteniendo, casi sin cambios, incluso después de
   que el EV dejó de decidir qué se muestra:** EV positivo (37.04%) sigue rindiendo mucho
   peor que EV negativo/cero (69.57%) — una brecha de 32.5 puntos, más grande incluso que
   la brecha de ~18 puntos que ya se había visto en el análisis del 24/08. Esto es
   justamente lo que predecía la validación (`tennis_validacion_filtro_ev.md`): el EV alto
   sigue señalando partidos donde el modelo discrepa fuerte del mercado, y esos partidos
   siguen rindiendo mal — el cambio no tenía por qué arreglar esto (el EV se sigue
   calculando y guardando, solo dejó de filtrar), y en efecto no lo arregló. Es un dato de
   seguimiento, no una sorpresa.

### Tabla de referencia — mismas 4 estrategias, sobre "antes" (n=133 resueltas, actualizado)

| Estrategia | n | Aciertos | Accuracy |
|---|---|---|---|
| Todos los picks | 133 | 76 | 57.14% |
| Prob ≥ 55% | 89 | 57 | 64.04% |
| Prob ≥ 60% | 45 | 31 | 68.89% |
| EV positivo | 60 | 30 | 50.00% |
| EV negativo o cero | 73 | 46 | 63.01% |

Comparando ambas tablas: en "antes", subir a prob≥60% ganaba **+11.75 puntos** sobre "todos
los picks" (57.14%→68.89%); en "después", el mismo salto gana solo **+4.25 puntos**
(52.00%→56.25%). La curva sigue apuntando en la misma dirección, pero mucho más chata — con
n=16 en el escalón alto de "después" es imposible saber todavía si es una curva realmente
más plana o si es solo que la muestra es demasiado chica para reproducir la pendiente
limpia que sí se ve con n=45+.

---

## Paso 5 — Verificación de datos (período "después")

- **Duplicados exactos — SÍ se encontraron, corregidos en este análisis:** 8 grupos de
  filas con `local`, `visitante`, `pick_descripcion`, `cuota`, `prob_predicha` y
  `ev_predicho` idénticos (7 pares + 1 trío = 9 filas de más), **todas dentro del 25/08/2026**,
  registradas en tres tandas ese mismo día (17:49, 18:57 y 19:09 UTC). No aparece ningún
  duplicado de este tipo en ningún otro día, antes o después — es un artefacto puntual del
  día del deploy (consistente con que se haya vuelto a correr el registro de picks más de
  una vez esa jornada mientras se verificaba el cambio), no un problema recurrente del
  pipeline. IDs removidos de todos los cálculos de este documento: 167, 179, 181, 183, 185,
  186, 187, 188, 189 (se conservó la primera copia de cada grupo, por `created_at`). Como
  las copias tienen resultado idéntico entre sí, esto no sesgó la accuracy de forma
  importante, pero sí inflaba artificialmente el tamaño de muestra (73→64 filas totales,
  59→50 resueltas) — importante corregirlo antes de sacar conclusiones sobre un período que
  ya es chico de por sí.
- **Coherencia `local`/`visitante` vs. `pick_descripcion`:** 0 incoherencias — en las 64
  filas (dedup), el jugador nombrado en el patrón `"<jugador> gana"` siempre es exactamente
  `local` o `visitante`.
- **Campos vacíos donde no deberían estarlo:** 0 — `local`, `visitante`,
  `pick_descripcion`, `cuota`, `prob_predicha` y `confianza_badge` están completos en las
  64 filas.
- **Tipo de pick:** las 64 filas son picks "X gana" (match winner); no hay picks de "Total
  Games" en este período (a diferencia del período anterior, que tenía 2).
- **Rango de cuota (1.20–6.00, el que usa producción):** las 64 filas caen dentro del
  rango — 0 fuera de rango.
- **`stake = 0` (10 filas, no es un error):** las 10 filas con `stake=0` son todas badge
  `amarillo`/`verde` con cuota muy baja (1.22–1.48) — consistente con que el módulo de
  staking decidió no apostar por cuota/edge insuficiente pero igual quedó logueado el pick
  para tracking. No afecta el cálculo de accuracy (que usa `resultado`, no `stake`), se
  menciona solo para que no se confunda con una fila mal cargada.

**Conclusión del Paso 5:** el único problema real encontrado fue la duplicación puntual del
25/08, ya corregida en todos los números de este documento. El resto de los chequeos de
consistencia salió limpio.

---

## Paso 6 — Conclusión honesta

- **Tamaño de muestra "después":** 50 picks resueltos (tras deduplicar). Está en el borde
  superior del rango que se pidió tratar con cautela (<30-40) — no es una muestra minúscula,
  pero tampoco es grande.
- **Accuracy global:** 57.14% (antes) vs. 52.00% (después) — una caída de 5.1 puntos que
  **no es estadísticamente distinguible de ruido** (p≈0.53, CIs muy superpuestos). No hay
  evidencia de que el cambio haya empeorado el resultado real.
- **Tampoco hay evidencia de que lo haya mejorado.** La única promesa concreta del cambio
  (dejar de premiar el EV alto y premiar la probabilidad alta) sigue viéndose en la
  dirección correcta pero mucho más débil que en el histórico: el escalón prob≥60% pasó de
  +11.75pp de mejora (antes) a +4.25pp (después, n=16) — compatible con "la señal sigue
  siendo real pero se necesita más muestra para verla con la misma claridad", pero también
  compatible con "es ruido y con más datos se aplana del todo". No se puede distinguir
  todavía.
- **La señal más alentadora es puntual:** el badge `amarillo` (n=13) cayó exactamente en el
  rango que predijo el backtest (60-67% esperado, 61.54% observado). El badge `verde`
  (n=3) no aporta nada todavía por tamaño de muestra.
- **La señal que más se sostiene es la que ya se conocía:** el EV sigue comportándose al
  revés de lo intuitivo (EV positivo 37.04% vs. EV negativo/cero 69.57%, brecha aún más
  grande que antes), reforzando — aunque no era necesario para decidir nada nuevo — que
  sacarlo como filtro de entrada fue la decisión correcta.

**Resumen en una frase: todavía es pronto para confirmar el efecto del cambio; la
dirección cruda hasta ahora es levemente peor, pero la diferencia cae completamente dentro
del ruido esperable con n=50, y el único corte con muestra algo razonable (`amarillo`)
está en línea con lo que se había validado.** Recomendación: volver a correr este mismo
corte cuando el grupo "después" tenga al menos 100-120 resueltas (algo así como duplicar la
muestra actual) antes de sacar una conclusión firme — a este ritmo de registro (~50 picks
en una semana), debería alcanzar para entonces.
