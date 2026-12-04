# ¿Puede un modelo chico rescatar las "memorias oscuras" de uno grande?

**Reporte del Experimento 5 · Hitos 1 a 6 · 30 de noviembre de 2026**
· [English version](REPORT.en.md)

Este experimento parte de [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Hazy Research, Stanford) y prueba una aplicación que el artículo no explora: usar un modelo **chico** como
parche barato para que uno **grande** recupere hechos que tiene guardados pero no logra decir.

## Resumen

- **La transferencia del artículo se reproduce.** En cinco parejas de modelos, la llave rotada de otro
  modelo hace que el receptor conteste la respuesta de otro sujeto en 25–51% de los casos (el artículo:
  34–46%), con controles por debajo de 1%.
- **El rescate con un donante chico no supera a los controles.** Con donantes de 1.5B y 2B, la llave del
  donante recupera 1.8–1.9% de los fallos del receptor, lo mismo que sacudir la llave con ruido
  (1.4–1.7%).
- **Con donantes más grandes aparece un efecto real pero pequeño.** Con un donante de 3B la ventaja sobre
  el ruido es de +0.5 puntos (IC 95% [+0.1, +1.0]) y con uno de 7B, de +0.7 [+0.2, +1.2].
- **El rescate ocurre casi solo donde el donante sabe el hecho.** Ahí la llave recupera 17–27% de los
  fallos. Donde el donante no sabe, no se distingue del ruido en ninguna pareja.
- **Preguntarle de otra forma al mismo receptor rescata mucho más.** Una paráfrasis recupera 6–13% de los
  fallos y tres ejemplos en contexto (3-shot), 9–14%, sin un segundo modelo.
- **Con un receptor de 14B el cuadro no cambia** (sección 8). Con un donante de 8B de otra familia la
  ventaja sobre el ruido es de +0.8 puntos [+0.3, +1.4], la mayor observada; con uno de 7B de la misma
  familia no hay ventaja (−0.4 [−0.8, +0.0]).
- **Conclusión.** La idea de un donante chico como parche barato no se sostiene en estas condiciones: el
  modelo chico sabe muy pocos de los hechos que el grande falla (3–6% de los fallos), y aun en esos la
  llave funciona una de cada cinco veces.

## 1. Pregunta e hipótesis

El artículo muestra que el recuerdo de un hecho depende del estado oculto en el último token del sujeto
(la "llave"), y que una rotación más una escala global bastan para traducir esa llave entre modelos. Con
ella recupera el 18% de las "memorias oscuras" de un receptor, usando donantes de tamaño comparable.

La pregunta aquí: **¿funciona con un donante bastante más chico que el receptor?** Si sí, sería un parche
barato en el momento de responder. Las hipótesis se fijaron antes de correr:

| | Hipótesis |
|---|---|
| H1 | Un donante chico rescata una fracción de los fallos del receptor claramente por encima de todos los controles, incluido el de ruido |
| H2 | Interviniendo solo cuando un detector indica duda, la ganancia neta es positiva y significativa con un costo extra menor a 10% |
| H3 | El rescate ocurre aun cuando el donante no sabe el hecho |

## 2. Método

**Datos.** 12,208 hechos de 16 relaciones y 10,068 sujetos, tomados de PopQA. Los splits son por sujeto:
6,142 hechos para ajustar el mapa (`fit`), 1,242 para elegir capas (`val`) y 4,824 para medir (`test`).

**Prompts y calificación.** Una plantilla declarativa por relación (`"The capital of {subject} is"`).
Decodificación greedy de 8 tokens; la respuesta cuenta si la generación normalizada empieza con la
respuesta o con un alias, en frontera de palabra.

**Llave y mapa.** La llave es el flujo residual en el último token del sujeto. El mapa es
`ẑ_B = μ_B + s·R·(z_A − μ_A)`, con `R` de Procrustes ortogonal y `s` una escala global, ajustado con hasta
4,000 hechos de `fit`. Las capas `(ℓ_A, ℓ_B)` se eligen entre el 10 y el 50% de la profundidad, cada dos
capas, maximizando la transferencia en `val`.

**Dos protocolos.**

- *Transferencia* (réplica del artículo): al receptor se le da el prompt del sujeto X con la llave mapeada
  del donante para otro sujeto Y de la misma relación. Es éxito si contesta la respuesta de Y.
- *Rescate* (lo nuevo): en una pregunta que el receptor falla, se le pone la llave mapeada del donante
  para el **mismo** sujeto. Es éxito si ahora acierta. Se usa un detector oráculo, que interviene
  exactamente en los fallos reales: es el techo de cualquier detector.

**Controles**, cada uno con 5 semillas: una rotación aleatoria con la misma escala, una rotación ajustada
con las correspondencias barajadas y ruido isotrópico de la misma norma que el cambio que produce la llave
del donante. El de ruido es el decisivo: descarta que baste con sacudir la llave. Se añadió un cuarto, sin
parche, que repite la corrida base en los mismos lotes para medir el ruido numérico.

**Parejas.** Todos son modelos base.

| Pareja | Donante | Receptor | Tipo |
|---|---|---|---|
| P1 | Qwen2.5-1.5B | Qwen2.5-7B | Misma familia; la usa el artículo |
| P3 | Qwen2.5-1.5B | Llama-3.1-8B | Cruzada |
| P4 | Granite-3.1-2B | Gemma-2-9B | Cruzada |
| P2 | Llama-3.2-3B | Llama-3.1-8B | Misma familia |
| Ref | Mistral-7B-v0.3 | Llama-3.1-8B | Mismo tamaño; referencia |

**Estadística.** Intervalos de confianza de 95% por bootstrap remuestreando sujetos (1,000 réplicas). Las
comparaciones entre la llave del donante y un control son pareadas por pregunta.

**Decisiones que se apartan del plan original.** Las tres primeras se tomaron con la pareja de juguete
(Qwen 0.5B → 1.5B), antes de correr las parejas de este reporte; la cuarta, después del rescate:

1. El mapa se ajusta con todos los hechos de `fit`, no solo con los que ambos modelos saben. Con modelos
   chicos quedaban 340–1,031 hechos, menos que el ancho de los modelos, y la transferencia era peor (en P1,
   30.0% contra 36.7%).
2. En la transferencia, el sujeto Y nunca tiene una respuesta por defecto de su relación (la más frecuente
   del dataset, o una que el receptor da en ≥ 5% de las preguntas). Sin esto, los controles acertaban
   3–7% por tasa base.
3. En el barrido de capas cada hecho de `val` se usa con 3 sujetos Y.
4. No se corrieron los detectores (H2): el oráculo ya da su techo.

## 3. Resultados

### 3.1 La transferencia se reproduce

| Pareja | Capas (ℓ_A, ℓ_B) | Swaps | Llave rotada | Self-swap | Rot. aleatoria | Rot. barajada | Retención |
|---|---|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | (11, 9) | 360 | 36.7% [32.2, 41.8] | 60.3% | 0.1% | 0.2% | 61% |
| P3 · Qwen 1.5B → Llama 8B | (9, 8) | 391 | 41.2% [36.7, 46.0] | 62.9% | 0.5% | 0.8% | 65% |
| P4 · Granite 2B → Gemma 9B | (10, 7) | 402 | 24.6% [20.6, 29.0] | 62.2% | 0.1% | 0.3% | 40% |
| P2 · Llama 3B → Llama 8B | (9, 8) | 658 | 51.2% [47.5, 55.1] | 57.4% | 0.6% | 0.3% | 89% |
| Ref · Mistral 7B → Llama 8B | (8, 6) | 728 | 38.0% [34.6, 41.8] | 56.7% | 0.5% | 0.4% | 67% |

![Transferencia por pareja](results/report/fig_transfer_by_pair.png)

El artículo reporta una mediana de 41% (rango 34–46%), 55% con la llave propia del receptor y controles
≤ 2.2%. Cuatro de las cinco parejas caen en ese rango o por encima; P4 queda por debajo. Para P1 el
artículo da 43% de transferencia y 65% de self-swap; aquí, 36.7% y 60.3%. P2 y P5 también están en el
artículo: para P2 da 45% y 53% (aquí, 51.2% y 57.4%) y para P5, 45% y 65% (aquí, 39.4% y 67.2%; sección 8).

En P1 la relación de deporte aporta 55 swaps con 0% de transferencia y 1.8% de self-swap: los sujetos son
equipos cuyo nombre ya dice el deporte ("Birmingham City F.C."), y el modelo lo lee del nombre. Sin esa
relación P1 da 43.3% [37.6, 49.2]; es un análisis hecho después de ver los datos.

### 3.2 El rescate: pequeño, y solo con los donantes más grandes

| Pareja | Fallos | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Sin parche | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | 4,183 | 1.8% (77) | 2.0% | 1.9% | 1.7% | 0.14% | +0.1 [−0.3, +0.5] |
| P3 · Qwen 1.5B → Llama 8B | 3,716 | 1.9% (72) | 1.4% | 1.4% | 1.7% | 0.11% | +0.2 [−0.2, +0.6] |
| P4 · Granite 2B → Gemma 9B | 3,931 | 1.8% (69) | 1.0% | 0.9% | 1.4% | 0.00% | +0.3 [−0.1, +0.7] |
| P2 · Llama 3B → Llama 8B | 3,716 | 2.1% (78) | 1.4% | 1.5% | 1.6% | 0.11% | **+0.5** [+0.1, +1.0] |
| Ref · Mistral 7B → Llama 8B | 3,716 | 2.7% (102) | 1.4% | 1.6% | 2.0% | 0.11% | **+0.7** [+0.2, +1.2] |

![Ventaja de la llave del donante sobre el control de ruido](results/report/fig_advantage_over_noise.png)

- **H1 no se sostiene para donantes chicos.** Con donantes de 1.5B y 2B la llave del donante no supera al
  control de ruido. Lo supera con el de 3B y con el de 7B, por 0.5 y 0.7 puntos: unas 20 a 27 preguntas
  de 3,716.
- **La ventaja crece con el tamaño del donante**, de +0.1 a +0.7 puntos.
- **Sacudir la llave ya rescata 1.4–2.0%.** No es ruido numérico: repetir la corrida sin parche recupera
  entre 0 y 6 fallos por modelo (≤ 0.14%).
- **Intervenir siempre daña.** Poner la llave del donante en todas las preguntas hace fallar entre 25% y
  49% de las que el receptor acertaba.

### 3.3 El rescate ocurre donde el donante sabe el hecho

| Pareja | El donante | Fallos | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|
| P1 | sabe | 184 | 19.0% | 19.6% | 20.3% | 15.1% | +3.9 [−1.7, +9.4] |
| P1 | no sabe | 3,999 | 1.1% | 1.2% | 1.1% | 1.1% | −0.1 [−0.4, +0.2] |
| P3 | sabe | 150 | 27.3% | 17.7% | 16.8% | 10.5% | +16.8 [+10.5, +23.5] |
| P3 | no sabe | 3,566 | 0.9% | 0.7% | 0.8% | 1.4% | −0.5 [−0.8, −0.2] |
| P4 | sabe | 150 | 17.3% | 3.6% | 3.6% | 12.9% | +4.4 [−1.5, +10.9] |
| P4 | no sabe | 3,781 | 1.1% | 0.9% | 0.8% | 1.0% | +0.1 [−0.2, +0.4] |
| P2 | sabe | 111 | 23.4% | 7.9% | 8.8% | 16.0% | +7.4 [−0.2, +15.9] |
| P2 | no sabe | 3,605 | 1.4% | 1.2% | 1.3% | 1.1% | +0.3 [−0.0, +0.7] |
| Ref | sabe | 231 | 21.2% | 7.7% | 7.9% | 11.1% | +10.1 [+5.0, +15.2] |
| Ref | no sabe | 3,485 | 1.5% | 1.0% | 1.2% | 1.4% | +0.1 [−0.3, +0.5] |

- **H3 no se sostiene.** Donde el donante no sabe el hecho, su llave rescata lo mismo que el ruido en las
  cinco parejas. Lo que se transfiere es el conocimiento del donante, no solo una llave bien formada.
- **Donde el donante sabe, la llave recupera 17–27% de los fallos.** Es una tasa parecida en todas las
  parejas; no mejora con el tamaño del donante.
- **Lo que limita el rescate total es el tamaño de ese subconjunto:** el donante sabe entre 111 y 231 de
  los ~3,700–4,200 hechos que el receptor falla (3–6%).

**Los controles también rescatan mucho en ese subconjunto.** Los hechos que un modelo chico sabe suelen
tener la respuesta por defecto de su relación ("United States of America" para país); una llave rota hace
que el receptor conteste esa respuesta y acierte por tasa base. Quitando las preguntas con respuesta por
defecto (análisis posterior), las rotaciones de control bajan a 1–8% en tres parejas (P4, P2 y Ref); en
P1 y P3 siguen en 13–17%:

| Pareja | Fallos (donante sabe, respuesta no por defecto) | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|
| P1 | 87 | 12.6% | 16.6% | 15.6% | 11.7% | +0.9 [−6.9, +8.8] |
| P3 | 48 | 35.4% | 16.7% | 13.3% | 15.0% | +20.4 [+7.1, +34.6] |
| P4 | 105 | 16.2% | 1.3% | 1.1% | 10.1% | +6.1 [−1.4, +13.8] |
| P2 | 76 | 25.0% | 6.6% | 7.9% | 15.8% | +9.2 [+0.2, +19.3] |
| Ref | 167 | 23.4% | 4.3% | 4.3% | 11.0% | +12.3 [+5.6, +19.1] |

El control de ruido sigue recuperando 10–16%: son hechos que el receptor casi sabe, y perturbar la llave
basta para destrabar parte de ellos.

### 3.4 Memorias oscuras

Siguiendo al artículo, un fallo del receptor es una memoria oscura si pasa al menos una de tres pruebas:
acierta con 3 ejemplos en contexto, acierta con una paráfrasis, o pone la respuesta correcta en primer
lugar entre hasta 50 candidatas de la misma relación.

| Receptor | Exactitud | Fallos | 3-shot | Paráfrasis | 1.º entre ≤ 50 | Memorias oscuras |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 13.3% | 4,183 | 8.6% | 9.1% | 21.2% | 25.8% (1,081) |
| Llama-3.1-8B | 23.0% | 3,716 | 13.8% | 6.1% | 28.5% | 34.3% (1,275) |
| Gemma-2-9B | 18.5% | 3,931 | 13.8% | 13.0% | 25.1% | 32.4% (1,272) |

Entre un cuarto y un tercio de los fallos son memorias oscuras. El artículo reporta 56%, pero sobre otro
conjunto: fallos donde el donante acierta.

| Pareja | Memorias oscuras | Llave del donante | Ruido | Donante − ruido (puntos) | Oscuras donde el donante sabe | Llave del donante | Ruido | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|---|
| P1 | 1,081 | 5.8% | 5.2% | +0.6 [−0.6, +1.9] | 145 | 22.1% | 16.8% | +5.2 [−1.8, +11.7] |
| P3 | 1,275 | 4.5% | 4.4% | +0.1 [−1.0, +1.2] | 105 | 29.5% | 12.4% | +17.1 [+8.7, +25.1] |
| P4 | 1,272 | 4.6% | 3.9% | +0.8 [−0.4, +1.9] | 135 | 18.5% | 13.8% | +4.7 [−1.7, +11.2] |
| P2 | 1,275 | 5.1% | 3.9% | +1.2 [+0.1, +2.3] | 95 | 22.1% | 16.0% | +6.1 [−1.7, +14.9] |
| Ref | 1,275 | 6.9% | 5.2% | +1.7 [+0.4, +3.1] | 180 | 23.9% | 12.8% | +11.1 [+5.0, +17.3] |

- **En el conjunto comparable al del artículo** (memorias oscuras donde el donante sabe), la llave del
  donante recupera 18–30%. El artículo reporta 18%, así que la magnitud coincide.
- **La diferencia está en los controles.** El artículo reporta que ninguno pasa de 1.1%; aquí el de ruido
  recupera 12–17% de esas mismas memorias, y las rotaciones entre 3% y 21%. El artículo no publica código
  ni detalles de sus controles, así que no puedo decir a qué se debe.
- **Las memorias oscuras son frágiles en general:** casi todo lo que rescata cualquier condición, incluido
  el ruido, cae en ellas. De los rescates de la llave del donante, entre 79% y 86% son memorias oscuras.

### 3.5 Los competidores sin donante rescatan mucho más

![Rescate de cada método](results/report/fig_rescue_vs_competitors.png)

| Pareja | Fallos | Llave del donante | Paráfrasis | 3-shot | Rescates de la llave | …que también logra paráfrasis o 3-shot |
|---|---|---|---|---|---|---|
| P1 | 4,183 | 1.8% | 9.1% | 8.6% | 77 | 53 |
| P3 | 3,716 | 1.9% | 6.1% | 13.8% | 72 | 42 |
| P4 | 3,931 | 1.8% | 13.0% | 13.8% | 69 | 52 |
| P2 | 3,716 | 2.1% | 6.1% | 13.8% | 78 | 44 |
| Ref | 3,716 | 2.7% | 6.1% | 13.8% | 102 | 62 |

- **Volver a preguntar al mismo receptor recupera muchos más fallos:** el mejor de los dos competidores
  rescata entre 5 y 8 veces lo que la llave del donante, sin un segundo modelo en memoria.
- **Más de la mitad de lo que rescata la llave también lo rescatan los competidores** (56–75%). Lo que
  aporta en exclusiva son entre 17 y 40 preguntas por pareja, menos de 1.1% de los fallos.
- **Los competidores tampoco se pueden usar siempre:** aplicados a todas las preguntas dañan entre 15% y
  48% de los aciertos. Necesitan un detector igual que la llave.

### 3.6 Costo

El costo extra se calcula con el modelo analítico del plan (cómputo proporcional a tokens del prompt ×
parámetros × fracción de capas recorridas), con el detector oráculo.

| Pareja | Preguntas intervenidas | Costo extra, llave del donante | Δ exactitud, llave del donante | Δ exactitud, paráfrasis | Δ exactitud, 3-shot |
|---|---|---|---|---|---|
| P1 | 86.7% | 23.9% | +1.6 | +7.9 | +7.4 |
| P3 | 77.0% | 22.2% | +1.5 | +4.7 | +10.7 |
| P4 | 81.5% | 27.6% | +1.4 | +10.6 | +11.2 |
| P2 | 77.0% | 25.5% | +1.6 | +4.7 | +10.7 |
| Ref | 77.0% | 33.0% | +2.1 | +4.7 | +10.7 |

- **El techo de H2 queda fuera del criterio.** Con el detector perfecto la exactitud sube 1.4–2.1 puntos
  con 22–33% de costo extra; el criterio pedía menos de 10%. El costo es alto porque el receptor falla
  cerca de 80% de las preguntas.
- **La llave del donante es más barata por intervención que los competidores.** Cuesta entre 0.28 y 0.43
  de una pasada del receptor; la paráfrasis usa un prompt 1.6 veces más largo y el 3-shot, 5.0 veces.
  Pero esa ventaja de costo no compensa: casi todo lo que la llave rescata lo rescata también el ruido.

## 4. Evaluación contra el criterio de éxito

El criterio se fijó antes de correr.

| Nivel | Criterio | Resultado |
|---|---|---|
| Mínimo | El rescate queda claramente arriba de todos los controles, incluido el de ruido | **Solo en P2 y Ref** (donantes de 3B y 7B), por 0.5–0.7 puntos. No con donantes de 1.5B y 2B |
| Bueno | Ganancia neta positiva y significativa con costo extra < 10% | **No se cumple.** Ni con el detector perfecto: +1.4 a +2.1 puntos con 22–33% de costo |
| Muy bueno | Le gana a paráfrasis o 3-shot, o rescata cuando el donante no sabe | **No se cumple.** El mejor competidor recupera 5–8 veces más, y sin conocimiento del donante no hay rescate |

## 5. Qué explica el resultado

Dos números casi constantes entre parejas dan cuenta de todo:

1. **Cuando el donante sabe el hecho, su llave lo rescata cerca de una de cada cinco veces** (17–27%).
2. **El donante sabe pocos de los hechos que el receptor falla** (3–6%), porque un modelo más chico sabe,
   sobre todo, un subconjunto de lo que sabe el grande.

El rescate atribuible al donante es aproximadamente el producto: cerca de 1% de los fallos, del mismo
orden que lo que rescata perturbar la llave al azar. Un donante más grande sube el segundo número, y por eso la ventaja crece con
el tamaño; pero entonces deja de ser un parche barato.

## 6. Límites

- **Exactitud base baja.** Los receptores aciertan 13–23% de los hechos: PopQA tiene muchas entidades poco
  populares y relaciones con respuestas de nombre propio (director, guionista) que estos modelos casi no
  saben. Hay muchos fallos, pero pocos donde el donante sí sabe.
- **Una sola plantilla por relación, una sola posición y una sola capa.** La llave se lee y se escribe en
  el último token del sujeto, en una capa por modelo.
- **Las capas se eligieron por transferencia**, no por tasa de rescate. Reelegirlas podría mejorar el
  rescate; no se probó.
- **Media precisión.** En bfloat16, reponer la llave propia del receptor no reproduce la corrida base al
  100% (87–96% de generaciones idénticas), porque las llaves se leyeron en otros lotes. El control sin
  parche muestra que el efecto sobre el acierto es despreciable (≤ 0.14% de los fallos).
- **P1 se comporta distinto:** no muestra efecto ni donde el donante sabe el hecho. No tengo explicación.
- **Tres análisis son posteriores a ver los datos** y están marcados como tales: la exclusión de la
  relación de deporte en P1, el desglose por respuesta por defecto y el cruce con los competidores.
- **No se corrieron los detectores (H2)**, solo su techo.
- **Diferencias con el artículo que no puedo cerrar.** No publica código, plantillas, calificación ni las
  parejas del experimento de memorias oscuras. Aquí Mistral es la v0.3 y Gemma-2 se corre con atención
  `eager`.

## 7. Qué sigue

- **Reelegir las capas por tasa de rescate** en `val`.
- **Intervenir solo donde el donante está seguro.** El efecto vive donde el donante sabe el hecho; un
  detector del lado del donante atacaría el factor que más limita.

## 8. Expansión: receptor de 14B

Después del cierre se corrieron dos parejas con Qwen2.5-14B como receptor y un donante de cerca de la
mitad de su tamaño, con el mismo protocolo (solo el mapa de 4,000 hechos) más el control sin parche.

| Pareja | Transferencia | Self-swap | Fallos | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Sin parche | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|---|---|
| P5 · Qwen 7B → Qwen 14B | 39.4% [35.0, 43.9] | 67.2% | 4,053 | 1.7% (67) | 1.4% | 1.3% | 2.0% | 0.35% | −0.4 [−0.8, +0.0] |
| P6 · Llama 8B → Qwen 14B | 33.4% [29.8, 37.3] | 61.9% | 4,053 | 3.0% (120) | 1.4% | 1.4% | 2.1% | 0.35% | **+0.8** [+0.3, +1.4] |

![Ventaja sobre el ruido en las siete parejas](results/report/fig_advantage_over_noise_with_14b.png)

| Pareja | El donante | Fallos | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|
| P5 | sabe | 205 | 15.6% | 7.7% | 9.1% | 13.4% | +2.2 [−2.6, +6.8] |
| P5 | no sabe | 3,848 | 0.9% | 1.0% | 0.9% | 1.4% | −0.5 [−0.8, −0.2] |
| P6 | sabe | 498 | 14.3% | 5.1% | 4.9% | 9.2% | +5.1 [+1.9, +8.6] |
| P6 | no sabe | 3,555 | 1.4% | 0.9% | 0.9% | 1.1% | +0.2 [−0.1, +0.6] |

- **La transferencia también se reproduce con el receptor de 14B:** 33–39%, con controles ≤ 0.4%.
- **P6 da la mayor ventaja observada, +0.8 puntos, y sigue siendo pequeña:** 120 rescates contra 86 del
  ruido, de 4,053 fallos.
- **P6 mejora porque su donante sabe más de lo que el receptor falla:** 498 de los fallos (12.3%), contra
  3–6% en las demás parejas. Llama-3.1-8B tiene cerca de la mitad de parámetros que Qwen2.5-14B, pero
  acierta más hechos de este conjunto (22.8% contra 16.0% en `test`).
- **P5 no muestra ventaja**, ni siquiera donde el donante sabe el hecho. Es lo mismo que pasó en P1, la
  otra pareja de Qwen a Qwen. No es un efecto general de "misma familia": P2, de Llama a Llama, sí muestra
  ventaja. No tengo explicación.
- **H3 sigue sin sostenerse:** donde el donante no sabe, su llave no supera al ruido.
- **Donde el donante sabe, la llave recupera 14–16%,** menos que el 17–27% de las cinco primeras parejas.
- **Los competidores siguen muy por delante:** en este receptor la paráfrasis recupera 10.8% de los fallos
  y el 3-shot 12.6%. El 31.4% de sus fallos (1,271) son memorias oscuras.
- **Costo con el detector perfecto:** +1.4 puntos de exactitud con 32.4% de costo extra en P5, y +2.5 con
  26.8% en P6.

Juntando las siete parejas, la ventaja no se ordena solo por el tamaño del donante ni solo por cuántos
fallos conoce:

| Pareja | Exactitud del donante | Exactitud del receptor | Fallos que el donante sabe | Rescate ahí: llave del donante / ruido | Donante − ruido, todos los fallos (puntos) |
|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | 11.3% | 13.3% | 184 (4.4%) | 19.0% / 15.1% | +0.1 [−0.3, +0.5] |
| P3 · Qwen 1.5B → Llama 8B | 11.3% | 23.0% | 150 (4.0%) | 27.3% / 10.5% | +0.2 [−0.2, +0.6] |
| P4 · Granite 2B → Gemma 9B | 11.8% | 18.5% | 150 (3.8%) | 17.3% / 12.9% | +0.3 [−0.1, +0.7] |
| P2 · Llama 3B → Llama 8B | 16.0% | 23.0% | 111 (3.0%) | 23.4% / 16.0% | +0.5 [+0.1, +1.0] |
| Ref · Mistral 7B → Llama 8B | 19.9% | 23.0% | 231 (6.2%) | 21.2% / 11.1% | +0.7 [+0.2, +1.2] |
| P5 · Qwen 7B → Qwen 14B | 13.4% | 16.0% | 205 (5.1%) | 15.6% / 13.4% | −0.4 [−0.8, +0.0] |
| P6 · Llama 8B → Qwen 14B | 22.8% | 16.0% | 498 (12.3%) | 14.3% / 9.2% | +0.8 [+0.3, +1.4] |

La conclusión del reporte no cambia: aun en el mejor caso, la llave del donante añade menos de un punto
sobre el ruido, y los competidores sin donante recuperan varias veces más.

Un límite propio de esta corrida: en P5 la capa elegida para el donante (13 de 28) es la última de la
rejilla, así que el óptimo podría estar más arriba.

## 9. Reproducibilidad

Código, datos y resultados por pregunta están en este repositorio.

| Hito | Qué | Hardware | Cómputo | Commit | Resultados |
|---|---|---|---|---|---|
| H1 | Pipeline de juguete (Qwen 0.5B → 1.5B) | Tesla T4, float16 | 11 min | `de76bd9` | `results/h1/` |
| H2 | Transferencia en P1 | RTX 5090, bfloat16 | 9 min | `5bd972f` | `results/h2/` |
| H3 | Rescate en cinco parejas | RTX 5090, bfloat16 | 199 min | `554b2f6` (P4: `fc01114`) | `results/h3/` |
| H5 | Control sin parche, competidores, memorias oscuras | RTX 5090, bfloat16 | 22 min | `6c800e3` | `results/h5/` |
| H6 | Receptor de 14B: sondas y parejas P5 y P6 | L40S, bfloat16 | 72 min | `6b3e1b7` | `results/h6/` |

- **Versiones:** torch 2.11.0+cu128, transformers 5.24.1. Las revisiones de los modelos están fijadas en
  `configs/pairs.yaml`.
- **Tablas y figuras de este reporte:** `PYTHONPATH=src python analysis/report_tables.py` las regenera en
  `results/report/` a partir de los archivos de `results/`, sin GPU.
- **Corridas:** los comandos de cada hito están en el [`README.md`](README.md).
