# HANDOFF CAPAS — ¿Un giro por pareja de modelos sirve en todas las capas?

Sigue la estructura de [`PLANTILLA_PROYECTO.md`](PLANTILLA_PROYECTO.md). Los bloques 1 a 7 se escribieron
antes de correr; el 8 se llena mientras se corre. Los umbrales de los bloques 3 y 4 son una **propuesta**:
hay que confirmarlos antes de gastar GPU (Hito 2 en adelante).

## 1. Punto de partida

- **Qué muestra el trabajo base.** *Plato's Key* pasa la llave de un modelo a otro con una rotación y una
  escala, ajustadas en un par de capas `(ℓ_A, ℓ_B)` que se elige por pareja en validación. Reporta una
  mediana de 41% de transferencia y que el pico está entre 22% y 38% de la profundidad del receptor.
- **Qué muestra nuestro Experimento 5.** En siete parejas el mapa se reajustó en cada celda de la rejilla
  de capas (30 a 81 celdas por pareja). La capa donde se escribe tiene un pico claro (Llama 8B: 6–8 en sus
  tres parejas); la capa donde se lee es una meseta desde ~30% de la profundidad.
- **Qué no publica ninguno de los dos.** Si el giro ajustado en una celda sirve en las demás. El artículo
  elige un par de capas y no reporta otros; nosotros siempre reajustamos.
- **Por qué importa.** La idea de "un adaptador por modelo" (Figura 6 del artículo, *Multi-Way*) supone
  que cada modelo tiene un sistema de coordenadas. Si el giro cambia con la capa, el adaptador es por
  modelo **y** capa, y un estándar común se complica.

## 2. Pregunta principal

¿El giro ajustado en un par de capas de una pareja de modelos sirve en los demás pares de capas, sin
reajustarlo?

## 3. Hipótesis

Cada una compara el **giro congelado** (el de la celda de referencia) contra el **mapa reajustado** en la
misma celda, con los mismos swaps de test.

| | Hipótesis | Se compara contra |
|---|---|---|
| K1 | Local: en las celdas vecinas a la de referencia (un paso de rejilla, 2 capas, en un eje) el giro congelado conserva ≥ 90% de la transferencia | Mapa reajustado en esas celdas |
| K2 | Global: en todas las celdas útiles conserva ≥ 80% | Mapa reajustado en esas celdas |
| K3 | No trivial: en cada celda útil el giro congelado supera a una rotación aleatoria (IC 95% de la diferencia por encima de cero) | Rotación aleatoria con las medias y la escala de la celda |

## 4. Criterio de éxito, fijado antes de correr

| Nivel | Criterio |
|---|---|
| Mínimo | K3 en las tres parejas y K1 en al menos dos |
| Bueno | K2 en al menos dos de las tres parejas |
| Muy bueno | Retención ≥ 90% en todas las celdas útiles de las tres parejas, incluida la cruzada |

Si K1 falla, la respuesta es "no": el giro es propio de cada par de capas y hace falta un adaptador por
modelo y capa.

## 5. Fuera de alcance

Rescate, espacio común entre varios modelos, compresión, otras posiciones de token, modelos instruct o
chat, capas fuera de la rejilla (10–50% de la profundidad) y cualquier otro criterio para elegir capas.

## 6. Montaje y medición

**Lo que no cambia** respecto al Experimento 5: datos (12,208 hechos, splits por sujeto), plantillas,
calificación, llave en el último token del sujeto, mapa ajustado con 4,000 hechos de `fit`, swaps sin
respuestas por defecto, rejilla de capas (10–50%, cada dos capas) y revisiones de los modelos.

**Parejas propuestas** (cuatro modelos; por confirmar):

| Pareja | Origen → destino | Por qué |
|---|---|---|
| P0 | Qwen 0.5B → Qwen 1.5B | Juguete, gratis en CPU |
| P2 | Llama 3B → Llama 8B | Misma familia; la de mayor retención; está en el artículo |
| P3 | Qwen 1.5B → Llama 8B | Cruzada; comparte destino con P2 |
| P1 | Qwen 1.5B → Qwen 7B | Misma familia; comparte origen con P3; está en el artículo |

**Celda de referencia.** La de mayor transferencia en validación, como en el Experimento 5.

**Condiciones en cada celda `(ℓ_A, ℓ_B)`:**

| Condición | Giro | Medias y escala | Dónde se mide |
|---|---|---|---|
| Mapa reajustado | El de la celda | Las de la celda | val y test |
| Giro congelado | El de la referencia | Las de la celda | val y test |
| Mapa de referencia completo | El de la referencia | Las de la referencia | val |
| Rotación aleatoria (control) | Al azar | Las de la celda | test |

Las medias y la escala son estadísticas de cada capa que no requieren saber qué hecho es cuál; por eso
recalcularlas no cuenta como reajustar.

**Métrica principal.** Retención = aciertos con el giro congelado / aciertos con el mapa reajustado, en la
misma celda y con los mismos swaps. Un swap acierta si el destino contesta la respuesta de Y.

**Celdas útiles.** Las que en validación transfieren al menos 50% de lo que transfiere la mejor. Se eligen
en `val` y se miden en `test`. Donde el mapa reajustado casi no transfiere, la retención no dice nada.

**Controles y qué descarta cada uno:**

- *Rotación aleatoria*, 5 semillas, en cada celda útil: que cualquier giro sirva en esa capa.
- *Rotación barajada*, 5 semillas, en la celda de referencia (la corrida estándar): que el ajuste invente
  estructura.
- *Repetición en la celda de referencia*: ahí el giro congelado y el mapa reajustado son el mismo mapa. La
  diferencia entre las dos corridas es el ruido del propio procedimiento.

**Competidor.** El mapa de referencia completo, sin recalcular nada. Si rinde igual que el giro congelado,
ni siquiera hace falta recalcular medias y escala.

**Techo.** El mapa reajustado en cada celda. Por encima, el self-swap del destino en cada capa, que no usa
mapa (se mide en `val`).

**Medidas sin generación** (acompañan, no deciden): parecido entre el giro de cada celda y el de
referencia, y coseno entre las llaves de un mismo modelo en dos capas.

**Estadística.** IC 95% por bootstrap remuestreando sujetos (1,000 réplicas), con los mismos sujetos en
todas las celdas a la vez.

## 7. Plan por hitos

| Hito | Qué hace | Listo cuando | Puerta |
|---|---|---|---|
| 0 | Código y pruebas, sin GPU | Las pruebas pasan | — |
| 1 | P0 completo en CPU | Sale el reporte de P0 | La celda de referencia reproduce la transferencia de la corrida anterior de P0 (39.0%) y la repetición coincide al 100% |
| 2 | Corrida estándar de P2 en GPU | Sale `summary.txt` | **Si no reproduce 51.2% [47.5, 55.1], se detiene y se depura** |
| 3 | Estudio de capas en P2, P3 y P1 | Sale el reporte de las tres | Contesta la pregunta |
| 4 | Un solo giro ajustado con varias capas a la vez | — | Solo si K1 se cumple y K2 no |
| 5 | Reporte | Tablas y figuras generadas desde `results/` | — |
| 6 | Rejilla hasta 65% de profundidad; otras parejas | — | Solo después de cerrar |

**Presupuesto.** Hitos 0 y 1: gratis. Hitos 2 y 3, estimado con la velocidad del Experimento 5 (40–110
generaciones por segundo en una RTX 5090), sin contar descargas:

| Pareja | Celdas útiles | Generaciones | Tiempo estimado |
|---|---|---|---|
| P2 | 24 de 42 | ~184,000 | 28–77 min |
| P3 | 33 de 42 | ~119,000 | 18–50 min |
| P1 | 21 de 36 | ~74,000 | 11–31 min |

Seis de cada diez generaciones son del control con 5 semillas. Cada corrida imprime su propia estimación
con el 1% de los datos; si pasa del doble de lo previsto, se detiene y se pregunta.

**Reglas de trabajo.** Modelos, métricas, controles, criterio de éxito y presupuesto no se cambian sin
preguntar. Un comando por corrida. Resultados en `results/capas/<hito>/<pareja>/`. `HF_TOKEN` solo por
variable de entorno. Reporte por hito: qué se corrió, tabla de métricas, figuras, anomalías y siguiente
paso.

**Comando** (uno por pareja; es reanudable):

```bash
PYTHONPATH=src python -m latkeys.run_layers --pair P2 --hito h3
```

## 8. Registro de cambios al protocolo

### Hito 1 — P0 en CPU (2026-12-05)

**Puerta: se cumple.** La celda de referencia (7, 7) da 39.0% [32.7, 45.4] en test, igual que la corrida
anterior de P0, y coincide con ella swap por swap. La repetición en esa celda coincide al 100%.

**Resultado del juguete** (28 celdas útiles de 30, 218 swaps de test por celda; salidas en
`results/capas/h1/P0/`):

| Grupo de celdas | Retención | Celdas |
|---|---|---|
| Vecinas a la referencia (K1) | 94.8% [90.7, 99.4] | 4 |
| Todas las útiles (K2) | 84.5% [80.5, 88.3] | 27 |
| Solo cambia la capa del receptor | 93.2% [88.5, 98.5] | 5 |
| Solo cambia la capa del donante | 88.5% [81.7, 95.1] | 3 |

K3 se cumple en las 28 celdas: la menor ventaja del giro congelado sobre la rotación aleatoria es de +15.5
puntos [+11.1, +20.6], en la celda (3, 13).

**Cambios y correcciones:**

1. *Empate en el umbral de celdas útiles (error corregido).* Una celda con exactamente la mitad de la mejor
   transferencia (13 aciertos contra 26) quedaba dentro al calcularla y fuera al releer `sweep.csv`, por el
   último dígito del decimal. Ahora queda dentro en los dos casos; hay una prueba que lo cubre. La regla
   ("al menos 50% de la mejor") no cambió y las 28 celdas son las de la corrida original.
2. *La figura pasó de `val` a `test`.* Con 115 swaps, `val` es demasiado ruidoso para leer la retención. La
   figura muestra ahora el mapa reajustado, el giro congelado y la retención en test, y se dibuja desde
   `layers_metrics.json`.
3. *La corrida se interrumpió y se reanudó.* Llegó al límite de 2 horas de la sesión a media etapa de test
   y se reanudó desde la última celda guardada, con los mismos swaps (el archivo guarda una huella de los
   swaps y descarta filas que no coincidan).
4. *Tiempo en CPU mal estimado.* La etapa de test tomó cerca de 2 horas, no la hora que se había
   anticipado para toda la corrida: 7 corridas por celda en 28 celdas son 42,728 generaciones a ~6 por
   segundo. Solo afecta al juguete; el presupuesto de GPU del bloque 7 se calculó por número de
   generaciones y no cambia.

**Dos puntos por decidir antes del Hito 2** (no se cambió nada):

- *K1 y K2 no dicen si el umbral aplica al conjunto o a cada celda.* El código junta los aciertos de todas
  las celdas del grupo. Así, el juguete cumple K2 (84.5%). Celda por celda no: 8 de 27 quedan debajo de
  80%, y en 2 el intervalo completo queda debajo — (5, 11) con 66.0% [54.9, 77.0] y (5, 13) con 59.6%
  [50.0, 69.6]. En K1 pasa lo mismo: el conjunto da 94.8%, pero la vecina (5, 7) sola da 79.3%
  [69.2, 89.4].
- *Los umbrales de 90% y 80% siguen siendo propuesta.*

**Observaciones** (del juguete; no deciden nada):

- La pérdida se concentra en la capa 5 del donante: retención media de 72% en esa fila, contra 86–94% en
  las demás. Subir la capa del donante (9, 11) cuesta menos que bajarla.
- El parecido entre el giro de cada celda y el de referencia no predice la retención (correlación de
  rangos 0.18). Giros que como matrices solo se parecen 20–40% conservan 77–98% de la transferencia.
- En la celda (7, 5) el giro congelado rinde más que el mapa reajustado: 45.4% contra 41.3%, retención
  110% [101, 122].
- En `val`, el mapa de referencia completo (sin recalcular medias ni escala) conserva 84% y el giro
  congelado 90%. Con 115 swaps la diferencia no es concluyente.
