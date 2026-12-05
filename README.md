# Espacios latentes en LLMs de baja dimensionalidad

**Experimento 5: un modelo chico que rescata las "memorias oscuras" de uno grande.**

Parte de [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Stanford):
una rotación más una escala global, ajustadas en forma cerrada, bastan para que un LLM use la "llave"
(el estado oculto en el último token del sujeto) de otro LLM al recordar un hecho. Aquí se pregunta si un
donante **chico** puede servir de parche barato para que un receptor **grande** recupere hechos que tiene
guardados pero no logra decir.

El plan completo, las decisiones y el criterio de éxito están en [`HANDOFF.md`](HANDOFF.md). **Los
resultados y la conclusión están en [`REPORT.md`](REPORT.md)** ([English version](REPORT.en.md)).

## Estado

| Hito | Qué es | Estado |
|---|---|---|
| H0 | Repo, datos, paquete y pruebas (sin GPU) | Listo |
| H1 | Pipeline de juguete P0 | Listo: 12.6 min en una T4 (`results/h1/P0/`), repetido en CPU (`results/h1_cpu/P0/`) |
| H2 | Reproducir el artículo en P1 | Listo: transferencia 36.7% y controles en 0.1–0.2%; cumple la guía para seguir |
| H3 | Rescate con detector oráculo en P1–P4 y Ref | Listo: el rescate supera a todos los controles solo en P2 y Ref, y por menos de un punto |
| H4 | Detectores y costo | No se corre: el detector oráculo del Hito 3 ya da su techo (+1.4 a +2.1 puntos con 22–33% de costo extra) |
| H5 | Cierre: control sin parche, competidores (paráfrasis, 3-shot) y memorias oscuras en los receptores del Hito 3; reporte | Listo: ver [`REPORT.md`](REPORT.md) |
| H6 | Expansión, después del cierre: dos parejas con receptor de 14B | Listo: +0.8 puntos sobre el ruido con donante Llama-8B, sin ventaja con donante Qwen-7B (sección 8 del reporte) |

## Resultados del Hito 2 (P1: Qwen2.5-1.5B → Qwen2.5-7B)

Los 12,208 hechos en una RTX 5090 (bfloat16), 8.5 min de cómputo, commit `5bd972f`. Archivos en
[`results/h2/P1/`](results/h2/P1/). Los modelos saben 11.3% (donante) y 13.5% (receptor) de los hechos.
Se usa el protocolo de la sección siguiente.

| Transferencia en `test` (360 swaps) | Mapa con 4,000 hechos | Mapa con 498 hechos (ambos saben) |
|---|---|---|
| Llave rotada del donante | **36.7%** [32.2, 41.8] | 30.0% [25.6, 35.1] |
| Llave propia del receptor (self-swap) | 60.3% [55.8, 65.5] | 60.3% |
| Control: rotación aleatoria (5 semillas) | 0.1% (de 0.0% a 0.6%) | 0.3% (de 0.0% a 0.6%) |
| Control: rotación barajada (5 semillas) | 0.2% (de 0.0% a 0.6%) | 0.4% (de 0.0% a 1.4%) |
| Retención frente al self-swap | 61% | 50% |
| Capas elegidas (ℓ_A, ℓ_B) | (11, 9) | (9, 9) |
| Transferencia en `val` (151 swaps) | 42.4% | 39.7% |

**Guía del Hito 2** (transferencia ≥ ~30%, controles ≤ ~3%): **se cumple**. El artículo reporta para esta
pareja 43% de transferencia con 65% de self-swap (retención 66%); aquí salen 36.7% y 60.3% (retención
61%), dentro del rango de 34–46% que da para sus parejas. La transferencia en `val` es más alta que en
`test` porque es el máximo de 36 pares de capas. La diferencia entre los dos mapas, sobre los mismos
swaps, es de +6.7 puntos (IC 95% [3.1, 10.3]; McNemar p = 0.0007).

**La relación de deporte no mide la llave.** Aporta 55 de los 360 swaps y da 0% con la llave rotada y
1.8% con la llave propia del receptor. Tras excluir las respuestas por defecto solo quedan dos respuestas
posibles para Y (bádminton y rugby), y los sujetos X son casi todos equipos cuyo nombre ya dice el deporte
("Birmingham City F.C.", "1952 NFL season"): el modelo lo lee del nombre y conserva su respuesta original
en 85–89% de los casos, pongas la llave que pongas. Sin esa relación, sobre 305 swaps, la transferencia es
43.3% [37.6, 49.2] y el self-swap 70.8% [65.5, 75.7]. La cifra oficial sigue siendo la de todas las
relaciones (36.7%); la otra es un análisis hecho después de ver los datos.

Para el Hito 3: el receptor falla 4,183 de las 4,824 preguntas de `test`, y el donante sabe la respuesta
en solo 184 de esos fallos.

## Resultados del Hito 3 (rescate con detector oráculo)

Cinco parejas en una RTX 5090 (bfloat16), los 12,208 hechos, 4,824 preguntas de `test` por pareja.
Archivos en [`results/h3/`](results/h3/); los resultados por pregunta están en parquet
(`per_question.parquet`). Cómputo: 199 min en total (P1 18, P3 18, P2 40, Ref 83, P4 40).

En cada pregunta que el receptor falla se pone la llave mapeada del donante para el mismo sujeto. Los
controles (rotación aleatoria, rotación barajada, ruido de igual norma) se repiten con 5 semillas. Las
diferencias son pareadas por pregunta, con IC 95% remuestreando sujetos. Mapa con 4,000 hechos de `fit`.

| Pareja | Donante → receptor | Transferencia | Fallos | Rescate, llave del donante | Rot. aleatoria | Rot. barajada | Ruido | Donante − ruido (puntos) |
|---|---|---|---|---|---|---|---|---|
| P1 | Qwen 1.5B → Qwen 7B | 36.7% | 4,183 | 1.8% (77) | 2.0% | 1.9% | 1.7% | +0.1 [−0.3, +0.5] |
| P3 | Qwen 1.5B → Llama 8B | 41.2% | 3,716 | 1.9% (72) | 1.4% | 1.4% | 1.7% | +0.2 [−0.2, +0.6] |
| P4 | Granite 2B → Gemma 9B | 24.6% | 3,931 | 1.8% (69) | 1.0% | 0.9% | 1.4% | +0.3 [−0.1, +0.7] |
| P2 | Llama 3B → Llama 8B | 51.2% | 3,716 | 2.1% (78) | 1.4% | 1.5% | 1.6% | **+0.5** [+0.1, +1.0] |
| Ref | Mistral 7B → Llama 8B | 38.0% | 3,716 | 2.7% (102) | 1.4% | 1.6% | 2.0% | **+0.7** [+0.2, +1.2] |

![Ventaja de la llave del donante sobre el control de ruido, por pareja](results/h3/fig_advantage_over_noise.png)

- **H1 (un donante chico rescata por encima de todos los controles): no se sostiene con los donantes de
  1.5B y 2B.** La llave del donante supera a los tres controles solo en P2 (donante de 3B) y en Ref
  (donante de 7B, el de referencia), y por menos de un punto. La ventaja crece con el tamaño del donante.
- **El rescate es bajo en términos absolutos:** 2–3 de cada 100 fallos. Con el detector oráculo, que es
  el techo de cualquier detector, la exactitud sube entre 1.4 y 2.1 puntos con un costo extra analítico de
  22–33% (el receptor falla ~80% de las preguntas, así que casi siempre hay que recalcular).
- **Intervenir siempre daña:** se pierden entre 25% y 49% de los aciertos del receptor.
- **Transferencia:** P2 da 51.2% (el artículo, 45%) y los controles quedan en ≤ 0.8% en las cinco parejas.

**Según si el donante sabe el hecho (H3).** El rescate se concentra donde el donante sí sabe la respuesta:

| Pareja | Fallos donde el donante sabe | Llave del donante | Mejor rotación de control | Ruido | Fallos donde no sabe: llave del donante / ruido |
|---|---|---|---|---|---|
| P1 | 184 | 19.0% | 20.3% | 15.1% | 1.1% / 1.1% |
| P3 | 150 | 27.3% | 17.7% | 10.5% | 0.9% / 1.4% |
| P4 | 150 | 17.3% | 3.6% | 12.9% | 1.1% / 1.0% |
| P2 | 111 | 23.4% | 8.8% | 16.0% | 1.4% / 1.1% |
| Ref | 231 | 21.2% | 7.9% | 11.1% | 1.5% / 1.4% |

Donde el donante no sabe el hecho, la llave del donante no supera al ruido en ninguna pareja con el mapa
principal (diferencias entre −0.5 y +0.3 puntos). **H3 no se sostiene.** El artículo reporta que la llave
rotada recupera el 10% de los fallos donde el donante acierta, con controles ≤ 1.1%; aquí la llave del
donante recupera 17–27%, pero los controles también recuperan mucho.

**Por qué los controles rescatan tanto ahí** (análisis posterior, no planeado). Los hechos que un modelo
chico sabe suelen tener la respuesta por defecto de su relación ("United States of America" para país):
una llave rota hace que el receptor conteste esa respuesta y acierte por tasa base. Quitando las preguntas
cuya respuesta es una de las excluidas en `avoided_answers.csv`, las rotaciones de control bajan a 1–8%
en P4, P2 y Ref (en P1 y P3 siguen en 13–17%) y la llave del donante queda en 16–35% en cuatro parejas:

| Pareja | Fallos (donante sabe, respuesta no por defecto) | Llave del donante | Rot. aleatoria | Rot. barajada | Ruido |
|---|---|---|---|---|---|
| P1 | 87 | 12.6% | 16.6% | 15.6% | 11.7% |
| P3 | 48 | 35.4% | 16.7% | 13.3% | 15.0% |
| P4 | 105 | 16.2% | 1.3% | 1.1% | 10.1% |
| P2 | 76 | 25.0% | 6.6% | 7.9% | 15.8% |
| Ref | 167 | 23.4% | 4.3% | 4.3% | 11.0% |

El control de ruido sigue rescatando 10–16%: sacudir la llave basta para destrabar parte de esos fallos,
que son hechos que el receptor casi sabe.

**Límites de esta corrida.**

- El "parche identidad" no reproduce la corrida base al 100% en bfloat16 (87–96% de las generaciones
  idénticas): las llaves propias se leyeron en otros lotes y la media precisión hace que el estado dependa
  un poco del lote. Todas las condiciones corren en los mismos lotes, así que las diferencias entre ellas
  no se ven afectadas.
- El control sin parche se corrió después, en el Hito 5: recupera entre 0 y 6 fallos por receptor
  (≤ 0.14%), así que ese ruido es despreciable.
- En P1 no hay efecto ni donde el donante sabe el hecho; no sé por qué esta pareja se comporta distinto.
- Las capas se eligieron por transferencia. El handoff permite reelegirlas por tasa de rescate en `val`;
  no se hizo.

## Cambios acordados al handoff

Después del Hito 1 se acordaron tres cambios, que rigen desde el Hito 2:

1. **Con qué hechos se ajusta el mapa** (§4.2 decía "hechos que ambos modelos saben"). El mapa principal
   se ajusta con **todos** los hechos de `fit` (hasta 4,000), los sepan o no los modelos. El mapa con solo
   los hechos que ambos saben se sigue corriendo como comparación. En P0 la diferencia fue de +10.8 puntos
   de transferencia, y en P1 "ambos saben" tiene un techo de 732 hechos, menos que el ancho del donante.
2. **Semillas de los controles.** La rotación aleatoria y la barajada se repiten con **5 semillas** y se
   reporta el promedio (con una sola, el mismo control dio 3.5% y 7.3% en dos corridas de P0). En el
   rescate aplica igual, también al control de ruido.
3. **Elección del sujeto Y en la transferencia** (§4.3). Y es otro sujeto de la misma relación, y ahora
   además su respuesta no puede ser una **respuesta por defecto** de la relación: ni la más frecuente del
   dataset ni las que el receptor contesta en al menos 5% de las preguntas de `fit` de esa relación. Con
   una llave rota el modelo cae en una de esas respuestas ("tennis" para deporte, "Islam" para religión),
   y si coincide con la de Y el control acierta por tasa base. Las respuestas excluidas se fijan sin mirar
   `val` ni `test` y se guardan en `avoided_answers.csv`.

**Comprobación con P0.** Antes de gastar GPU, el protocolo nuevo se corrió con la pareja de juguete en
CPU, sobre las mismas etiquetas y llaves del Hito 1 ([`results/h2_protocol_check_cpu/P0/`](results/h2_protocol_check_cpu/P0/)):

| Transferencia en `test` (218 swaps, P0, CPU) | Mapa con 4,000 hechos | Mapa con 341 hechos |
|---|---|---|
| Llave rotada del donante | **39.0%** [32.7, 45.4] | 31.2% [24.9, 37.3] |
| Llave propia del receptor (self-swap) | 71.6% | 63.8% |
| Control: rotación aleatoria (5 semillas) | 0.2% (de 0.0% a 0.9%) | 0.4% (de 0.0% a 1.8%) |
| Control: rotación barajada (5 semillas) | 0.1% (de 0.0% a 0.5%) | 0.0% |

Los controles bajan de 3–7% a menos de 0.5%, y la transferencia queda en el mismo rango que antes. El
costo: quedan 218 swaps de 260, porque casi todos los hechos de deporte que saben los dos modelos tienen
una respuesta por defecto (fútbol, tenis, béisbol, críquet) y esa relación se queda sin sujetos Y.

Después del Hito 3 se acordaron dos cambios más:

4. **Se salta el Hito 4 (detectores).** Un detector solo decide cuándo intervenir, y el oráculo del Hito 3,
   que interviene exactamente en los fallos, ya marca el máximo alcanzable.
5. **Primero se cierra con un Hito 5 recortado** sobre las parejas ya corridas, y se escribe el reporte.
6. **Después, como expansión aparte (Hito 6), se añaden dos parejas con receptor de 14B** (§4.1): P5
   `Qwen2.5-7B → Qwen2.5-14B` y P6 `Llama-3.1-8B → Qwen2.5-14B`. El efecto del Hito 3 apareció con
   donantes de 3B y 7B; estas parejas prueban si un donante de la mitad del tamaño rescata a un receptor
   más grande. Solo se corren con el mapa principal (todos los hechos de `fit`).

Además, en el barrido de capas cada hecho de `val` se usa con 3 sujetos Y distintos: con un solo Y había
52 swaps en P0 y un swap decidía la capa ganadora. El criterio no cambia (transferencia en `val`, solo
hechos que ambos saben).

## Resultados del Hito 1 (P0: Qwen2.5-0.5B → Qwen2.5-1.5B)

Los 12,208 hechos. Corrida principal en Colab con una **Tesla T4** (float16): **12.6 min** el notebook
completo, commit `de76bd9`. Archivos en [`results/h1/P0/`](results/h1/P0/). La misma corrida en CPU
(float32, 224 min) está en [`results/h1_cpu/P0/`](results/h1_cpu/P0/) y sirve de réplica.
Los modelos saben 7.6% (donante) y 11.3% (receptor) de los hechos.

El mapa se ajustó de dos formas: con los hechos de `fit` que **ambos** saben (la decisión del handoff;
quedan 340) y con **todos** los hechos de `fit` (4,000, el tope).

| Transferencia en `test` (260 swaps, T4) | Mapa con 340 hechos | Mapa con 4,000 hechos |
|---|---|---|
| Llave rotada del donante | 35.0% [29.6, 40.8] | **45.8%** [40.0, 51.5] |
| Llave propia del receptor (self-swap) | 61.2% | 61.5% |
| Control: rotación aleatoria | 5.4% | 3.1% |
| Control: rotación barajada | 3.5% | 3.5% |
| Retención frente al self-swap | 57% | 74% |
| Capas elegidas (ℓ_A, ℓ_B) | (5, 11) | (7, 13) |

La diferencia entre los dos mapas, sobre los mismos swaps, es de +10.8 puntos (IC 95% [5.0, 16.4];
McNemar p = 0.0003). En CPU fue +8.8 (p = 0.0014). Los controles no llegan a 0 por tasa base: en
relaciones con pocas respuestas posibles (país, deporte, género, religión, color) una llave rota hace
contestar la respuesta más frecuente, que a veces es la del otro sujeto. En capitales y autores dan 0%.

| Rescate en `test` (4,284 fallos del receptor, detector oráculo, T4) | Mapa con 340 hechos | Mapa con 4,000 hechos |
|---|---|---|
| Llave rotada del donante | 0.9% (39) | 0.9% (37) |
| Control: rotación aleatoria | 0.9% (39) | 1.2% (53) |
| Control: rotación barajada | 0.6% (26) | 0.9% (37) |
| Control: ruido de igual norma | 0.7% (32) | 0.8% (34) |

En P0 **no hay rescate por encima de los controles**. En los 109 fallos donde el donante sí sabe el hecho
tampoco hay una señal estable: juntando las cuatro corridas (T4 y CPU, dos mapas) la llave del donante
rescata 13.8%, 8.3%, 14.7% y 13.8%, y el mejor control de cada corrida 6.4%, 12.8%, 11.9% y 14.7%. Ese
subconjunto hay que compararlo siempre con los controles del mismo subconjunto, porque los hechos que un
modelo chico sabe tienen respuestas frecuentes. El handoff no fija umbral para P0: el receptor de 1.5B
ignora de verdad la mayoría de lo que falla.

**T4 contra CPU.** Las etiquetas coinciden en 99.9% de los hechos (9 y 5 cambian de acierto a fallo o al
revés, de 12,208). Lo que sí cambia entre corridas:

- La **capa elegida** para el mapa de 4,000 hechos: (7, 13) en la T4 y (9, 5) en CPU. Con 52 swaps de
  validación, un swap decide el ganador; la transferencia en `test` es parecida con cualquiera (45.8% y 42.9%).
- Los **controles**: la rotación barajada dio 3.5% en la T4 y 7.3% en CPU con las mismas capas. Cada control
  usa una sola semilla; desde el Hito 2 conviene promediar varias.
- El "parche identidad" salió en 98.4% en la T4 (100% en CPU). No es un fallo del parcheo: se comparaba
  contra las etiquetas, generadas en otros lotes, y en media precisión el relleno del lote cambia algún
  token tardío. Desde este commit la comprobación compara contra una corrida base en los mismos lotes
  (debe dar 100%) y reporta aparte el efecto de cambiar de lote.

**Pendiente de decidir:** con qué hechos ajustar el mapa del Hito 2 en adelante. Para P1 el donante es el
modelo de 1.5B, que sabe 732 hechos de `fit`: ese es el techo de "ambos saben", menos que su ancho (1,536).

Como control del pipeline, la pareja "Qwen2.5-0.5B consigo mismo" (el mapa correcto es la identidad)
retiene 92% del self-swap con 370 hechos de ajuste y controles en ~0% (`tests/test_pipeline.py`).

## Cómo correr el Hito 1

Abre [`notebooks/h1_toy_pipeline.ipynb`](notebooks/h1_toy_pipeline.ipynb) en Colab
([enlace directo](https://colab.research.google.com/github/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad/blob/claude/focused-cori-sahjee/notebooks/h1_toy_pipeline.ipynb)),
elige `GPU T4` y ejecuta todo. No pide token ni pasos manuales. Al final imprime un bloque
`=== Resumen P0 ... ===` para pegar en el chat y descarga un zip con `results/h1/P0/`.

En una máquina propia:

```bash
pip install -r requirements.txt
```

```bash
PYTHONPATH=src python -m latkeys.run --pair P0 --extra-fit-on all
```

## Cómo correr el Hito 2

En la GPU rentada (RTX PRO 6000; hacen falta ~20 GB de VRAM, así que no cabe en la T4 de Colab). Los dos
modelos son públicos: no hace falta token. Se descargan ~18 GB.

```bash
git clone --branch claude/focused-cori-sahjee https://github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad.git
```

Con Jupyter, abre `notebooks/h2_replicate_p1.ipynb` y ejecuta todo. Sin Jupyter, desde la carpeta del repo:

```bash
pip install -r requirements.txt
```

```bash
HF_HOME=../hf_home PYTHONPATH=src python -m latkeys.run --pair P1 --hito h2 --extra-fit-on both --no-rescue
```

Las dos formas guardan lo mismo en `results/h2/P1/` e imprimen el bloque `=== Resumen P1 ... ===`, que
incluye si se cumple la guía del Hito 2 (transferencia ≥ ~30%, controles ≤ ~3%).

## Cómo correr el Hito 3

Rescate con detector oráculo en las cinco parejas, una tras otra. GPU con ≥ 24 GB de VRAM (RTX 5090 o
RTX PRO 6000) y ~60 GB de disco libres (los pesos de Gemma-2-9B ocupan 37 GB: están en float32). Hace falta haber aceptado en Hugging Face las licencias de
`meta-llama/Llama-3.2-3B`, `meta-llama/Llama-3.1-8B` y `google/gemma-2-9b`, y un token de lectura.

El token se escribe una sola vez en la terminal de la instancia; este comando no lo muestra ni lo deja en
el historial:

```bash
read -s -p "HF_TOKEN: " HF_TOKEN && export HF_TOKEN
```

Desde la carpeta del repo, con las dependencias instaladas como en el Hito 2:

```bash
HF_HOME=$HOME/hf_home PYTHONPATH=src nohup python -u -m latkeys.run_pairs --hito h3 --extra-fit-on both --purge-models > h3.log 2>&1 &
```

```bash
tail -f h3.log
```

- Antes de cargar nada comprueba el acceso a cada modelo y avisa qué parejas no podrá correr.
- Orden: P1, P3, P2, Ref, P4. Las parejas que comparten modelo van seguidas; sus etiquetas y llaves se
  calculan una sola vez y, con `--purge-models`, sus pesos se borran en cuanto ya no hacen falta.
- Si una pareja falla, las demás siguen. Repetir el comando retoma desde lo que quedó en disco.
- Al final escribe `results/h3/summary_all.txt` (el texto para pegar en el chat) y `results/h3.tar.gz`.

También está como notebook: `notebooks/h3_rescue.ipynb`.

Por pregunta de `test` se generan 16 respuestas con parche (la llave del donante y 3 controles × 5
semillas) con cada uno de los dos mapas.

## Cómo correr el Hito 5 (cierre)

Sondas de los tres receptores del Hito 3, sin donante. GPU con ≥ 24 GB de VRAM (RTX 5090 o L40S) y
~60 GB de disco libres. Hacen falta las licencias de Llama-3.1-8B y Gemma-2-9B y el `HF_TOKEN`. Desde la
carpeta del repo:

```bash
HF_HOME=$HOME/hf_home PYTHONPATH=src nohup python -u -m latkeys.run_h5 --only gemma-2-9b Qwen2.5-7B Llama-3.1-8B --purge-models > h5.log 2>&1 &
```

```bash
tail -f h5.log
```

Para cada pregunta de `test` y cada receptor: la corrida base repetida sin parche (mide el ruido
numérico), la paráfrasis, el 3-shot y la posición de la respuesta correcta entre ≤ 50 candidatas de la
misma relación. Un fallo es **memoria oscura** si pasa al menos una de las tres últimas. Esos resultados
se cruzan con el rescate del Hito 3 por `fact_id`.

Al final escribe `results/h5/summary_all.txt` y el paquete `results/h5_probes.tar.gz`. Si un paso falla,
los demás siguen; repetir el comando retoma desde lo que quedó en disco.

## Cómo correr el Hito 6 (expansión a 14B)

Aparte y después del cierre. El trabajo de este hito va en la rama `claude/h6-receptor-14b`. GPU con
≥ 40 GB de VRAM (L40S o RTX PRO 6000: Qwen2.5-14B ocupa ~30 GB en bf16 y no cabe en 32 GB) y ~70 GB de
disco libres. Hacen falta la licencia de Llama-3.1-8B y el `HF_TOKEN`.

```bash
git clone --branch claude/h6-receptor-14b https://github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad.git
```

```bash
HF_HOME=$HOME/hf_home PYTHONPATH=src nohup python -u -m latkeys.run_h5 --hito h6 --only Qwen2.5-14B P5 P6 --purge-models > h6.log 2>&1 &
```

Corre las sondas del receptor de 14B y las parejas P5 y P6 con el pipeline del Hito 3 más el control sin
parche. Deja `results/h6_probes.tar.gz`, `results/h6_P5.tar.gz` y `results/h6_P6.tar.gz`.

## Estudio de capas (segundo experimento)

Pregunta: ¿el giro ajustado en un par de capas de una pareja de modelos sirve en los demás pares de capas,
sin reajustarlo? El plan, las hipótesis y el criterio de éxito están en [`HANDOFF_CAPAS.md`](HANDOFF_CAPAS.md).

```bash
PYTHONPATH=src python -m latkeys.run_layers --pair P0 --hito h1 --dtype fp32 --batch-size 32
```

Corre la pareja con el pipeline estándar (etiquetas, llaves, barrido de capas y transferencia) y después,
con el giro de la celda de mayor transferencia en `val`, mide cada celda de la rejilla sin reajustar. Es
reanudable. Deja en `results/capas/<hito>/<pareja>/`:

| Archivo | Contenido |
|---|---|
| `layers_summary.txt` | Retención del giro congelado, por grupo de celdas y por celda |
| `layers_metrics.json` | Lo mismo con intervalos, más las medidas sin generación |
| `layers_val.csv` | Cada celda en `val`: mapa reajustado, giro congelado y mapa de referencia completo |
| `layers_per_question.csv` | Cada swap de `test` en las celdas útiles, por condición y semilla |
| `selfswap_val.csv` | Self-swap del receptor en cada capa (sin mapa) |
| `fig_layers.png` | Tres mapas de calor de `test`: mapa reajustado, giro congelado y retención |

## Pruebas

```bash
python -m pytest tests -q
```

Las pruebas marcadas `hub` descargan tokenizers (y las `slow`, Qwen2.5-0.5B, ~1 GB) de Hugging Face;
se saltan solas si no hay red ni caché. Para saltar las lentas: `LATKEYS_SKIP_SLOW=1`.

- Calificación: normalización, prefijo en frontera de palabra, alias.
- Localización del último token del sujeto en 6 tokenizers (Qwen2.5, Granite 3.1, Mistral v0.3, Llama 3.1,
  Llama 3.2, Gemma 2), con sujetos difíciles y con padding.
- Mapa de Procrustes: recupera una rotación, escala y medias sintéticas; anchos distintos; menos hechos que
  dimensiones; controles.
- Lectura y parcheo de llaves sobre Qwen2.5-0.5B real en CPU, incluyendo dos comprobaciones exactas: parchar
  un prompt con su propia llave reproduce la corrida base, y si el sujeto es el último token, parchar X con
  la llave de Y da exactamente la predicción de Y.
- Pipeline completo con la pareja "un modelo consigo mismo" (donde el mapa correcto es la identidad).
- Estudio de capas: giro congelado en llaves sintéticas (exacto si las capas comparten base, falla si
  cada capa tiene su giro) y la corrida completa con la pareja "un modelo consigo mismo".

## Datos

`data/facts.parquet`: **12,208 hechos** de 16 relaciones y 10,068 sujetos, construidos desde
[PopQA](https://huggingface.co/datasets/akariasai/PopQA) con `data/build_facts.py`. Es reproducible: la
revisión del dataset está fija, el archivo crudo se verifica por sha256 y `--check` compara la
reconstrucción con el parquet guardado.

Esquema: `fact_id, subject, relation, answer, aliases, popularity`.

Filtros sobre las 14,267 filas de PopQA (los conteos están en `data/facts_stats.json`):

| Filtro | Filas |
|---|---|
| Mismo nombre y relación apuntando a entidades distintas de Wikidata (sujeto ambiguo) | −1,385 |
| Relaciones con varios valores: una fila por (entidad, relación), con todos los valores como respuestas válidas | −399 |
| La respuesta aparece en el propio sujeto ("Babino, Haiti" → país Haiti) | −272 |
| Sujeto vacío | −3 |

**Alias.** Se descartan los alias que, ya normalizados, tienen menos de 3 caracteres (salvo `us` y `uk`),
porque con comparación por prefijo generan falsos positivos: "in the north of…" contaría como "in", alias
de India. También caen así los emojis de bandera.

**Calificación.** Greedy, hasta 8 tokens. Se normaliza (minúsculas, sin acentos, sin puntuación, sin
artículos; guiones y diagonales pasan a espacio) y cuenta como correcta si la generación **empieza** con
la respuesta o un alias y termina en frontera de palabra ("Parisian" no cuenta como "Paris").

**Splits.** Por sujeto, con un hash del nombre normalizado: 50% `fit`, 10% `val`, 40% `test`
(6,142 / 1,242 / 4,824 hechos). No dependen de la pareja ni de lo que sepa ningún modelo, así que son
idénticos para todas las parejas y `test` conserva la proporción real de aciertos y fallos.

**Plantillas.** `configs/relations.yaml`. Una declarativa y una paráfrasis (formato pregunta-respuesta de
PopQA) por relación. Se eligieron midiendo variantes con los dos Qwen chicos sobre hechos de `fit`; el
archivo documenta qué se midió y qué no se pudo validar.

## Convenciones

- **Capa ℓ** = flujo residual después de ℓ bloques (`hidden_states[ℓ]` en transformers), ℓ = 1…L.
  Parchear en ℓ reemplaza la salida del bloque ℓ; leer llaves en ℓ detiene el forward ahí (salida temprana).
- **Último token del sujeto.** Se localiza con dos métodos independientes y se comparan: offsets del
  tokenizer, y contar los tokens del texto hasta el final del sujeto. En las plantillas principales
  coinciden siempre (hay prueba).
- **BOS.** Qwen y Granite no agregan BOS; se antepone su token de fin de texto para que ningún sujeto
  quede en la posición 0, cuyo estado oculto es atípico. Los demás tokenizers ya lo agregan.
- **Precisión.** bf16 donde la GPU lo soporta de forma nativa, fp16 en la T4, fp32 en CPU.
  Las llaves se guardan en float16. En media precisión el "parche identidad" (reponer la llave propia) no
  reproduce la corrida base al 100%: las llaves se leyeron en otros lotes y el estado depende un poco del
  lote. En fp32 es exacto (hay prueba).
- **Ajuste del mapa en GPU.** La descomposición se obtiene de los autovectores de MᵀM, que es mucho más
  rápido que la SVD directa en matrices de 4096 × 4096 (en el Hito 3 la SVD dominaba el barrido de
  capas). Coincide con la SVD exacta hasta ~1e-12 en llaves reales; las direcciones con valor singular
  relativo menor a 1e-7 se descartan.
- **Gemma 2** se carga con atención `eager`: su atención limita los logits (softcapping) y la
  implementación `sdpa` de transformers 5.24 no lo soporta.
- **Un modelo a la vez.** El donante se usa para etiquetar y sacar llaves y se libera; después solo hacen
  falta sus llaves en disco.

## Estructura

```
configs/pairs.yaml        parejas, IDs y revisiones de los modelos
configs/relations.yaml    plantillas y paráfrasis
data/build_facts.py       constructor de facts.parquet
src/latkeys/
  data.py       hechos, prompts, splits, parejas para el swap, few-shot
  scoring.py    normalización y calificación
  models.py     carga de modelos, acceso a capas, reporte del entorno
  keys.py       localizar el sujeto y leer llaves: get_keys(lm, prompts, layer)
  patching.py   run_with_patched_key(lm, prompts, layer, new_keys), log-prob de la respuesta
  mapping.py    Procrustes + escala, rotación aleatoria y barajada, ruido, rejilla de capas
  gates.py      G0, G1, G2, oráculo, regla de aceptación, curva de umbral
  metrics.py    rescate, daño, McNemar, bootstrap por sujeto, AUROC
  cost.py       costo extra analítico
  pipeline.py   etapas reanudables: etiquetado, llaves, barrido, transferencia, rescate
  plots.py      figuras
  run.py        línea de comandos (una pareja)
  run_pairs.py  varias parejas seguidas, con chequeo de licencias y limpieza de disco
  probes.py     sondas del receptor: control sin parche, paráfrasis, 3-shot, ranking, memorias oscuras
  run_h5.py     el Hito 5 completo en un comando
  layers.py     estudio de capas: giro congelado en la celda de referencia contra el mapa reajustado
  run_layers.py línea de comandos del estudio de capas (una pareja)
analysis/report_tables.py   tablas y figuras de REPORT.md, a partir de results/
notebooks/h1_toy_pipeline.ipynb
notebooks/h2_replicate_p1.ipynb
notebooks/h3_rescue.ipynb
results/<hito>/<pareja>/  config.json, metrics.json, per_question.csv, figuras
tests/
```

Las etiquetas, las llaves y el barrido se guardan en `cache/` conforme se calculan; si la sesión se cae,
volver a ejecutar reanuda desde ahí.

## Dependencias

`requirements.txt` fija transformers, tokenizers y huggingface_hub, que son las que cambian el
comportamiento del experimento. `torch` queda como `>=2.7` a propósito: en Colab se usa el preinstalado, y
en las GPU Blackwell (RTX PRO 6000, RTX 5090) hay que instalar la compilación con CUDA 12.8:

```bash
pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
```

La primera celda de cada notebook imprime GPU, VRAM, versiones y commit, y prueba una multiplicación de
matrices en la GPU.

El token de Hugging Face se lee solo de la variable de entorno `HF_TOKEN` (hace falta desde el Hito 3,
para Llama y Gemma). Nunca va en el código ni en las salidas.
