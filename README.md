# Espacios latentes en LLMs de baja dimensionalidad

**Experimento 5: un modelo chico que rescata las "memorias oscuras" de uno grande.**

Parte de [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Stanford):
una rotación más una escala global, ajustadas en forma cerrada, bastan para que un LLM use la "llave"
(el estado oculto en el último token del sujeto) de otro LLM al recordar un hecho. Aquí se pregunta si un
donante **chico** puede servir de parche barato para que un receptor **grande** recupere hechos que tiene
guardados pero no logra decir.

El plan completo, las decisiones y el criterio de éxito están en [`HANDOFF.md`](HANDOFF.md).

## Estado

| Hito | Qué es | Estado |
|---|---|---|
| H0 | Repo, datos, paquete y pruebas (sin GPU) | Listo |
| H1 | Pipeline de juguete P0 | Corrido completo en CPU (`results/h1_cpu/P0/`); falta la corrida en T4 para confirmar el tiempo |
| H2–H5 | Réplica en P1, rescate, detectores, reporte | Pendientes |

## Resultados del Hito 1 (P0: Qwen2.5-0.5B → Qwen2.5-1.5B, CPU, float32)

Los 12,208 hechos, 224 min de cómputo. Archivos en [`results/h1_cpu/P0/`](results/h1_cpu/P0/).
Los modelos saben 7.7% (donante) y 11.3% (receptor) de los hechos.

El mapa se ajustó de dos formas: con los hechos de `fit` que **ambos** saben (la decisión del handoff;
quedan 341) y con **todos** los hechos de `fit` (4,000, el tope).

| Transferencia en `test` (261 swaps) | Mapa con 341 hechos | Mapa con 4,000 hechos |
|---|---|---|
| Llave rotada del donante | 34.1% [28.5, 40.0] | **42.9%** [36.9, 49.0] |
| Llave propia del receptor (self-swap) | 60.9% | 66.3% |
| Control: rotación aleatoria | 6.1% | 4.2% |
| Control: rotación barajada | 7.3% | 4.6% |
| Retención frente al self-swap | 56% | 65% |

La diferencia entre los dos mapas, sobre los mismos swaps, es de +8.8 puntos (IC 95% [3.8, 13.8];
McNemar p = 0.0014). Los controles no llegan a 0 por tasa base: en relaciones con pocas respuestas
posibles (país, deporte, color) una llave rota hace contestar la respuesta más frecuente, que a veces es
la del otro sujeto. En capitales y géneros los controles dan 0%.

| Rescate en `test` (4,281 fallos del receptor, detector oráculo) | Mapa con 341 hechos | Mapa con 4,000 hechos |
|---|---|---|
| Llave rotada del donante | 1.0% (41) | 0.9% (40) |
| Control: rotación aleatoria | 0.9% (38) | 1.1% (47) |
| Control: rotación barajada | 1.1% (45) | 1.3% (55) |
| Control: ruido de igual norma | 0.7% (31) | 1.0% (42) |

En P0 **no hay rescate por encima de los controles**. Tampoco en los 109 fallos donde el donante sí sabe
el hecho: 14.7% con la llave del donante contra 11.9% con la rotación barajada (mapa de 341 hechos). Ese
subconjunto hay que compararlo siempre con los controles del mismo subconjunto, porque los hechos que un
modelo chico sabe tienen respuestas frecuentes. El handoff no fija umbral para P0: el receptor de 1.5B
ignora de verdad la mayoría de lo que falla.

**Pendiente de decidir:** con qué hechos ajustar el mapa del Hito 2 en adelante. Para P1 el donante es el
modelo de 1.5B, que sabe 733 hechos de `fit`: ese es el techo de "ambos saben", menos que su ancho (1,536).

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
  Las llaves se guardan en float16.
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
  run.py        línea de comandos
notebooks/h1_toy_pipeline.ipynb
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
