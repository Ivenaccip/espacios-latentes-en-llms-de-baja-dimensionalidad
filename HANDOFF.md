# HANDOFF — Espacios latentes en LLMs de baja dimensionalidad

**Experimento 5: un modelo chico que rescata las "memorias oscuras" de uno grande**

Repositorio: `github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad`
Responsable: Ivenaccip (corre Colab y la GPU rentada).
Fecha del handoff: 26-nov-2026.

---

## 0. Cómo usar este documento (léelo primero)

**Tu rol.** Eres el ingeniero/a de investigación de este experimento. Escribes el código, las pruebas, los notebooks y el análisis en este repo.

**Lo que no tienes.** No tienes GPU, ni acceso a Colab, ni a la máquina rentada. Ivenaccip corre los notebooks que le entregues y te devuelve los resultados, ya sea subidos a `results/` o pegados en el chat.

**Tu primer entregable.** Hito 0 y luego Hito 1 (ver §8).

**Decide por tu cuenta:**
- La estructura del código.
- Librerías menores.
- Detalles de implementación que no cambien las decisiones de §4.

**Detente y pregunta antes de:**
- Cambiar modelos, métricas, controles o el criterio de éxito.
- Pedir más horas de GPU que el tope de la fase (§9).
- Avanzar al Hito 3 si el Hito 2 no reproduce el artículo.

**Reglas para cada notebook que entregues:**
1. Corre completo con "Run all", sin pasos manuales.
2. En la primera celda imprime la GPU, la VRAM, las versiones (torch, transformers, CUDA) y el commit del repo.
3. Antes de cualquier corrida pesada, estima su duración con ~1% de los datos e imprímela.
4. Guarda todo en `results/<hito>/<pareja>/`, con un `config.json` de lo que se corrió.
5. Guarda en disco las activaciones y las etiquetas caras, para poder reanudar si se cae la sesión.

**Idioma.** Documentación y reportes en español. Código, variables y nombres de archivo en inglés.

---

## 1. Contexto: "Plato's Key" (Hazy Research, Stanford)

- **Fuente:** https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- **Autores:** Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré.
- **Pregunta del artículo:** la hipótesis platónica de representaciones dice que redes entrenadas por separado convergen a representaciones parecidas. El artículo pregunta si un LLM puede *usar* las representaciones de otro, no solo si se parecen. Respuesta: sí. Una rotación más una escala global, ajustadas en forma cerrada, bastan para transferir recuerdo factual entre LLMs.

### Mecanismo

**La llave.** El recuerdo factual funciona como una búsqueda llave-valor:
- Las capas tempranas y medias construyen una "llave" en el **último token del sujeto** ("France").
- Las capas tardías usan esa llave para recuperar el valor ("Paris") de los pesos.
- Lo que se intercambia entre modelos es la llave, no la respuesta.

**El mapa** (z son estados ocultos; μ son medias calculadas sobre los hechos de ajuste):

```
ẑ_B = μ_B + s · R · (z_A − μ_A)
```

- Z̃_A y Z̃_B son las matrices de llaves centradas, con una columna por hecho y el mismo orden de hechos en ambas.
- R = U·Vᵀ, donde U·Σ·Vᵀ es la SVD delgada de Z̃_B · Z̃_Aᵀ (Procrustes ortogonal). R tiene forma d_B × d_A y es semi-ortogonal si los anchos de los modelos difieren.
- s = ‖Z̃_B‖_F / ‖Z̃_A‖_F (escala global).
- Se ajusta con menos de 5,000 hechos que **ambos** modelos recuerdan. No hay gradientes.

**El intercambio (swap).** Se toma la llave del donante en la capa ℓ_A, se mapea y se sustituye por la llave del receptor en la capa ℓ_B. El par (ℓ_A, ℓ_B) se elige maximizando la exactitud de transferencia en validación.

### Resultados relevantes para nosotros

- **Escala del estudio:** 12 modelos base de 8 familias (1.5B–27B), 20 parejas, 8,800 hechos de 16 relaciones, con splits por sujeto.
- **Transferencia:** mediana de 41% (rango 34–46%). La propia llave del receptor (self-swap) da 55%, así que la rotación retiene ~73%.
- **Controles:** la rotación aleatoria y la barajada dan ≤ 2.2%.
- **Mapas alternativos:** ridge, rotación blanqueada y MLP rara vez superan a la rotación.
- **Elección de capas:** elegir capas por similitud geométrica (mutual-kNN) da solo 4.5% de transferencia. La transferencia alcanza su pico entre el 22 y el 38% de la profundidad.
- **Encadenar** A→B→C retiene el 99% de la transferencia directa.
- **Compresión PCA:** 256 componentes retienen 74% y 512 retienen 87%.
- **Memorias oscuras** (hechos guardados que el modelo no logra recordar):
  - Se juntaron 2,600 fallos del receptor en los que el donante sí acierta.
  - Un fallo cuenta como memoria oscura si pasa al menos una de tres pruebas: (1) acierta con 3 ejemplos en contexto; (2) acierta con una paráfrasis; (3) pone la respuesta correcta en primer lugar entre hasta 50 candidatas de la misma relación.
  - El 56% de los fallos (1,463) son memorias oscuras.
  - La llave rotada del donante recupera 267 de ellas (18%), sin modificar pesos. Ningún control pasa de 1.1%.

### Lo que el artículo NO publica (lo definimos nosotros en §4)

Código, dataset, plantillas de prompt, criterio de calificación, rejilla de capas, tamaño de validación y qué parejas se usaron en el experimento de memorias oscuras.

---

## 2. Objetivo e hipótesis

**Pregunta.** ¿Un modelo **chico** puede servir de parche barato al momento de responder, para que uno **grande** recupere hechos que tiene guardados pero no logra decir?

- **H1.** Un donante chico rescata una fracción de los fallos del receptor que queda claramente por encima de todos los controles, incluido el de ruido.
- **H2.** Interviniendo solo cuando un detector indica duda, la ganancia neta (rescates − daños) es positiva y significativa, con un costo extra bajo (< 10%).
- **H3.** El rescate ocurre aun cuando el donante **no** sabe el hecho. Si se cumple, lo que importa es la llave y no el conocimiento del donante. El artículo no probó esto: solo usó fallos donde el donante acertaba.

**Protocolo de rescate.** Ojo, es distinto del protocolo de transferencia: para rescatar, la llave del donante es la del **mismo sujeto** de la pregunta. En la transferencia se usa la llave de otro sujeto, para ver si la respuesta cambia.

## 3. Fuera de alcance

Fine-tuning, edición de pesos, modelos post-entrenados (instruct o chat), razonamiento de varios saltos y otras modalidades. Todo esto es para experimentos posteriores.

---

## 4. Decisiones tomadas

### 4.1 Modelos (todos base, en bf16)

| Par | Donante | Receptor | Tipo | Para qué |
|---|---|---|---|---|
| P0 (juguete) | `Qwen/Qwen2.5-0.5B` | `Qwen/Qwen2.5-1.5B` | Misma familia | Depurar el pipeline en Colab gratis |
| P1 | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen2.5-7B` | Misma familia | Validación: el artículo usa esta pareja |
| P2 | `meta-llama/Llama-3.2-3B` | `meta-llama/Llama-3.1-8B` | Misma familia | Segunda familia |
| P3 | `Qwen/Qwen2.5-1.5B` | `meta-llama/Llama-3.1-8B` | Cruzada | ¿Se sostiene la ventaja de las parejas cruzadas con un donante chico? |
| P4 | `ibm-granite/granite-3.1-2b-base` | `google/gemma-2-9b` | Cruzada | Otra arquitectura de receptor |
| Ref | `mistralai/Mistral-7B-v0.3` | `meta-llama/Llama-3.1-8B` | Mismo tamaño | Medir cuánto se pierde al achicar el donante |

- Antes de usarlos, verifica los IDs exactos en Hugging Face. El artículo no dice qué versión de Mistral-7B usó.
- Gemma-2: revisa en la documentación de transformers qué implementación de atención se recomienda (usa softcapping).

### 4.2 Datos

- **Fuente preferida: PopQA.** Viene de Wikidata y trae la popularidad de cada entidad, lo que permite desglosar por popularidad. Alternativa: una extracción propia de Wikidata.
- **Meta:** ~10,000 hechos. Hacen falta muchas entidades poco populares, porque ahí están los fallos del receptor.
- **Esquema de `facts.parquet`:** `fact_id, subject, relation, answer, aliases (list), popularity`.
- **Plantillas:** declarativas, en inglés, una por relación, con el sujeto al final o cerca del final para que queden pocos tokens después de él. Ejemplo: `"The capital of {subject} is"`. Agrega una **plantilla de paráfrasis** por relación, que se usa en el competidor y en la prueba de memoria oscura.
- **Calificación:** decodificación greedy de hasta 8 tokens. Se normaliza (minúsculas, sin puntuación ni artículos). Cuenta como correcta si la generación normalizada **empieza** con la respuesta o con algún alias. También guarda el log-prob de la respuesta completa, que se usa en la prueba de ranking.
- **Último token del sujeto:** se localiza con los offsets del tokenizer (`return_offsets_mapping`). Cuidado con los espacios iniciales: la tokenización cambia entre modelos. Hay que tener pruebas unitarias para esto.
- **Splits por sujeto, con semilla fija e iguales para todas las parejas cuando se pueda:**
  - `fit`: hasta ~4,000 hechos que **ambos** modelos de la pareja saben (se usan para ajustar el mapa).
  - `val`: ~1,000 hechos, para elegir capas y umbrales.
  - `test`: el resto.
  - Reporta cuántos hechos quedan en cada split por pareja. Si `fit` < 2,000, avisa.

### 4.3 Mapa y elección de capas

- Procrustes más escala global, en forma cerrada (`torch.linalg.svd` en float32 o float64; puede correr en CPU).
- **Rejilla:** ℓ_A y ℓ_B entre el 10 y el 50% de la profundidad de cada modelo, cada 2 capas.
- **Criterio:** exactitud de transferencia en `val`, con el protocolo del artículo. Al receptor se le da un prompt con el sujeto X y la llave mapeada del donante para el sujeto Y de la misma relación. Cuenta como éxito si el receptor responde la respuesta de Y. Solo se usan hechos que ambos modelos saben.
- **Para el rescate:** se empieza con las capas elegidas por transferencia. Opcionalmente, se reeligen por tasa de rescate en `val` y se reportan las dos.

### 4.4 Herramientas

- PyTorch **≥ 2.7 con CUDA 12.8**. Es obligatorio en la RTX PRO 6000 y la RTX 5090, que son Blackwell.
- transformers, datasets, pandas, numpy, scipy, statsmodels y matplotlib.
- Para leer y escribir activaciones: nnsight o hooks nativos de PyTorch, a tu elección. Lo importante es una interfaz única: `get_keys(model, prompts, layer)` y `run_with_patched_key(model, prompts, layer, new_keys)`.
- Fija las versiones en `requirements.txt`.

### 4.5 GPU (en Hostinger)

| Uso | GPU | VRAM | Créditos/h |
|---|---|---|---|
| Depurar P0 | Colab gratis (T4) | 16 GB | 0 |
| Depurar, si Colab limita las sesiones | RTX 4090 | 24 GB | 42 |
| **Corridas reales (P1–P4, Ref)** | **RTX PRO 6000** | 96 GB | 70 |
| Plan B, si no hay PRO 6000 | RTX 5090 | 32 GB | 64 |

Los precios listados son "desde". El costo real puede variar según la configuración.

---

## 5. Arquitectura

### Parte A — construir el mapa (una vez por pareja)

1. **Etiquetado.** Correr ambos modelos sobre todos los hechos. Resultado: una tabla de hecho × modelo × acierto, más el log-prob de la respuesta.
2. **Extracción de llaves.** El estado oculto (residual stream) en el último token del sujeto, en todas las capas de la rejilla. Se guarda en disco en float16.
3. **Ajuste del mapa.** μ_A, μ_B, R y s para cada par (ℓ_A, ℓ_B), usando el split `fit`.
4. **Elección de capas** según §4.3.
5. **Chequeo de sanidad** (Hito 2): ver la condición para seguir en §8.

### Parte B — el sistema que responde (por pregunta)

1. **Receptor.** Corre normal. Se registra su respuesta y la señal de duda.
2. **Detector.** Decide si intervenir (ver abajo).
3. **Donante.** Procesa solo el texto hasta el sujeto y solo hasta la capa ℓ_A (salida temprana).
4. **Mapa.** ẑ_B = μ_B + s·R·(z_A − μ_A).
5. **Parche.** Se sustituye la llave del receptor en ℓ_B, en el último token del sujeto, y se recalcula su salida.
   - Primera versión: volver a correr el forward completo con el parche. Es más simple, y el costo se calcula de forma analítica (abajo).
   - Optimización opcional: recalcular solo de ℓ_B hacia arriba y solo los tokens posteriores al sujeto, con KV cache. Es correcto porque el modelo solo mira hacia atrás.
6. **Regla de aceptación (variante a comparar).** La respuesta parchada se queda solo si su probabilidad en el primer token es mayor que la de la respuesta original sin parche.

### Detectores a comparar

| Detector | Señal | Cuándo decide |
|---|---|---|
| G0 | Ninguna: interviene siempre | Antes de responder |
| G1 | Entropía, o la diferencia p1 − p2, en el primer token de la respuesta del receptor | Después de la salida del receptor |
| G2 | Sonda lineal (regresión logística) sobre la llave del receptor en ℓ_B, que predice si va a fallar. Se entrena con `fit` + `val`, nunca con `test` | A mitad del forward: una sola pasada |

Los umbrales de G1 y G2 se eligen en `val`.

### Costo extra (en FLOPs, aproximando ~2·P FLOPs por token)

Notación: n = tokens del prompt; n_antes = tokens hasta el sujeto (inclusive); n_después = n − n_antes; P = parámetros; L = capas; f = fracción de preguntas en las que dispara el detector.

```
G0:  costo_extra ≈ n_antes · P_A · (ℓ_A / L_A)  ÷  (n · P_B)

G1:  costo_extra ≈ f × [ n_antes · P_A · (ℓ_A / L_A) + n_después · P_B · (1 − ℓ_B / L_B) ]  ÷  (n · P_B)

G2:  costo_extra ≈ f × n_antes · P_A · (ℓ_A / L_A)  ÷  (n · P_B)     (más el costo despreciable de la sonda)
```

Reporta el costo analítico y la latencia medida.

---

## 6. Métricas

Todas se calculan sobre `test`, con las **mismas preguntas** con y sin intervención.

### Principales

- **Exactitud:** `acc_base` (receptor solo), `acc_sys` (con el sistema) y `Δacc = acc_sys − acc_base`, en puntos porcentuales.
- **Tasa de rescate:** casos fallo→acierto entre fallos de base. Se reporta también sobre el subconjunto de memorias oscuras.
- **Tasa de daño:** casos acierto→fallo entre aciertos de base.
- **Ganancia neta:** rescates − daños, en conteo absoluto.
- **Costo:** el costo extra analítico (§5) y la latencia medida.

### Del detector

- AUROC de la señal para predecir fallos.
- Tasa de disparo f, y precisión y recall con el umbral elegido.
- **Figura central:** costo extra (eje x) contra ganancia neta (eje y), moviendo el umbral. Va una curva por detector y los competidores como puntos.

### Controles (para probar que el efecto viene de la llave del donante)

- **Rotación aleatoria:** R ortogonal muestreada uniformemente (Haar), con la misma escala.
- **Rotación barajada:** R ajustada con las correspondencias de hechos permutadas.
- **Ruido:** sumar a la llave del receptor ruido aleatorio con la misma norma que ‖ẑ_B − z_B‖. Es el control clave, porque quizá basta con sacudir la llave para que el modelo se destrabe.
- **Otro sujeto:** la llave del donante para otro sujeto de la misma relación. Se espera la respuesta de ese otro sujeto, no un rescate.

### Competidores sin donante

- **Paráfrasis:** se le pregunta al receptor con la plantilla de paráfrasis.
- **3-shot:** tres ejemplos de la misma relación tomados de `fit`.
- Cada uno cuesta una pasada extra del receptor. Se ubican en la figura central.

### Techo

- **Detector oráculo:** interviene exactamente en los fallos reales de base.

### Memorias oscuras

Se aplican las tres pruebas del artículo a los fallos de `test`:
1. 3-shot.
2. Paráfrasis.
3. La respuesta correcta queda en primer lugar entre ≤ 50 respuestas de la misma relación, ordenadas por log-prob de la respuesta completa.

### Desgloses

- Si el donante sabe o no el hecho (**H3**).
- Por relación.
- Por popularidad (quintiles).
- Misma familia contra cruzada.
- Tamaño del donante (la pareja Ref contra las demás).

### Estadística

- McNemar sobre los resultados pareados (acierto/fallo de cada pregunta, con y sin intervención).
- IC 95% por bootstrap remuestreando **sujetos**, con 1,000 réplicas.

### Criterio de éxito (fijado antes de correr)

- **Mínimo:** la tasa de rescate queda claramente arriba de todos los controles, incluido el de ruido.
- **Bueno:** la ganancia neta es positiva y significativa (McNemar p < 0.05) con un costo extra < 10%.
- **Muy bueno:** le gana a la paráfrasis o al 3-shot con un costo igual o menor, o hay rescate significativo cuando el donante no sabe el hecho (H3).

---

## 7. Entorno y accesos

**Qué corre en cada lugar:**
- **Tú (sesión online):** código, pruebas unitarias en CPU (con tensores sintéticos o modelos diminutos si tu red alcanza Hugging Face), notebooks y análisis.
- **Ivenaccip:** corre los notebooks en Colab o en la GPU rentada, y sube los resultados a `results/` o te los pega.

**Secretos:**
- El token de Hugging Face se lee de la variable de entorno `HF_TOKEN`. En Colab, de Secrets: `from google.colab import userdata; userdata.get('HF_TOKEN')`.
- **Nunca** va en el código, en las salidas de los notebooks ni en commits.

**`.gitignore`:** `.env`, cachés de HF, `*.safetensors`, activaciones (`*.pt`, `*.npy` grandes) y `data/raw/`.

**Licencias:** antes del Hito 3, Ivenaccip debe aceptar en Hugging Face las licencias de Llama 3.1, Llama 3.2 y Gemma 2, con la misma cuenta del token.

**Blackwell:** la primera celda de los notebooks de GPU verifica `torch.cuda.get_device_capability()` y hace una multiplicación de matrices de prueba. Si falla, hay que instalar PyTorch ≥ 2.7 con cu128.

**Almacenamiento en la máquina rentada:**
- `HF_HOME` en disco persistente. Son ~75 GB de modelos; volver a descargarlos cuesta horas pagadas.
- Las activaciones se guardan en disco en float16.

---

## 8. Plan por hitos

**Hito 0 — Repo y datos (sin GPU)**
- Esqueleto del repo (§10), `requirements.txt` y `.gitignore`.
- Constructor de `facts.parquet`, plantillas (normales y de paráfrasis), calificación, localización del sujeto y splits.
- Pruebas unitarias de calificación, localización del sujeto en al menos 3 tokenizers, y mapa de Procrustes (que recupere una rotación sintética conocida).
- **Listo cuando:** las pruebas pasan, `facts.parquet` tiene ~10k hechos y el constructor es reproducible.

**Hito 1 — Pipeline de juguete P0 (Colab gratis)**
- Notebook `h1_toy_pipeline.ipynb` de principio a fin: etiquetado, llaves, mapa, barrido de capas grueso, transferencia, rescate con detector oráculo, y controles de rotación aleatoria y ruido.
- **Listo cuando:** corre con "Run all" en una T4 en menos de ~1 h y guarda resultados, y la rotación aleatoria queda cerca de 0. No hay umbral de exactitud para P0: son modelos muy chicos.

**Hito 2 — Reproducir el artículo en P1 (GPU)**
- Transferencia con capas elegidas en `val`, más controles.
- **Condición para seguir:** la transferencia cae cerca del rango del artículo (34–46%; como guía, ≥ ~30%) y los controles quedan ≤ ~3%. El artículo no publica la cifra exacta de P1, así que esto es una guía, no un objetivo exacto. Si queda muy por debajo, **se detiene todo y se depura**.

**Hito 3 — Rescate (GPU)**
- Detector oráculo en P1–P4 y Ref, con el desglose de si el donante sabe el hecho.

**Hito 4 — Detectores y costo (GPU)**
- G0, G1 y G2, la regla de aceptación y la figura central.

**Hito 5 — Controles, competidores y reporte (GPU + análisis)**
- Ruido y otro sujeto, paráfrasis y 3-shot, las tres pruebas de memoria oscura, los desgloses y la estadística.
- `REPORT.md` con figuras y la evaluación contra el criterio de éxito.

---

## 9. Presupuesto de GPU

**Saldo:** 2,563.12 créditos. Con la RTX PRO 6000 a 70 créditos/h son ~36 h.

| Hito | Tope (h) | Créditos aprox. |
|---|---|---|
| H0–H1 | 0 (Colab) | 0 |
| H2 | 4 | 280 |
| H3 | 8 | 560 |
| H4 | 4 | 280 |
| H5 | 7 | 490 |
| Margen | 5 | 350 |
| **Total** | **~28** | **~1,960** |

Los topes son estimados. Los ~600 créditos que sobran se reservan para un experimento posterior (Neuralese).

**Reglas:**
- Apagar la instancia cuando no esté calculando.
- Calcular las activaciones una sola vez y guardarlas.
- Procesar en lotes.
- Estimar el tiempo con ~1% de los datos antes de cada corrida larga.
- Si una fase va a pasar su tope, avisar **antes** de correrla.

---

## 10. Estructura del repo y formato de reportes

```
README.md
HANDOFF.md
REPORT.md                # Hito 5
requirements.txt
.gitignore
configs/
  pairs.yaml             # IDs de modelos por pareja
  relations.yaml         # plantillas y paráfrasis por relación
data/
  build_facts.py
  facts.parquet          # si pesa poco; si no, instrucciones para regenerarlo
src/latkeys/
  models.py              # carga y acceso a capas
  keys.py                # localizar el sujeto y extraer llaves
  mapping.py             # Procrustes, escala y controles (aleatoria, barajada)
  patching.py            # correr con la llave parchada
  scoring.py             # calificación y log-probs
  gates.py               # G0, G1, G2 y regla de aceptación
  metrics.py             # rescate, daño, AUROC, McNemar, bootstrap
  cost.py                # costo analítico
notebooks/
  h1_toy_pipeline.ipynb
  h2_replicate_p1.ipynb
  h3_rescue.ipynb
  h4_gates_cost.ipynb
  h5_controls_report.ipynb
results/<hito>/<pareja>/ # config.json, metrics.json, per_question.csv, figuras
tests/
```

**`per_question.csv` (una fila por pregunta y condición):**
`fact_id, pair, condition, relation, subject, popularity, base_correct, donor_correct, gate_score, fired, patched_correct, accepted, final_correct, n_pre, n_post, layer_a, layer_b`

**Reporte al cerrar cada hito** (en el PR o en el chat):
1. Qué se corrió: config, commit, GPU, tiempo y créditos gastados.
2. Tabla de métricas.
3. De 1 a 3 figuras.
4. Anomalías o dudas.
5. Siguiente paso propuesto.

---

## 11. Riesgos conocidos

- **Tokenización:** el último token del sujeto cambia según el tokenizer y los espacios iniciales. Es la primera fuente de bugs.
- **Modelos base:** tienden a seguir escribiendo después de la respuesta. Se mitiga con greedy, comparación por prefijo y alias.
- **Pocos datos útiles:** con un donante chico hay menos hechos que ambos saben (para `fit`) y menos fallos del receptor donde el donante acierta. Se mitiga con un `test` grande y muchas entidades poco populares.
- **Gemma-2:** detalles de atención (softcapping). Revisar la documentación.
- **Blackwell:** con un PyTorch viejo, los modelos no corren en la GPU.
- **Colab gratis:** corta sesiones. Hay que guardar avances y poder reanudar.
