# HANDOFF — Qué cambió tras leer las fuentes (2026-12-04)

Fuentes leídas: el artículo de *Plato's Key* completo, un hilo de X donde Vivien Cheng contesta preguntas,
y tres artículos del grupo GLADIA (arXiv 2209.15430, 2311.00664 y 2602.06205).

Contexto mínimo: replicamos *Plato's Key* (pasar la "llave" de un modelo a otro con una rotación y una
escala) en siete parejas, y probamos si un modelo chico rescata fallos de uno grande. La réplica
reproduce; el rescate no se sostiene. Hay un segundo artículo planeado sobre un espacio común entre
modelos (HANDOFF 2).

## 1. Antes y después

| Tema | Lo que sabía antes | Lo que sé ahora |
|---|---|---|
| Parejas compartidas con el artículo | Solo P1 (Qwen 1.5B → 7B): 36.7% aquí, 43% allá | Son tres. P5 (Qwen 7B → 14B): 39.4% contra 45%. P2 (Llama 3B → 8B): 51.2% contra 45%. La diferencia no va en una sola dirección |
| Retención frente a la llave propia | Aquí 40–89% | Allá la mediana es 73% (60–93%). La nuestra es ~61%, y Granite → Gemma (40%) queda fuera de su rango |
| Sentido de las parejas del artículo | No lo había revisado | Muchas van de grande a chico. Sus 2,600 fallos se juntan de las 20 parejas |
| Controles en memorias oscuras | "Ninguno pasa de 1.1%" | El artículo no dice cuáles son, en qué parejas ni en qué capas. Sigue sin conciliarse con nuestro 3–21% |
| Conjunto de ajuste del mapa | Hechos que ambos modelos saben | Confirmado. "Menos de 5,000" es probablemente el tamaño de su split de entrenamiento |
| Espacio común entre modelos | El artículo no lo propone | Lo plantea como pregunta abierta en su Figura 6 (rotación y escala por modelo, 12 modelos, sin cifras) y como trabajo futuro |
| Compresión | 256 componentes retienen 74%; 512, 87% | Rejilla completa: 16 → 4%, 32 → 13%, 64 → 35%, 128 → 57%, 1,024 → 90%. Método: PCA por modelo, se ajusta el mapa, y el resto de componentes del receptor se fija en su media |
| Encadenar A → B → C | Retiene 99% | 40 de 47 cadenas ≥ 95%, ninguna < 92%, medido en hechos que los tres modelos saben |
| Código y datos | No publicados | Confirmado: "solo el blog por ahora". No nombran el conjunto de datos |

## 2. Lo que aportan los tres artículos

- **Representaciones relativas (2209.15430).** Describe cada punto por su parecido con anclas. No tiene
  camino de vuelta al espacio del modelo, así que **no sirve para parchear** un modelo congelado. Solo
  sirve como medida de similitud. Unas 1,000 anclas bastan y elegirlas al azar funciona.
- **Traducción por alineación semántica (2311.00664).** Estandariza cada dimensión antes de rotar y lo
  deshace después; nosotros usamos una sola escala global. Es una ablación barata. La rotación es estable
  con pocas anclas; el mapa lineal libre se vuelve inestable cuando las anclas se acercan a la dimensión.
- **Multi-Way (2602.06205).** Procrustes generalizado para M modelos. El espacio común rinde casi igual
  que los mapas por pareja, mejora las parejas débiles, y un modelo nuevo entra ajustando un solo mapa.
  Probado solo en codificadores de visión y texto, con sondeo y recuperación.

## 3. Consecuencias

**Para el reporte actual (ya aplicadas, commit `8de7819`):**
- El reporte y el correo hablan de tres parejas compartidas.
- No apareció ningún error de montaje. El rescate falla por la pregunta: probamos solo de chico a grande,
  donde el donante sabe pocos de los hechos que el receptor falla.

**Para el segundo artículo (pendientes):**
- Corregir el HANDOFF 2: el artículo sí plantea el espacio común, y *Multi-Way* ya tiene el método.
- La hipótesis U1 (el común conserva ≥ 90% del mapa directo) probablemente se cumple sin sorpresa.
- Lo que queda libre: medirlo con llaves en modelos de lenguaje, la baja dimensión, cuántos hechos
  necesita un modelo nuevo y los dos sentidos.
- Prueba nueva que sugiere *Multi-Way*: ver si el espacio común mejora Granite → Gemma.
- La alternativa de anclas del HANDOFF 2 queda descartada como constructor.
- Riesgo: los propios autores lo listan como siguiente paso.

## 4. Lo que corregí de mí mismo

Dije que el conjunto de "ambos saben" del artículo parecía 5 a 10 veces mayor que el nuestro. No hay base:
con 8,800 hechos en total, sus tasas de acierto se ven parecidas a las nuestras.

## 5. Lo que no está verificado

- El artículo y dos de los PDF (2209.15430 y 2311.00664) los leí por extracción dirigida, no línea por
  línea. *Multi-Way* lo leí directo hasta la página 9, sin apéndices.
- Que el artículo use PopQA es una inferencia (coinciden las 16 relaciones).
- No leí *Latent Cache Flow* (citado en el hilo: 256 dimensiones como punto óptimo) ni el artículo de
  memorias oscuras (arXiv 2503.15299).
