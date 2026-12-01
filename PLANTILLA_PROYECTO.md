# Plantilla de proyecto: de la pregunta al veredicto

Estructura que siguió el Experimento 5 (réplica y extensión de *Plato's Key*), lista para copiar a otro
proyecto. Cada bloque dice qué va ahí y, en cursiva, cómo quedó en este proyecto.

El orden importa: los bloques 1 a 7 se escriben **antes** de correr nada (son el handoff), el 8 se llena
mientras se corre, y los 9 a 14 son el reporte.

## Antes de correr (el handoff)

### 1. Punto de partida

- Qué muestra el trabajo base, con sus cifras.
- Qué **no** publica (plantillas, calificación, controles, código). Eso lo tendrás que decidir tú y es de
  donde saldrán las diferencias al final.

*Plato's Key: una rotación más una escala deja que un modelo use la "llave" de otro; transferencia de
34–46%; no publica plantillas, regla de calificación ni cómo arma los controles.*

### 2. Pregunta principal

Una sola frase, que se pueda contestar con sí o no.

*¿Un modelo chico puede servir de parche barato para que uno grande recupere hechos que tiene guardados
pero no logra decir?*

### 3. Hipótesis

Dos a cinco, numeradas. Cada una debe poder salir falsa y decir contra qué se compara.

*H1: el donante chico rescata por encima de todos los controles, incluido el de ruido. H2: interviniendo
solo cuando un detector indica duda, la ganancia neta es positiva con costo extra < 10%. H3: hay rescate
aun cuando el donante no sabe el hecho.*

### 4. Criterio de éxito, fijado antes de correr

Tres escalones (mínimo, bueno, muy bueno), con umbrales numéricos. Es lo que evita mover la portería
cuando llegan los resultados.

*Mínimo: rescate claramente arriba de todos los controles. Bueno: ganancia neta significativa con costo
< 10%. Muy bueno: le gana a la paráfrasis o al 3-shot, o se cumple H3.*

### 5. Fuera de alcance

Lo que no se va a tocar, para no desviarse.

*Fine-tuning, edición de pesos, modelos instruct o chat, razonamiento de varios saltos.*

### 6. Montaje y medición

- **Decisiones tomadas:** modelos (con revisión fija), datos, splits, método, herramientas, GPU.
- **Métrica principal** y cómo se califica una respuesta.
- **Controles:** qué descarta cada uno. Incluye siempre uno que mida el ruido del propio procedimiento.
- **Competidores:** la alternativa barata contra la que tu método tiene que ganar.
- **Techo:** lo máximo que podría dar el método en el mejor caso.
- **Estadística:** intervalos, unidad de remuestreo, número de semillas.

*Siete parejas de modelos base; 12,208 hechos de PopQA con splits por sujeto; controles de rotación
aleatoria, rotación barajada y ruido de igual norma, con 5 semillas; competidores: paráfrasis y 3-shot;
techo: detector oráculo; IC 95% por bootstrap sobre sujetos.*

### 7. Plan por hitos, de barato a caro

Cada hito tiene una condición de "listo" y, cuando aplica, una condición para seguir o detenerse.

| Hito | Qué hace | Para qué sirve |
|---|---|---|
| 0 | Repo, datos y pruebas, sin GPU | Que el código esté probado antes de gastar |
| 1 | Pipeline completo en modelos de juguete, gratis | Encontrar errores de protocolo baratos |
| 2 | Reproducir el resultado del trabajo base | **Puerta:** si no reproduce, se detiene y se depura |
| 3 | El experimento propio | Contesta la pregunta principal |
| 4 | Análisis que dependen del 3 | Se salta si el 3 ya lo acota |
| 5 | Controles restantes, competidores y reporte | Cierre |
| 6 | Expansión (otra escala, otros modelos) | Solo después de cerrar |

Reglas de trabajo que acompañan el plan:

- Qué decide quien programa y cuándo debe parar a preguntar (*modelos, métricas, controles, criterio de
  éxito y presupuesto no se cambian sin preguntar*).
- Presupuesto de cómputo por hito.
- Formato de reporte por hito: qué se corrió, tabla de métricas, figuras, anomalías, siguiente paso.

## Mientras se corre

### 8. Registro de cambios al protocolo

Cada cambio acordado, con su motivo y el dato que lo provocó. Va al reporte tal cual.

*Tras el Hito 1: ajustar el mapa con todos los hechos de `fit`; controles con 5 semillas; el sujeto de
intercambio nunca tiene una "respuesta por defecto". Tras el Hito 3: saltar el Hito 4 porque el oráculo
ya quedaba fuera del criterio.*

## El reporte

### 9. Resumen, idea, hipótesis y montaje

Los bloques 1 a 6 condensados, más un párrafo con **lo que el trabajo base no especifica y tuviste que
elegir**.

### 10. Resultados, en este orden

1. Lo que reproduce del trabajo base (da credibilidad a todo lo demás).
2. El resultado principal, contra los controles.
3. Dónde ocurre el efecto (el desglose que lo explica).
4. Análisis secundarios.
5. Competidores y costo.

*Transferencia 25–51% con controles < 1%; rescate con ventaja < 1 punto sobre el ruido; el rescate ocurre
donde el donante sabe el hecho; memorias oscuras 26–34% de los fallos; paráfrasis y 3-shot recuperan
6–14% contra 2–3% de la llave.*

### 11. Veredicto de cada hipótesis

Una tabla: hipótesis, veredicto, la cifra que lo sostiene. Después, dos o tres frases con la explicación
más simple del resultado.

*H1, H2 y H3 no se sostienen. Explicación: la llave rescata uno de cada cinco hechos que el donante sabe,
y un donante chico sabe pocos de los que el grande falla; el producto es ~1% de los fallos.*

### 12. Diferencias que no logramos conciliar

Cada diferencia con el trabajo base: su cifra, la tuya, y qué probaste para explicarla. Sin atribuir
culpa.

### 13. Preguntas para los autores

Una pregunta concreta por diferencia.

### 14. Límites y reproducibilidad

Qué no generaliza; versiones, hardware, horas de cómputo y qué archivo regenera cada tabla y figura.

## La comunicación

Correo corto a los autores: qué hiciste y el enlace; dos o tres resultados; las diferencias, cada una con
su pregunta; qué piensas hacer después; el reporte como adjunto.

## Lo que conviene repetir

- **Un control de "no hacer nada".** Repetir la corrida sin intervenir mostró cuánto cambia la respuesta
  solo por ruido numérico.
- **Revisar las respuestas por defecto.** Los controles acertaban 3–7% por tasa base hasta que se
  excluyeron.
- **Probar el protocolo en modelos de juguete.** Los tres cambios al protocolo salieron del Hito 1, que
  fue gratis.
- **Tablas y figuras generadas desde los resultados,** nunca copiadas a mano.

## Lo que conviene hacer distinto

- **Guardar las activaciones fuera de la instancia** antes de destruirla; aquí hay que recalcularlas.
- **Estimar tiempo y disco con una corrida al 1%** antes de la corrida completa; las estimaciones a ojo
  quedaron cortas varias veces.
- **Un archivo de resultados por pareja,** para no topar con límites de tamaño al transferirlos.
