# Hallazgos y decisiones del EDA

Registro para la defensa: qué encontramos, con qué números y qué decidimos por eso.
Se actualiza al cerrar cada paso del EDA. El detalle y el código están en `notebooks/01_eda.ipynb`.

## En 30 segundos

1. El dataset son **3.932 fotos laterales de 40 pozos** (86 tomas), después de limpiar. CAm-24 queda aparte como test de iluminación.
2. **Ningún pozo domina**: el mayor aporta el 5 %. El desbalance real es entre yacimientos: Cañadón León tiene el 70 % de las fotos.
3. **Yacimiento, pintura y resolución están mezclados**: Amarillo es casi todo rojo, y el contraluz y el 1080p son solo de León. Los resultados por estrato hay que leerlos cruzados.
4. Encontramos **78 fotos que decían ser laterales y eran diagonales**, cruzando la etiqueta con la orientación real de la cámara. Las sacamos.
5. Todo es reproducible: manifiesto congelado con su huella, versiones fijadas, semilla global y tests.

## Por qué rehicimos el EDA

El EDA anterior tenía problemas que cambiaban las conclusiones:

| Problema del EDA anterior | Qué hicimos |
|---|---|
| Incluía CAm-24, que era el 27,6 % del dataset y estuvo en el entrenamiento del modelo viejo | CAm-24 queda afuera del análisis y del entrenamiento; se usa solo como test de iluminación |
| Incluía frontales y diagonales | Solo laterales, como decidió el equipo con el profesor |
| Concluía "es el ángulo, no la escala" midiendo el tamaño solo donde el modelo viejo detectó | No se afirma nada del tamaño hasta tener las cajas anotadas (sesgo de supervivencia) |
| Contaba duplicados solo por huella idéntica | Se miden casi duplicados por distancia entre huellas (paso 4) |
| Chequeos de calidad que no detectaban nada ("el 2 % peor" siempre da 2 %) | Umbrales fijos por resolución (paso 5) |
| Usaba "contraluz" como si fuera un color de pintura | Se trata como pintura desconocida |

Antecedente clave: el modelo viejo daba **mAP50-95 de 0,853 sin servir**, porque había cuadros del mismo clip en train y en validación (fuga de datos). Por eso todo el diseño gira alrededor de cortar por pozo.

## Paso 0 — Reproducibilidad

| Qué | Cómo |
|---|---|
| Entorno | uv + Python 3.12, 8 dependencias con versión exacta en `pyproject.toml` |
| Datos | Manifiesto congelado en `data/raw/` (fuera de git), con su sha256 en `src/config.py`. Si cambia, el código se frena |
| Aleatoriedad | Semilla global 42 |
| Portabilidad | Las rutas del manifiesto son de la máquina de Bruno; `AIB_DATOS` dice dónde están las fotos en cada máquina |
| Verificación | Se borró el entorno y se reconstruyó desde cero con `uv pip install -e .`; los tests pasan |

## Paso 1 — Carga y contrato de datos

- **Contrato:** valores permitidos, rangos, 27 columnas obligatorias sin faltantes, que nadie tenga etiqueta todavía, y que cada toma pertenezca a un solo video, vista y pozo.
- **Resultado:** dentro del alcance el contrato se cumple completo. En el manifiesto completo, el único error era la vista `diagnali` (50 fotos de P13, mal escrito).
- **Las 4.010 fotos laterales existen, abren y tienen la resolución declarada.** No hubo que descartar ninguna por archivo roto.

## Paso 2 — Coherencia de las etiquetas

El contrato dice si los valores son válidos; este paso verifica si son **verdaderos**, cruzándolos con datos independientes.

| Chequeo | Hallazgo |
|---|---|
| Vista contra orientación del gimbal | Izquierda y derecha a 176° entre sí y cada lateral a ~90° del frente: la gran mayoría coincide |
| Fotos que no son laterales | **78 fotos**: las 18 primeras de A07 (el dron estaba girando desde una diagonal, de 33° a 58°) y la toma entera de P10 izquierda c1 (a 47°, una diagonal). **Confirmadas a ojo** |
| Lado invertido | **6 tomas (290 fotos)** filmadas desde el lado contrario al que dice su nombre. Son laterales; solo está mal el nombre |
| Franja contra hora | 40 fotos de A09 dicen "mañana" y son de las 12: el video empezó 11:58. La franja es la de **inicio del video** |
| Tiempos | La hora de cada foto coincide con el inicio del video más su segundo, con 1,6 s de diferencia como máximo |
| Coordenadas | Las coordenadas del nombre de cada carpeta son **la posición del dron, no la del equipo** (en 11 pozos la distancia da 0 m). No sirven para medir distancia al AIB, y no se publican |
| Sin referencia | 10 pozos (550 fotos) no tienen toma frontal; se revisan a ojo en el paso 5 |

**Por qué importa:** si una "lateral" es en realidad una diagonal, el modelo aprende de algo que el proyecto declaró fuera de alcance, y las métricas por vista mienten.

## Paso 3 — Inventario y estructura

| | EDA anterior | Ahora |
|---|---|---|
| Pozo que más aporta | 27,6 % | **5,3 %** |
| Mayor / menor | 94 veces | **5 veces** |
| Índice de Gini (0 parejo, 1 uno solo) | — | **0,28** |

- **Por yacimiento:** Cañadón León 2.770 fotos (70 %, 25 pozos), Cañadón Amarillo 962 (25 %, 12 pozos), Fernández Oro 200 (5 %, 3 pozos).
- **Mezclas:** Amarillo es casi todo rojo (9 de 12 pozos), León mayormente óxido (15 de 25); los 5 pozos a contraluz y las 510 fotos en 1080p son todos de León.
- **Lados:** parejos en total (1.940 izquierda, 1.992 derecha); 16 pozos tienen un solo lado. No afecta al detector, que voltea las fotos al entrenar.
- **Tomas por pozo:** de 1 a 4. Anotar la misma cantidad por toma haría pesar más a los pozos con más tomas.

## Análisis previo: cuántas fotos anotar

Hecho antes de empezar el EDA, sobre las 4.010 laterales; se confirma en el paso 4.

- Dos fotos consecutivas de una toma difieren en **2 bits de 64** en la huella perceptual; dos fotos de pozos distintos, en **30**.
- Considerando repetidas las que difieren en 4 bits o menos, cada toma tiene **unas 14 fotos realmente distintas**.
- Anotar todo serían ~24 h, casi todo fotos repetidas; 12 a 15 por toma, 6 a 8 h. Estimación propia: 10 s por caja revisada y 40 s por caja dibujada.
- Lo que más le aporta al modelo es la variedad **entre** tomas, pozos y condiciones, no más cuadros de la misma toma.

## Decisiones tomadas

| Fecha | Decisión | Por qué |
|---|---|---|
| 28/10/2026 | EDA solo de laterales y sin CAm-24 | Alcance del proyecto; CAm-24 es el test de iluminación y no puede influir en ninguna decisión |
| 28/10/2026 | Split por pozo, 60/20/20 (24/8/8 pozos), estratificado por yacimiento y pintura, con semilla | Es lo único que mide si el modelo anda en un equipo que nunca vio. Estratificar asegura que los tres conjuntos tengan los mismos tipos de pozo |
| 28/10/2026 | Lista para anotar priorizada por toma: primero 15, después el resto | Ninguna opción desperdicia trabajo; se decide con la curva de aprendizaje |
| 29/10/2026 | Sacar las 78 fotos que no son laterales | Son diagonales, confirmadas a ojo |
| 29/10/2026 | Corregir el lado de las 6 tomas invertidas y la vista `diagnali` | Errores de etiqueta. Se corrige en código: el manifiesto congelado no cambia |

## Pendientes

- Decidir si la muestra para anotar se reparte por toma o por pozo (paso 10).
- Revisar a ojo los 10 pozos sin toma frontal (paso 5).

## Preguntas probables en la defensa

- **¿Por qué no usan todas las fotos?** Porque las de una misma toma son casi idénticas: anotarlas no agrega información y hace pesar más a algunas tomas. Lo medimos con la huella perceptual.
- **¿Cómo saben que no hay fuga de datos?** El corte es por pozo y un test verifica que ningún pozo, video ni toma aparezca en dos conjuntos.
- **¿Por qué sacaron CAm-24?** Porque es un único equipo filmado a distintas horas y con distintos cielos: sirve para aislar el efecto de la luz, siempre que el modelo no lo vea al entrenar.
- **¿Cómo saben que las etiquetas de vista están bien?** Las cruzamos con la orientación real de la cámara que graba el dron, y las dudosas las miramos a ojo.
- **¿Por qué modificaron datos?** No modificamos el manifiesto: las correcciones están en código, documentadas, y el archivo original conserva su huella.
