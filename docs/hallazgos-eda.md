# Hallazgos y decisiones del EDA

Registro para la defensa: qué encontramos, con qué números y qué decidimos por eso.
Se actualiza al cerrar cada paso del EDA. El detalle y el código están en `notebooks/01_eda.ipynb`.

## En 30 segundos

1. El dataset son **3.932 fotos laterales de 40 pozos** (86 tomas), después de limpiar. CAm-24 queda aparte como test de iluminación.
2. **Ningún pozo domina**: el mayor aporta el 5 %. El desbalance real es entre yacimientos: Cañadón León tiene el 70 % de las fotos.
3. **Hay unas 1.200 fotos realmente distintas sobre 3.932**: las de una misma toma son casi iguales, y entre pozos no hay escenas repetidas.
4. **Las condiciones están mezcladas**: Amarillo es casi todo rojo y casi solo de mañana; el mediodía es casi todo 1080p; cada cielo se grabó en pocos días. Con los 40 pozos no se aísla el efecto de la luz: por eso el estudio de luz y clima es CAm-24.
5. **La etiqueta "llovizna" la confirma la estación local solo en 4 de 20 tomas.** No se puede afirmar robustez a la llovizna con estos datos.
6. Encontramos **78 fotos que decían ser laterales y eran diagonales**, cruzando la etiqueta con la orientación real de la cámara. Las sacamos.
7. **Hay dos diseños de yugo, uno por zona**: eso explica por qué el modelo actual falla en León aun con yugos rojos. Y el yugo es chico: a 640 px queda en 13 px.
8. **Se anotan las 3.932 fotos en un orden que aguanta cortar antes**: acuerdo entre los dos, después val y test, al final train. Test sin pre-anotación del modelo viejo.
9. Todo es reproducible: manifiesto congelado con su huella, versiones fijadas, semilla global y tests.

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

## Paso 4 — Calidad de datos: faltantes y casi duplicados

**Faltantes: ninguno es al azar y no se imputa nada.** Cada hueco tiene una causa conocida y ninguna de esas columnas entra al modelo (el detector solo recibe la imagen).

| Columnas | % | Causa |
|---|---|---|
| `iso`, `shutter`, `fnum`, `ev` | 13 % | Son exactamente las 510 fotos en 1080p: esos videos no graban la exposición. Estructural |
| `pintura_h/s/v` y afines | 3,1 % | Todo el pozo P09: tiene color asignado pero no la medición |
| `yolo_*` | 37,3 % | El modelo viejo no detectó. Es información, no error: 0 % en Amarillo, 51 % en León, 68 % a la tarde, 77 % con cielo despejado |
| `pintura_v_relativo` | 100 % | Nunca se calculó, aunque el diccionario del EDA anterior decía que estaba completa |

**Casi duplicados** (huella perceptual de 64 bits; 0 = idéntica):

| Par de fotos | Distancia mediana | Casi duplicados (≤ 4 bits) |
|---|---|---|
| Misma toma | 11 | 13.260 pares |
| Mismo video, otra toma | 32 | 0 |
| Mismo pozo, otro video | 30 | 41 |
| **Pozos distintos** | **30** | **0** (mínimo: 7) |

- **Entre pozos distintos no hay ninguna escena repetida.** Los pares más parecidos se miraron a ojo: son escenas distintas. Si la misma escena apareciera con dos códigos de pozo, cortar por pozo no evitaría la fuga. Queda verificado por un test.
- Dos tomas del mismo video (los dos lados del equipo) están tan lejos entre sí como dos pozos distintos: desde cada lado se ve otro fondo.
- **Hay unas 1.200 fotos realmente distintas sobre 3.932**: una mediana de 12 por toma, y 59 de 86 tomas tienen menos de 15.
- Matiz: la huella mira la foto entera y el yugo es el 2,5 % del cuadro, así que casi no registra su posición. Por eso el muestreo para anotar se reparte a lo largo de la carrera.

**Clima:** las mediciones están a 75 s de cada foto (Tempest, mediana). Pero **en Fernández Oro la estación está a más de 20 km**: el clima de esas fotos describe la zona, no el pozo. La altura del dron es relativa al despegue, no al suelo: en Amarillo da negativa y no se compara entre yacimientos.

## Paso 5 — Calidad de imagen

**No hay fotos inservibles, y no se saca ninguna.** Lo que las métricas marcan como "malo" son condiciones reales del campo.

| Marca (umbral fijo) | Fotos | Qué son, mirando las fotos |
|---|---|---|
| Nitidez baja (Laplaciano < 500 a 960×540) | 10 (7 pozos) | Bruma o polvo, poco detalle o el foco algo corrido. En el recorte, **el yugo se reconoce en todas** |
| Contraluz (> 5 % de píxeles casi negros) | 4 (P10) | Sol de frente: el equipo queda como silueta |
| Destello (> 2 % de píxeles casi blancos) | 9 (una toma de P13) | Sol entrando en la lente. **El modelo viejo no detectó el yugo en ninguna** |
| Oscuras o sobreexpuestas en general | 0 | Brillo medio de 93 a 186 sobre 255 |

- **Por qué no se sacan:** son condiciones que el modelo va a encontrar en producción, y en algunas es donde falla el modelo actual. Sacarlas dejaría un test más fácil que la realidad. Quedan marcadas para medir el recall en cada condición.
- **Cómo se eligieron los umbrales:** mirando las fotos de los extremos, recortadas alrededor del yugo en la foto original. El Laplaciano mide cuánto detalle tiene la foto, no si está movida: una foto con bruma da bajo aunque esté enfocada.
- **Corrección técnica:** la nitidez del manifiesto estaba medida sobre la foto achicada 4 veces (una 4K a 960×540 y una 1080p a 480×270). Se recalculó con todas a la misma escala. En la práctica la diferencia resultó chica (medianas de 1.934 y 1.897).
- **Los 10 pozos sin toma frontal son laterales** (revisión a ojo de sus 12 tomas, incluidas P07 y P24, que generaban duda).

**Para la guía de anotación:** en P08 aparece una pieza que se puede confundir con un yugo, aunque hay uno solo; en E02 hay dos piezas rojas sobre el vástago. Hay que definir cuál es el yugo y cuáles son distractores. E03 (Fernández Oro) tiene de fondo un monte frutal, distinto de la estepa del resto.

## Paso 6 — Condiciones de luz y clima

**Las asociaciones se miden por toma, no por foto:** las 40 fotos de una toma comparten hora y cielo, y medidas por foto la misma condición se cuenta 40 veces.

**Las condiciones están muy mezcladas** (V de Cramér: 0 es nada de relación, 1 es que una determina la otra):

| Par | V | Qué significa |
|---|---|---|
| Franja – resolución | **0,95** | Las 12 tomas 1080p son todas del mediodía, y 12 de 13 del mediodía son 1080p. No se separa la luz del mediodía de la resolución |
| Franja – cielo | **0,74** | "Despejado" solo a la tarde (y un solo día), "mayormente despejado" solo a la mañana, la llovizna sobre todo al mediodía |
| Cielo – yacimiento | 0,50 | Cañadón Amarillo nunca tiene cielo despejado |
| Pintura – franja | 0,18 | La única sin relación significativa (p = 0,23) |

Además, **Cañadón Amarillo es casi solo de mañana** (21 de 22 tomas).

**La "llovizna" casi no es llovizna.** La etiqueta de cielo viene de Open-Meteo, un modelo meteorológico de grilla gruesa. De 20 tomas etiquetadas como llovizna, **solo 4 tienen lluvia medida** por la estación del yacimiento, y es mínima (0,025 mm). Las otras 16 marcan 0 mm, con humedad de día despejado y radiación solar alta. En cambio, **CAm-24 tiene 240 fotos laterales con lluvia medida**.

**Conclusión fuerte para la defensa:** con los 40 pozos no se puede aislar el efecto de la luz ni del clima. Esto confirma **con datos** la decisión de usar CAm-24 (el mismo equipo filmado a distintas horas y con lluvia medida) como estudio controlado de luz y clima. Los resultados por franja o cielo del test general se reportan sin atribuir causas.

## Paso 7 — El objeto: el yugo

Todavía no hay cajas anotadas: se usan las detecciones del modelo viejo, con dos cuidados. **Sesgo de supervivencia** (solo existen donde detectó, el 63 %) y **detectar no es acertar** (ver P19).

**Dos diseños de yugo, que coinciden con el yacimiento** (mosaico con un recorte por pozo):

- Amarillo y Fernández Oro: barra portadora con **lazos de cable en U** arriba de una pieza roja.
- León: **bloque compacto rectangular**, sin lazos a la vista.
- E02: variante con cable negro y **dos piezas rojas**.

Esto explica por qué el modelo viejo, entrenado con pozos de Amarillo, falla en León aun con yugos rojos: **no es el color, es otro diseño.** Como el diseño coincide con el yacimiento, estratificar el split por yacimiento ya pone los dos diseños en train, validación y test.

**"Contraluz" no era un color.** Mirando los 5 pozos así etiquetados en cada una de sus tomas, con luz normal el yugo es óxido; el contraluz es de algunas tomas (P19 se ve normal en tres y como silueta en una). **Se pasan a óxido.** Queda: rojo 16 pozos, óxido 24.

**El modelo viejo tiene falsos positivos:** en P19 (mañana, derecha) detectó una pieza redonda roja y verde, no el yugo.

**Tamaño** (relativo al ancho; el diccionario del manifiesto se equivoca: en 1080p `yolo_lado_px` no está en píxeles del 4K):

| Yacimiento | % del ancho | px a 640 | px a 1280 |
|---|---|---|---|
| León | 2,1 % | **13,5** | 27 |
| Amarillo | 2,4 % | 15,5 | 31 |
| Fernández Oro | 3,6 % | 23 | 46 |

A la entrada por defecto de YOLO, el yugo de León queda en 13 px: **la resolución de entrada es la decisión técnica más importante.** Y como se mide solo donde detectó, el tamaño real es probablemente menor.

**Posición** (`yolo_x` y `yolo_y` son el centro de la caja, no la esquina; se comprobó con los datos): el 93 % de los yugos está centrado en horizontal (entre 0,45 y 0,55 del ancho); en vertical recorre toda la altura según la carrera. **Riesgo de atajo:** el modelo puede aprender "el yugo está en el centro", así que hacen falta aumentaciones de posición. Hay 24 fotos con el yugo pegado al borde (probablemente cortado).

## Paso 8 — El modelo actual como referencia

Las tasas se dan con **intervalo de confianza del 95 % remuestreando pozos** (no fotos), como pide la definición para evaluar. Tres advertencias: es el **mejor caso** del modelo (1536 px, con reintentos a otras escalas; producción usa 640), puede estar **inflado en Amarillo** (se entrenó con pozos de ahí que podrían ser A01 a A13) y **detectar no es acertar**.

| | Detecta | IC 95 % (por pozo) |
|---|---|---|
| Global | 63 % | — |
| Cañadón Amarillo | 100 % | 100 a 100 |
| **Cañadón León** | **49 %** | 42 a 58 |
| Fernández Oro | 73 % | 34 a 100 (3 pozos) |

**Paradoja de Simpson con la pintura:** con todos los pozos, el modelo parece detectar mejor el rojo (75 %) que el óxido (55 %). **Dentro de León la ventaja del rojo desaparece** (41 % contra 51 %; los intervalos se superponen porque hay solo 5 pozos rojos). El "efecto del color" era el efecto del yacimiento: Amarillo es casi todo rojo y ahí detecta todo.

**La franja sí afecta dentro de León:** 68 % de mañana, 54 % al mediodía, **25 % a la tarde**. Es la mejor evidencia de que la luz afecta, aunque sigue mezclada con cielo y día.

**Detectar no es acertar.** En 48 detecciones al azar (16 por yacimiento), mirando la caja: Amarillo 16 de 16; León 14 de 16 (una válvula y una dudosa); Fernández Oro 14 de 16, y **en E02 el modelo duda entre las dos piezas rojas**. Alrededor del 90 % cae sobre la pieza esperada; es una estimación gruesa.

**Consecuencias:** la comparación contra el modelo actual se hace con cajas anotadas, no con su tasa de detección; si se usan sus cajas para pre-anotar se revisan todas; y el objetivo "mejora significativa en León" apunta justo donde detecta menos de la mitad.

**Error corregido en este paso:** `yolo_x` y `yolo_y` son el **centro** de la caja, no la esquina. Tomadas como esquina, 122 cajas quedarían fuera de la foto. Se corrigieron los recortes de los pasos 5 y 7 y el análisis de posición (el número de yugos pegados al borde pasó de 42 a 24).

## Paso 9 — Split

**Decidido:** 24 pozos para train, 8 para validación y 8 para test, cortando por pozo. CAm-24 aparte.

| Conjunto | Pozos |
|---|---|
| train (24) | A01, A02, A03, A04, A05, A11, A12, E01, E03, P04, P06, P08, P10, P12, P13, P14, P19, P20, P22, P23, P24, P25, P26, P27 |
| val (8) | A06, A08, A09, P02, P03, P11, P16, P21 |
| test (8) | A07, A10, E02, P01, P05, P07, P09, P15 |

**Cómo se hizo:**

1. **Cuotas por estrato** (yacimiento × pintura) con el método de **restos mayores**: cada estrato se reparte 60/20/20, se da la parte entera y los pozos que sobran van a los pares con mayor resto hasta completar 24/8/8.
2. **E02 fijo en test**, para poder medir Fernández Oro (se reporta aparte: es un solo pozo).
3. Con semilla 42 se generan **1.000 repartos** que respetan las cuotas y se elige el de menor **desbalance** (cuánto se aleja cada conjunto del total en franja, fotos y lados). **El elegido tiene 0,28; un sorteo simple, 0,90.**

**Resultado:**

| | Train | Val | Test |
|---|---|---|---|
| Fotos | 2.390 (61 %) | 850 (22 %) | 692 (18 %) |
| Mañana / mediodía / tarde | 56 / 14 / 30 % | 55 / 16 / 28 % | 57 / 14 / 29 % |
| Fuga (pozo, video, toma) | 0 | 0 | 0 |

La franja quedó casi idéntica en los tres conjuntos sin estratificar por ella.

**Lo que hay que tener presente:** test tiene más rojo (4 de 8 pozos, 52 % de sus fotos, contra 32 % en train); validación no tiene pozos de Fernández Oro; test no tiene Amarillo con óxido. No sesga la comparación entre modelos, porque se miden sobre los mismos pozos.

**Regla:** el test general no se mira hasta el final. Ningún hiperparámetro ni umbral se elige con él. La asignación se guarda en `data/processed/split.csv` y se regenera igual con el código y la semilla; un test lo verifica.

## Paso 10 — Lista de anotación

**Decidido:** se anotan las 3.932 fotos, en un orden que deja un dataset útil aunque se corte antes de terminar.

| Grupo | Fotos | Quién | Pre-anotación |
|---|---|---|---|
| Acuerdo | 60 | los dos, por separado | no |
| Validación | 841 | alternado | sí (544 con caja del modelo viejo) |
| Test | 680 | alternado | **no** |
| Train | 2.351 | alternado | sí (1.442 con caja) |

Cada uno anota **1.936 fotos** más las 60 de acuerdo.

**Cómo se ordena:**

1. **Acuerdo primero.** 60 fotos, 20 por yacimiento, de 28 pozos, con casos difíciles a propósito: 2 a contraluz, 2 con destello, 2 de nitidez baja y 7 de E02 (el pozo con el elemento que se confunde con el yugo). Sirven para medir cuánto coinciden nuestras cajas y alinear el criterio antes de repartirnos el resto.
2. **Después val y test, al final train.** Sin evaluación completa no se puede medir nada; train sirve aunque quede a medias.
3. **Dentro de cada toma:** primero un extremo de la carrera, después el otro, y así siempre la foto más lejos de las ya elegidas. Las casi duplicadas (dHash ≤ 4) van al final.
4. **Los pozos van intercalados** (la primera de cada pozo, la segunda de cada pozo, ...). Si se corta en cualquier punto, todos los pozos del conjunto tienen la misma cantidad de fotos (±1).
5. **Anotador alternado foto por foto** dentro de cada pozo: los dos vemos todos los pozos, y una diferencia de criterio no queda pegada a un pozo.

**El modelo viejo como ayuda, no como verdad.** En train y val sus cajas se cargan como sugerencia y se corrigen a mano. En test se anota desde cero, porque la referencia de test no puede salir del modelo que queremos superar. El riesgo es el **anclaje**: aceptar una caja mala porque ya está dibujada. Por eso el acuerdo se hace sin pre-anotación y sirve de control.

**Archivos** (en `data/processed/anotacion/`, fuera de git porque tienen las rutas con coordenadas):

- `anotar.csv`: la lista completa con orden, conjunto, anotador y si va pre-anotada.
- `labelstudio_acuerdo.json`, `labelstudio_bautista.json`, `labelstudio_bruno.json`: tareas para importar.
- `labelstudio_config.xml`: la configuración del proyecto (etiqueta `rod_head`, igual que la exportación anterior).

Las rutas apuntan a `capturas/`, que es lo que monta el `docker-compose.yml` de Label Studio. Un test verifica que estén todas las fotos una sola vez, el orden de los grupos, que test no tenga pre-anotación, que cortar deje los pozos parejos y que todas las cajas caigan dentro de la foto.

## Análisis previo: cuántas fotos anotar

Hecho antes de empezar el EDA, sobre las 4.010 laterales. El paso 4 lo confirmó sobre el alcance limpio: 1.177 fotos distintas, mediana de 12 por toma.

- Dos fotos consecutivas de una toma difieren en **2 bits de 64** en la huella perceptual; dos fotos de pozos distintos, en **30**.
- Considerando repetidas las que difieren en 4 bits o menos, cada toma tiene **unas 14 fotos realmente distintas**.
- Anotar todo serían ~24 h, casi todo fotos repetidas; 12 a 15 por toma, 6 a 8 h. Estimación propia: 10 s por caja revisada y 40 s por caja dibujada.
- Lo que más le aporta al modelo es la variedad **entre** tomas, pozos y condiciones, no más cuadros de la misma toma.

## Decisiones tomadas

| Fecha | Decisión | Por qué |
|---|---|---|
| 28/10/2026 | EDA solo de laterales y sin CAm-24 | Alcance del proyecto; CAm-24 es el test de iluminación y no puede influir en ninguna decisión |
| 28/10/2026 | Split por pozo, 60/20/20 (24/8/8 pozos), estratificado por yacimiento y pintura, con semilla | Es lo único que mide si el modelo anda en un equipo que nunca vio. Estratificar asegura que los tres conjuntos tengan los mismos tipos de pozo |
| 29/10/2026 | Split elegido entre 1.000 repartos estratificados, con E02 fijo en test | El de menor desbalance en franja, fotos y lados; un solo sorteo podía dejar un conjunto desparejo. Un pozo de Fernández Oro en test permite medir ese yacimiento |
| 28/10/2026 | Lista para anotar priorizada por toma: primero 15, después el resto | Ninguna opción desperdicia trabajo; se decide con la curva de aprendizaje. Reemplazada el 29/10 por la lista completa del paso 10 |
| 29/10/2026 | Sacar las 78 fotos que no son laterales | Son diagonales, confirmadas a ojo |
| 29/10/2026 | Corregir el lado de las 6 tomas invertidas y la vista `diagnali` | Errores de etiqueta. Se corrige en código: el manifiesto congelado no cambia |
| 29/10/2026 | No sacar fotos por calidad de imagen; marcarlas (nitidez baja, contraluz, destello) | Son condiciones reales; sacarlas haría el test más fácil que la realidad |
| 29/10/2026 | Los 5 pozos "contraluz" pasan a pintura óxido | Con luz normal son óxido; el contraluz es una condición de la toma |
| 29/10/2026 | El diseño del yugo se describe, sin columna nueva | Coincide con el yacimiento, que ya está en los estratos |
| 29/10/2026 | Anotar las 3.932, en orden: acuerdo, val, test, train; pozos intercalados | Si se corta antes, la evaluación está completa y todos los pozos quedan parejos |
| 29/10/2026 | Repartir foto por foto entre Bautista y Bruno, con 60 fotos de acuerdo anotadas por los dos | Medir y alinear el criterio entre anotadores; que ninguna diferencia quede pegada a un pozo |
| 29/10/2026 | Pre-anotar con el modelo viejo en train y val, no en test ni en el acuerdo | Ahorra tiempo sin que la referencia de evaluación dependa del modelo a superar |

## Pendientes

- Paso 11: conclusiones del EDA.
- Guía de anotación: los dos diseños con ejemplos, los distractores (P08, E02), el yugo a contraluz y qué hacer si está cortado por el borde.

## Preguntas probables en la defensa

- **¿Por qué no usan todas las fotos?** Porque las de una misma toma son casi idénticas: anotarlas no agrega información y hace pesar más a algunas tomas. Lo medimos con la huella perceptual.
- **¿Cómo eligieron qué pozos van a test?** Estratificando por yacimiento y pintura con restos mayores, y entre 1.000 repartos con semilla fija nos quedamos con el más parejo en franja, fotos y lados. Es reproducible y tiene un criterio explícito.
- **¿Cómo saben que no hay fuga de datos?** El corte es por pozo y un test verifica que ningún pozo, video ni toma aparezca en dos conjuntos. Además medimos que no hay escenas repetidas entre pozos distintos (distancia mínima entre huellas: 7 de 64 bits).
- **¿El modelo anda con llovizna?** Con los 40 pozos no lo podemos afirmar: la etiqueta de cielo es de un modelo meteorológico y la estación local solo confirmó lluvia en 4 de 20 tomas. La prueba de clima se hace con CAm-24, donde hay lluvia medida.
- **¿Por qué CAm-24 aparte, y no analizar la luz con todos los pozos?** Porque en los 40 pozos la luz está mezclada con el yacimiento, la resolución y el día de grabación (V de Cramér entre franja y resolución: 0,95). Solo un mismo equipo filmado a distintas horas aísla la luz.
- **¿El modelo actual anda peor con yugos de óxido?** No: es una paradoja de Simpson. Con todos los pozos juntos parece que sí, pero dentro de León la ventaja del rojo desaparece. Lo que pesa es el yacimiento, o sea, el diseño del yugo.
- **¿Cómo comparan contra el modelo actual?** Con cajas anotadas a mano, no con su tasa de detección: en una muestra vimos que a veces detecta otra pieza.
- **¿Por qué el modelo actual falla en Cañadón León?** Porque ahí el yugo tiene otro diseño (bloque compacto, sin lazos de cable), y el modelo se entrenó con pozos de Cañadón Amarillo.
- **¿Qué resolución de entrada usan?** Alta: a 640 px el yugo de León queda en 13 px. Lo comparamos en los experimentos.
- **¿Sacaron fotos malas?** No: miramos las de peor calidad y en todas se reconoce el yugo. Son bruma, contraluz o destello, condiciones reales. Las marcamos para medir el rendimiento en cada una.
- **¿Imputaron faltantes?** No: cada faltante tiene una causa conocida (por ejemplo, los videos 1080p no graban la exposición) y ninguna de esas columnas entra al modelo.
- **¿Por qué sacaron CAm-24?** Porque es un único equipo filmado a distintas horas y con distintos cielos: sirve para aislar el efecto de la luz, siempre que el modelo no lo vea al entrenar.
- **¿Cómo saben que las etiquetas de vista están bien?** Las cruzamos con la orientación real de la cámara que graba el dron, y las dudosas las miramos a ojo.
- **¿Usar el modelo viejo para pre-anotar no los sesga?** Puede: es el riesgo de anclaje. Por eso test se anota desde cero y las 60 fotos de acuerdo también, y con ellas medimos si las cajas corregidas se parecen a las dibujadas desde cero.
- **¿Cómo saben que las anotaciones de los dos son consistentes?** Anotamos 60 fotos los dos por separado, con casos difíciles incluidos, y medimos la coincidencia de las cajas antes de seguir.
- **¿Por qué modificaron datos?** No modificamos el manifiesto: las correcciones están en código, documentadas, y el archivo original conserva su huella.
