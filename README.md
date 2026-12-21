<div align="center">

# Detector de yugo de AIB

### Un sistema que encuentra el yugo de los aparatos de bombeo en video de dron y mide su movimiento sin ir al pozo

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-trabajo%20final-green.svg)]()

[Reportar un bug](../../issues) · [Pedir una funcionalidad](../../issues)

</div>

---

## 📋 Tabla de contenidos

- [Demo](#-demo)
- [Sobre el proyecto](#-sobre-el-proyecto)
  - [Project Charter](#project-charter)
  - [Contexto académico](#contexto-académico)
  - [Construido con](#construido-con)
- [El dataset](#-el-dataset)
- [Metodología](#-metodología)
- [Resultados](#-resultados)
- [Estructura del proyecto](#-estructura-del-proyecto)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Roadmap](#-roadmap)
- [Autores](#-autores)
- [Licencia](#-licencia)
- [Agradecimientos y referencias](#-agradecimientos-y-referencias)

---

## 🎬 Demo

![La lista de inspecciones y el resumen de una](docs/img/sistema/web_resumen.png)

Esta es la web del sistema. A la izquierda está cada video que llegó, con sus golpes por minuto y un veredicto que dice si sirve para la inspección. A la derecha están las medidas de la inspección elegida.

![El detalle completo de una inspección](docs/img/sistema/web_detalle.jpg)

Más abajo se ve el video con la caja del yugo en cada cuadro, las curvas de posición, velocidad y aceleración, y las fotos de los dos puntos donde el yugo cambia de sentido. No publicamos una página en GitHub Pages porque por ahora el repositorio es privado.

---

## 📖 Sobre el proyecto

Un AIB (aparato individual de bombeo) es el equipo que saca petróleo de un pozo con un movimiento de sube y baja. El **yugo** es la pieza que aprieta la varilla pulida contra el cable del balancín, así que sube y baja con ella. Si se sigue el yugo cuadro a cuadro en un video, se puede medir la carrera y los golpes por minuto del equipo. Con un dron que filma el equipo de costado, esa medición se puede hacer sin mandar a nadie al pozo.

Encontrarlo no es tan simple como parece. El yugo es una pieza chica, que ocupa alrededor del 2 % del ancho de la foto, y no es igual en todos los equipos. Hay yugos de lazos, de bloque y cilíndricos, con distintas pinturas, y los vuelos se hacen a distintas horas, con distinto clima y desde distintos ángulos.

El trabajo se hizo en dos etapas. En el MVP armamos un dataset propio con videos de dron de tres yacimientos, entrenamos un detector YOLO y lo comparamos con una búsqueda por plantilla con OpenCV. YOLO encontró el yugo en el **93,5 %** de las fotos de los pozos de test y la búsqueda por plantilla en el 17,6 %, así que hacía falta una red neuronal.

En el trabajo final mejoramos el modelo y construimos el sistema que lo usa. Entrenamos una versión nueva con los yugos que el MVP no reconocía, y combinamos YOLO con la plantilla de OpenCV en un **detector híbrido** que da la posición del yugo en cada cuadro del video. En el test en video encontró el yugo en el **100 %** de las fotos medidas, contra el 71,7 % de YOLO solo. Alrededor de ese detector hay un sistema que recibe el video, mide los golpes por minuto y la carrera, dice si el video sirve y muestra todo en una web.

### Project Charter

#### Definición del problema

Dado un video 4K o 1080p de un dron quieto que filma un AIB de costado, el sistema devuelve la posición del yugo en cada cuadro, los golpes por minuto, la carrera, la velocidad y la aceleración, y un veredicto sobre el video. La parte de aprendizaje es un problema de detección de objetos con una sola clase.

| PEAS | |
|---|---|
| Rendimiento (Performance) | Acierto por foto (la caja cae sobre el yugo, con IoU de 0,5 o más), precisión, recall, F0,5 y mAP, en fotos que el modelo no usó |
| Entorno (Environment) | Pozos de Cañadón Amarillo (Mendoza), Cañadón León (Santa Cruz) y Estación Fernández Oro (Río Negro), filmados a distintas horas y con distinto clima |
| Actuadores (Actuators) | La posición del yugo por cuadro, las medidas del movimiento, el veredicto y un correo cuando un video no sirve |
| Sensores (Sensors) | La cámara del dron DJI Matrice 4TD, en vista lateral |

#### Origen y naturaleza de los datos

El dataset es propio y lo filmamos con drones entre el 1 de octubre y el 28 de noviembre de 2026. Los cuadros de un mismo video son casi copias, así que el corte entre conjuntos se hace por pozo y no por foto. El detalle está en [El dataset](#-el-dataset).

En el MVP había tres sesgos que cuidar. La luz, el clima y el yacimiento estaban mezclados, así que dejamos aparte un pozo, CAm-24, filmado en 9 vuelos con climas distintos. Además sacamos 78 fotos que estaban marcadas como laterales pero eran diagonales, y corregimos el lado de 6 tomas. Más adelante descubrimos que A02, A11 y CAm-250 eran el mismo pozo registrado con tres nombres, y desde entonces el split se corta por pozo físico.

#### Métricas de éxito y baseline

La métrica principal es el **acierto por foto**, que es el porcentaje de fotos donde la caja cae sobre el yugo. La elegimos porque para seguir el yugo hay que encontrarlo en cada cuadro. En el MVP fijamos como criterio de éxito un mAP50 de 0,90 o más en test, un recall de 0,85 o más en el peor grupo de franja horaria y de pintura, y que en CAm-24 el acierto no cayera entre horarios.

El baseline sin IA es una búsqueda por plantilla con `cv2.matchTemplate` de OpenCV. La regla para decidir si YOLO se justificaba la fijamos antes de correr test.

| Acierto de OpenCV en test | Conclusión |
|---|---|
| A 5 puntos o menos del de YOLO | YOLO no se justifica |
| Menos de 50 % | Hacía falta aprendizaje |
| En el medio | YOLO se justifica por ser más robusto |

En el trabajo final cada modelo nuevo se compara con el anterior en videos que ninguno usó, ni para entrenar ni para elegir la época o el umbral.

#### Límites del alcance

El trabajo usa solo vistas laterales con el dron quieto. Quedan afuera las otras vistas y los vuelos de noche, con niebla cerrada o con lluvia fuerte, porque en esas condiciones el dron no vuela. La carrera se informa en píxeles. El vuelo y la subida del video desde la plataforma del dron se simulan con un script, y la inferencia a bordo, el diagnóstico de fallas del equipo, los usuarios y las bases de datos quedan afuera.

### Contexto académico

- **Asignatura:** Inteligencia Artificial, Ingeniería en Informática
- **Institución:** Universidad de la Defensa Nacional, Centro Regional Universitario Córdoba, IUA
- **Cohorte / año:** 2026
- **Docente:** Ing. Hernando Alexis González

### Construido con

- [Python 3.12](https://www.python.org/)
- [Ultralytics YOLO](https://docs.ultralytics.com/) (`yolo26m`) y [PyTorch](https://pytorch.org/), para entrenar y predecir
- [OpenCV](https://opencv.org/), para el baseline, para propagar las cajas al anotar, para seguir el yugo, para afinar su posición y para medir el movimiento de la cámara
- [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) y [matplotlib](https://matplotlib.org/)
- [FastAPI](https://fastapi.tiangolo.com/) y [Vue](https://vuejs.org/), para la API y la web
- [boto3](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html), para S3 y SQS
- [Docker](https://www.docker.com/), para instalar el sistema
- [Label Studio](https://labelstud.io/), para anotar
- [uv](https://docs.astral.sh/uv/), para los entornos y las dependencias

---

## 📊 El dataset

Lo generamos nosotros. Filmamos los AIB con drones DJI Matrice 4TD, operados con Dock 3 y FlightHub 2, en Cañadón León, Cañadón Amarillo y Estación Fernández Oro. De cada video sacamos fotos repartidas a lo largo de la carrera del yugo. Cuánto y cuándo se pudo volar dependió de la autorización de la empresa de drones y de la operadora de los pozos.

| Campo | Detalle |
|---|---|
| Fuente | Propio, videos de dron filmados entre el 1 de octubre y el 28 de noviembre de 2026 |
| MVP | 4.352 fotos laterales de 43 pozos (96 tomas), más 720 fotos de CAm-24 |
| Modelo final | 5.892 fotos de 48 pozos físicos, registrados con 53 nombres (148 tomas) entre train y validación, más 200 fotos de 6 videos para su test |
| Variables | 88 columnas por foto en los manifiestos, con el pozo, la vista y la toma, la telemetría del dron, medidas de la imagen y el clima |
| Variable objetivo | La caja del yugo (centro, ancho y alto). En cada toma se dibujaron algunas a mano y el resto se propagó con OpenCV |
| Licencia del dataset | Privado. Las fotos no se publican, salvo seis de ejemplo en `data/ejemplos/`. En el repo hay además figuras, recortes y tres videos cortos para probar el sistema |

Cada versión del dataset es una copia de la anterior con las filas nuevas agregadas al final, así los cuadernos viejos siguen dando lo mismo.

| Etapa | Manifiesto | Cajas | Split o tomas |
|---|---|---|---|
| MVP | `manifiesto.csv` | `cajas.csv` | `split.csv` |
| Modelo nuevo | `manifiesto_v2.csv` | `cajas_v2.csv` | `split_v2.csv` |
| Test del modelo nuevo | `manifiesto_test.csv` | `cajas_test.csv` | `tomas_test.csv` |
| Versión 3 | `manifiesto_v3.csv` | `cajas_v3.csv` | `split_v3.csv` |
| Test de la versión 3 | `manifiesto_test_v3.csv` | `cajas_test_v3.csv` | `tomas_test_v3.csv` |

Los manifiestos están en `data/raw/` y el resto en `data/processed/`. Las fotos ocupan unos 26 GB y no están en el repo. El código las busca en la carpeta que indica la variable `AIB_DATOS` (ver [Instalación](#-instalación)).

---

## 🔬 Metodología

```mermaid
flowchart LR
    A[Videos de dron] --> B[01 y 02<br/>anotación y split]
    B --> C[03 y 04<br/>YOLO del MVP]
    B --> D[05<br/>OpenCV]
    C --> E[06<br/>comparación]
    D --> E
    E --> F[07<br/>modelo nuevo y versión 3]
    F --> G[08<br/>detector híbrido]
    G --> H[09<br/>sistema]
```

### Análisis exploratorio

El EDA está en [`02_eda.ipynb`](notebooks/02_eda.ipynb) y la revisión de las etiquetas en [`01_anotacion.ipynb`](notebooks/01_anotacion.ipynb). Lo primero que encontramos fue que 78 fotos marcadas como laterales eran diagonales y que 6 tomas tenían el lado al revés. Lo detectamos cruzando la etiqueta con la orientación de la cámara que guarda el dron, y lo corregimos en el código sin tocar el manifiesto.

Después vimos que las fotos de una toma son casi copias y que entre pozos distintos no hay escenas repetidas, así que el split se corta por pozo, que es la única forma de medir si el modelo anda en un equipo que no vio. El yugo mide el 2,1 % del ancho de la foto, unos 13 px si la foto se achica a 640, así que hay que entrenar con un tamaño de imagen alto.

### Preprocesamiento

Para anotar escribimos primero una guía de qué es un yugo y cómo se encuadra. En cada toma dibujamos a mano algunas cajas en Label Studio, repartidas a lo largo de la carrera, y el resto se propagó con `cv2.matchTemplate` a partir de ellas. En una prueba con 8 pozos anotados a mano, el 99 % de las cajas propagadas coincidió con la hecha a mano (IoU de 0,7 o más).

El split del MVP es por pozo, con semilla 42, y quedaron 26 pozos para train, 8 para validación y 9 para test. No hubo que imputar ni normalizar columnas, porque el detector solo recibe la imagen.

### El modelo del MVP

Entrenamos YOLO (`yolo26m`) partiendo de los pesos preentrenados de Ultralytics, en una RTX 3090, con hasta 300 épocas, `patience` de 50, semilla 42 y modo determinista. En validación comparamos dos tamaños de imagen, 1280 y 1536, y elegimos **1536** porque con un umbral fijo pierde menos yugos (33 contra 55). El umbral de confianza fue **0,75**, el de mayor F0,5 en validación. Usamos F0,5 porque le da más peso a la precisión, y para seguir el yugo es peor una caja en otra pieza que un cuadro sin caja.

El baseline sin IA busca en cada foto 43 recortes de yugos de train con `cv2.matchTemplate`. Sus perillas y su umbral se eligieron con una muestra de validación, igual que con YOLO. Los dos detectores quedaron congelados antes de mirar test.

### El modelo nuevo y la versión 3

El MVP casi no encontraba los yugos cilíndricos ni uno filmado muy desde arriba, porque no los había visto. El [cuaderno 7](notebooks/07_modelo_nuevo.ipynb) entrena un modelo nuevo que suma esos casos, con la misma configuración y un split por pozo físico elegido entre 200.000 repartos al azar con semilla 42. Como usó para entrenar el test del MVP, la comparación se hizo con videos nuevos.

Con los videos de ese test entrenamos después la **versión 3**, que es el modelo final, con 4.822 fotos de train y 1.070 de validación. Frenó en la época 74, 50 después de la mejor. Su umbral quedó en **0,77** con la misma regla del F0,5, y se midió con videos grabados más tarde.

### El detector híbrido

YOLO solo deja cuadros sin caja y sin GPU es lento. En cambio `matchTemplate` es muy bueno para seguir algo que ya se encontró. El [cuaderno 8](notebooks/08_hibrido.ipynb) reparte el trabajo así. YOLO corre en 1 de cada 5 cuadros, y las detecciones con confianza de al menos 0,77 quedan como semillas. Las semillas que no son coherentes entre sí se descartan. Desde cada una, la plantilla sigue al yugo hacia adelante y hacia atrás, y un cuadro tiene posición solo si las dos búsquedas coinciden. El resultado nunca inventa posiciones.

![El paso a paso del detector híbrido](docs/img/hibrido/como_funciona.png)

### El sistema

![Las piezas del sistema y el camino de un video, en la demo y en el producto](docs/img/sistema/arquitectura.png)

La figura separa la demo, que es lo que hicimos, del producto, que es una propuesta. Cambia cómo llega el video y quién avisa, y desde el worker en adelante todo es igual.

El video llega a una entrada, que puede ser una carpeta o un bucket de S3. Un **worker** lo procesa y guarda el resultado, una **API** lo lee y la **web** lo muestra. El [cuaderno 9](notebooks/09_sistema.ipynb) lo cuenta completo.

Los puntos muertos son los extremos de la posición vertical del yugo, suavizada con un filtro de Savitzky-Golay. Los golpes por minuto salen del tiempo entre dos puntos muertos del mismo tipo, y la carrera de la diferencia de altura entre los dos. Si en el video entra un solo ciclo, el período se estima entre dos pasadas por la mitad del recorrido.

La velocidad y la aceleración necesitan una posición más fina, porque derivar agranda los errores chicos. Para eso el video se vuelve a leer y el yugo se compara en cada cuadro con 7 recortes fijos del mismo video, que sacan los saltos de 1 o 2 píxeles que deja el híbrido al cambiar de semilla. También se le resta el movimiento del dron, medido con puntos quietos cerca del pozo. Este paso no cambia los golpes por minuto, la carrera ni el veredicto.

Cada video termina con un veredicto.

| Veredicto | Cuándo |
|---|---|
| Apto | Se midieron los golpes por minuto y la carrera, sin avisos |
| Revisar | Se midieron, pero hay algún aviso, como huecos de más de 0,5 s, movimiento de la cámara, cambio de zoom o un solo ciclo |
| No sirve | No se pudieron medir los golpes por minuto o la carrera |

Cuando un video no sirve o falla, el worker puede mandar un correo con el motivo.

---

## 📈 Resultados

### El MVP

Los dos detectores se midieron con el mismo código, en los 9 pozos de test y en CAm-24. Entre paréntesis está el intervalo del 95 % con bootstrap por pozo.

| Métrica | Baseline: OpenCV | YOLO |
|---|---|---|
| Acierto por foto en test | 17,6 % (6 a 28) | **93,5 %** (83 a 98) |
| Acierto por foto en test sin E05 | 18,2 % | **96,9 %** |
| Acierto en las 367 fotos de test con la caja dibujada a mano | 20,4 % | **95,9 %** |
| Acierto por foto en CAm-24 | 3,1 % | **92,3 %** |
| Falsos positivos en test (1.160 fotos) | 119 | **1** |
| Precisión / recall en test | 0,632 / 0,176 | **0,999 / 0,935** |
| AP50 en test | 0,193 | **0,970** |

![Acierto por grupo en test](docs/img/comparacion/por_grupo.png)

### El modelo nuevo y la versión 3

El test del modelo nuevo son 850 fotos de 23 videos grabados entre el 25 y el 27 de noviembre. La fila de pozos nuevos es la que mide cómo anda cada modelo en un equipo que no conoce.

| Test del modelo nuevo | MVP | Modelo nuevo |
|---|---|---|
| Pozos que no vio ningún modelo (400 fotos) | 49,2 % | **81,5 %** |
| Pozos conocidos, filmados otro día (450 fotos) | 35,1 % | **82,7 %** |
| mAP50 en todo el test | 0,608 | **0,877** |

El test de la versión 3 son 200 fotos de 6 videos del 28 de noviembre, de tres pozos donde el modelo nuevo fallaba.

| Test de la versión 3 | MVP | Modelo nuevo | Versión 3 |
|---|---|---|---|
| Acierto con el umbral de cada uno | 0 % | 44 % | **71,5 %** |
| Acierto con el mismo umbral de 0,5 | | 38,5 % | **94 %** |
| mAP50 | 0,003 | 0,564 | **0,989** |

En validación la versión 3 tiene una precisión de 0,984 y un recall de 0,947 con su umbral.

### El detector híbrido

Las dos comparaciones usan solo cajas dibujadas a mano, porque las propagadas salen de la misma función que usa el híbrido para seguir al yugo.

| Fotos con la posición correcta | YOLO solo | Híbrido |
|---|---|---|
| Validación (317 fotos de 11 pozos) | 95,0 % | **97,5 %** |
| Test en video (60 fotos de 6 videos) | 71,7 % | **100 %** |

| Milisegundos por cuadro 4K | Con GPU (RTX 3070 Ti) | Sin GPU (Ryzen 7 5800X) |
|---|---|---|
| YOLO en todos los cuadros | 22,8 | 563,6 |
| Híbrido | **14,4** | **145,2** |

### La aceleración

Un equipo que trabaja parejo hace casi lo mismo en cada vuelta, así que lo que cambia la curva de una vuelta a la siguiente es sobre todo error de medición. Lo medimos en 9 videos de 6 pozos, grabados con el dron quieto. Va en porcentaje de la aceleración típica del equipo, y cuanto más bajo mejor.

| Cómo se calcula la aceleración | Diferencia entre vueltas (mediana) | Del mejor al peor video |
|---|---|---|
| Posición del híbrido, restando cuadros vecinos | 31 % | 13 a 84 % |
| Posición del híbrido, con la derivada del polinomio que la suaviza | 15 % | 7 a 41 % |
| **Posición fina**, con la derivada del polinomio | **5 %** | 3 a 15 % |

![La velocidad y la aceleración, antes y ahora](docs/img/sistema/velocidad_aceleracion.png)

### Análisis crítico

En el MVP se dio el segundo caso de la regla, porque OpenCV queda debajo de 50 % y su intervalo también. La búsqueda por plantilla compara píxeles, y entre pozos cambian el diseño, la pintura, la luz y el fondo. YOLO falló con lo que no había visto, como el yugo amarillo de E05. Contra el criterio de éxito, el mAP50 en test dio 0,965 (pedíamos 0,90) y en CAm-24 no hubo caída entre horarios. El recall de 0,85 en el peor grupo se cumplió en franja y en las pinturas roja y óxido, pero no con el amarillo de E05, que es un solo pozo. Parte de las cajas se propagó con OpenCV, pero midiendo solo con las dibujadas a mano la conclusión es la misma. Test tenía solo 9 pozos, y A11 resultó ser el mismo pozo que A02, que estaba en train. Sin A11 el acierto en test pasa de 93,5 % a 93,2 %.

Los modelos siguientes mejoraron justo en lo que les mostramos, lo que también marca su límite. El test de la versión 3 es chico y usa pozos que el modelo ya conocía de otro día, así que muestra que ahora reconoce esos yugos pero no cómo anda con un yugo nuevo. Con su umbral de 0,77 deja sin caja fotos donde el yugo está bien encontrado con menos confianza. El umbral de 0,5 de la tabla es una segunda medida, y el resultado oficial es el de su umbral.

Con respecto al uso de OpenCV, no armamos un baseline más exigente. Lo usamos para lo que sí hace bien, seguir al yugo una vez que YOLO lo encontró. En el test en video interpolar en línea recta anduvo tan bien como el híbrido porque los huecos eran cortos, pero interpolar inventa posiciones y altera las velocidades que después se quieren analizar. El híbrido necesita que el dron esté quieto, arrastra los errores de sus semillas y no puede hacer nada si YOLO no encuentra el yugo en ningún momento.

En las mediciones, la carrera está en píxeles y sirve para comparar un mismo equipo filmado desde el mismo punto. La aceleración se repite bien de una vuelta a la otra cuando el dron está quieto. Si se mueve durante el video mejora, pero no alcanza para confiar en ella. Para medir bien los golpes por minuto hacen falta al menos dos ciclos, y con uno solo el sistema los estima y marca el video para revisar. No contrastamos las medidas con un conteo en el pozo ni con otro instrumento.

En el sistema, el almacenamiento en S3 y la cola de SQS se probaron con un video real y una cola propia, donde el aviso lo manda el sistema al subir el video y no S3. La subida desde la plataforma del dron está simulada. La web no tiene usuarios propios. La publicada en el servidor pide una contraseña compartida que pone nginx.

El detalle está en los cuadernos [4](notebooks/04_evaluacion.ipynb), [5](notebooks/05_opencv.ipynb), [6](notebooks/06_comparacion_y_conclusiones.ipynb), [7](notebooks/07_modelo_nuevo.ipynb), [8](notebooks/08_hibrido.ipynb) y [9](notebooks/09_sistema.ipynb).

---

## 📂 Estructura del proyecto

```text
.
├── README.md
├── pyproject.toml                  # dependencias del análisis, con versiones fijadas
├── requirements-entrenamiento.txt  # Ultralytics y PyTorch, para entrenar y predecir
├── requirements-worker.txt         # lo anterior más lo que usa el worker
├── requirements-api.txt            # la API, sin PyTorch
├── compose.yaml                    # levanta el sistema con Docker
├── compose.gpu.yaml                # le da la GPU al worker
├── compose.publico.yaml            # suma la web al nginx que la publica en un dominio
├── .env.ejemplo                    # las variables de configuración
├── src/
│   ├── predecir.py                 # el detector por consola
│   ├── hibrido/                    # el detector híbrido
│   ├── pipeline/                   # de un video a las medidas y el veredicto
│   └── notebooks/                  # código que usan los cuadernos
├── servicios/                      # worker, API, almacenamiento, AWS y correo
├── web/                            # la web en Vue
├── docker/                         # los Dockerfiles y la configuración de nginx
├── scripts/                        # el simulador de la subida del dron
├── videos/                         # tres videos de ejemplo
├── notebooks/                      # 01_anotacion → 09_sistema, en orden
├── data/
│   ├── raw/                        # los manifiestos, una fila por foto
│   ├── processed/                  # cajas, splits y tomas
│   └── ejemplos/                   # seis fotos para probar el detector
├── models/
│   ├── corridas/                   # pesos (best.pt) y results.csv de cada entrenamiento
│   ├── predicciones/               # predicciones por conjunto
│   └── ajuste_plantillas/          # puntajes de las búsquedas de OpenCV
├── tests/                          # tests de pytest
└── docs/                           # figuras (img/) y medidas de memoria y velocidad (medidas/)
```

---

## ⚙️ Instalación

### Prerrequisitos

- [uv](https://docs.astral.sh/uv/getting-started/installation/) y Git
- Para el sistema con Docker, Docker con Compose
- Para el sistema sin Docker, [ffmpeg](https://ffmpeg.org/) y Node 22
- Para entrenar, una GPU NVIDIA con CUDA. El detector y el sistema también andan en la CPU, más lento

### Los entornos

Cada parte tiene su entorno, porque Ultralytics instala `opencv-python`, que choca con el `opencv-python-headless` del resto.

| Entorno | Para qué |
|---|---|
| `.venv` del proyecto | Los cuadernos y los tests, sin GPU |
| `venv` del worker | El detector por consola, entrenar, medir el híbrido y el worker |
| `venv-api` de la API | La API, sin PyTorch |
| `web/` | La web |

### Pasos

```bash
# 1. Cloná el repositorio
git clone https://github.com/BrunoGaribaldi/proyecto-final-ia.git
cd proyecto-final-ia

# 2. El entorno del proyecto
uv sync

# 3. El entorno del worker
uv venv venv --python 3.12
VIRTUAL_ENV=venv uv pip install -r requirements-worker.txt --extra-index-url https://download.pytorch.org/whl/cu130

# 4. El entorno de la API
uv venv venv-api --python 3.12
VIRTUAL_ENV=venv-api uv pip install -r requirements-api.txt

# 5. La web
npm --prefix web install
```

Los comandos son para Linux y Mac. En Windows los entornos se activan con `venv\Scripts\activate` antes de instalar. Para usar el sistema con Docker alcanza con el paso 1.

Las fotos no son públicas, así que para correr los cuadernos de punta a punta hay que tenerlas e indicar dónde están con `export AIB_DATOS=/ruta/al/dataset`. Sin ellas se pueden leer los cuadernos con sus resultados ya guardados, correr los tests, probar el detector con las fotos de `data/ejemplos/` y usar el sistema con los videos de `videos/`.

---

## ▶️ Uso

### Detectar el yugo en una foto

El detector se usa por consola, en el entorno del worker. Recibe una o más fotos y devuelve, para cada una, las cajas del yugo con su confianza, en píxeles y como fracción de la foto. Usa la versión 3 y su umbral de 0,77, y si hay una GPU la usa.

```bash
source venv/bin/activate
python -m src.predecir data/ejemplos/*.jpg
python -m src.predecir data/ejemplos/E02_20261008_114037_laterald_c1_20.jpg --salida cajas.json
```

Las seis fotos de ejemplo sirven para ver que el detector funciona y no para medirlo, porque la versión 3 las usó al entrenar (cinco) o en validación (P22).

| Foto | Qué muestra | Confianza |
|---|---|---|
| `A03_..._c1_20.jpg` | Yugo de lazos rojo | 0,93 |
| `E02_..._c1_20.jpg` | Lazos negros, una variante | 0,94 |
| `P22_..._c1_21.jpg` | Yugo de bloque oxidado, en 4K | 0,94 |
| `P03_..._c1_26.jpg` | Yugo de bloque en 1080p, a contraluz | 0,92 |
| `CAm-24_..._c1_21.jpg` | CAm-24 con la lluvia más fuerte | 0,95 |
| `E05_..._c1_21.jpg` | El yugo amarillo filmado desde arriba, que el MVP no encontraba | 0,95 |

La salida de E02 se ve así.

```json
[
  {
    "imagen": "data/ejemplos/E02_20261008_114037_laterald_c1_20.jpg",
    "ancho": 3840,
    "alto": 2160,
    "cajas": [
      {
        "confianza": 0.9391,
        "x1": 1828.1, "y1": 1274.0, "x2": 1918.2, "y2": 1368.1,
        "cx": 0.487802, "cy": 0.61161, "w": 0.02346, "h": 0.04358
      }
    ]
  }
]
```

Si una foto no tiene cajas, el detector no encontró el yugo con ese umbral, que se puede cambiar con `--umbral`. Con `python -m src.predecir --help` se ven todas las opciones.

### El sistema con Docker

```bash
docker compose up --build
```

Con una GPU NVIDIA y el NVIDIA Container Toolkit se agrega el segundo archivo.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

La web queda en `http://127.0.0.1:8090`. En otra terminal se manda un video como si llegara del dron. También se puede subir desde la web.

```bash
docker compose exec api python -m scripts.simular_flighthub /videos/ejemplo_E01.mp4
```

### El sistema publicado

El sistema quedó instalado en un servidor con una RTX 3090, en modo S3, y la web está publicada en `https://mvp.qntdrones.com`, con una contraseña que hay que pedirle al grupo. El certificado HTTPS lo tiene la máquina de entrada de la red, y el nginx del servidor manda el dominio a la web y pide la contraseña con `docker/aib.conf`. `compose.publico.yaml` suma la web a la red de ese nginx. En el `.env` del servidor los tres archivos van juntos.

```bash
COMPOSE_FILE=compose.yaml:compose.gpu.yaml:compose.publico.yaml
```

El detalle está en la sección 6 del cuaderno 9.

### El sistema sin Docker

Cada pieza va en una terminal, desde la raíz del repo, así las tres comparten la carpeta de datos `data/inspecciones/`.

```bash
# La API
venv-api/bin/uvicorn servicios.api:app --port 8000

# El worker
venv/bin/python -m servicios.worker

# La web, en http://localhost:5173
npm --prefix web run dev

# El video
venv/bin/python -m scripts.simular_flighthub videos/ejemplo_E01.mp4
```

Si la API va en otro puerto, la web se levanta con `API_URL=http://127.0.0.1:<puerto>`.

### Los videos de ejemplo

Estos son los resultados que tienen que dar. Los medimos con GPU. Sin GPU YOLO da confianzas apenas distintas y los golpes por minuto pueden cambiar en el segundo decimal, por ejemplo E01 da 4,70.

| Video | Duración | Golpes por minuto | Carrera | Veredicto |
|---|---|---|---|---|
| `ejemplo_E01.mp4` | 32 s | 4,68 | 672 px | Apto |
| `ejemplo_CAm-24.mp4` | 30 s | 2,40 | 737 px | Revisar, un solo ciclo |
| `ejemplo_CAm-29.mp4` | 32 s | 2,47 | 698 px | Revisar, un solo ciclo |

Los tres se usan como `.mp4` en los dos modos. En modo `s3` el sistema les cambia solo la extensión a `.mov` al subirlos, sin convertirlos, y en modo local quedan como `.mp4`. No hace falta preparar archivos `.mov`.

### La configuración

Todo se configura con variables de entorno. Docker Compose las lee de un archivo `.env`, que se arma copiando `.env.ejemplo` y no se sube al repo. Sin Docker hay que cargarlas en cada terminal, por ejemplo con `set -a; . ./.env; set +a`.

| Variable | Qué hace |
|---|---|
| `UMBRAL` | Confianza mínima de YOLO para que una detección sea semilla del híbrido |
| `MODO` | `local` guarda todo en una carpeta y `s3` usa dos buckets |
| `BUCKET_ENTRADA`, `BUCKET_SALIDA`, `PREFIJO` | Los buckets y la carpeta dentro de ellos. Tienen que ser buckets distintos |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_DEFAULT_REGION` | Las credenciales y la región de AWS |
| `COLA_DEMO_URL` | Una cola de SQS propia, con un nombre que empiece con `demo`. La web y el simulador avisan ahí cada video. Vacía, el worker revisa la entrada |
| `CORREO_USUARIO`, `CORREO_CLAVE`, `CORREO_PARA` | La cuenta de Gmail que avisa, su contraseña de aplicación y quién recibe. Vacías, no se manda nada |
| `WEB_HOST`, `WEB_PUERTO`, `WEB_URL` | Dónde se publica la web y la dirección que va en el correo |

En modo `s3` los buckets pueden estar compartidos con otros sistemas, así que el código toma algunas precauciones. Trabaja solo dentro de `PREFIJO`, procesa únicamente videos cuyo nombre empieza con `TESTEO_MVP` y guarda los videos de entrada `.mp4` como `.mov`, para no activar avisos pensados para archivos `.mp4`. A `COLA_DEMO_URL` hay que darle una cola creada para este sistema, porque leer una cola de otro le quita sus mensajes. Conviene que esa cola tenga una cola de errores que reciba el aviso después de 3 intentos, porque si no un video roto se reintenta cada 10 minutos y manda un correo cada vez. El aviso lo manda quien sube el video, con el mismo formato que los de S3, así no hace falta cambiar la configuración del bucket. Estas precauciones son de la demo. Un producto con buckets propios no las necesitaría, pero habría que cambiar el código, como cuenta la sección 2 del cuaderno 9.

### El baseline de OpenCV

La búsqueda por plantilla del MVP es el punto de comparación y no tiene un comando para una foto suelta, porque recorta sus plantillas de las fotos de train. Sus predicciones sobre test y CAm-24 están en `models/predicciones/`, y el cuaderno 6 las mide desde ahí.

### Los cuadernos y los resultados

Los cuadernos se leen en orden, con el kernel del entorno del proyecto.

```bash
uv run jupyter notebook notebooks/01_anotacion.ipynb
```

| Cuaderno | Qué hace |
|---|---|
| `01_anotacion` | Revisa las etiquetas, define qué es un yugo y arma las cajas |
| `02_eda` | Analiza los datos con las cajas y decide el split por pozo |
| `03_entrenamiento` | Elige el modelo, el `imgsz` y el `batch` |
| `04_evaluacion` | Elige el umbral en validación y mide test, CAm-24 y la velocidad |
| `05_opencv` | Arma y ajusta el baseline de búsqueda por plantilla |
| `06_comparacion_y_conclusiones` | Compara los dos detectores del MVP |
| `07_modelo_nuevo` | Suma datos, entrena el modelo nuevo y la versión 3 y los mide |
| `08_hibrido` | Explica el detector híbrido y lo mide |
| `09_sistema` | Cuenta el sistema completo y cómo se calculan las medidas |

Los pasos pesados se corren por consola, y los cuadernos leen lo que guardan. Los de YOLO van en el entorno del worker y los de OpenCV en el del proyecto. Para el MVP son estos.

```bash
# YOLO: entrenar los dos tamaños de imagen
python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6
python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1280 --batch 8

# YOLO: predecir en validación con los dos modelos, y en test y CAm-24 con el elegido
python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 --conjunto val
python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1280_b8/weights/best.pt --imgsz 1280 --conjunto val
python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 --conjunto test
python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1536_b6/weights/best.pt --imgsz 1536 --conjunto cam24

# OpenCV: elegir las plantillas, ajustar con validación y correr test y CAm-24
python -m src.notebooks.plantillas elegir
python -m src.notebooks.plantillas buscar --conjunto val --margenes 0 0.25
python -m src.notebooks.plantillas buscar --conjunto val --margenes 0.5 1
python -m src.notebooks.plantillas predecir --conjunto test
python -m src.notebooks.plantillas predecir --conjunto cam24
python -m src.notebooks.plantillas mismo-equipo
```

Para el modelo nuevo y la versión 3 son estos. El cuaderno 7 tiene además los de cada conjunto de validación y de test.

```bash
python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6 --modelo-nuevo
python -m src.notebooks.entrenamiento --modelo yolo26m.pt --imgsz 1536 --batch 6 --modelo-nuevo --version v3
python -m src.notebooks.evaluacion --pesos models/corridas/yolo26m_1536_b6_v3/weights/best.pt --imgsz 1536 --conjunto test_v3
```

Y las mediciones del híbrido son estas.

```bash
python -m src.notebooks.medir_hibrido plantilla --video VIDEO.mp4
python -m src.notebooks.medir_hibrido velocidad --video VIDEO.mp4
python -m src.notebooks.medir_hibrido val --conjunto val_v3 --umbrales 0.3 0.5 0.77
python -m src.notebooks.medir_hibrido test --umbral-yolo 0.77 --umbral-semilla 0.77
```

La mejora de la aceleración con la posición fina se mide sobre una carpeta con videos.

```bash
python -m src.notebooks.medir_posicion CARPETA_CON_VIDEOS
```

### Los tests

```bash
uv run pytest
```

En el entorno del proyecto se saltean los tests de la API y de S3. Para correrlos todos se suman sus dependencias solo para esa ejecución. S3 y SQS se prueban contra un AWS simulado, sin conectarse a ninguna cuenta.

```bash
uv run --with fastapi==0.141.1 --with python-multipart==0.0.32 --with httpx==0.28.1 --with boto3==1.44.11 --with "moto[s3,sqs]==5.2.6" python -m pytest
```

---

## 🗺️ Roadmap

El trabajo final llega hasta acá. Estos son los pasos que quedan pendientes.

- Pasar la carrera a metros o pulgadas.
- Suavizar mejor la velocidad y la aceleración.
- Validar las medidas contra una medición en el pozo.
- Sumar pozos, sobre todo con yugos que el modelo conoce poco.
- Agregar usuarios propios a la web, en lugar de una contraseña compartida.
- Publicar la página en GitHub Pages cuando el repositorio sea público.

---

## 👥 Autores

- **Bruno Garibaldi** · [GitHub](https://github.com/BrunoGaribaldi)
- **Bautista Macedo** · [GitHub](https://github.com/bautimacedo)

---

## 📄 Licencia

El código está bajo la licencia [MIT](LICENSE). Las fotos y los videos del dataset no son públicos y no entran en esta licencia.

---

## 🙏 Agradecimientos y referencias

- A QNTDrones, por los vuelos, y a Quintana, la operadora de los pozos, por autorizar las filmaciones.
- Al Ing. Hernando Alexis González, docente de la materia.
- [Ultralytics YOLO](https://docs.ultralytics.com/), para el entrenamiento, la validación y la exportación a TensorRT.
- [OpenCV, Template Matching](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html), para `cv2.matchTemplate` y `TM_CCOEFF_NORMED`.
- Lin et al., *Microsoft COCO: Common Objects in Context* (2014), para la forma de emparejar cajas y calcular el AP.
- Efron y Tibshirani, *An Introduction to the Bootstrap* (1993), para los intervalos con bootstrap por pozo.
