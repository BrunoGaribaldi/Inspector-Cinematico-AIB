<div align="center">

# Detector de yugo de AIB

### Un detector YOLO que encuentra el yugo de los aparatos de bombeo en video de dron, para medir su movimiento sin ir al pozo

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-MVP%20terminado-green.svg)]()

[Demo en vivo](https://brunogaribaldi.github.io/proyecto-final-ia/) · [Reportar un bug](../../issues) · [Pedir una funcionalidad](../../issues)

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

![YOLO contra OpenCV en fotos de test](docs/img/comparacion/galeria.jpg)

Son cuatro pozos que el modelo nunca vio. Arriba está el yugo, con la caja que anotamos nosotros en verde y la de YOLO en azul. Abajo está dónde puso la caja la búsqueda por plantilla con OpenCV en esas mismas fotos.

**🔗 Demo en vivo:** https://brunogaribaldi.github.io/proyecto-final-ia/

---

## 📖 Sobre el proyecto

Un AIB (aparato individual de bombeo) es el equipo que saca petróleo de un pozo con un movimiento de sube y baja. El **yugo** es la pieza que aprieta la varilla pulida contra el cable del balancín, así que sube y baja con ella. Si se sigue el yugo cuadro a cuadro en un video, se puede medir la carrera y los golpes por minuto del equipo. Con un dron que filma el equipo de costado, esa medición se puede hacer sin mandar a nadie al pozo, y para eso lo primero es encontrar el yugo en cada cuadro.

Encontrarlo no es tan simple como parece. El yugo es una pieza chica, que ocupa alrededor del 2 % del ancho de la foto, y no es igual en todos los equipos. Hay dos diseños, de lazos y de bloque, con pintura roja, oxidada o amarilla, y los vuelos se hacen a distintas horas y con distinto clima. Un detector que solo anda con el yugo y la luz con que se entrenó no sirve para recorrer un yacimiento entero, así que la exigencia es que funcione en pozos que nunca vio.

El trabajo tiene tres objetivos. El primero es armar un dataset propio con videos de dron de tres yacimientos y anotarlo. El segundo es entrenar un detector YOLO con esos datos y medirlo en pozos que no vio, y también en un pozo filmado con climas distintos. El tercero es compararlo con un baseline sin IA, una búsqueda por plantilla con OpenCV ajustada con los mismos datos, para responder con números si de verdad hacía falta una red neuronal.

YOLO encuentra el yugo en el **93,5 %** de las fotos de los pozos de test, con **un solo falso positivo** en 1.160 fotos, y en el 92,3 % de las fotos del pozo filmado con climas distintos. La búsqueda por plantilla lo encuentra en el 17,6 % y en el 3,1 %. La respuesta es que sí, hacía falta aprendizaje.

### Project Charter

#### Definición del problema

Dado un cuadro de video 4K o 1080p de un dron que filma un AIB de costado, el sistema devuelve la caja del yugo y su confianza. Es un problema de detección de objetos con una sola clase. Con las cajas de cuadros seguidos después se puede armar la trayectoria del yugo, pero eso queda fuera de este trabajo.

| PEAS | |
|---|---|
| Rendimiento (Performance) | Acierto por foto (la caja más confiable cae sobre el yugo, con IoU de 0,5 o más), precisión, recall, F0,5 y mAP, siempre en pozos que el modelo no vio |
| Entorno (Environment) | Pozos de Cañadón Amarillo (Mendoza), Cañadón León (Santa Cruz) y Estación Fernández Oro (Río Negro), filmados a la mañana, al mediodía y a la tarde, con distinto clima. Yugos de dos diseños y tres pinturas |
| Actuadores (Actuators) | La caja del yugo y su confianza, una por cuadro |
| Sensores (Sensors) | La cámara del dron DJI Matrice 4TD, en vista lateral |

#### Origen y naturaleza de los datos

El dataset es propio. Lo filmamos con drones en 43 pozos de tres yacimientos, entre el 1 de octubre y el 2 de noviembre de 2026, y de cada video sacamos fotos repartidas a lo largo de la carrera del yugo. Quedaron 4.352 fotos laterales en 96 tomas, más 720 de CAm-24, un pozo que filmamos en 9 vuelos con climas distintos. El detalle está en [El dataset](#-el-dataset).

Había tres sesgos que cuidar. Las fotos de una misma toma son casi copias, así que el corte entre train, validación y test se hace por pozo y no por foto. La luz, el clima y el yacimiento están mezclados (por ejemplo, todo el 1080p es de un mismo mediodía), así que con los 43 pozos no se puede aislar el efecto de la luz, y para eso dejamos CAm-24 aparte. Además, CAm-24 tenía muchas más fotos que cualquier otro pozo, y si entraba al entrenamiento iba a pesar demasiado. En cuanto a la limpieza, sacamos 78 fotos que estaban marcadas como laterales pero eran diagonales, y corregimos el lado de 6 tomas.

#### Métricas de éxito y baseline

La métrica principal es el **acierto por foto en test**, que es el porcentaje de fotos donde la caja más confiable cae sobre el yugo. La elegimos porque para seguir el yugo hay que encontrarlo en cada cuadro, y al lado informamos el mAP50. Antes de empezar fijamos como criterio de éxito un mAP50 de 0,90 o más en test, un recall de 0,85 o más en el peor grupo de franja horaria y de pintura, y que en CAm-24 el acierto no cayera entre horarios.

El baseline sin IA es una búsqueda por plantilla con `cv2.matchTemplate` de OpenCV. La regla para decidir si YOLO se justificaba la fijamos antes de correr test, para no acomodar la conclusión a los números.

| Acierto de OpenCV en test | Conclusión |
|---|---|
| A 5 puntos o menos del de YOLO | YOLO no se justifica |
| Menos de 50 % | Hacía falta aprendizaje |
| En el medio | YOLO se justifica por ser más robusto |

#### Límites del alcance

Este MVP trabaja solo con vistas laterales, así que las vistas frontal, trasera y diagonal quedan afuera. Tampoco cubre vuelos de noche, con niebla cerrada o con lluvia fuerte, porque en esas condiciones el dron no vuela. El seguimiento del yugo entre cuadros y el cálculo de la carrera y los golpes por minuto quedan para después, igual que la inferencia a bordo del dron, la integración con otros sistemas, las interfaces de usuario y las bases de datos.

### Contexto académico

- **Asignatura:** Inteligencia Artificial, Ingeniería en Informática
- **Institución:** Universidad de la Defensa Nacional, Centro Regional Universitario Córdoba, IUA
- **Cohorte / año:** 2026
- **Docente:** Ing. Hernando Alexis González

### Construido con

- [Python 3.12](https://www.python.org/)
- [Ultralytics YOLO](https://docs.ultralytics.com/) (`yolo26m`) y [PyTorch](https://pytorch.org/), para entrenar y predecir
- [OpenCV](https://opencv.org/), para el baseline y para propagar las cajas al anotar
- [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) y [SciPy](https://scipy.org/)
- [matplotlib](https://matplotlib.org/)
- [Label Studio](https://labelstud.io/), para anotar
- [uv](https://docs.astral.sh/uv/), para el entorno y las dependencias

---

## 📊 El dataset

Lo generamos nosotros. Filmamos los AIB con drones DJI Matrice 4TD, operados con Dock 3 y FlightHub 2, en Cañadón León, Cañadón Amarillo y Estación Fernández Oro, a la mañana, al mediodía y a la tarde. De cada video sacamos fotos repartidas a lo largo de media carrera del yugo. Cuánto y cuándo se pudo volar dependió de la autorización de la empresa de drones y de la operadora de los pozos.

| Campo | Detalle |
|---|---|
| Fuente | Propio, videos de dron filmados entre el 1 de octubre y el 2 de noviembre de 2026 |
| Registros | 4.352 fotos laterales de 43 pozos (96 tomas), más 720 fotos de CAm-24 |
| Variables | 88 columnas por foto en `data/raw/manifiesto.csv`, con el pozo, la vista y la toma, la telemetría del dron, medidas de la imagen y el clima de la estación meteorológica más cercana |
| Variable objetivo | La caja del yugo (centro, ancho y alto), en `data/processed/cajas.csv`. En los 43 pozos, 1.456 cajas se dibujaron a mano y 2.936 se propagaron con OpenCV dentro de cada toma. En CAm-24, 180 a mano y 537 propagadas |
| Período / cobertura | 3 yacimientos, 3 franjas horarias, 4K y 1080p, 2 diseños de yugo (lazos y bloque) y pinturas roja, óxido y amarilla |
| Licencia del dataset | Privado. Las fotos no se publican, salvo seis de ejemplo en `data/ejemplos/` para probar el detector. En el repo hay además figuras y recortes para mostrar los resultados |

Las fotos ocupan unos 26 GB y no están en el repo, salvo las seis de ejemplo. El código las busca en la carpeta que indica la variable `AIB_DATOS` (ver [Instalación](#-instalación)).

---

## 🔬 Metodología

```mermaid
flowchart LR
    A[Videos de dron] --> B[Manifiesto<br/>4.352 fotos]
    B --> C[01 Anotación<br/>a mano + propagación]
    C --> D[02 EDA y split<br/>por pozo]
    D --> E[03 Entrenamiento<br/>yolo26m]
    E --> F[04 Evaluación<br/>val, test, CAm-24]
    D --> G[05 OpenCV<br/>búsqueda por plantilla]
    F --> H[06 Comparación]
    G --> H
```

### Análisis exploratorio

El EDA está en [`02_eda.ipynb`](notebooks/02_eda.ipynb) y la revisión de las etiquetas en [`01_anotacion.ipynb`](notebooks/01_anotacion.ipynb). Lo primero que encontramos fue que 78 fotos marcadas como laterales eran diagonales y que 6 tomas tenían el lado al revés. Lo detectamos cruzando la etiqueta con la orientación de la cámara que guarda el dron, y lo corregimos en el código sin tocar el manifiesto.

Después vimos que las fotos de una toma son casi copias y que entre pozos distintos no hay escenas repetidas, así que el split se corta por pozo, que es la única forma de medir si el modelo anda en un equipo que no vio. También encontramos dos diseños de yugo, de lazos y de bloque, con variantes en E02, E05 y E06, y que la luz, el clima y el yacimiento están mezclados. Como con los 43 pozos no se puede aislar el efecto de la luz, CAm-24 queda aparte para medirlo.

El yugo es chico. Mide el 2,1 % del ancho de la foto, unos 13 px si la foto se achica a 640, así que hay que entrenar con un tamaño de imagen alto. Por último, no encontramos fotos inservibles. Las de baja nitidez, contraluz o destello se marcan y se miden aparte, pero no se sacan.

### Preprocesamiento

Para anotar escribimos primero una guía de qué es un yugo y cómo se encuadra. En cada toma dibujamos a mano algunas cajas en Label Studio, repartidas a lo largo de la carrera, y el resto se propagó con `cv2.matchTemplate` a partir de ellas. En una prueba con 8 pozos anotados a mano, el 99 % de las cajas propagadas coincidió con la hecha a mano (IoU de 0,7 o más).

El split es por pozo, con semilla 42. Quedaron 26 pozos para train, 8 para validación y 9 para test (el 53, el 20 y el 27 % de las fotos), con los dos diseños y las dos pinturas principales en los tres conjuntos. El cuaderno 2 verifica que ningún pozo, video ni toma esté en dos conjuntos. No hubo que imputar ni normalizar columnas, porque el detector solo recibe la imagen.

### Modelo(s)

Entrenamos YOLO (`yolo26m`) partiendo de los pesos preentrenados de Ultralytics, en una RTX 3090, con hasta 300 épocas, `patience` de 50, semilla 42 y modo determinista. En validación comparamos dos tamaños de imagen, 1280 y 1536, y elegimos **1536** porque con un umbral fijo pierde menos yugos (33 contra 55). El umbral de confianza es **0,75**, el de mayor F0,5 en validación. Usamos F0,5 porque le da más peso a la precisión, y para seguir el yugo es peor una caja en otra pieza que un cuadro sin caja.

El baseline sin IA busca en cada foto 43 recortes de yugos de train con `cv2.matchTemplate`, en color, con un margen de 25 % alrededor del yugo y en 3 tamaños. Esas perillas y su umbral (0,77) se eligieron con una muestra de validación, igual que con YOLO. Los dos detectores quedaron congelados antes de mirar test, y test se midió una sola vez.

---

## 📈 Resultados

Los dos detectores se midieron con el mismo código, en los 9 pozos de test y en CAm-24. Entre paréntesis está el intervalo del 95 % con bootstrap por pozo.

| Métrica | Baseline: OpenCV | YOLO |
|---|---|---|
| Acierto por foto en test | 17,6 % (6 a 28) | **93,5 %** (83 a 98) |
| Acierto por foto en test sin E05 | 18,2 % | **96,9 %** |
| Acierto por foto en CAm-24 | 3,1 % | **92,3 %** |
| Falsos positivos en test (1.160 fotos) | 119 | **1** |
| Precisión / recall en test | 0,632 / 0,176 | **0,999 / 0,935** |
| AP50 en test | 0,193 | **0,970** |
| mAP50 / mAP50-95 en test (Ultralytics) | | 0,965 / 0,744 |
| ms por foto en la CPU (Ryzen 7 5800X, 8 núcleos) | unos 2.430 | **unos 615** |
| ms por cuadro 4K en la GPU (RTX 3070 Ti, TensorRT fp16) | | **unos 15** |

![Acierto por grupo en test](docs/img/comparacion/por_grupo.png)

### Análisis crítico

Se dio el segundo caso de la regla, porque OpenCV queda debajo de 50 % y su intervalo también. La búsqueda por plantilla compara píxeles, y entre pozos cambian el diseño, la pintura, la luz y el fondo. Con los yugos de lazos no anda nunca (0,8 %), y su puntaje no separa el yugo de otras piezas, así que ningún umbral la arregla. También probamos el caso más favorable para OpenCV, con plantillas sacadas del mismo pozo en otros vuelos. Ahí anda mucho mejor, pero según de qué vuelo salga la plantilla acierta entre 0 y 97 %, así que habría que juntar plantillas de cada lado de cada equipo en varios vuelos, y con un equipo nuevo no sirve.

YOLO, en cambio, anda parejo en todos los grupos de diseño, pintura, franja, contraluz y resolución, entre 95,7 y 99,3 % sin E05, y en CAm-24 va de 87,5 a 97,5 % según el vuelo, sin seguir a la lluvia ni a la luz. Donde falla es con lo que no vio. E05, el único yugo amarillo y filmado desde arriba, da 0 %, y por eso el intervalo de test es ancho. Se arregla sumando ejemplos así a train. En los demás pozos, los yugos que pierde los ve con poca confianza. De las 35 fotos de test que pierde fuera de E05, en 34 tenía una caja sobre el yugo con confianza menor a 0,75, y en un video esos cuadros se pueden completar con los vecinos. En CAm-24 el lado derecho queda en 86,6 % y el izquierdo en 98,1 %, y como en test los dos lados dan casi igual (96,8 y 97,0 % sin E05), parece algo de cómo se ve ese yugo desde ese lado.

Contra el criterio de éxito, el mAP50 en test da 0,965 (pedíamos 0,90) y en CAm-24 no hay caída entre horarios. El recall de 0,85 en el peor grupo se cumple en franja, donde la mañana es la más baja con 90,4 %, y en las pinturas roja y óxido, pero no con el amarillo de E05, que es un solo pozo.

Hay que tener en cuenta dos límites. Test tiene solo 9 pozos, así que los intervalos son anchos, y parte de las cajas de evaluación se propagaron con OpenCV a partir de cajas hechas a mano en la misma toma.

El detalle está en [`04_evaluacion.ipynb`](notebooks/04_evaluacion.ipynb), [`05_opencv.ipynb`](notebooks/05_opencv.ipynb) y [`06_comparacion_y_conclusiones.ipynb`](notebooks/06_comparacion_y_conclusiones.ipynb).

---

## 📂 Estructura del proyecto

```text
.
├── README.md
├── pyproject.toml                  # dependencias del análisis, con versiones fijadas
├── requirements-entrenamiento.txt  # dependencias para entrenar y predecir (Ultralytics, PyTorch)
├── src/
│   ├── predecir.py                 # el detector por consola: recibe fotos y devuelve las cajas en JSON
│   └── notebooks/                  # código que usan los cuadernos (datos, split, anotación, entrenamiento, evaluación, OpenCV)
├── notebooks/                      # 01_anotacion → 06_comparacion_y_conclusiones, en orden
├── data/
│   ├── raw/                        # manifiesto.csv, una fila por foto
│   ├── processed/                  # cajas.csv, split.csv y las listas de plantillas de OpenCV
│   └── ejemplos/                   # seis fotos para probar el detector
├── models/
│   ├── corridas/                   # pesos (best.pt) y results.csv de cada entrenamiento
│   ├── predicciones/               # predicciones de YOLO y de OpenCV por conjunto
│   └── ajuste_plantillas/          # puntajes de las búsquedas de OpenCV
├── tests/                          # tests de pytest, del detector y de las métricas
└── docs/                           # página de GitHub Pages, figuras (img/) y medidas de memoria y velocidad (medidas/)
```

---

## ⚙️ Instalación

### Prerrequisitos

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Git
- Para entrenar, una GPU NVIDIA con CUDA. El detector por consola también anda en la CPU, más lento

### Pasos

```bash
# 1. Cloná el repositorio
git clone https://github.com/BrunoGaribaldi/proyecto-final-ia.git
cd proyecto-final-ia

# 2. Creá el entorno virtual
uv venv --python 3.12

# 3. Activalo
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 4. Instalá las dependencias
uv pip install -e .

# 5. Indicá dónde están las fotos (la carpeta que tiene capturas/)
export AIB_DATOS=/ruta/al/dataset
```

Las fotos no son públicas, así que para correr los cuadernos de punta a punta hay que tenerlas. Sin ellas, los cuadernos se pueden leer en GitHub con sus resultados ya guardados. Al volver a ejecutarlos, las tablas de resultados se recalculan con los CSV del repo, pero fallan las celdas que dibujan fotos o miden algo sobre la imagen. El detector sí se puede probar sin el dataset, con las fotos de `data/ejemplos/`.

Para entrenar o volver a predecir con YOLO se usa un entorno aparte, porque Ultralytics instala `opencv-python`, que choca con el `opencv-python-headless` del resto.

```bash
uv venv venv --python 3.12
source venv/bin/activate
uv pip install -r requirements-entrenamiento.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

---

## ▶️ Uso

### Detectar el yugo en una foto

El detector se usa por consola, en el entorno de entrenamiento. Recibe una o más fotos y devuelve, para cada una, las cajas del yugo con su confianza, en píxeles y como fracción de la foto. Usa el modelo elegido en el cuaderno 4 y su umbral de 0,75, y si hay una GPU la usa.

Para probarlo sin el dataset, en `data/ejemplos/` hay seis fotos de pozos que el modelo no vio en el entrenamiento.

```bash
python -m src.predecir data/ejemplos/*.jpg
python -m src.predecir data/ejemplos/E02_20261008_114037_laterald_c1_20.jpg --salida cajas.json
```

| Foto | Qué muestra | Resultado |
|---|---|---|
| `A03_..._c1_20.jpg` | Yugo de lazos rojo | Lo encuentra, con 0,93 |
| `E02_..._c1_20.jpg` | Lazos negros, una variante | Lo encuentra, con 0,94 |
| `P22_..._c1_21.jpg` | Yugo de bloque oxidado, en 4K | Lo encuentra, con 0,95 |
| `P03_..._c1_26.jpg` | Yugo de bloque en 1080p, a contraluz | Lo encuentra, con 0,94 |
| `CAm-24_..._c1_21.jpg` | CAm-24 con la lluvia más fuerte | Lo encuentra, con 0,93 |
| `E05_..._c1_21.jpg` | El yugo amarillo filmado desde arriba | No lo encuentra, es el caso donde falla |

La salida de E02 y de E05 se ve así.

```json
[
  {
    "imagen": "data/ejemplos/E02_20261008_114037_laterald_c1_20.jpg",
    "ancho": 3840,
    "alto": 2160,
    "cajas": [
      {
        "confianza": 0.9444,
        "x1": 1824.2, "y1": 1266.2, "x2": 1929.2, "y2": 1369.0,
        "cx": 0.488723, "cy": 0.609989, "w": 0.027333, "h": 0.047609
      }
    ]
  },
  {
    "imagen": "data/ejemplos/E05_20261102_110844_laterald_c1_21.jpg",
    "ancho": 3840,
    "alto": 2160,
    "cajas": []
  }
]
```

Si una foto no tiene cajas, el detector no encontró el yugo con ese umbral, que se puede cambiar con `--umbral`. Si una foto no se puede leer, su entrada lleva un campo `error` y el resto se procesa igual. Con `python -m src.predecir --help` se ven todas las opciones.

### El baseline de OpenCV

La búsqueda por plantilla es el punto de comparación y no el producto, así que no tiene un comando para una foto suelta. Corre sobre los conjuntos del dataset y necesita las fotos, porque recorta sus 43 plantillas de las fotos de train cada vez que se ejecuta. Por eso no se puede probar con las fotos de `data/ejemplos/`. Sus predicciones sobre test y CAm-24 ya están guardadas en `models/predicciones/plantillas_test.csv` y `models/predicciones/plantillas_cam24.csv`, con las mismas columnas que las de YOLO más la plantilla y el tamaño que ganaron en cada foto, y el cuaderno 6 las mide desde ahí. Los comandos para volver a correrla con el dataset están más abajo, en la lista para reproducir los resultados.

### Los cuadernos y los resultados

Los cuadernos se leen en orden, con el kernel del entorno del proyecto.

```bash
jupyter notebook notebooks/01_anotacion.ipynb
```

| Cuaderno | Qué hace |
|---|---|
| `01_anotacion` | Revisa las etiquetas, define qué es un yugo y arma las cajas |
| `02_eda` | Analiza los datos con las cajas y decide el split por pozo |
| `03_entrenamiento` | Elige el modelo, el `imgsz` y el `batch`, y deja el comando para entrenar |
| `04_evaluacion` | Elige el modelo y el umbral en validación y mide test, CAm-24 y la velocidad |
| `05_opencv` | Arma y ajusta el baseline de búsqueda por plantilla, y lo prueba con plantillas del mismo pozo |
| `06_comparacion_y_conclusiones` | Compara los dos detectores y responde la pregunta del trabajo |

Los pasos pesados se corren por consola, y los cuadernos leen lo que guardan. Para reproducir los resultados, estos son los comandos en orden. Los de YOLO van en el entorno de entrenamiento y los de OpenCV en el del proyecto.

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

Las predicciones quedan en `models/predicciones/`, con una fila por caja, el centro y el tamaño como fracción de la foto, y la confianza.

```text
imagen,conf,cx,cy,w,h
.../E02_..._laterald_c1_01.jpg,0.940444,0.482755,0.126433,0.020363,0.046031
```

Los tests se corren con `pytest`.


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
