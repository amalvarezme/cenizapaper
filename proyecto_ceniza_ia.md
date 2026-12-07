# Morfometría y clasificación con inteligencia artificial de partículas de ceniza volcánica colombiana, con transferencia educativa y comunitaria

**Versión:** borrador 0.1, 2026-12-07
**Área:** vulcanología, visión por computador, IA en el borde (*edge AI*), apropiación social del conocimiento

---

## 1. Resumen

Proponemos desarrollar modelos de visión por computador **ligeros (≤ 5 M de parámetros)** que detecten, segmenten y clasifiquen partículas de ceniza volcánica por componente (juvenil, lítico, cristal libre, material alterado) y por morfología (bloque, vesicular, elongada, redondeada), y que se ejecuten **sin conexión a internet** sobre teléfonos móviles y placas embebidas. Preentrenaremos los modelos con bases de datos internacionales públicas (VolcAshDB) y los ajustaremos con un **conjunto nuevo y abierto de ceniza colombiana** (Nevado del Ruiz, Galeras, Puracé, Chiles–Cerro Negro, Nevado del Huila), capturado en el laboratorio y con microscopios de bajo costo que se acoplan al celular. La transferencia se hará con un kit didáctico (celular + lente de microscopio + aplicación) para colegios, vigías comunitarios y gestores del riesgo en las zonas de influencia volcánica.

## 2. Planteamiento del problema

- El análisis de componentes de la ceniza (qué proporción es juvenil y qué proporción es lítica o alterada) indica si una erupción es freática, freatomagmática o magmática. Por eso es un insumo de vigilancia volcánica.
- Hoy ese análisis es **manual**: un petrólogo clasifica cientos de partículas bajo la lupa binocular. Es lento, subjetivo y depende de pocos expertos.
- Los modelos publicados que lo automatizan (ViT, XGBoost) **no están diseñados para equipos de bajo costo** y se entrenaron sin muestras colombianas.
- Las comunidades expuestas a la caída de ceniza (Manizales, Pasto, Popayán, Villamaría, municipios del Huila y Tolima) tienen poco acceso a herramientas que les permitan **entender y observar** la ceniza.

**Pregunta de investigación:** ¿un modelo de menos de 5 M de parámetros, cuantizado a INT8 y ejecutado en un celular, alcanza una exactitud cercana a la del modelo de referencia (Vision Transformer, ≈ 93 % de exactitud sobre VolcAshDB) al clasificar componentes de ceniza volcánica colombiana?

## 3. Objetivos

### General
Desarrollar y validar un sistema de morfometría y clasificación de partículas de ceniza volcánica colombiana basado en modelos ligeros de IA desplegables en dispositivos móviles y embebidos, y transferirlo a comunidades educativas y de gestión del riesgo.

### Específicos
1. **Datos:** construir y publicar un conjunto de datos abierto de imágenes etiquetadas de ceniza colombiana (meta ≥ 5.000 partículas), con protocolo de captura en laboratorio y con celular.
2. **Morfometría:** implementar un pipeline reproducible de descriptores de forma, textura y color, compatible con los 33 descriptores de VolcAshDB.
3. **Modelos:** entrenar y comparar detectores y clasificadores ligeros con transferencia de aprendizaje y destilación de conocimiento, y optimizarlos para el borde (cuantización, poda).
4. **Despliegue:** integrar el mejor modelo en una aplicación móvil sin conexión y en un prototipo embebido, y medir latencia, consumo y exactitud en el dispositivo.
5. **Transferencia:** diseñar y probar un kit didáctico y talleres con colegios, vigías y consejos municipales de gestión del riesgo.

## 4. Bases de datos públicas utilizables

| Base de datos | Contenido | Etiquetas | Acceso | Uso en el proyecto |
|---|---|---|---|---|
| **VolcAshDB v2** (Benet et al., 2025, *Scientific Data*) | 11.808 partículas, 53 muestras, 13 volcanes; imágenes de microscopio óptico multifoco + 33 descriptores | cristal libre, alterado, juvenil, lítico (+ subtipos) | Figshare, colección 7644656 (v2, 2025-03-25) | **Preentrenamiento principal** y línea base |
| **VolcAshDB web** (Benet et al., 2024, *Bull. Volcanol.*) | > 6.300 imágenes multifoco de alta resolución | mismas 4 clases | volcash.wovodat.org | Exploración visual y descarga por muestra |
| **Liu, Cashman & Rust (2015) ash shape data** | Medidas de tamaño y forma sobre imágenes SEM de electrones retrodispersados | parámetros de forma (solidez, convexidad, razón axial, factor de forma) | Repositorio Univ. de Bristol | Validar el módulo de morfometría |
| **Nurfiani & Bouvet de Maisonneuve** | Tabla de parámetros de forma y dimensión fractal de partículas reales y sintéticas | estilo eruptivo | Mendeley Data `y8d3d5b7cs` | Descriptores fractales y validación |
| **Shoji et al. (2018)** | Imágenes Morphologi G3 de cuatro formas básicas | bloque, vesicular, elongada, redondeada | No hay disponibilidad pública confirmada: **solicitar a los autores** | Tarea auxiliar de forma |

**Brecha:** **no encontramos ningún conjunto público con ceniza colombiana**. Hay caracterizaciones publicadas (componentes y SEM de la erupción del Ruiz de 1984 al presente, Galeras holoceno, Nevado del Huila 2007–2009) pero no imágenes etiquetadas. Eso convierte el conjunto colombiano (Objetivo 1) en un **aporte original** del proyecto.

> Pendiente: confirmar la licencia de VolcAshDB en Figshare antes de redistribuir imágenes derivadas.

### Socios de datos sugeridos
- Servicio Geológico Colombiano (SGC): observatorios vulcanológicos de Manizales, Pasto y Popayán, que tienen muestras de caída de ceniza.
- Earth Observatory of Singapore (autores de VolcAshDB): protocolo de etiquetado y posible inclusión de las muestras colombianas en VolcAshDB.
- Universidades con laboratorios de petrografía (UNAL, U. de Caldas, U. de Nariño, U. del Cauca).

## 5. Metodología

### 5.1 Adquisición y etiquetado
- **Dos dominios de captura:** (a) lupa binocular con apilamiento de foco, comparable a VolcAshDB; (b) celular con lente de microscopio de bajo costo (60–100×), que es el dominio del despliegue comunitario.
- Muestras tamizadas en fracciones estándar (p. ej. 250–500 µm), lavadas, sobre fondo uniforme y con escala de referencia.
- **Segmentación asistida** con un modelo de segmentación general (MobileSAM o FastSAM) y corrección manual. Etiquetado de componentes por petrólogos con el esquema de VolcAshDB; acuerdo entre anotadores medido con kappa de Cohen.
- **División de datos por muestra o erupción, nunca por partícula**, para evitar fuga de información entre entrenamiento y prueba.

### 5.2 Morfometría
- Descriptores con `scikit-image` (`regionprops`): área, perímetro, solidez, convexidad, razón axial, circularidad, rugosidad, dimensión fractal.
- Textura (GLCM, LBP) y color (HSV, momentos), alineados con los 33 descriptores de VolcAshDB para comparar directamente.
- Línea base con modelos clásicos (XGBoost, Random Forest) sobre descriptores: es interpretable y cabe en un microcontrolador.

### 5.3 Modelos ligeros candidatos

| Tarea | Modelo | Parámetros aprox. | Motivo |
|---|---|---|---|
| Detección + segmentación (imagen con muchas partículas) | YOLO11n-seg / YOLOv8n-seg | ~3 M | Detección por instancia en tiempo real en celular |
| Detección ultraligera | NanoDet-Plus-m | ~1,2 M | Placas con poca memoria |
| Clasificación por partícula | MobileNetV3-Small / MobileNetV4-Conv-S | 2,5–3,8 M | Muy optimizados para CPU y NPU móviles |
| Clasificación por partícula | EfficientNet-Lite0 | ~4,7 M | Sin operaciones problemáticas para TFLite |
| Clasificación por partícula | GhostNetV2 | ~6 M (variantes menores) | Buena relación exactitud/FLOPs |
| Docente (*teacher*) | ViT-B/16 o ConvNeXt-T | 28–86 M | Solo para destilar; no se despliega |

**Estrategia de entrenamiento**
1. Preentrenamiento en ImageNet → ajuste fino en VolcAshDB v2 → ajuste fino en el conjunto colombiano.
2. **Destilación de conocimiento**: un docente grande (ViT, que en la literatura alcanza ≈ 93 % de exactitud) entrena al modelo ligero.
3. **Adaptación de dominio** entre lupa y celular: aumentos de color y desenfoque, normalización de estilo y, si hace falta, adaptación no supervisada.
4. **Modelo híbrido**: la red recibe la imagen y además los descriptores morfométricos (fusión tardía), lo que mejora la interpretabilidad.
5. Manejo del desbalance de clases: *focal loss* y muestreo balanceado.

### 5.4 Optimización y despliegue
- Cuantización INT8 posentrenamiento y, si se pierde exactitud, entrenamiento consciente de la cuantización (QAT); poda estructurada.
- Formatos de exportación: LiteRT (TFLite) para Android, Core ML para iOS, ONNX Runtime Mobile y ncnn.
- Hardware objetivo:
  - **Celular Android de gama media** (dispositivo principal de transferencia).
  - **Raspberry Pi 5** (CPU, y opcionalmente con acelerador Hailo-8L) para estaciones fijas.
  - **ESP32-S3** solo para el clasificador sobre descriptores (XGBoost o una MLP pequeña), como prueba de concepto de ultra bajo costo.
- Aplicación móvil sin conexión: captura → segmentación → conteo por clase → histograma de componentes y de formas → exportación CSV.

### 5.5 Métricas de evaluación
- **Detección:** mAP@0.5 y mAP@0.5:0.95, recall por clase.
- **Clasificación:** F1 macro, matriz de confusión, calibración (ECE).
- **Componentes:** error absoluto en la proporción de cada componente por muestra frente al conteo del experto. Es la métrica que importa para vigilancia.
- **Borde:** parámetros, MFLOPs, tamaño del modelo (MB), latencia (ms por imagen), memoria pico y energía por inferencia.
- **Robustez:** exactitud por volcán y por dominio de captura, y validación cruzada dejando un volcán fuera.

## 6. Transferencia educativa y comunitaria

- **Kit "Mira tu ceniza":** celular + lente de microscopio + tarjeta de escala + guía impresa + aplicación sin conexión.
- **Talleres** con colegios en zonas de influencia del Ruiz, Galeras y Puracé, alineados con las ciencias naturales escolares: qué es la ceniza, cómo se forma y qué nos dice su forma.
- **Vigías comunitarios y CMGRD:** protocolo de recolección de ceniza (bandeja, fecha, ubicación) que alimente una **red de muestreo ciudadano** coordinada con el SGC.
- **Ciencia abierta:** conjunto de datos, código y modelos publicados con licencias abiertas (CC BY 4.0 para los datos, MIT o Apache-2.0 para el código).
- **Indicadores:** número de instituciones y participantes, muestras ciudadanas recolectadas, ganancia de aprendizaje medida con pre y postest, y uso de la aplicación.

> Mensaje clave para la comunidad: la aplicación es educativa y complementaria. **No reemplaza los boletines oficiales del SGC** ni sus niveles de alerta.

## 7. Cronograma (24 meses)

| Fase | Meses | Entregables |
|---|---|---|
| 1. Datos públicos y línea base | 1–4 | Pipeline morfométrico, líneas base sobre VolcAshDB |
| 2. Campaña de muestreo y etiquetado colombiano | 3–10 | Conjunto colombiano v1, protocolo de captura |
| 3. Modelos ligeros, destilación y adaptación de dominio | 8–15 | Comparativo de modelos, artículo 1 |
| 4. Optimización y despliegue | 13–18 | Aplicación móvil y prototipo embebido, artículo 2 (datos) |
| 5. Transferencia y validación en campo | 16–24 | Kit, talleres, evaluación pedagógica, artículo 3 |

## 8. Productos esperados
- Conjunto de datos abierto de ceniza volcánica colombiana (artículo tipo *data paper*).
- Artículo sobre modelos ligeros para clasificación de ceniza en el borde.
- Aplicación móvil y prototipo embebido de código abierto.
- Kit didáctico, guía docente y evaluación de apropiación social.
- Formación de estudiantes de pregrado y posgrado.

## 9. Riesgos y mitigación

| Riesgo | Mitigación |
|---|---|
| Acceso limitado a muestras del SGC | Convenio temprano; muestreo de depósitos recientes con permisos |
| Cambio de dominio entre lupa y celular | Capturar ambos dominios de las mismas muestras; adaptación de dominio |
| Pocas partículas juveniles o desbalance de clases | *Focal loss*, aumento de datos, muestreo dirigido por erupción |
| Desacuerdo entre expertos al etiquetar | Doble anotación, kappa, clase "incierto" |
| Uso de la app como si fuera una alerta oficial | Advertencias en la app y articulación con el SGC y las CMGRD |

## 10. Referencias clave
- Benet, D., Costa, F., Widiwijayanti, C., et al. (2024). VolcAshDB: a Volcanic Ash DataBase of classified particle images and features. *Bulletin of Volcanology*. https://doi.org/10.1007/s00445-023-01695-4
- Benet, D., Costa, F., & Widiwijayanti, C. (2024). [Clasificación de ceniza con XGBoost y Vision Transformer sobre VolcAshDB; verificar título exacto]. *Geochemistry, Geophysics, Geosystems*. https://doaj.org/article/f79d41b2dc0142378201fbed708906ec
- Benet, D., et al. (2025). A repository-hosted dataset of volcanic ash particle images and features. *Scientific Data*. https://doi.org/10.1038/s41597-025-04942-9
- VolcAshDB dataset (Figshare). https://figshare.com/collections/VolcAshDB_Dataset_of_classified_volcanic_ash_particle_images_and_features/7644656
- Shoji, D., Noguchi, R., Otsuki, S., & Hino, H. (2018). Classification of volcanic ash particles using a convolutional neural network and probability. *Scientific Reports*, 8, 8111. https://doi.org/10.1038/s41598-018-26200-2
- Liu, E. J., Cashman, K. V., & Rust, A. C. (2015). Optimising shape analysis to quantify volcanic ash morphology. *GeoResJ*. Datos: https://research-information.bris.ac.uk/en/datasets/liu-et-al-2015-ash-shape-data/
- Nurfiani, D., & Bouvet de Maisonneuve, C. Shape data. Mendeley Data. https://data.mendeley.com/datasets/y8d3d5b7cs
- Finding eruptive mechanisms through pyroclasts from the current eruption (1984–present) at Nevado del Ruiz Volcanic Complex, Colombia. *J. Volcanol. Geotherm. Res.* https://www.sciencedirect.com/science/article/abs/pii/S0377027317306996
- New evidence of Holocene pyroclastic density currents at Galeras volcano, Colombia. *J. Volcanol. Geotherm. Res.* (2024). https://www.sciencedirect.com/science/article/pii/S0377027324001951
- Componentry time series at Tungurahua with FastSAM segmentation. EGU26-18595. https://meetingorganizer.copernicus.org/EGU26/EGU26-18595.html
