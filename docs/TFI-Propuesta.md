# **Propuesta de Trabajo Final Integrador**

**a) Nombre y apellido del Alumno:** Iván Knopoff 

     **Carrera:** Especialización en Inteligencia de Datos orientada a Big Data

**b) Directores:** Dra. Laura Lanzarini, Dr. Aurelio Fernández

**c) Título del Tema de Trabajo Final propuesto**

   *Predicción de trayectorias de los hogares respecto de la línea de pobreza a partir de datos longitudinales de la EPH (2003–2025)*

**d) Motivación y Objetivo** 

La pobreza es uno de los principales problemas socioeconómicos de la Argentina, y su medición es central para diseñar y evaluar políticas públicas. La Encuesta Permanente de Hogares (EPH), elaborada por el Instituto Nacional de Estadística y Censos (INDEC), constituye una de las principales fuentes para estudiar las condiciones de vida de la población urbana (INDEC, s. f.).

Una parte considerable de la literatura basada en la EPH adoptó una perspectiva descriptiva o inferencial tradicional, orientada a estimar indicadores de pobreza, caracterizar perfiles poblacionales o analizar los determinantes socioeconómicos asociados a dicha condición. Incluso los trabajos que aprovechan el panel de la encuesta para estudiar la dinámica de la pobreza (Paz, 2002; Venturi Grosso, 2019\) o del empleo formal (Beccaria et al., 2022\)  explican transiciones ya ocurridas, con herramientas estadísticas clásicas.

En los últimos años han comenzado a aparecer trabajos que aplican técnicas de aprendizaje automático sobre los datos de la EPH. Hasta donde se relevó, son investigaciones que se orientan a la clasificación de los hogares según su condición de pobreza en el mismo trimestre, utilizando variables sociales no monetarias y con una partición en la que, por la rotación de la encuesta, un mismo hogar puede aparecer en los datos de entrenamiento y de prueba (Dabús, 2020). Alvarez (2025) avanza hacia la predicción a un año, pero sobre transiciones laborales individuales. 

Por otra parte, el problema de la no respuesta y la subdeclaración de ingresos limita la medición de la pobreza. Esto tiene su propia línea de investigación con técnicas estadísticas (Donza, 2013; INDEC, 2017\) y, más recientemente, utilizando el aprendizaje automático y registros administrativos (Lastra, 2022).

En el plano internacional, diversos estudios han demostrado el potencial del aprendizaje automático para la estimación de condiciones socioeconómicas y la identificación de hogares vulnerables. Por ejemplo, Jean et al. (2016) mostraron que la combinación de imágenes satelitales y técnicas de aprendizaje profundo permite predecir niveles de pobreza en países en desarrollo, mientras que Blumenstock et al. (2015) utilizaron información anonimizada de telefonía móvil para estimar condiciones de bienestar económico con elevados niveles de precisión. Estas investigaciones evidencian la creciente utilización de técnicas de inteligencia de datos para complementar los métodos tradicionales de medición socioeconómica.

Sin embargo, los trabajos con aprendizaje automático se concentran en clasificar situaciones observadas en el mismo período o en imputar ingresos faltantes o corregirlos, y los que estudian la dinámica de la pobreza describen transiciones ya ocurridas. Este trabajo busca anticipar la trayectoria futura de cada hogar a partir de la información disponible en el momento de la predicción.

Aprovechando la estructura de panel rotativo de la EPH, que permite observar al mismo hogar un trimestre y un año después, se propone desarrollar modelos de aprendizaje supervisado que anticipen cómo se mueve cada hogar respecto de la línea de pobreza. Este enfoque abarca a todos los hogares, no solo a los pobres, y permite distinguir los que tienden a acercarse a la línea de los que se alejan de ella, así como el riesgo de entrar en la pobreza del de no poder salir. Un sistema de alerta temprana de qué hogares se acercan o se alejan de la línea permitiría focalizar políticas de manera preventiva y no solamente reactiva.

El objetivo general del trabajo consiste en desarrollar y evaluar modelos de aprendizaje supervisado que anticipen la trayectoria de los hogares argentinos respecto de la línea de pobreza, utilizando información longitudinal de la Encuesta Permanente de Hogares. Asimismo, se analizará el impacto que diferentes estrategias de tratamiento de la no respuesta de ingresos pueden tener sobre la capacidad predictiva de dichos modelos. 

Los objetivos específicos son los siguientes:

* Determinar en qué medida la información relevada por la EPH permite anticipar cuánto se acerca o se aleja cada hogar de la línea de pobreza, incluidos los que no son pobres, así como su entrada en la pobreza o su permanencia en ella, más allá de suponer que la situación del hogar se mantiene o vuelve al promedio de su decil.

* Evaluar la capacidad predictiva de distintas técnicas de aprendizaje supervisado y su estabilidad a lo largo del tiempo.

* Analizar la influencia de las características demográficas, educativas, laborales y habitacionales sobre la trayectoria futura de los hogares.

* Estudiar el efecto de distintas estrategias de tratamiento de la no respuesta de ingresos sobre el desempeño y las conclusiones de los modelos predictivos.

* Identificar perfiles de hogares con mayor riesgo de empobrecerse, distinguiendo el riesgo de ingresar a la pobreza del de no poder salir de ella.


**e) Plan de Trabajo con Actividades y Tiempos** 

Se trabajará con los 86 trimestres publicados entre 2003 y 2025[^1], vinculando a cada hogar con su observación un trimestre y un año después. Se definen tres objetivos de modelado: la variación a un trimestre y a un año de la razón entre el ingreso del hogar y la línea, que mide cuánto se acerca o se aleja de ella, para todos los hogares; la entrada en la pobreza, entre los hogares no pobres; y la permanencia en ella, entre los pobres. Como la canasta regional oficial existe desde 2016, se reportarán dos mediciones: 2016–2025 con la canasta oficial y 2003–2025 extendiendo las líneas hacia atrás según la propuesta metodológica de Tornarolli (2018), con el índice de precios por provincias de CIFRA-CTA para 2007–2015, y contrastándolas con las series comparables publicadas en ese trabajo[^2]. Las técnicas (modelo lineal regularizado, árbol de decisión, random forest y gradient boosting) se compararán entre sí y contra dos referencias que no aprenden de los predictores: la persistencia y el promedio por decil de distancia a la línea. La selección se hará con validación walk-forward dentro del período de entrenamiento, y 2023–2025 quedará reservado como prueba final, que se evalúa una sola vez. La no respuesta de ingresos se tratará como análisis de sensibilidad en todo el período: desde 2016 los no respondentes están identificados en la base, y entre 2003 y 2015 los ingresos imputados por el INDEC están marcados, lo que permite conservarlos para las tasas y los niveles y tratarlos como no declarados para las trayectorias. Además, se compararán distintas estrategias (excluir, conservar y reponderar) para ver si cambian el desempeño y las conclusiones de los modelos.

El trabajo se desarrollará en un período estimado de seis meses, organizado en las siguientes etapas:

Etapa 1\. Revisión bibliográfica y diseño metodológico (Mes 1\)

* Relevamiento de antecedentes sobre pobreza, vulnerabilidad socioeconómica y aprendizaje automático.

* Revisión de trabajos relacionados con la EPH, imputación de ingresos y modelos predictivos.

* Definición del marco conceptual y metodológico del trabajo.

Etapa 2\. Construcción y preparación de la base de datos (Mes 2\)

* Obtención y procesamiento de los microdatos de la EPH.

* Construcción de una base longitudinal a partir de la vinculación de hogares observados en distintos períodos.

* Análisis de calidad de datos y tratamiento de valores faltantes.

* Definición de las variables explicativas y de las variables objetivo.

Etapa 3\. Desarrollo de modelos predictivos (Meses 3 y 4\)

* Construcción de los conjuntos de entrenamiento y evaluación.

* Implementación y comparación de distintos modelos de aprendizaje supervisado.

* Evaluación del impacto de diferentes estrategias de tratamiento de la no respuesta de ingresos.

* Selección del modelo con mejor capacidad predictiva.

Etapa 4\. Análisis e interpretación de resultados (Mes 5\)

* Evaluación del desempeño de los modelos desarrollados.

* Identificación de los factores más relevantes asociados al riesgo futuro de pobreza y al movimiento de los hogares respecto de la línea.

* Elaboración de visualizaciones y análisis de los resultados obtenidos.

Etapa 5\. Redacción del informe final y preparación de la defensa (Mes 6\)

* Redacción del informe final.

* Elaboración de conclusiones y líneas futuras de investigación.

* Preparación de la presentación para la defensa del trabajo.

| Actividades | M1 | M2 | M3 | M4 | M5 | M6 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| *Revisión bibliográfica* | X |  |  |  |  |  |
| *Diseño metodológico* | X |  |  |  |  |  |
| *Construcción del panel EPH* |  | X |  |  |  |  |
| *Preparación y depuración de datos* |  | X |  |  |  |  |
| *Desarrollo de modelos predictivos* |  |  | X | X |  |  |
| *Evaluación y selección de modelos* |  |  | X | X |  |  |
| *Análisis e interpretación de resultados* |  |  |  |  | X |  |
| *Elaboración de visualizaciones* |  |  |  |  | X |  |
| *Redacción del informe final* |  |  |  |  |  | X |
| *Preparación de la defensa* |  |  |  |  |  | X |

**f) Posibilidades de Realización en el Ámbito del Alumno** 

La realización del presente trabajo resulta factible debido a la disponibilidad de las fuentes de información necesarias y a los recursos técnicos con los que cuenta el tesista. Los microdatos de la Encuesta Permanente de Hogares (EPH), junto con la documentación metodológica asociada y diversos indicadores socioeconómicos complementarios, son de acceso público, lo que garantiza la disponibilidad de la información requerida para el desarrollo de este TFI.

Asimismo, el tesista dispone de la infraestructura informática necesaria para el almacenamiento, procesamiento y análisis de datos, así como de los conocimientos metodológicos y técnicos requeridos para la aplicación de técnicas de aprendizaje automático sobre datos socioeconómicos.

La temática propuesta se encuentra además estrechamente vinculada con los contenidos abordados durante la carrera de Especialización en Inteligencia de Datos orientada a Big Data, integrando aspectos relacionados con la preparación y análisis de datos, el desarrollo de modelos predictivos, la evaluación de su desempeño y la comunicación de resultados. En consecuencia, el tesista posee las condiciones técnicas, metodológicas y operativas necesarias para llevar adelante el trabajo y cumplir con los objetivos planteados dentro de los plazos previstos.

**g) Bibliografía básica relacionada**

* Alvarez, F. (2025). Predicción del empleo formal en la Argentina aplicando algoritmos de aprendizaje automático. En *Memorias de las 54 JAIIO – Simposio de Informática en el Estado (SIE 2025\)* (pp. 167–179). SADIO. 

* Beccaria, L. A., Filipetto, S. M. y Mura, N. (2022). Heterogeneidad en el sector informal y transiciones entre estados. Un análisis de largo plazo para el mercado laboral argentino. *Desarrollo y Sociedad*, (92), 195–235.

* Blumenstock, J., Cadamuro, G. y On, R. (2015). Predicting poverty and wealth from mobile phone metadata. *Science*, 350(6264), 1073–1076.

* Dabús, A. (2020). *Pobreza en Argentina: un análisis predictivo utilizando herramientas de machine learning* \[Tesis de maestría, Universidad de San Andrés\].

* Donza, E. (2013). Método de imputación de la no respuesta en las preguntas de ingresos en la Encuesta Permanente de Hogares. Gran Buenos Aires 1990–2010. X Jornadas de Sociología, Facultad de Ciencias Sociales, UBA.

* INDEC. (2016). *La medición de la pobreza y la indigencia en la Argentina* (Metodología INDEC N.º 22). Instituto Nacional de Estadística y Censos.

* INDEC. (2017). *No respuesta de ingresos en la Encuesta Permanente de Hogares*. Instituto Nacional de Estadística y Censos.

* Jean, N., Burke, M., Xie, M., Davis, W., Lobell, D. y Ermon, S. (2016). Combining satellite imagery and machine learning to predict poverty. *Science*, 353(6301), 790–794.

* Lastra, F. (2022). Imputación de ingresos en la Encuesta Permanente de Hogares en base a los datos del Sistema Integrado Previsional Argentino mediante modelos de machine learning. Trabajo Final de Especialización, Facultad de Ciencias Exactas y Naturales, UBA.

* Paz, J. A. (2002). Una introducción a la dinámica de la pobreza en la Argentina. Universidad del CEMA. 

* Tornarolli, L. (2018). *Series comparables de indigencia y pobreza: una propuesta metodológica*. CEDLAS, Facultad de Ciencias Económicas, Universidad Nacional de La Plata. ISSN 1853-0168.

* Venturi Grosso, L. (2019). Dinámica de la pobreza en Argentina: una estimación con múltiples paneles sintéticos. Documento de Trabajo 242, CEDLAS-UNLP. 

**Fuentes de datos**

* INDEC. (s. f.). Encuesta Permanente de Hogares: bases de microdatos y documentación metodológica. Instituto Nacional de Estadística y Censos.

* INDEC. Canasta Básica Alimentaria y Canasta Básica Total regionales.

* INDEC. Índice de Precios al Consumidor.

* CIFRA-CTA. Índice de Precios al Consumidor por provincias, 2007–2018.

[^1]:  No existen los datos para los trimestres 2007T3 y 2015T3, 2015T4 y 2016T1.

[^2]:  Se adopta la propuesta de Tornarolli (2018) porque reconstruye las líneas de pobreza e indigencia anteriores a 2016 con la metodología oficial vigente del INDEC (INDEC, 2016), a partir de canastas oficiales como anclas, lo que da continuidad con las mediciones desde 2016\. Además, publica series comparables calculadas sobre la misma EPH, que permiten contrastar la reconstrucción. Otras series disponibles para el período, como la del Observatorio de la Deuda Social Argentina (UCA), usan la canasta de la metodología anterior, otro índice de precios y una encuesta propia, por lo que no son comparables con estas líneas.