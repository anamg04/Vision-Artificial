# Visión Artificial - Prácticas

**Autora:** Ana Martínez García

**Breve descripción:**  
El propósito de este proyecto es desarrollar diferentes aplicaciones utilizando técnicas de **Visión Artificial** mediante Python y OpenCV. A lo largo de las distintas prácticas se implementan algoritmos de procesamiento de imágenes para resolver problemas relacionados con la calibración de cámaras, el análisis de tráfico, la detección de movimiento, la clasificación de imágenes, el aprendizaje profundo y la rectificación de imágenes.


El **Ejercicio 1** consiste en la **calibración de una cámara** a partir de imágenes de un patrón de calibración. El sistema obtiene los parámetros intrínsecos de la cámara, permitiendo corregir distorsiones y mejorar la precisión en posteriores procesos de visión artificial.

El **Ejercicio 2** implementa un **sistema de análisis de tráfico**, capaz de detectar y contabilizar vehículos que atraviesan una determinada zona de la imagen. Además, genera estadísticas de circulación y gráficos con la evolución temporal del tráfico.

El **Ejercicio 3** consiste en un **sistema de detección de movimiento**, que monitoriza una escena mediante vídeo y detecta eventos de actividad. Cuando se produce un movimiento significativo, el sistema almacena automáticamente el vídeo del evento y puede integrarse con un bot para enviar notificaciones.

El **Ejercicio 4** consiste en un **clasificador de imágenes**, capaz de identificar la categoría de una imagen a partir de sus características visuales empleando técnicas de clasificación estudiadas durante la asignatura.

El **Ejercicio 5** implementa un sistema basado en **Deep Learning**, utilizando redes neuronales convolucionales para realizar tareas de clasificación o reconocimiento de imágenes con un mayor nivel de precisión que los métodos clásicos.

El **Ejercicio 6** desarrolla un sistema de **rectificación de imágenes**, aplicando transformaciones geométricas para corregir la perspectiva y obtener una representación frontal de la escena, facilitando su posterior análisis.

Además, el repositorio incluye una **memoria** en la que se describe el desarrollo de todas las prácticas, la metodología empleada, los experimentos realizados y los resultados obtenidos.

## Estructura del proyecto

- **Ejercicio1Calibracion/**: Calibración de cámaras mediante OpenCV.
- **Ejercicio2AnalisisDeTrafico/**: Detección, seguimiento y análisis de vehículos.
- **Ejercicio3Actividad/**: Detección automática de movimiento.
- **Ejercicio4Clasificador/**: Clasificación de imágenes mediante técnicas de visión artificial.
- **Ejercicio5DL/**: Clasificación y reconocimiento utilizando Deep Learning.
- **Ejercicio6Rectificacion/**: Rectificación geométrica y corrección de perspectiva de imágenes.
- **Memoria/**: Documento con la explicación teórica, metodología, resultados obtenidos y conclusiones de todas las prácticas realizadas.

## Ejecución de la aplicación

Cada ejercicio puede ejecutarse de forma independiente. Para ello, basta con abrir el proyecto en Visual Studio Code (o cualquier IDE compatible con Python) e instalar las dependencias indicadas.

Los scripts principales de cada práctica se encuentran dentro de la carpeta correspondiente a cada ejercicio.

La aplicación utiliza principalmente **Python**, **OpenCV**, **NumPy** y otras bibliotecas auxiliares para el procesamiento de imágenes, el análisis de vídeo y la representación de resultados.
