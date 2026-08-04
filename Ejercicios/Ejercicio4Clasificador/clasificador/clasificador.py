#!/usr/bin/env python

# Aplicación sencilla de reconocimiento de imágenes.
# Cada fotograma de entrada se compara con los modelos utilizando el método seleccionado 
# y se muestra información sobre el resultado (el modelo más parecido o probable, las 
# distancias a los diferentes modelos, alguna medida de confianza, etc.).

# Uso: ./recognition.py --models=<directorio> --method=<nombre> [opciones]

# Métodos disponibles:
#    - embedding: MediaPipe Image Embedder con similitud coseno
#    - procustes: Reconocimiento de gestos de mano basado en distancia de Procustes
#    - shapes: Coincidencia de contornos (formas)
#    - sift: SIFT keypoints con ratio test

import cv2 as cv
import sys
from pathlib import Path
from datetime import datetime

from umucv.stream import autoStream
from umucv.util import putText, read_arguments

# Importa los métodos disponibles para reconocimiento
from methods.embedding import EmbeddingMethod
from methods.procustes import ProcustesMethod
from methods.shapes import ShapesMethod
from methods.sift import SiftMethod

# Diccionario de métodos disponibles para reconocimiento, mapeando el nombre del método a su clase correspondiente
AVAILABLE_METHODS = {
    'embedding': EmbeddingMethod,
    'procustes': ProcustesMethod,
    'shapes': ShapesMethod,
    'sift': SiftMethod,
}

# Función para obtener la clase del método de reconocimiento a partir de su nombre
def get_method(name):
    if name not in AVAILABLE_METHODS:
        raise ValueError(f"Método desconocido: {name}. Disponibles: {list(AVAILABLE_METHODS.keys())}")
    return AVAILABLE_METHODS[name]

# Definición de argumentos de línea de comandos para selección de método y directorio de modelos
def my_arguments(parser):
    parser.add_argument('--models', help='Directorio con modelos de imágenes', type=str, required=True)
    parser.add_argument('--method', help=f'Método de reconocimiento: {", ".join(AVAILABLE_METHODS.keys())}', type=str, default='embedding', choices=list(AVAILABLE_METHODS.keys()))

# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)

# Configuración inicial
models_dir = args.models # Directorio donde se encuentran las imágenes de los modelos a reconocer
method_name = args.method # Método de reconocimiento a usar (embedding, procustes, shapes, sift)

# Valida la ruta del directorio
models_path = Path(models_dir)
if not models_path.exists():
    print(f"ERROR: Directorio no existe: {models_dir}")
    sys.exit(1)

# Imprime el método de reconocimiento y directorio de modelos seleccionados
print(f"\n{'='*60}")
print(f"Método: {method_name}")
print(f"Directorio de modelos: {models_dir}")
print(f"{'='*60}\n")

# Inicializa el método de reconocimiento seleccionado
try:
    MethodClass = get_method(method_name) # Obtiene la clase del método seleccionado
    recognizer = MethodClass() # Crea una instancia del método de reconocimiento
except Exception as e:
    print(f"ERROR inicializando método: {e}")
    sys.exit(1)

# Carga los modelos
print(f"Cargando modelos desde {models_dir}...")
try:
    recognizer.load_models_from_directory(models_dir) # Carga las imágenes de los modelos desde el directorio especificado y precomputa sus características
    print(f"{len(recognizer.models)} modelos cargados\n") # Imprime la cantidad de modelos cargados exitosamente
except Exception as e:
    print(f"ERROR cargando modelos: {e}")
    sys.exit(1)

# Stream de captura
print("Iniciando captura...")
# Imprime las instrucciones de uso y control al iniciar la aplicación
print("Teclas de control:\n   c: Capturar frame actual como nuevo modelo y guardarlo en la carpeta de modelos\n   d: Listar modelos cargados\n   r: Recargar modelos desde directorio\n   x: Limpiar la base de modelos\n   ESC/q: Salir")


frame_count = 0 # Contador de frames procesados
new_model_count = 0 # Contador de nuevos modelos capturados durante la sesión

# Bucle principal de captura y reconocimiento
for key, frame in autoStream():
    frame_count += 1 # Incrementa el contador de frames
    raw_frame = frame.copy() # Guarda una copia del frame original sin procesar para usarlo como modelo si se captura un nuevo modelo
    
    # Reconocer el frame actual utilizando el método seleccionado y dibujar el resultado en la imagen
    try:
        result = recognizer.recognize(frame)
        frame = recognizer.draw_result(frame, result)
    except Exception as e:
        putText(frame, f"Error en reconocimiento: {str(e)[:40]}", 
               color=(0, 0, 255))
    
    # Mostrar contador de frames y cantidad de modelos cargados en la parte inferior de la imagen
    putText(frame, f"Frame {frame_count} | {len(recognizer.models)} modelos",
           orig=(10, frame.shape[0] - 10), color=(150, 150, 150), scale=0.6)
    
    # Muestra el frame procesado en la ventana 'Recognition'
    cv.imshow('Recognition', frame)
    
    # Procesamiento de teclas
    if key == ord('q') or key == 27:  # ESC o 'q' para salir
        print("\nSaliendo...")
        break
    
    elif key == ord('c'):  # 'c' para capturar nuevo modelo
        # Genera un nombre único para el nuevo modelo con la fecha y hora actual
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") 
        model_name = f"model_{timestamp}"
        try:
            recognizer.add_model(model_name, raw_frame) # Agrega el frame crudo como un nuevo modelo al reconocedor (precomputando sus características)
            new_model_count += 1 # Incrementa el contador de nuevos modelos capturados
            model_file = models_path / f"{model_name}.png" # Ruta completa para guardar la imagen del nuevo modelo en el directorio de modelos
            if cv.imwrite(str(model_file), raw_frame): # Guarda la imagen del nuevo modelo en el directorio de modelos
                print(f"Modelo capturado y guardado: {model_file}")
            else:
                print(f"Modelo capturado en memoria, pero no se pudo guardar: {model_file}")
        except Exception as e:
            print(f"ERROR capturando modelo: {e}")
    
    elif key == ord('d'):  # 'd' para listar modelos cargados
        print(f"\n{len(recognizer.models)} modelos cargados:")
        for name in recognizer.model_names: # Imprime el nombre de cada modelo cargado en la base de modelos
            print(f"  - {name}")
        print()
    
    elif key == ord('r'):  # 'r' para recargar los modelos desde directorio
        print(f"Recargando modelos desde {models_dir}...")
        recognizer.models.clear() # Limpia la base de modelos actual
        recognizer.model_names.clear() # Limpia la lista de nombres de modelos
        if hasattr(recognizer, 'model_images'):
            recognizer.model_images.clear() # Limpia la base de imágenes de modelos, si el método las utiliza
        try:
            recognizer.load_models_from_directory(models_dir) # Vuelve a cargar las imágenes de los modelos desde el directorio especificado y precomputa sus características
            print(f"{len(recognizer.models)} modelos recargados\n")
        except Exception as e:
            print(f"ERROR recargando: {e}")
    
    elif key == ord('x'):  # 'x' para limpiar modelos cargados
        recognizer.models.clear() # Limpia la base de modelos actual
        recognizer.model_names.clear() # Limpia la lista de nombres de modelos
        if hasattr(recognizer, 'model_images'):
            recognizer.model_images.clear() # Limpia la base de imágenes de modelos, si el método las utiliza
        print("Base de modelos limpiada")

# Muestra las estadísticas finales
print(f"\n{'='*60}")
print(f"Sesión finalizada")
print(f"Frames procesados: {frame_count}") # Imprime la cantidad total de frames procesados durante la sesión
print(f"Modelos originales: {abs(len(recognizer.models) - new_model_count)}") # Imprime la cantidad de modelos cargados desde el directorio al finalizar (excluyendo los nuevos modelos capturados durante la sesión)
print(f"Modelos capturados: {new_model_count}") # Imprime la cantidad de nuevos modelos capturados durante la sesión
print(f"{'='*60}\n")

cv.destroyAllWindows()
