#!/usr/bin/env python

# Interfaz base para métodos de reconocimiento de imágenes.

# Cada método debe implementar precompute() y compare() para 
# extraer características y comparar con modelos precomputados, 
# y draw_result() para mostrar resultados. 
# Y retornar un resultado con información de confianza.

from abc import ABC, abstractmethod
import cv2 as cv
import numpy as np
from pathlib import Path
import pickle

class RecognitionMethod(ABC):
    def __init__(self):
        self.models = {}  # {nombre_modelo: características precomputadas}
        self.model_names = []  # Lista ordenada de nombres
        self.model_images = {}  # {nombre_modelo: imagen original BGR}
    
    # Método abstracto para precomputar características de una imagen (modelo o frame)
    @abstractmethod
    def precompute(self, image):
        # Precomputa características de una imagen.
        
        # Args:
        #    image: Frame de opencv
        # Returns: 
        #    Objeto serializable con las características

        pass
    
    # Método abstracto para comparar características de frame y modelos
    @abstractmethod
    def compare(self, frame_features, model_features):
        # Comparación rápida de características.
        
        # Args:
        #    frame_features: Características del frame actual
        #    model_features: Características de un modelo   
        # Returns:
        #    float: Similitud (0-1) o distancia (menor es mejor)
        
        pass
   
    # Función para añadir un modelo (guarda características precomputadas).
    def add_model(self, name, image):
        features = self.precompute(image) # Precomputa características del modelo usando el método específico
        self.models[name] = features # Guarda las características precomputadas en la base de modelos con el nombre del modelo como clave
        self.model_images[name] = image.copy() # Guarda la imagen original del modelo para mostrar miniaturas
        if name not in self.model_names: 
            self.model_names.append(name) # Agrega el nombre del modelo a la lista ordenada si no está ya presente
    
    # Función para eliminar un modelo por nombre.
    def remove_model(self, name):
        # Si el modelo existe
        if name in self.models:
            del self.models[name] # Elimina las características precomputadas del modelo de la base de modelos
            self.model_images.pop(name, None) # Elimina la imagen del modelo de la base de imágenes
            self.model_names.remove(name) # Elimina el nombre del modelo de la lista ordenada de nombres
    
    # Función para cargar modelos desde un directorio con imágenes.
    def load_models_from_directory(self, directory):
        path = Path(directory) # Convierte la ruta del directorio a un objeto Path
        # Verifica que el directorio exista
        if not path.exists():
            raise ValueError(f"Directorio no existe: {directory}")
        
        # Extensiones de imagen soportadas
        image_exts = {'.jpg', '.jpeg', '.png'}
        
        # Recorre los archivos del directorio
        for img_path in sorted(path.glob('*')):
            if img_path.suffix.lower() in image_exts: # Verifica que el archivo tenga una extensión de imagen válida
                try:
                    image = cv.imread(str(img_path)) # Lee la imagen usando OpenCV
                    if image is not None: # Verifica que la imagen se haya leído correctamente
                        model_name = img_path.stem  # Usa el nombre del archivo sin extensión
                        self.add_model(model_name, image) # Agrega la imagen como un nuevo modelo al reconocedor
                        print(f"  Modelo cargado: {model_name}")
                except Exception as e:
                    print(f"  Error cargando {img_path}: {e}")
    
    # Función para reconocer un frame contra los modelos cargados.
    def recognize(self, frame):
        # Si no hay modelos cargados, retorna resultado vacío
        if not self.models:
            return {'best_match': None, 'matches': [], 'distances': {}}
        
        frame_features = self.precompute(frame) # Precomputa características del frame actual usando el método específico
        
        matches = [] # Lista para almacenar los resultados de comparación con cada modelo
        for model_name in self.model_names:
            model_features = self.models[model_name] # Obtiene las características precomputadas del modelo actual
            distance = self.compare(frame_features, model_features) # Compara las características del frame con las del modelo usando el método específico y obtiene una medida de similitud o distancia
            matches.append((model_name, distance)) # Agrega el resultado de la comparación a la lista de matches como una tupla (nombre del modelo, distancia/similitud)
        
        # Ordena por similitud (menores distancias/mayores similitudes primero)
        matches_sorted = sorted(matches, key=lambda x: x[1])
        
        # Crea un diccionario de resultados que incluye el mejor modelo encontrado, la lista ordenada de matches y un diccionario de distancias/similitudes por modelo
        result = {
            'best_match': matches_sorted[0][0] if matches_sorted else None,
            'matches': matches_sorted,
            'distances': {name: dist for name, dist in matches}
        } 
        
        return result
    
    # Función para dibujar miniatura del mejor modelo en la esquina superior izquierda.
    def draw_best_model_thumbnail(self, frame, result, panel_h=150):
        H, W = frame.shape[:2] # Dimensiones del frame
        text_x = 10 # Posición horizontal inicial para el texto (ajustada después de la miniatura)

        best_name = result.get('best_match') # Obtiene el nombre del mejor modelo encontrado en el resultado
        # Si no hay un mejor modelo, retorna la posición inicial del texto
        if not best_name: 
            return text_x

        best_image = self.model_images.get(best_name) # Obtiene la imagen original del mejor modelo desde la base de imágenes usando el nombre del modelo como clave
        # Si no se encuentra la imagen del modelo o está vacía, retorna la posición inicial del texto
        if best_image is None or best_image.size == 0:
            return text_x

        mh, mw = best_image.shape[:2] # Dimensiones de la imagen del mejor modelo
        # Calcula el tamaño de la miniatura manteniendo la relación de aspecto
        thumb_h = panel_h - 20
        thumb_w = int(mw * (thumb_h / max(mh, 1)))
        thumb_w = max(80, min(thumb_w, W // 3))
        thumb = cv.resize(best_image, (thumb_w, thumb_h), interpolation=cv.INTER_AREA) # Redimensiona la imagen del mejor modelo a las dimensiones de la miniatura

        # Calcula la posición de la miniatura en la esquina superior izquierda y verifica que no se salga del frame
        x0, y0 = 10, 10
        x1, y1 = x0 + thumb_w, y0 + thumb_h
        if x1 >= W or y1 >= H:
            return text_x

        # Dibuja la miniatura del mejor modelo en el frame y un borde verde alrededor de la miniatura, además de poner el nombre del modelo debajo de la miniatura
        frame[y0:y1, x0:x1] = thumb
        cv.rectangle(frame, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), (0, 255, 0), 2)
        cv.putText(frame, best_name, (x0 + 4, y1 - 6), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv.LINE_AA)
        return x1 + 12
    
    # Método abstracto para dibujar el resultado en el frame.
    @abstractmethod
    def draw_result(self, frame, result):
        # Dibuja el resultado en el frame.
        
        # Args:
        #    frame: Frame de opencv
        #    result: Resultado de recognize()   
        # Returns:
        #    Frame modificado
        
        pass
