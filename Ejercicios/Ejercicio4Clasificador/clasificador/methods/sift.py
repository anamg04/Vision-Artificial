#!/usr/bin/env python

# Método de reconocimiento basado en SIFT (Scale-Invariant Feature Transform)

import cv2 as cv
import numpy as np
from umucv.util import putText

from .base import RecognitionMethod


class SiftMethod(RecognitionMethod):
    # Inicializa el método de reconocimiento basado en SIFT con parámetros para número de características y umbral de ratio test
    def __init__(self, nfeatures=500, ratio_threshold=0.75):
        super().__init__() # Llama al constructor de la clase base RecognitionMethod para inicializar la base de modelos y otras variables necesarias
        self.sift = cv.SIFT_create(nfeatures=nfeatures) # Crea un detector de características SIFT con el número máximo de características especificado
        self.matcher = cv.BFMatcher() # Crea un matcher de fuerza bruta para comparar descriptores SIFT entre el frame actual y los modelos precomputados
        self.ratio_threshold = ratio_threshold  # Umbral para el ratio test de Lowe
    
    # Función para precomputar características de una imagen (modelo o frame) extrayendo keypoints y descriptores SIFT
    def precompute(self, image):
        # Convierte la imagen a escala de grises si es necesario, SIFT funciona mejor en imágenes monocromáticas
        if len(image.shape) == 3:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detecta keypoints y calcula descriptores SIFT en la imagen
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask=None)
        
        # Si no se detectan características, retorna None
        if descriptors is None:
            return None
        
        # Crea un diccionario con los keypoints, descriptores y el número de características detectadas
        features = {
            'keypoints': keypoints,
            'descriptors': descriptors,
            'num_features': len(keypoints)
        }
        
        return features
    
    # Función para aplicar el ratio test de Lowe a los matches obtenidos por el matcher de fuerza bruta
    def _ratio_test_matches(self, matches):
        good = [] # Lista para almacenar los matches que pasan el ratio test
        # Recorre cada conjunto de matches
        for m in matches:
            if len(m) >= 2:
                best, second = m[:2] # Obtiene el mejor y segundo mejor match
                # Aplica el ratio test: si la distancia del mejor match es menor que el umbral multiplicado por la distancia del segundo mejor match, se considera un buen match
                if best.distance < self.ratio_threshold * second.distance:
                    good.append(best) # Agrega el mejor match a la lista de buenos matches
        return good
    
    # Función para comparar las características de un frame con las características de un modelo
    def compare(self, frame_features, model_features):
        # Si las características del frame o del modelo son None, retorna una similitud de 0.0 (no coinciden)
        if frame_features is None or model_features is None:
            return 0.0
        
        try:
            # Obtiene los 2 mejores matches para cada descriptor del frame usando el matcher de fuerza bruta
            matches = self.matcher.knnMatch(
                frame_features['descriptors'],
                model_features['descriptors'],
                k=2
            ) 
            
            # Aplica el ratio test para filtrar los matches y quedarse solo con los buenos
            good_matches = self._ratio_test_matches(matches)
            
            # Calcula la similitud
            max_possible = min(
                frame_features['num_features'],
                model_features['num_features']
            )
            
            # Si no hay características detectadas en el frame o el modelo, la similitud es 0.0
            if max_possible == 0:
                return 0.0
            
            score = len(good_matches) / max_possible # Similitud basada en el número de buenos matches sobre el número máximo posible de matches (normalizado a [0, 1])
            return min(1.0, score)  # Asegura que la similitud no exceda 1.0
        
        except Exception as e:
            print(f"Error en comparación SIFT: {e}")
            return 0.0
    
    # Sobrescribe recognize para invertir el orden (mayor es mejor en SIFT).
    def recognize(self, frame):
        # Si no hay modelos cargados, retorna resultado vacío
        if not self.models:
            return {'best_match': None, 'matches': [], 'distances': {}}
        
        # Precomputa características del frame actual usando el método específico
        frame_features = self.precompute(frame) 
        
        # Si no se detectan características en el frame, retorna resultado vacío
        if frame_features is None:
            return {'best_match': None, 'matches': [], 'distances': {}}
        
        matches = [] # Lista para almacenar los resultados de comparación con cada modelo
        # Recorre cada modelo cargado
        for model_name in self.model_names:
            model_features = self.models[model_name] # Obtiene las características precomputadas del modelo actual
            # Si no se detectan características en el modelo, asigna una similitud de 0.0
            if model_features is None:
                matches.append((model_name, 0.0))
            else: # Calcula la similitud entre las características del frame y las del modelo usando el método específico y obtiene una medida de similitud (score)
                score = self.compare(frame_features, model_features)
                matches.append((model_name, score))
        
        # Ordena los matches por similitud de mayor a menor (mayor es mejor en SIFT)
        matches_sorted = sorted(matches, key=lambda x: -x[1])
        
        # Crea un diccionario de resultados que incluye el mejor modelo encontrado, la lista ordenada de matches y un diccionario de similitudes por modelo
        result = {
            'best_match': matches_sorted[0][0] if matches_sorted else None,
            'matches': matches_sorted,
            'distances': {name: score for name, score in matches}
        }
        
        return result
    
    # Sobrescribe draw_result para mostrar información adicional sobre los keypoints detectados y las coincidencias con el mejor modelo
    def draw_result(self, frame, result):
        raw_frame = frame.copy() # Guarda una copia del frame original sin procesar
        H, W = frame.shape[:2] # Obtiene las dimensiones del frame
        panel_h = 150 # Altura del panel para mostrar información y miniatura del modelo identificado

        # Extrae las keypoints del frame actual
        current_features = self.precompute(raw_frame)

        # Si se detectan keypoints
        if current_features is not None and current_features['keypoints']:
            # Dibuja la miniatura del mejor modelo identificado en la esquina superior izquierda
            text_x = self.draw_best_model_thumbnail(frame, result, panel_h=panel_h)
            
            # Obtiene los keypoints detectados en el frame actual
            keypoints = current_features['keypoints'] 

            # Dibuja los keypoints detectados en el frame
            frame = cv.drawKeypoints(
                frame,
                keypoints,
                frame,
                color=(0, 200, 100),
                flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            )

            y_offset = 25 # Posición vertical inicial para mostrar el texto de resultados
            # Muestra el número de keypoints detectados en el frame actual
            putText(
                frame,
                f"Keypoints detectados: {len(keypoints)}",
                orig=(text_x, y_offset),
                color=(200, 200, 0),
                scale=0.8,
            ) 

            if result['best_match']: # Si se identificó un modelo de forma exitosa
                matches_count = int(result['distances'][result['best_match']] * min(len(keypoints), 100)) # Estima el número de matches buenos basado en la similitud del mejor modelo y el número de keypoints detectados

                # Dibuja el nombre del mejor modelo identificado, el número de coincidencias estimadas y el score de similitud en el frame de display
                putText(frame, f"Mejor: {result['best_match']}", orig=(text_x, y_offset + 30), color=(0, 255, 0), scale=0.9)
                putText(frame, f"Coincidencias: {matches_count}", orig=(text_x, y_offset + 60), color=(0, 255, 0), scale=0.8)
                putText(frame, f"Score: {result['distances'][result['best_match']]:.3f}", orig=(text_x, y_offset + 90), color=(0, 255, 0), scale=0.8)

                # Dibuja el top-3 de modelos con sus respectivas similitudes en el frame de display
                putText(frame, "Top 3:", orig=(text_x, y_offset + 120), color=(100, 255, 100), scale=0.7)
                for i, (name, score) in enumerate(result['matches'][:3]):
                    putText(frame, f"{i+1}. {name}: {score:.3f}", orig=(text_x, y_offset + 145 + i * 20), color=(100, 255, 100), scale=0.7)
            else:
                putText(frame, "Sin modelos cargados", orig=(text_x, y_offset + 30), color=(0, 0, 255), scale=0.8)
        
        else: # Si no se detectan keypoints, muestra un mensaje indicando que no se detectaron características y sugiere usar imágenes con más texturas o características para mejorar la detección
            overlay = frame.copy()
            cv.rectangle(overlay, (8, 8), (W - 8, panel_h), (0, 0, 0), -1)
            cv.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            putText(frame, "Sin keypoints detectados", orig=(10, 25), color=(0, 0, 255), scale=0.9)

        return frame
