#!/usr/bin/env python

# Metodo de reconocimiento basado en coincidencia de contornos (shapes)

import cv2 as cv
import numpy as np
from umucv.util import putText

from .base import RecognitionMethod


class ShapesMethod(RecognitionMethod):
    # Inicializa el método de reconocimiento basado en coincidencia de contornos
    def __init__(self, binop_threshold=128, binary_method='otsu'):
        super().__init__() # Llama al constructor de la clase base RecognitionMethod para inicializar la base de modelos y otras variables necesarias
        self.binop_threshold = binop_threshold # Umbral para binarización fija
        self.binary_method = binary_method  # Método de binarización: 'otsu' o 'fixed'

    # Función para binarizar una imagen usando el método especificado (Otsu o umbral fijo)
    def _binarize(self, gray_image):
        # Si el método de binarización es 'otsu'
        if self.binary_method == 'otsu':
            _, binary = cv.threshold(gray_image, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU) # Aplica el método de Otsu para encontrar automáticamente el umbral óptimo y binarizar la imagen
        else: # Si el método de binarización es 'fixed'
            _, binary = cv.threshold(gray_image, self.binop_threshold, 255, cv.THRESH_BINARY) # Aplica un umbral fijo para binarizar la imagen usando el valor de self.binop_threshold
        return binary

    # Función para extraer el contorno más grande de una imagen binarizada
    def _extract_largest_contour(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) # Convierte la imagen a escala de grises para facilitar la detección de contornos
        binary = self._binarize(gray) # Binariza la imagen usando el método especificado para resaltar las formas y facilitar la detección de contornos

        # Encuentra los contornos en la imagen binarizada
        contours, _ = cv.findContours(binary.copy(), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)[-2:]

        # Si no se detectan contornos, retorna None
        if not contours:
            return None

        largest = max(contours, key=cv.contourArea) # Encuentra el contorno con el área más grande
        epsilon = 0.02 * cv.arcLength(largest, True) # Calcula la precisión para aproximar el contorno usando un polígono
        approx = cv.approxPolyDP(largest, epsilon, True) # Aproxima el contorno a un polígono con la precisión calculada para simplificar la forma y reducir el número de puntos del contorno

        return approx.reshape(-1, 2).astype(np.float32) # Retorna el contorno aproximado como un array de puntos 2D en formato float32

    # Función para precomputar características de una imagen (modelo o frame) extrayendo el contorno más grande 
    def precompute(self, image):
        # Extrae el contorno más grande de la imagen
        contour = self._extract_largest_contour(image)

        # Si no se detecta un contorno válido, retorna None
        if contour is None or len(contour) < 3:
            return None

        moments = cv.HuMoments(cv.moments(contour.astype(np.uint8))) # Calcula los momentos de Hu del contorno para obtener características invariantes a escala, rotación y traslación
        hu_norm = -np.sign(moments) * np.log10(np.abs(moments) + 1e-10) # Normaliza los momentos de Hu para mejorar la comparación

        # Crea un diccionario con las características extraídas del contorno
        features = {
            'contour': contour,
            'hu_moments': hu_norm.flatten(),
            'area': cv.contourArea(contour),
            'perimeter': cv.arcLength(contour, True),
        }

        return features

    # Función para comparar las características de un frame con las características de un modelo con los momentos de Hu
    def _compare_hu_moments(self, hu1, hu2):
        return np.sqrt(np.sum((hu1 - hu2) ** 2))

    # Función para comparar las características de un frame con las características de un modelo usando los contornos
    def _compare_contours_shape(self, contour1, contour2):
        distance = cv.matchShapes(contour1, contour2, cv.CONTOURS_MATCH_I1, 0)
        similarity = np.exp(-distance)
        return similarity

    # Función para comparar las características de un frame con las características de un modelo combinando los momentos de Hu, la similitud de contornos y la relación de áreas
    def compare(self, frame_features, model_features):
        # Si las características del frame o del modelo son None, retorna la máxima distancia (1.0) (no coinciden)
        if frame_features is None or model_features is None:
            return 1.0

        # Calcula la distancia de Hu Moments entre las características del frame y del modelo
        hu_distance = self._compare_hu_moments(
            frame_features['hu_moments'],
            model_features['hu_moments'],
        )

        # Calcula la similitud de forma entre las características del frame y del modelo
        shape_similarity = self._compare_contours_shape(
            frame_features['contour'].astype(np.int32),
            model_features['contour'].astype(np.int32),
        )

        # Obtiene el área del contorno del frame y del modelo
        area1 = frame_features['area']
        area2 = model_features['area']
        # Si ambas áreas son mayores que cero, calcula la relación de áreas obteniendo un valor entre 0 y 1 que indica qué tan similares son las áreas de las formas del frame y del modelo
        if area1 > 0 and area2 > 0:
            area_ratio = min(area1, area2) / max(area1, area2)
        else: # Si alguna de las áreas es cero o negativa, asigna una relación de áreas de 0 (no son similares en términos de área)
            area_ratio = 0

        combined = 0.4 * hu_distance + 0.4 * (1 - shape_similarity) + 0.2 * (1 - area_ratio) # Combina las tres medidas en una sola medida de distancia/similitud usando pesos para cada componente
        return min(1.0, combined) # Retorna la medida combinada de distancia/similitud entre el frame y el modelo, en el rango [0, 1] (0 es idéntico y 1 es completamente diferente)
    
    # Sobrescribe draw_result para mostrar información adicional sobre el contorno detectado
    def draw_result(self, frame, result):
        raw_frame = frame.copy() # Guarda una copia del frame original sin procesar
        H, W = frame.shape[:2] # Obtiene las dimensiones del frame
        panel_h = 150 # Altura del panel para mostrar información y miniatura del modelo identificado

        # Extrae las características del frame actual para dibujar el contorno detectado
        current_features = self.precompute(raw_frame) 

        # Si se detecta un contorno válido en el frame actual
        if current_features is not None:
            # Dibuja la miniatura del mejor modelo identificado en la esquina superior izquierda
            text_x = self.draw_best_model_thumbnail(frame, result, panel_h=panel_h)

            # Obtiene el contorno detectado en el frame actual y lo convierte a coordenadas de píxeles enteras para dibujarlo
            contour_px = current_features['contour'].astype(int)
            cv.drawContours(frame, [contour_px], 0, (200, 200, 0), 2) # Dibuja el contorno detectado

            y_offset = 25 # Posición vertical inicial para mostrar el texto de resultados
            # Si se identificó un modelo de forma
            if result['best_match']:
                distance = result['distances'][result['best_match']] # Obtiene la distancia combinada para el mejor modelo identificado
                confidence = max(0, 1.0 - distance) # Calcula la confianza (mayor distancia = menor confianza)

                # Muestra la información del resultado en el frame, incluyendo el nombre de la forma identificada, la distancia combinada y la confianza calculada
                putText(frame, f"Forma: {result['best_match']}", orig=(text_x, y_offset), color=(0, 255, 0), scale=0.9)
                putText(frame, f"Distancia: {distance:.3f}", orig=(text_x, y_offset + 30), color=(0, 255, 0), scale=0.8)
                putText(frame, f"Confianza: {confidence:.1%}", orig=(text_x, y_offset + 60), color=(0, 255, 0), scale=0.8)

                # Dibuja el top-3 de modelos con sus respectivas similitudes en el frame de display
                putText(frame, "Top 3:", orig=(text_x, y_offset + 90), color=(100, 255, 100), scale=0.7)
                for i, (name, dist) in enumerate(result['matches'][:3]):
                    conf = max(0, 1.0 - dist)
                    putText(frame, f"{i+1}. {name}: {conf:.1%}", orig=(text_x, y_offset + 115 + i * 25), color=(100, 255, 100), scale=0.7)
            else:
                putText(frame, "Sin modelos cargados", orig=(text_x, y_offset), color=(0, 0, 255), scale=0.8)
        
        else: # Si no se detecta un contorno válido, muestra un mensaje indicando que no se detectó contorno
            putText(frame, "Sin contorno detectado", orig=(text_x, 25), color=(0, 0, 255), scale=0.9)
            
        return frame
