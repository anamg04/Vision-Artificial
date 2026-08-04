#!/usr/bin/env python

# Método de reconocimiento de gestos de mano basado en distancia de Procustes

import cv2 as cv
import numpy as np
import mediapipe as mp
from umucv.util import putText

from .base import RecognitionMethod


class ProcustesMethod(RecognitionMethod):    
    # Inicializa el método de reconocimiento de gestos de mano basado en distancia de Procustes
    def __init__(self):
        super().__init__() # Llama al constructor de la clase base RecognitionMethod para inicializar la base de modelos y otras variables necesarias
        self.hands_detector = mp.solutions.hands.Hands() # Crea un detector de manos de MediaPipe para detectar y extraer landmarks de las manos en las imágenes
        self.no_hands_consecutive = 0 # Contador para llevar el número de frames consecutivos sin detección de manos
    
    # Función para precomputar características de una imagen (modelo o frame) extrayendo los landmarks de la mano usando MediaPipe
    def precompute(self, image):
        H, W = image.shape[:2] # Obtiene las dimensiones de la imagen
        
        rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB) # Convierte la imagen de BGR a RGB para que sea compatible con MediaPipe
        results = self.hands_detector.process(rgb_image) # Procesa la imagen con el detector de manos para obtener los resultados de detección
        
        # Si no se detectan manos, retorna None
        if not results.multi_hand_landmarks:
            return None
        
        # Extrae los landmarks de la primera mano detectada
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Crea un array con las coordenadas normalizadas de los landmarks de la mano
        points = np.array([
            [lm.x, lm.y] for lm in hand_landmarks.landmark
        ], dtype=np.float32) 
        
        return points
    
    # Función para calcular la distancia de Procustes entre dos conjuntos de puntos (landmarks de mano)
    def _procustes_distance(self, X, Y):
        # Si alguno de los conjuntos de puntos es None, retorna la máxima distancia (1.0)
        if X is None or Y is None:
            return 1.0
        
        # Centra los puntos en el origen
        X_centered = X - X.mean(axis=0)
        Y_centered = Y - Y.mean(axis=0)
        
        # Normaliza los puntos
        X_norm = np.linalg.norm(X_centered)
        Y_norm = np.linalg.norm(Y_centered)
        
        # Si la norma es muy pequeña, retorna la máxima distancia (1.0) para evitar divisiones por cero
        if X_norm < 1e-6 or Y_norm < 1e-6:
            return 1.0
        
        # Escala los puntos para que tengan norma 1
        X_scaled = X_centered / X_norm
        Y_scaled = Y_centered / Y_norm
        
        # Calcula la matriz de covarianza para rotación óptima
        H = X_scaled.T @ Y_scaled
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Aplica la rotación óptima
        X_rotated = X_scaled @ R
        
        # Calcula la distancia de Procustes (MSE de puntos transformados)
        distance = np.sqrt(np.mean((X_rotated - Y_scaled) ** 2))
        
        # Normaliza la distancia a [0, 1]
        distance = np.clip(distance, 0, 1)
        
        return distance
    
    # Función para comparar con la distancia de Procustes
    def compare(self, frame_features, model_features):
        return self._procustes_distance(frame_features, model_features)
    
    # Sobrescribe recognize para manejar el caso sin detección de manos
    def recognize(self, frame):
        result = super().recognize(frame) # Llama al método recognize de la clase base para obtener el resultado de comparación con los modelos precomputados
        
        # Registrar si no se detectó mano en este frame
        if result['best_match'] is None or self.precompute(frame) is None:
            self.no_hands_consecutive += 1 # Incrementa el contador de frames consecutivos sin detección de manos
        else:
            self.no_hands_consecutive = 0 # Reinicia el contador si se detecta una mano
        
        return result
    
    # Sobrescribe draw_result para mostrar información adicional sobre la detección de manos
    def draw_result(self, frame, result):
        raw_frame = frame.copy() # Guarda una copia del frame original sin procesar
        display = frame.copy() # Crea una copia del frame para dibujar los resultados sin modificar el frame original
        H, W = display.shape[:2] # Obtiene las dimensiones del frame
        panel_h = 150 # Altura del panel para mostrar información y miniatura del modelo identificado 

        # Extrae los landmarks de la mano del frame actual para dibujarlos
        hand_landmarks = self.precompute(raw_frame)

        # Si se detectan landmarks de la mano, dibuja los puntos y conexiones de la mano en el frame de display
        if hand_landmarks is not None: 
            # Dibuja la miniatura del mejor modelo identificado en la esquina superior izquierda
            text_x = self.draw_best_model_thumbnail(display, result, panel_h=panel_h)
            
            # Convierte los puntos normalizados a coordenadas de píxeles en el frame
            points_px = (hand_landmarks * np.array([W, H])).astype(int)

            # Lista de tuplas con las conexiones entre los puntos de la mano para dibujar las líneas entre ellos
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
            ]

            # Dibuja las conexiones entre los puntos de la mano en el frame de display
            for start, end in connections:
                cv.line(display, tuple(points_px[start]), tuple(points_px[end]), (200, 200, 0), 2)

            # Dibuja los puntos de la mano en el frame de display
            for pt in points_px:
                cv.circle(display, tuple(pt), 3, (0, 200, 255), -1)

            y_offset = 25 # Posición vertical inicial para mostrar el texto de resultados
            if result['best_match']: # Si se identificó un modelo de gesto
                distance = result['distances'][result['best_match']] # Obtiene la distancia de Procustes para el mejor modelo identificado
                confidence = max(0, 1.0 - distance) # Calcula la confianza (mayor distancia = menor confianza)

                # Dibuja el nombre del gesto identificado, la distancia y la confianza en el frame de display 
                putText(display, f"Gesto: {result['best_match']}", orig=(text_x, y_offset), color=(0, 255, 0), scale=0.9)
                putText(display, f"Distancia: {distance:.3f}", orig=(text_x, y_offset + 30), color=(0, 255, 0), scale=0.8)
                putText(display, f"Confianza: {confidence:.1%}", orig=(text_x, y_offset + 60), color=(0, 255, 0), scale=0.8)

                # Dibuja el top-3 de modelos con sus respectivas confianzas
                putText(display, "Top 3:", orig=(text_x, y_offset + 90), color=(100, 255, 100), scale=0.7)
                for i, (name, dist) in enumerate(result['matches'][:3]):
                    conf = max(0, 1.0 - dist)
                    putText(display, f"{i+1}. {name}: {conf:.1%}", orig=(text_x, y_offset + 115 + i * 25), color=(100, 255, 100), scale=0.7)
            else:
                putText(display, "Sin modelos de gestos", orig=(text_x, y_offset), color=(0, 0, 255), scale=0.8)
        
        else: # Si no se detectan manos, muestra un mensaje indicando que no se detectó mano
            putText(display, "Sin deteccion de mano en el frame", orig=(text_x, 25), color=(0, 0, 255), scale=0.9)

        return display
