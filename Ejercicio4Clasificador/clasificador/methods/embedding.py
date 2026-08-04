#!/usr/bin/env python

# Método de reconocimiento basado en embeddings de MediaPipe

import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from umucv.util import putText, check_and_download

from .base import RecognitionMethod


class EmbeddingMethod(RecognitionMethod):
    # Inicializa el método de reconocimiento basado en embeddings de MediaPipe
    def __init__(self):
        super().__init__() # Llama al constructor de la clase base RecognitionMethod para inicializar la base de modelos y otras variables necesarias
        
        # Descarga modelo si no existe
        check_and_download(
            "embedder.tflite",
            "https://storage.googleapis.com/mediapipe-models/image_embedder/"
            "mobilenet_v3_small/float32/1/mobilenet_v3_small.tflite"
        )
        
        # Configura embedder con normalización L2
        options = vision.ImageEmbedderOptions(
            base_options=python.BaseOptions(model_asset_path='embedder.tflite'),
            l2_normalize=True,
            quantize=True
        )
        self.embedder = vision.ImageEmbedder.create_from_options(options) # Crea un embedder de imágenes de MediaPipe con las opciones especificadas para extraer embeddings L2-normalizados de las imágenes de entrada
    
    # Función para precomputar características de una imagen (modelo o frame) extrayendo el embedding L2-normalizado usando MediaPipe
    def precompute(self, image):
        # Convierte la imagen de BGR a RGB y crea un objeto mp.Image para procesarlo con el embedder de MediaPipe
        mpimage = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv.cvtColor(image, cv.COLOR_BGR2RGB)
        )
        # Extrae el embedding de la imagen procesada por el embedder de MediaPipe, asumiendo que se obtiene un solo embedding por imagen. El embedding ya está normalizado a L2 debido a las opciones configuradas en el constructor del embedder
        embedding = self.embedder.embed(mpimage).embeddings[0]
        return embedding
    
    # Función para comparar las características de un frame con las características de un modelo utilizando similitud coseno entre los embeddings L2-normalizados
    def compare(self, frame_features, model_features):
        # MediaPipe devuelve similitud (mayor = mejor). El recognizer espera "menor = mejor",
        # así que devolvemos 1 - similarity para mantener la semántica común.
        similarity = vision.ImageEmbedder.cosine_similarity(
            frame_features, model_features
        )
        return 1.0 - float(similarity)
    
    # Sobrescribe la función draw_result para mostrar los resultados de reconocimiento basados en embeddings
    def draw_result(self, frame, result):
        H, W = frame.shape[:2] # Obtiene las dimensiones del frame
        panel_h = 150 # Altura del panel lateral para mostrar resultados y miniaturas de modelos

        # Dibuja la miniatura del mejor modelo identificado en la esquina superior izquierda
        text_x = self.draw_best_model_thumbnail(frame, result, panel_h=panel_h)

        if result['best_match']:
            # El recognizer almacena distancias (menor = mejor). Convertimos a similitud para mostrar.
            distance = float(result['distances'][result['best_match']])
            best_similarity = max(0.0, 1.0 - distance) # Convierte la distancia a similitud (mayor es mejor)

            y_offset = 25 # Posición vertical inicial para mostrar el texto de resultados
            # Muestra el nombre del mejor modelo identificado y su similitud en el panel lateral del frame
            putText(frame, f"Mejor: {result['best_match']}", orig=(text_x, y_offset), color=(0, 255, 0), scale=0.8)
            putText(frame, f"Similitud: {best_similarity:.3f}", orig=(text_x, y_offset + 30), color=(0, 255, 0), scale=0.8)

            bar_x0 = text_x # Posición horizontal inicial para la barra de similitud
            bar_x1 = W - 10 # Posición horizontal final para la barra de similitud
            bar_w = max(1, bar_x1 - bar_x0) # Ancho total de la barra de similitud
            bar_width = int(best_similarity * bar_w) # Ancho de la barra proporcional a la similitud del mejor modelo identificado
            cv.rectangle(frame, (bar_x0, y_offset + 50), (bar_x0 + bar_width, y_offset + 70), (0, 255, 0), -1) # Dibuja la barra de similitud en el panel lateral del frame, con un ancho proporcional a la similitud del mejor modelo identificado
            cv.rectangle(frame, (bar_x0, y_offset + 50), (bar_x1, y_offset + 70), (100, 100, 100), 2) # Dibuja un borde alrededor de la barra de similitud para mejorar su visibilidad

            y = y_offset + 85 # Posición vertical para mostrar el top-3 de modelos identificados
            # Muestra los 3 mejores modelos identificados y sus similitudes en el panel lateral del frame
            putText(frame, "Top 3:", orig=(text_x, y), color=(100, 255, 100), scale=0.7)
            for i, (name, dist) in enumerate(result['matches'][:3]):
                sim = max(0.0, 1.0 - float(dist))
                putText(frame, f"{i+1}. {name}: {sim:.3f}", orig=(text_x + 5, y + 20 + i * 20), color=(100, 255, 100), scale=0.7)
        else:
            putText(frame, "Sin modelos cargados", orig=(text_x, 25), color=(0, 0, 255), scale=0.8)

        return frame
