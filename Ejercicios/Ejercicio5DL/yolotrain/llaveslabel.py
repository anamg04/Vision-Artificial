#!/usr/bin/env python3

import cv2 as cv
import os

from umucv.stream import autoStream
from umucv.util import putText

N = 0 # contador de imagenes guardadas
frame_count = 0 # contador de frames para controlar la frecuencia de guardado
guardando = False # estado de grabación

os.makedirs("train/images_box", exist_ok=True)

# Imprimir instrucciones
print("a: iniciar guardado | z: pausar | q: salir")

# Función para detectar la llave en la imagen
def detect_key(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # Convertir a escala de grises
    blur = cv.GaussianBlur(gray, (5, 5), 0) # Aplicar desenfoque para reducir ruido
    _, thresh = cv.threshold(blur, 100, 255, cv.THRESH_BINARY_INV) # Umbral para resaltar la llave

    # Encontrar contornos en la imagen umbralizada
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE) 
    # Si no se encuentran contornos, retornar None
    if not contours:
        return None

    # Encontrar el contorno más grande, se asume es la llave
    largest_contour = max(contours, key=cv.contourArea) 
    # Si el área del contorno más grande es demasiado pequeña, se considera ruido y se retorna None
    if cv.contourArea(largest_contour) <= 500:
        return None

    return cv.boundingRect(largest_contour) # Retorna las coordenadas del rectángulo que encierra la llave (x, y, ancho, alto)

# Bucle principal de captura y procesamiento de video
for key, frame in autoStream():
    frame = cv.flip(frame, 1) # Girar la imagen horizontalmente para una vista tipo espejo
    h, w = frame.shape[:2] # Obtener las dimensiones de la imagen
    original = frame.copy()

    bbox = detect_key(frame) # Detectar la llave en el frame actual
    annotated = frame.copy()

    # Si se detecta la llave, dibujar un rectángulo alrededor de ella y guardar la imagen y etiqueta si se está en modo guardado
    if bbox is not None:
        x, y, bw, bh = bbox # Coordenadas del rectángulo que encierra la llave
        cv.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        if guardando:
            frame_count += 1 # Incrementar el contador de frames para frecuencia de guardado
            if frame_count % 30 == 0: # Guardar cada 30 frames para evitar guardar demasiadas imágenes similares
                N += 1 # Incrementar el contador de imágenes guardadas
                cv.imwrite(f"train/images/{N:03}.jpg", original) # Guardar la imagen original con un nombre secuencial
                cv.imwrite(f"train/images_box/{N:03}.jpg", annotated) # Guardar la imagen con el recuadro verde

                # Calcular las coordenadas normalizadas para el formato YOLO
                xc = x + bw / 2
                yc = y + bh / 2
                # Guardar la etiqueta en formato YOLO (clase, x_center, y_center, width, height) con coordenadas normalizadas
                with open(f"train/labels/{N:03}.txt", "w") as f:
                    f.write(f"0 {xc / w:.5f} {yc / h:.5f} {bw / w:.5f} {bh / h:.5f}\n")
                print(f"captura {N:03}")

    # Mostrar el estado de grabación en la imagen
    if guardando:
        cv.circle(annotated, (30, 30), 10, (0, 0, 255), -1)
        putText(annotated, "REC - capturando")
        putText(annotated, "Pulsa 'z' para pausar", orig=(50, 45), color=(0, 255, 255))
    else:
        putText(annotated, "PAUSADO")
        putText(annotated, "Pulsa 'a' para iniciar", orig=(20, 45), color=(0, 255, 255))

    # Mostrar el frame con las detecciones y el estado de grabación
    cv.imshow('Autolabel de Llaves', annotated)

    if key == ord('a'): # Con 'a' iniciar el modo de guardado
        if not guardando:
            guardando = True
            print("grabacion activada")

    elif key == ord('z'): # Con 'z' pausar el modo de guardado
        if guardando:
            guardando = False
            print("grabacion pausada")

    elif key == ord('q'): # Con 'q' salir del programa
        break

cv.destroyAllWindows()