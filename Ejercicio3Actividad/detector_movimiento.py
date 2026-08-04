#! /usr/bin/env python

# Detector de movimiento en una región de interés de la imagen marcada manualmente. 
# Guarda 2 ó 3 segundos de la secuencia detectada en un archivo de vídeo y envía a tu móvil (via Telegram)
# una imagen del evento. La notificación debe hacerse solo para los objetos detectados que pertenezcan 
# a una determinada categoría de interés, que debe determinarse mediante algún método de clasificación. 
# Si el evento incluye personas deben ser anonimizadas.

import os
import time
import cv2 as cv
import numpy as np
from io import BytesIO
from PIL import Image
from collections import deque
from datetime import datetime
from dotenv import load_dotenv
from telegram.ext import Updater
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from umucv.stream import autoStream
from umucv.util import ROI, putText, read_arguments

# Constantes de configuración
BASE_FPS = 20.0 # fps para calcular duración de clips
MIN_MOTION_AREA = 1800 # Pixeles mínimos en mascara de movimiento para disparar evento
PERSON_THR = 0.4 # Umbral del clasificador HOG para considerar persona
ANONYMIZE_EVERY = 5 # Ejecutar deteccion de caras cada N frames
FACE_SCALE = 0.6 # Escala para deteccion de caras
MIN_PERSON_W, MIN_PERSON_H = 32, 32 # Tamaño mínimo de píxeles de la caja delimitadora de una persona para considerarla válida
MIN_FACE_W, MIN_FACE_H = 24, 24 # Tamaño mínimo de píxeles de la caja delimitadora de una cara para considerarla válida


# Definición de argumentos de línea de comandos para personalizar la grabación y notificación de eventos
def my_arguments(parser):
    parser.add_argument('--outdir', type=str, default='detectado_movimiento', help='carpeta para guardar los clips')
    parser.add_argument('--clip-sec', type=float, default=3.0, help='duracion del clip tras detectar evento')
    parser.add_argument('--pre-sec', type=float, default=1.0, help='segundos previos a detectar evento incluidos en el clip')
    parser.add_argument('--category', choices=['person', 'any'], default='person', help='categoria de interes')
    parser.add_argument('--cooldown-sec', type=float, default=5.0, help='tiempo minimo entre alertas')


# Normaliza la ROI para mantenerla dentro de la imagen
def sanitize_roi(roi, frame_shape):
    h, w = frame_shape[:2] # alto, ancho
    x1, y1, x2, y2 = roi # coordenadas de la ROI (pueden estar desordenadas)
    xa = max(0, min(x1, x2)) # coordenada x del extremo izquierdo de la ROI
    ya = max(0, min(y1, y2)) # coordenada y del extremo superior de la ROI
    xb = min(w - 1, max(x1, x2)) # coordenada x del extremo derecho de la ROI
    yb = min(h - 1, max(y1, y2)) # coordenada y del extremo inferior de la ROI
    return [xa, ya, xb, yb] # devuelve la ROI normalizada


# Detecta personas con MediaPipe para obtener cajas delimitadoras de cada persona detectada en la imagen
def detect_person_boxes(image, person_detector):
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB) # Transforma la imagen a RGB para MediaPipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) # Convierte la imagen de OpenCV al contenedor que usa MediaPipe Tasks
    results = person_detector.detect(mp_image) # Ejecuta la detección de personas con MediaPipe Tasks
    people = [] # Lista de personas detectadas
    # Si se decta algo se recorre lo encontrado y se busca si pertenece a la categoria de 'person' con una confianza suficiente
    if results.detections: 
        for det in results.detections:
            for cat in det.categories:
                if cat.category_name == 'person' and cat.score >= PERSON_THR:
                    bbox = det.bounding_box # Se obtiene la caja delimitadora de la persona detectada
                    h, w = image.shape[:2] # Se obtiene el alto y ancho de la imagen
                    x = int(bbox.origin_x) # Se obtiene la coordenada x del extremo izquierdo de la caja delimitadora
                    y = int(bbox.origin_y) # Se obtiene la coordenada y del extremo superior de la caja delimitadora
                    bw = int(bbox.width) # Se obtiene el ancho de la caja delimitadora
                    bh = int(bbox.height) # Se obtiene el alto de la caja delimitadora
                    x, y = max(0, x), max(0, y) # Se asegura que las coordenadas no sean negativas
                    bw, bh = min(bw, w - x), min(bh, h - y) # Se asegura que el ancho y alto de la caja delimitadora no excedan los límites de la imagen
                    if bw > 0 and bh > 0:
                        people.append((x, y, bw, bh)) # Se añade la persona detectada a la lista de personas con su caja delimitadora si tiene un tamaño válido
                    break
    return people


# Detecta caras con salida unificada en cajas para anonimizar
def detect_face_boxes(frame, face_detector):
    # Escala la imagen para acelerar la detección de caras
    s = min(1.0, max(0.4, float(FACE_SCALE)))
    if s < 0.999:
        small = cv.resize(frame, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    else:
        small = frame

    boxes = [] # Lista de cajas delimitadoras de caras detectadas
    hs, ws = small.shape[:2] # Se obtiene el alto y ancho de la imagen escalada
    rgb = cv.cvtColor(small, cv.COLOR_BGR2RGB) # Transforma la imagen a RGB para MediaPipe Face Detection
    result = face_detector.process(rgb) # Ejecuta la detección de caras con MediaPipe Face Detection
    # Si se decta algo se recorre lo encontrado
    if result.detections:
        for det in result.detections:
            rb = det.location_data.relative_bounding_box # Se obtiene la caja delimitadora relativa de la cara detectada
            x = int(rb.xmin * ws) # Se calcula la coordenada x del extremo izquierdo de la caja delimitadora en la imagen original
            y = int(rb.ymin * hs) # Se calcula la coordenada y del extremo superior de la caja delimitadora en la imagen original
            w = int(rb.width * ws) # Se calcula el ancho de la caja delimitadora en la imagen original
            h = int(rb.height * hs) # Se calcula el alto de la caja delimitadora en la imagen original
            x = max(0, x) # Se asegura que la coordenada x no sea negativa
            y = max(0, y) # Se asegura que la coordenada y no sea negativa
            w = min(w, ws - x) # Se asegura que el ancho de la caja delimitadora no exceda los límites de la imagen
            h = min(h, hs - y) # Se asegura que el alto de la caja delimitadora no exceda los límites de la imagen
            if w > 0 and h > 0:
                boxes.append((x, y, w, h)) # Se añade la caja delimitadora de la cara detectada a la lista de cajas si tiene un tamaño válido

    # Si se ha escalado la imagen, se ajustan las coordenadas de las cajas delimitadoras a la imagen original
    if s < 0.999:
        inv = 1.0 / s
        boxes = [(int(x * inv), int(y * inv), int(w * inv), int(h * inv)) for (x, y, w, h) in boxes]

    return boxes


# Anonimiza cada caja detectada con un rectangulo negro
def anonymize_boxes(frame, boxes):
    out = frame.copy() # Se crea una copia de la imagen original para modificarla sin alterar la original
    
    # Vuelve a comprobar que las cajas delimitadoras estén dentro de los límites de la imagen por si el 
    # reescalado ha provocado que alguna caja quede fuera de la imagen
    H, W = out.shape[:2]
    for (x, y, w, h) in boxes:
        x = max(0, x)
        y = max(0, y)
        w = min(w, W - x)
        h = min(h, H - y)
        if w <= 0 or h <= 0:
            continue
        # Se rellena la región de la caja delimitadora con un rectángulo
        out[y:y + h, x:x + w] = (0, 0, 0)
    return out


# Envío de una foto del evento por Telegram
def send_telegram_photo(bot, user_id, image_bgr, photo_name):
    frame = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB) # Transforma la imagen de BGR a RGB
    image = Image.fromarray(frame, mode='RGB') # Convierte la imagen de OpenCV a un objeto de imagen de PIL
    bio = BytesIO() # Crea un objeto de bytes en memoria para almacenar la imagen en formato PNG
    image.save(bio, 'PNG') # Guarda la imagen en el objeto de bytes en formato PNG
    bio.name = photo_name+'.png' # Asigna un nombre al objeto de bytes
    bio.seek(0) # Mueve el puntero del objeto de bytes al inicio
    bot.sendPhoto(chat_id=user_id, photo=bio, caption=photo_name) # Envía la foto al usuario de Telegram con el nombre del evento como leyenda


# Guarda el clip en formato mp4 en el disco con el nombre dado, devolviendo la ruta del clip guardado y los fps usados para guardarlo
def save_event_clip(frames, out_stem, fps):
    if not frames:
        return None, None

    # Ajusta los fps para que el clip mantenga una duración aproximada a la configurada
    write_fps = float(fps)
    write_fps = max(3.0, min(30.0, write_fps))

    # Crea un objeto VideoWriter de OpenCV para guardar el clip en formato mp4
    H, W = frames[0].shape[:2]
    writer = cv.VideoWriter(out_stem, cv.VideoWriter_fourcc(*'mp4v'), write_fps, (W, H))

    # Imprime una advertencia si no se pudo abrir el VideoWriter
    if not writer.isOpened():
        print('[WARN] No se pudo abrir VideoWriter MP4.')
        return None, None

    # Escribe cada frame en el VideoWriter, ajustando su tamaño si es necesario para que coincida con el tamaño del primer frame
    for f in frames:
        if f.shape[0] != H or f.shape[1] != W:
            f = cv.resize(f, (W, H), interpolation=cv.INTER_LINEAR)
        writer.write(f)
    writer.release() # Cierra el achivo mp4
    return out_stem, write_fps # Devuelve la ruta del clip guardado y los fps usados para guardarlo


# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)

# Recibe el nombre de la carpeta para guardar los clips de eventos detectados desde la línea de comandos 
# y la crea si no existe
outdir = args.outdir 
os.makedirs(outdir, exist_ok=True)

# Crea el selector de la región de interés en la ventana de entrada
region = ROI('input')
# Crea el sustractor de fondo para detectar movimiento
bgsub = cv.createBackgroundSubtractorMOG2(500, varThreshold=16, detectShadows=False)

# Crea el detector de personas utilizndo MediaPipe
base_options = python.BaseOptions(model_asset_path='person_detector.tflite')
person_options = vision.ObjectDetectorOptions(base_options=base_options, category_allowlist=['person'], score_threshold=0.1)
person_detector = vision.ObjectDetector.create_from_options(person_options)

# Crea el detector de caras utilizndo MediaPipe
face_detector = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) 

# Inicializa el bot de Telegram utilizando el token de acceso almacenado en el archivo bot/token.env
load_dotenv('bot/token.env')
bot = Updater(os.environ['TOKEN'], use_context=True).bot
user_id = os.environ['USER_ID']

# Crea un buffer circular para incluir frames previos a la detección del evento
pre_n = max(1, int(args.pre_sec * BASE_FPS))
prebuffer = deque(maxlen=pre_n)


anonymize_every = max(1, int(ANONYMIZE_EVERY)) # Control de frecuencia de detecciones pesadas
frame_id = 0 # Contador de frames procesados

# Estado del evento actual
event_active = False # Indica si hay un evento activo en curso
event_frames = [] # Lista de frames acumulados del evento actual
event_times = [] # Lista de tiempos correspondientes a cada frame acumulado del evento actual
event_start_t = 0.0 # Tiempo de inicio del evento actual
last_notify_t = -1e9 # Tiempo de la última notificación enviada
event_counter = 0 # Contador de eventos detectados
event_label = '' # Etiqueta del evento actual con formato de fecha y hora
event_roi = None # Región de interés del evento actual
event_person_frame = None # Primer frame del evento con persona detectada para usar como foto de aviso

person_boxes_cache_roi = [] # Cache de cajas delimitadoras de personas detectadas en la ROI
face_boxes_cache_roi = [] # Cache de cajas delimitadoras de caras detectadas en la ROI para anonimizar el prebuffer
face_boxes_cache_event = [] # Cache de cajas delimitadoras de caras detectadas en el evento para anonimizar
face_shape_cache_roi = None # Tamaño de la ROI en el último frame en el que se ejecutó la detección de caras para el prebuffer
face_shape_cache_event = None # Tamaño del evento en el último frame en el que se ejecutó la detección de caras para el evento
face_hold_roi = ANONYMIZE_EVERY # Contador de frames para controlar la frecuencia de detección de caras para el prebuffer
face_hold_event = ANONYMIZE_EVERY # Contador de frames para controlar la frecuencia de detección de caras en el evento

# Mensajes de información para el usuario
print('[INFO] Arrastra el ratón en la ventana para definir ROI')
print('[INFO] Pulsa x para limpiar la ROI')

# Bucle principal de captura
for key, frame in autoStream():
    frame_id += 1 # Incrementa el contador de frames procesados
    now = time.time() # Obtiene el tiempo actual para controlar la duración de los eventos y las notificaciones
    vis = frame.copy() # Crea una copia del frame para dibujar la visualización sin alterar el frame original

    # Limpia la ROI y el buffer previo al pulsar la tecla 'x'
    if key == ord('x'):
        region.roi = []
        prebuffer.clear()

    # Inicializa variables para el procesamiento del frame actual
    motion = False # Indica si se ha detectado movimiento en la ROI en el frame actual
    motion_pixels = 0 # Número de píxeles detectados como movimiento en la ROI en el frame actual
    person_count = 0 # Número de personas detectadas en la ROI en el frame actual
    category_ok = False # Indica si se cumple la condición de categoría para disparar el evento)
    roi = None # ROI definida en el frame actual

    if region.roi: # Si hay una ROI definida
        roi = sanitize_roi(region.roi, frame.shape) # Normaliza la ROI para mantenerla dentro de los límites de la imagen
        x1, y1, x2, y2 = roi # Desempaqueta las coordenadas de la ROI

        if getattr(region, 'DOWN', False):
            # La ROI no se considera creada hasta soltar el click.
            roi = None
            prebuffer.clear()
        elif x2 > x1 and y2 > y1: # Si la ROI tiene un tamaño válido
            roi_img = frame[y1:y2 + 1, x1:x2 + 1] # Recorta la región de interés de la imagen original
            rh, rw = roi_img.shape[:2] # Obtiene el alto y ancho de la ROI

            # Mascara de movimiento en la ROI
            fgmask = bgsub.apply(roi_img) # Sustrae el fondo a la ROI
            _, fgmask = cv.threshold(fgmask, 200, 255, cv.THRESH_BINARY) # Obtiene una mascara binaria de movimiento
            kernel = np.ones((3, 3), np.uint8) # Crea un kernel para operaciones morfológicas
            fgmask = cv.morphologyEx(fgmask, cv.MORPH_OPEN, kernel, iterations=1) # Elimina el ruido en la mascara de movimiento
            fgmask = cv.dilate(fgmask, kernel, iterations=2) # Aumenta las regiones de movimiento detectadas en la mascara

            motion_pixels = int(cv.countNonZero(fgmask)) # Cuenta los píxeles en movimiento
            motion = motion_pixels >= MIN_MOTION_AREA # Considera que hay movimiento si supera el umbral configurado
            # Muestra la mascara de movimiento para la ROI en una ventana aparte
            cv.imshow('mask_roi', fgmask) 

            # Comprueba la categoria de interés (person o any)
            category_ok = (args.category == 'any') # Si es any considera que se cumple la condición de categoría
            # Si es person, hay movimiento y la ROI tiene un tamaño mínimo
            if args.category == 'person' and motion and rw >= MIN_PERSON_W and rh >= MIN_PERSON_H:
                if person_detector is not None: # si el detector de personas se ha inicializado
                    person_boxes_cache_roi = detect_person_boxes(roi_img, person_detector) # Ejecuta la detección de personas en la ROI y almacena las cajas delimitadoras en la cache
                else:
                    person_boxes_cache_roi = []
                person_count = len(person_boxes_cache_roi) # Cuenta el número de personas detectadas
                category_ok = person_count > 0 # Considera que se cumple la condición de categoría si se detecta al menos una persona
            elif args.category == 'person': # Si la categoría es person pero no se cumplen las condiciones para ejecutar la detección
                # Limpia la cache de personas detectadas
                person_boxes_cache_roi = [] 
                person_count = 0
                category_ok = False # considera que no se cumple la condición de categoría

            # Dibuja las cajas delimitadoras de las personas detectadas en la ROI
            for (px, py, pw, ph) in person_boxes_cache_roi:
                cv.rectangle(vis, (x1 + px, y1 + py), (x1 + px + pw, y1 + py + ph), (0, 0, 255), 2)
  
            if rw < MIN_FACE_W or rh < MIN_FACE_H: # Si la ROI es demasiado pequeña para detectar caras
                # Se devuelve la ROI sin anonimizar y se limpia la cache de caras detectadas
                roi_anon = roi_img.copy()
                face_boxes_cache_roi = []
                face_hold_roi = anonymize_every
            else: # Si la ROI tiene un tamaño suficiente para detectar caras
                # Decide si se ejecuta la detección de caras en este frame
                run_face = (
                    face_hold_roi >= anonymize_every
                    or ((rh, rw) != face_shape_cache_roi)
                )
                if run_face: 
                    face_boxes_cache_roi = detect_face_boxes(roi_img, face_detector) # Ejecuta la detección de caras en la ROI y almacena las cajas delimitadoras en la cache
                    face_shape_cache_roi = (rh, rw) # Actualiza el tamaño de la ROI en el cache para la frecuencia de detección de caras
                    face_hold_roi = 0 # Reinicia el contador de frames para controlar la frecuencia de detección de caras
                else:
                    face_hold_roi += 1 # Incrementa el contador de frames para controlar la frecuencia de detección de caras
                # Anonimiza las cajas delimitadoras de caras detectadas
                roi_anon = anonymize_boxes(roi_img, face_boxes_cache_roi) 
            # Añade la ROI anonimizada al buffer circular para incluirla en el clip del evento si se dispara
            prebuffer.append((roi_anon, now)) 

        # Dibuja la ROI en la imagen de visualización
        cv.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
    else: 
        # Si no hay una ROI válida, muestra información para definirla una ROI
        putText(vis, 'Define una ROI con el raton', (8, 22), (0, 255, 255))

    # Determina si se dispara el evento
    triggered = roi is not None and motion and category_ok

    # Si se dispara el evento, no hay un evento activo en curso y se ha cumplido el tiempo de cooldown desde la última notificación, inicia un nuevo evento
    if triggered and not event_active and (now - last_notify_t >= args.cooldown_sec):
        event_active = True
        event_start_t = now
        event_counter += 1
        event_label = datetime.now().strftime('%Y%m%d-%H%M%S')
        event_roi = roi
        event_person_frame = None # Reinicia la foto de aviso del evento para que se actualice si se detecta una persona en los primeros frames del evento
        event_frames = [f for (f, _) in prebuffer] # Incluye los frames del buffer previos al evento para que el clip incluya segundos previos a la detección
        event_times = [t for (_, t) in prebuffer] # Tiempos correspondientes a cada frame incluido en el evento
        # Si en este mismo frame ya se detectó persona en la ROI, lo guarda para enviarlo a Telegram
        if args.category == 'person' and person_count > 0 and event_frames:
            event_person_frame = event_frames[-1].copy()
        face_boxes_cache_event = list(face_boxes_cache_roi) # Inicializa la cache de caras detectadas para el evento con las detectadas en la ROI en el momento de disparar el evento para intentar anonimizar desde el primer frame del evento
        face_shape_cache_event = None # Reinicia para forzar a que se ejecute la detección de caras en el primer frame del evento
        face_hold_event = 0 # Reinicia el contador de frames para la frecuencia de detección de caras
        print(f'[ALERT] evento={event_counter} iniciado') # Imprime una alerta en la consola indicando que se ha iniciado un nuevo evento
        last_notify_t = now # Actualiza el tiempo de la última notificación

    # Si el evento esta activo, acumula frames de la ROI para el clip
    if event_active and event_roi is not None:
        ex1, ey1, ex2, ey2 = event_roi # Obtiene las coordenadas de la ROI del evento
        # Verifica que la ROI del evento tenga un tamaño válido
        if ex2 > ex1 and ey2 > ey1:
            event_crop = frame[ey1:ey2 + 1, ex1:ex2 + 1] # Recorta la región de interés del evento del frame original
            eh, ew = event_crop.shape[:2] # Obtiene el alto y ancho de la ROI del evento

            # Si la ROI del evento es demasiado pequeña para detectar caras
            if ew < MIN_FACE_W or eh < MIN_FACE_H:
                event_anon = event_crop.copy() # Se añade el recorte sin anonimizar
                face_boxes_cache_event = [] # Se limpia la cache de caras detectadas para el evento
                face_hold_event = anonymize_every # Se reinicia el contador de frames para la frecuencia de detección de caras
            else: # Si la ROI del evento tiene un tamaño suficiente para detectar caras
                # Decide si se ejecuta la detección de caras en este frame
                run_face = (
                    face_hold_event >= anonymize_every
                    or ((eh, ew) != face_shape_cache_event)
                )
                if run_face:
                    face_boxes_cache_event = detect_face_boxes(event_crop, face_detector) # Ejecuta la detección de caras en la ROI del evento y almacena las cajas delimitadoras en la cache
                    face_shape_cache_event = (eh, ew) # Actualiza el tamaño de la ROI del evento en el cache para la frecuencia de detección de caras
                    face_hold_event = 0 # Reinicia el contador de frames para controlar la frecuencia de detección de caras
                else:
                    face_hold_event += 1 # Incrementa el contador de frames para controlar la frecuencia de detección de caras
                # Anonimiza las cajas delimitadoras de caras detectadas en la ROI del evento
                event_anon = anonymize_boxes(event_crop, face_boxes_cache_event)

            # Si aún no se ha seleccionado una foto de aviso para el evento y se detecta al menos una persona con un tamaño mínimo en la ROI del evento
            if event_person_frame is None and ew >= MIN_PERSON_W and eh >= MIN_PERSON_H:
                if person_detector is not None:
                    # Ejecuta la detección de personas en la ROI del evento para intentar seleccionar una foto de aviso con una persona detectada
                    pboxes_event = detect_person_boxes(event_crop, person_detector)
                    if len(pboxes_event) > 0: # Si se detecta al menos una persona en la ROI del evento
                        event_person_frame = event_anon.copy() # Se selecciona la foto de aviso del evento

            event_frames.append(event_anon) # Añade el frame anonimizado de la ROI del evento a la lista de frames del evento para incluirlo en el clip
            event_times.append(now) # Añade el tiempo correspondiente al frame añadido para controlar la duración del evento

        # Si se ha superado la duración configurada para el clip del evento
        if now - event_start_t >= args.clip_sec:
            base_name = f'Evento_{event_counter}_detectado_{event_label}' # Crea el nombre base para el clip y la foto
            stem = os.path.join(outdir, base_name + '.mp4') # Crea la ruta del clip del evento en formato mp4
            clip_path, used_fps = save_event_clip(event_frames, stem, BASE_FPS) # Guarda el clip del evento en formato mp4 y obtiene la ruta y los fps usados
            if clip_path: # Si se ha guardado correctamente el clip del evento
                if event_person_frame is not None:
                    snap = event_person_frame # Si se ha seleccionado una foto de aviso con persona detectada, se usa esa foto para la notificación
                else:
                    snap = event_frames[len(event_frames) // 2] # Si no se ha seleccionado una foto de aviso con persona detectada, se usa el frame central del evento para la notificación
                send_telegram_photo(bot, user_id, snap, base_name) # Envía la foto de aviso del evento por Telegram con el nombre base del evento como leyenda
                print(f'[SAVE] evento={event_counter} clip={clip_path} fps={used_fps:.1f}') # Imprime un mensaje en la consola indicando que se ha guardado el clip del evento, su ruta y los fps usados
            else:
                print(f'[WARN] evento={event_counter} sin clip guardado') # Imprime una advertencia en la consola indicando que no se ha podido guardar el clip del evento

            # Reinicia el estado del evento para detectar nuevos eventos
            event_frames = []
            event_times = []
            event_active = False
            event_roi = None
            event_person_frame = None
            face_boxes_cache_event = []
            face_hold_event = 0

    # Aviso visual de evento activo
    if event_active:
        putText(vis, 'REC', (8, 22), (0, 0, 255))

    # Muestra frame procesado en la ventana
    cv.imshow('input', vis)

# Cierra los recursos de los detectores de personas y caras
if face_detector is not None:
    face_detector.close()
if person_detector is not None:
    person_detector.close()

cv.destroyAllWindows()
