#!/usr/bin/env python

# Programa que analiza una secuencia de vídeo como la del alias "carretera" 
# y cuente el número de vehículos por unidad de tiempo que transitan en cada sentido. 
# Puedes apoyarte en los substractores de fondo de los ejemplos code/color/backsub*.py 
# o en otra técnica que te parezca apropiada intentando evitar por el momento técnicas 
# de Machine Learning avanzadas. Genera gráficas que muestren horas punta u otras situaciones de interés.

import csv
import os
import time
from datetime import datetime

import cv2 as cv
import numpy as np

from umucv.stream import autoStream
from umucv.util import ROI, Slider, putText, read_arguments
from traffic_bins import FlowBins
from traffic_tracker import CentroidTracker

import matplotlib.pyplot as plt

# Constantes para el nombre de la ventana y parámetros de procesamiento
WIN_NAME = "traffic" # nombre de la ventana para el interfaz de usuario
MIN_AREA = 260 # área mínima de un contorno para ser considerado como posible vehículo
MAX_AREA = 60000 # área máxima de un contorno para ser considerado como posible vehículo
SPLIT_AREA = 12000 # área de división para segmentar la imagen
SPLIT_REF_AREA = 4500 # área de referencia para la división
SPLIT_MAX_PARTS = 4 # número máximo de partes en las que dividir la imagen
SPLIT_MAX_PIXELS = 3500 # número máximo de píxeles en una parte
SPLIT_MAX_BLOBS = 2 # número máximo de blobs en una parte
BG_HISTORY = 800 # número de frames para que el modelo de fondo se estabilice y se adapte a la escena
BG_VAR_THRESHOLD = 24.0 # umbral de varianza para la detección de movimiento en el modelo de fondo
MAX_DIST = 75 # distancia máxima en píxeles para asociar una detección a un track existente
MAX_MISS = 10 # número máximo de frames consecutivos sin detección antes de considerar un objeto como perdido
MIN_HITS = 4 # número mínimo de frames con detección antes de considerar un objeto como válido
COOLDOWN = 12 # número de frames a ignorar después de un evento de cruce para evitar duplicados


# Definición de argumentos de línea de comandos para personalizar el comportamiento del programa
def my_arguments(parser):
    parser.add_argument("--axis", choices=["x", "y"], default="x", help="eje de cruce de la línea virtual (si la carretera va horizontal, elige x, si va vertical, elige y)")
    parser.add_argument("--warmup", type=int, default=90, help="frames iniciales sin conteo")
    parser.add_argument("--bin-sec", type=int, default=60, help="tamaño de ventana temporal en segundos")
    parser.add_argument("--outdir", type=str, default="traffic_stats", help="carpeta para guardar resultados csv y gráficas")


# Normaliza la ROI para mantenerla dentro de la imagen
def sanitize_roi(roi, frame_shape):
    h, w = frame_shape[:2] # alto, ancho
    x1, y1, x2, y2 = roi # coordenadas de la ROI (pueden estar desordenadas)
    xa = max(0, min(x1, x2)) # coordenada x del extremo izquierdo de la ROI
    ya = max(0, min(y1, y2)) # coordenada y del extremo superior de la ROI
    xb = min(w - 1, max(x1, x2)) # coordenada x del extremo derecho de la ROI
    yb = min(h - 1, max(y1, y2)) # coordenada y del extremo inferior de la ROI
    return [xa, ya, xb, yb] # devuelve la ROI normalizada


# Determina el lado de la linea virtual para una posición dada, para detectar cruces entre frames.
def side_of_line(pt, axis, line_pos):
    # Elige la coordenada relevante según el eje de cruce
    if axis == "x":
        v = pt[0]
    else:
        v = pt[1]
    # Compara la coordenada con la posición de la línea virtual para determinar el lado
    if v < line_pos:
        return -1
    return 1


# Etiquetas por defecto para los sentidos de cruce, dependiendo del eje elegido, perpendicular a la carretera.
def default_labels(axis):
    if axis == "x":
        return "izq->der", "der->izq"
    return "arr->abj", "abj->arr"


# Exporta un reporte con los eventos detectados y las gráficas generadas.
def export_report(args, events, bins, dir_a, dir_b):
    # Genera un sello de tiempo para los nombres de archivo
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Define las rutas de salida
    csv_path = os.path.join(args.outdir, f"{stamp}_events.csv")
    png_path = os.path.join(args.outdir, f"{stamp}_timeseries.png")
    hour_path = os.path.join(args.outdir, f"{stamp}_hourly.png")
    
    # Ejecutamos la exportación física
    write_csv(csv_path, events)
    rep = make_graphs(png_path, hour_path, bins, dir_a, dir_b)
    
    if rep is None:
        print(f"[INFO] Aún no hay eventos para generar gráficas")
    else:
        print(f"[INFO] Gráficas guardadas en: {png_path} y {hour_path}")
        print(f"[INFO] Hora punta estimada: {rep['peak_hour']:02d}:00 ({rep['peak']} vehículos)")


# Guarda eventos de cruce en un fichero .csv
def write_csv(path, events):
    with open(path, "w", newline="", encoding="utf-8") as f: # abre el fichero para escritura, con manejo de nueva línea y codificación utf-8
        w = csv.writer(f) # crea un objeto escritor de CSV
        w.writerow(["date", "time", "direction", "track_id"]) # escribe la fila de encabezado con los nombres de las columnas
        # escribe una fila por cada evento registrado, con la marca de tiempo formateada, la dirección del cruce y el ID del track asociado
        for e in events:
            dt = datetime.fromtimestamp(e["t"])
            
            fecha = dt.strftime("%Y-%m-%d")        # Formato: 2026-05-05
            hora = dt.strftime("%H:%M:%S.%f")[:-3] # Formato: 14:18:55.123

            w.writerow([fecha, hora, e["label"], e["tid"]])


# Genera gráficas de serie temporal y distribución horaria a partir de los conteos acumulados, y guarda las imágenes resultantes.
def make_graphs(out_png, out_hour_png, bins, dir_a, dir_b):
    ts, a, b = bins.series() # obtiene las series temporales de conteos para ambos sentidos a partir del acumulador de bins
    # si no hay eventos registrados, no se pueden generar gráficas
    if not ts:
        return None

    fig = plt.figure(figsize=(11, 7)) # crea una figura para las gráficas
    
    # Primer subplot: serie temporal de conteos por ventana temporal para ambos sentidos
    ax1 = fig.add_subplot(2, 1, 1) # añade el primer subplot para la serie temporal
    ax1.plot(ts, a, "-o", label=dir_a) # dibuja la línea temporal de conteos para el sentido A con marcadores
    ax1.plot(ts, b, "-o", label=dir_b) # dibuja la línea temporal de conteos para el sentido B con marcadores
    ax1.set_title("Flujo por ventana temporal") # añade el título
    ax1.set_ylabel("Vehículos / bin") # añade la etiqueta del eje y
    ax1.grid(True, alpha=0.3) # añade una cuadrícula con transparencia
    ax1.legend() # añade una leyenda para identificar cada sentido

    # Segundo subplot: gráfico de barras apiladas para comparar los conteos acumulados entre ambos sentidos
    ax2 = fig.add_subplot(2, 1, 2) # añade el segundo subplot para la comparación acumulada
    x = np.arange(len(ts)) # genera un array de índices para el eje x según el número de ventanas temporales
    ax2.bar(x, a, label=dir_a) # dibuja las barras para el sentido A
    ax2.bar(x, b, bottom=a, label=dir_b) # dibuja las barras para el sentido B apiladas sobre las de A para mostrar el total acumulado
    ax2.set_ylabel("Vehículos / bin") # añade la etiqueta del eje y
    ax2.set_title("Acumulado por sentido") # añade el título
    ax2.grid(True, axis="y", alpha=0.3) # añade una cuadrícula solo para el eje y con transparencia
    ax2.legend() # añade una leyenda para identificar cada sentido
    ax2.set_xticks(x) # establece las posiciones de las marcas del eje x para que correspondan a cada ventana temporal
    ax2.set_xticklabels([t.strftime("%H:%M") for t in ts], rotation=45, ha="right") # establece las etiquetas rotadas del eje x con las horas correspondientes a cada ventana temporal

    fig.tight_layout() # ajusta espacios entre elementos para que no se solapen
    fig.savefig(out_png, dpi=140) # guarda la figura con las gráficas
    plt.close(fig) # cierra la figura

    hours = np.zeros((24, 2), dtype=np.int32) # matriz para acumular conteos por hora del día para ambos sentidos
    for k, (ca, cb) in bins.bins.items(): # recorre las ventanas temporales y sus conteos acumulados
        hh = datetime.fromtimestamp(k * bins.bin_sec).hour # obtiene la hora del día correspondiente a la ventana temporal
        hours[hh, 0] += ca # acumula el conteo para el sentido A en la hora correspondiente
        hours[hh, 1] += cb # acumula el conteo para el sentido B en la hora correspondiente

    fig2 = plt.figure(figsize=(11, 4)) # crea una figura para la gráfica de distribución horaria
    ax = fig2.add_subplot(1, 1, 1) # añade un subplot
    h = np.arange(24) # array de horas del día para el eje x
    ax.bar(h, hours[:, 0], label=dir_a) # dibuja las barras para el sentido A con los conteos acumulados por hora
    ax.bar(h, hours[:, 1], bottom=hours[:, 0], label=dir_b) # dibuja las barras para el sentido B apiladas sobre las de A
    ax.set_xticks(h) # establece las posiciones de las marcas del eje x para cada hora del día
    ax.set_xlabel("Hora del día") # añade la etiqueta del eje x
    ax.set_ylabel("Vehículos") # añade la etiqueta del eje y
    ax.set_title("Distribución horaria (detecciones acumuladas)") # añade el título
    ax.grid(True, axis="y", alpha=0.3) # añade una cuadrícula solo para el eje y con transparencia
    ax.legend() # añade una leyenda para identificar cada sentido
    fig2.tight_layout() # ajusta espacios entre elementos para que no se solapen
    fig2.savefig(out_hour_png, dpi=140) # guarda la figura con la gráfica de distribución horaria
    plt.close(fig2) # cierra la figura

    return { # devuelve el pico máximo y la hora del día correspondiente a él
        "peak": int((hours[:, 0] + hours[:, 1]).max()),
        "peak_hour": int(np.argmax(hours[:, 0] + hours[:, 1])),
    }


# Intenta separar blobs grandes en varios vehiculos con k-means.
def split_blob_kmeans(mask, bbox, min_area, ref_area, max_parts, max_pixels):
    x, y, bw, bh = bbox # coordenadas y tamaño del bounding box del blob a dividir
    roi = mask[y : y + bh, x : x + bw] # recorta la región de interés del blob en la máscara binaria
    ys, xs = np.where(roi > 0) # obtiene las coordenadas de los píxeles activos que pertenecen al blob
    n = len(xs) # número de píxeles activos en el blob
    # si hay pocos píxeles activos, no se intenta dividir el blob
    if n < max(60, min_area): 
        return []
    # si hay demasiados píxeles activos, dividirlo es costoso
    if n > max_pixels:
        return []

    pts = np.column_stack((xs, ys)).astype(np.float32) # crea un array de puntos con las coordenadas de los píxeles activos para aplicar k-means
    k = int(np.clip(round(n / max(1, ref_area)), 2, max_parts)) # estima el número de partes a dividir el blob
    if k < 2: # si se estima menos de 2 partes, no se intenta dividir el blob
        return []

    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 20, 0.8) # criterios de parada para k-means: máximo 20 iteraciones o convergencia de 0.8
    try:
        _, labels, _ = cv.kmeans(pts, k, None, criteria, 2, cv.KMEANS_PP_CENTERS) # aplica k-means para dividir el blob en k partes, obteniendo las etiquetas de cada punto para cada parte
    except cv.error:
        return []

    labels = labels.ravel() # convierte las etiquetas a un array unidimensional
    boxes = [] # lista para almacenar los bounding boxes de las partes resultantes
    for cid in range(k): # recorre cada parte identificada por k-means
        sel = pts[labels == cid] # selecciona los puntos que pertenecen a la parte actual según las etiquetas
        # si la parte resultante es demasiado pequeña, se descarta para evitar falsos positivos
        if len(sel) < max(40, int(0.35 * min_area)):
            continue
        x0, y0 = np.floor(sel.min(axis=0)).astype(int) # calcula la esquina superior izquierda
        x1, y1 = np.ceil(sel.max(axis=0)).astype(int) # calcula la esquina inferior derecha
        wb = int(x1 - x0 + 1) # calcula el ancho del bounding box resultante
        hb = int(y1 - y0 + 1) # calcula el alto del bounding box resultante
        # si el bounding box resultante es demasiado pequeño, se descarta para evitar falsos positivos
        if wb * hb < max(60, int(0.5 * min_area)):
            continue
        boxes.append((x + int(x0), y + int(y0), wb, hb)) # añade el bounding box de la parte resultante a la lista
    return boxes



# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)

# Define las etiquetas de los sentidos de cruce según el eje elegido
dir_a, dir_b = default_labels(args.axis)

# Crea el objeto de sustracción de fondo MOG2
bgsub = cv.createBackgroundSubtractorMOG2(history=BG_HISTORY, varThreshold=BG_VAR_THRESHOLD, detectShadows=False)

# Crea el kernel de apertura para limpiar la máscara de movimiento
open_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))

# Crea el objeto de tracking de centroides para asociar detecciones entre frames y mantener la identidad de los vehículos a lo largo del tiempo
tracker = CentroidTracker(max_dist=MAX_DIST, max_miss=MAX_MISS, min_hits=MIN_HITS, cooldown=COOLDOWN)

# Crea el acumulador de conteos por ventana temporal para generar las series temporales y gráficas al final
bins = FlowBins(args.bin_sec)

events = [] # Lista para almacenar los eventos de cruce detectados
total_a = 0 # contador de eventos en el sentido A
total_b = 0 # contador de eventos en el sentido B
nframe = 0 # contador de frames procesados

region = ROI(WIN_NAME) # objeto para seleccionar la región de interés (ROI) con el ratón en la ventana
line_slider = Slider("counting line", WIN_NAME, value=50, start=0, stop=100, step=1) # slider para ajustar la posición de la línea virtual de conteo
min_area_slider = Slider("min area", WIN_NAME, value=MIN_AREA, start=80, stop=2500, step=10) # slider para ajustar el área mínima de los contornos considerados como vehículos
split_area_slider = Slider("split area", WIN_NAME, value=SPLIT_AREA, start=2000, stop=40000, step=250) # slider para ajustar el área a partir de la cual se intenta dividir un blob grande en varios vehículos
close_slider = Slider("close k", WIN_NAME, value=5, start=1, stop=17, step=2) # slider para ajustar el tamaño del kernel de cierre en la morfología de la máscara, unir o separar vehículos adyacentes

# Mensajes de información para el usuario
print('[INFO] Arrastra el ratón en la ventana para definir ROI')
print("[INFO] Teclas: x limpia ROI, c reinicia conteo, p guarda reporte parcial, q/ESC salir")

# Inicializa la altura y ancho de la imagen a None, dependerán del primer frame
H = None
W = None

# Bucle principal de procesamiento de frames del vídeo
for key, frame in autoStream():
    nframe += 1 # incrementa el contador de frames procesados
    now = time.time() # obtiene la marca de tiempo actual en segundos

    # Si aún no se han definido las dimensiones de la imagen, se obtienen del primer frame
    if H is None:
        H, W = frame.shape[:2]

    # Si se pulsa la tecla x, se limpia la ROI seleccionada
    if key == ord("x"):
        region.roi = []
    # Si se pulsa la tecla c, se reinicia el conteo, el tracker y el acumulador de bins
    if key == ord("c"):
        total_a = 0
        total_b = 0
        bins = FlowBins(args.bin_sec)
        events = []
        tracker = CentroidTracker(max_dist=MAX_DIST, max_miss=MAX_MISS, min_hits=MIN_HITS, cooldown=COOLDOWN)
        print("[INFO] Conteo reiniciado")

    crop = frame # la imagen a procesar inicialmente es el frame completo
    roi = None
    offx = 0 # desplazamiento en x para ajustar las coordenadas de las detecciones si se ha definido una ROI
    offy = 0 # desplazamiento en y para ajustar las coordenadas de las detecciones si se ha definido una ROI
    
    if region.roi: # Si se ha definido una ROI
        roi = sanitize_roi(region.roi, frame.shape) # normaliza la ROI para que esté dentro de los límites de la imagen
        x1, y1, x2, y2 = roi # obtiene las coordenadas de la ROI normalizada

        if getattr(region, "DOWN", False): # Si se está arrastrando el ratón, no hay ROI definida 
            roi = None
        elif x2 > x1 and y2 > y1: # Si la ROI es válida
            offx, offy = x1, y1 # actualiza los desplazamientos para ajustar las coordenadas de las detecciones al recortar la imagen
            crop = frame[y1 : y2 + 1, x1 : x2 + 1] # recorta la imagen a la ROI para procesar solo esa parte

    h, w = crop.shape[:2] # obtiene las dimensiones de la imagen a procesar
    line_frac = np.clip(line_slider.value / 100.0, 0.0, 1.0) # obtiene la posición de la línea virtual desacoplada del tamaño de la imagen
    line_pos_local = int(line_frac * (w if args.axis == "x" else h)) # calcula la posición de la línea virtual en coordenadas locales de la imagen a procesar
    line_pos_global = line_pos_local + (offx if args.axis == "x" else offy) # calcula la posición de la línea virtual en coordenadas globales de la imagen original para detectar cruces correctamente
    min_area_eff = int(min_area_slider.value) # obtiene el área mínima efectiva para considerar un contorno como vehículo a partir del slider
    split_area_eff = int(split_area_slider.value) # obtiene el área de división efectiva para intentar separar blobs grandes en varios vehículos a partir del slider
    close_k = int(close_slider.value) # obtiene el tamaño del kernel de cierre efectivo para la morfología de la máscara a partir del slider
    # si el tamaño del kernel de cierre es par, se ajusta a impar para que tenga un centro definido y no desplace la máscara
    if close_k % 2 == 0:
        close_k += 1

    # crea el kernel de cierre para unir o separar vehículos adyacentes según el tamaño ajustado
    close_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (close_k, close_k))

    # si todavía está en la fase de warmup
    if nframe <= args.warmup:
        lr = 0 # no se actualiza el modelo de fondo para que se estabilice con la escena sin movimiento
    else:
        lr = -1 # se actualiza el modelo de fondo con la tasa de aprendizaje calculada automáticamente


    fg = bgsub.apply(crop, learningRate=lr) # genera la máscara aplicando el sustractor de fondo
    _, fg = cv.threshold(fg, 200, 255, cv.THRESH_BINARY) # umbraliza la máscara para obtener una imagen binaria de movimiento
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, open_kernel, iterations=1) # elimina el ruido y las pequeñas regiones no deseadas
    fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, close_kernel, iterations=1) # une o separa vehículos adyacentes según el tamaño del kernel de cierre ajustado
    contours = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[-2] # encuentra los contornos de las regiones activas en la máscara
   
    detections = [] # lista con las detecciones de vehículos en el frame actual
    raw_boxes = [] # lista con los bounding boxes sin procesar de los contornos detectados
    split_used = 0 # contador de blobs grandes que se han intentado dividir en partes
    
    for c in contours: # recorre cada contorno encontrado
        area = cv.contourArea(c) # calcula el área del contorno para filtrar por tamaño
        # si el área del contorno es demasiado pequeña o demasiado grande, se descarta para evitar falsos positivos o agrupaciones
        if area < min_area_eff or area > MAX_AREA:
            continue
        
        x, y, bw, bh = cv.boundingRect(c) # obtiene el bounding box del contorno
        # si el área del contorno es mayor que el área de división y no se ha superado el número máximo de blobs a dividir, se intenta separar el blob en varios vehículos con k-means
        if area >= split_area_eff and split_used < SPLIT_MAX_BLOBS:
            parts = split_blob_kmeans(fg, (x, y, bw, bh), min_area=min_area_eff, ref_area=SPLIT_REF_AREA, max_parts=SPLIT_MAX_PARTS, max_pixels=SPLIT_MAX_PIXELS)
            # si se han obtenido partes válidas al dividir el blob, se añaden a la lista de detecciones en lugar del blob original, y se incrementa el contador de blobs divididos
            if len(parts) >= 2:
                split_used += 1
                for px, py, pw, ph in parts:
                    raw_boxes.append((px + offx, py + offy, pw, ph))
                continue

        raw_boxes.append((x + offx, y + offy, bw, bh)) # si el blob no se ha dividido, se añade su bounding box original a la lista de detecciones sin procesar

    # recorre los bounding boxes sin procesar de las detecciones
    for x, y, bw, bh in raw_boxes:
        # calcula el centroide del bounding box
        cx = x + bw // 2
        cy = y + bh // 2
        detections.append({"pt": (cx, cy), "bbox": (x, y, bw, bh)}) # añade la detección con su posición y bounding box a la lista de detecciones para el frame actual

    tracker.update(detections, nframe) # actualiza el estado de los tracks con las detecciones del frame actual

    vis = frame.copy() # crea una copia del frame original para no modificar el frame de entrada

    # rrecorre las detecciones para dibujar sus bounding boxes en la imagen de visualización
    for d in detections:
        x, y, bw, bh = d["bbox"]
        cv.rectangle(vis, (x, y), (x + bw, y + bh), (0, 190, 255), 2)

    # Bucle para que recorre los tracks activos y detecta cruces de la línea virtual
    for tid, tr in tracker.tracks.items():
        # ignora los tracks que no son visibles actualmente
        if tr["miss"] != 0:
            continue
        p0 = tr["prev"] # posición del track en el frame anterior
        p1 = tr["pt"] # posición del track en el frame actual
        s0 = side_of_line(p0, args.axis, line_pos_global) # determina el lado de la línea virtual en el frame anterior
        s1 = side_of_line(p1, args.axis, line_pos_global) # determina el lado de la línea virtual en el frame actual

        # color verde para tracks válidos con suficientes hits, o gris si no han alcanzado el mínimo de hits para ser considerados como vehículos confirmados
        color = (0, 220, 0) 
        if tr["hits"] < tracker.min_hits:
            color = (140, 140, 140)

        cv.circle(vis, p1, 3, color, -1, cv.LINE_AA) # dibuja un círculo en la posición actual del track con el color determinado
        cv.putText(vis, str(tid), (p1[0] + 5, p1[1] - 5), cv.FONT_HERSHEY_PLAIN, 1.1, color, 1, cv.LINE_AA) # dibuja el ID del track junto a su posición actual

        # Bloquea el conteo de cruces para evitar falsos positivos o múltiples conteos del mismo vehículo
        if nframe <= args.warmup: # si todavía está en la fase de warmup
            continue
        if tr["hits"] < tracker.min_hits: # si el track no ha alcanzado el mínimo de hits para ser considerado como vehículo confirmado
            continue
        if s0 == s1: # si el track no ha cruzado la línea virtual entre el frame anterior y el actual
            continue
        if nframe - tr["last_count"] < tracker.cooldown: # si el track ha cruzado la línea virtual recientemente y todavía está en periodo de cooldown para evitar conteos duplicados
            continue

        # Si se detecta un cruce en el sentido A
        if s0 < s1:
            total_a += 1 # incrementa el contador de eventos en el sentido A
            bins.add(now, 0) # añade un conteo para el sentido A en el acumulador de bins
            label = dir_a # etiqueta para el sentido A
            color_evt = (163, 14, 227) # color violeta para eventos en el sentido A
        # Si se detecta un cruce en el sentido B
        else:
            total_b += 1 # incrementa el contador de eventos en el sentido B
            bins.add(now, 1) # añade un conteo para el sentido B en el acumulador de bins
            label = dir_b # etiqueta para el sentido B
            color_evt = (0, 0, 255) # color rojo para eventos en el sentido B

        tr["last_count"] = nframe # actualiza el frame del último conteo para este track para activar el periodo de cooldown
        events.append({"t": now, "label": label, "tid": tid}) # añade un evento con la marca de tiempo, la etiqueta del sentido y el ID del track al registro de eventos
        cv.circle(vis, p1, 8, color_evt, 2, cv.LINE_AA) # dibuja un círculo más grande alrededor del track que ha cruzado la línea virtual para resaltar el evento de cruce, con el color correspondiente al sentido del cruce

    # Dibuja la ROI o indica como definirla
    if region.roi:
        cv.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 2)
    else:
        putText(vis, 'Define una ROI con el raton', (450, 22), (255, 200, 0))

    # Dibuja la línea virtual de conteo, dependiendo del eje elegido, perpendicular a la carretera
    if args.axis == "x":
        cv.line(vis, (line_pos_global, 0), (line_pos_global, H - 1), (255, 120, 0), 2)
    else:
        cv.line(vis, (0, line_pos_global), (W - 1, line_pos_global), (255, 120, 0), 2)

    # Dibuja los contadores de eventos para cada sentido en la imagen de visualización
    putText(vis, f"{dir_a}: {total_a}", (8, 22), color=(0, 255, 0))
    putText(vis, f"{dir_b}: {total_b}", (8, 44), color=(0, 180, 255))

    # Muestra la imagen de visualización con las detecciones, tracks, línea virtual y contadores, y la máscara de movimiento para referencia visual
    cv.imshow(WIN_NAME, vis)
    cv.imshow("mask", fg)

    # Si se pulsa la tecla p, se exporta un reporte parcial con los eventos registrados sin detener el procesamiento
    if key == ord("p"):
        export_report(args, events, bins, dir_a, dir_b)

# Exporta resultados finales al terminar la ejecución.
export_report(args, events, bins, dir_a, dir_b)
print("\n[INFO] Ejecución finalizada")