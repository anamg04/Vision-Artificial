#!/usr/bin/env python

# Rectificación de un plano para medir distancias.
# Deshaz la deformación de perspectiva de la imagen de un plano 
# para medir distancias (tomando manualmente referencias conocidas). 
# Las coordenadas reales de los puntos de referencia y sus posiciones 
# en la imagen deben pasarse como parámetro en un archivo de texto. 
# Aunque puedes mostrar la imagen rectificada para comprobar las operaciones, 
# debes marcar los puntos y mostrar el resultado sobre la imagen original.


# El fichero de configuración debe contener correspondencias manuales entre
# puntos de la imagen y puntos del plano real:

#   ref x y X Y [nombre]
#   mark nombre x y
#   pair nombre1 nombre2 [etiqueta]

# Las referencias "ref" se usan para estimar la homografía.
# Las marcas "mark" son puntos que se quieren medir o mostrar.
# Cada "pair" dibuja el segmento entre dos marcas y anota su distancia.

import os

import cv2 as cv
import numpy as np

from umucv.htrans import htrans
from umucv.util import putText, read_arguments

# Globales para la escala de rectificación y el margen en píxeles alrededor del contenido rectificado.
SCALE = 40.0 # escala de rectificación: píxeles por unidad del mundo real
MARGIN = 40.0 # margen en píxeles alrededor del contenido rectificado


# Clase para representar un punto de referencia con su posición en la imagen, su posición en el mundo real y su nombre.
class RefPoint:
    def __init__(self, image: np.ndarray, world: np.ndarray, name: str):
        self.image = image # posición en la imagen (x, y)
        self.world = world # posición en el mundo real (X, Y)
        self.name = name # nombre del punto de referencia


# Clase para representar una marca con su posición en la imagen y su nombre.
class MarkPoint:
    def __init__(self, image: np.ndarray, name: str):
        self.image = image # posición en la imagen (x, y)
        self.name = name # nombre de la marca


# Clase para representar un par de marcas con su etiqueta.
class Pair:
    def __init__(self, first: str, second: str, label: str):
        self.first = first # nombre de la primera marca
        self.second = second # nombre de la segunda marca
        self.label = label # etiqueta del par


# Clase para representar la especificación de la escena, incluyendo las referencias, marcas y pares.
class SceneSpec:
    def __init__(self, refs: list[RefPoint], marks: list[MarkPoint], pairs: list[Pair], units: str = 'cm'):
        self.refs = refs # lista de puntos de referencia
        self.marks = marks # lista de marcas
        self.pairs = pairs # lista de pares
        self.units = units # unidades del sistema de coordenadas del mundo


# Función para analizar el archivo de especificación y construir la estructura de datos correspondiente.
def parse_spec(path):
    refs: list[RefPoint] = [] # lista de puntos de referencia
    marks: list[MarkPoint] = [] # lista de marcas
    pairs: list[Pair] = [] # lista de pares
    units = 'cm'

    # Lee el archivo de especificación y procesa cada línea.
    with open(os.path.abspath(os.path.expanduser(path)), encoding='utf-8') as spec_file:
        lines = spec_file.read().splitlines() 

    # Procesa cada línea del archivo de especificación.
    for lineno, raw in enumerate(lines, start=1):
        header = raw.strip().lower()
        # Si la línea es un comentario que especifica las unidades del mundo real, se extraen las unidades y se continúa con la siguiente línea.
        if header.startswith('# unidades:'):
            units = raw.split(':', 1)[1].strip().split()[0].lower()
            continue

        line = raw.split('#', 1)[0].strip() # Elimina comentarios y espacios en blanco
        
        # Si la línea está vacía después de eliminar comentarios, se ignora.
        if not line:
            continue

        # Divide la línea en partes para analizar su contenido.
        parts = line.split()
        kind = parts[0].lower() # Tipo de línea: "ref", "mark" o "pair"

        # Si la línea es una referencia "ref", formato "ref x y X Y [nombre]".
        if kind == 'ref':
            # Comprueba que la línea tiene el formato correcto para una referencia.
            if len(parts) not in (5, 6):
                raise ValueError(f'{path}:{lineno}: Se esperaba "ref x y X Y [nombre]"')
            
            x, y, X, Y = map(float, parts[1:5]) # Convierte las coordenadas a números flotantes
            name = parts[5] if len(parts) == 6 else f'ref{len(refs) + 1}' # Asigna un nombre por defecto si no se proporciona
            refs.append(RefPoint(np.array([x, y], np.float32), np.array([X, Y], np.float32), name)) # Agrega el punto de referencia a la lista
            continue

        # Si la línea es una marca "mark", formato "mark nombre x y".
        if kind in ('mark'):
            # Comprueba que la línea tiene el formato correcto para una marca.
            if len(parts) != 4:
                raise ValueError(f'{path}:{lineno}: Se esperaba "mark nombre x y"')
            
            name = parts[1] # Nombre de la marca
            x, y = map(float, parts[2:4]) # Convierte las coordenadas a números flotantes
            mark = MarkPoint(np.array([x, y], np.float32), name) # Crea un objeto MarkPoint para la marca
            marks.append(mark) # Agrega la marca a la lista de marcas
            continue

        # Si la línea es un par "pair", formato "pair nombre1 nombre2 [etiqueta]".
        if kind == 'pair':
            # Comprueba que la línea tiene el formato correcto para un par.
            if len(parts) not in (3, 4):
                raise ValueError(f'{path}:{lineno}: Se esperaba "pair nombre1 nombre2 [etiqueta]"')
            
            first, second = parts[1:3] # Nombres de las marcas que forman el par
            label = parts[3] if len(parts) == 4 else f'{first}-{second}' # Etiqueta del par, por defecto "nombre1-nombre2"
            pairs.append(Pair(first, second, label)) # Agrega el par a la lista de pares
            continue

        raise ValueError(f'{path}:{lineno}: Directiva desconocida "{parts[0]}"')

    # Se requieren al menos 4 puntos de referencia para calcular la homografía.
    if len(refs) < 4:
        raise ValueError('Hacen falta al menos 4 puntos de referencia')

    return SceneSpec(refs, marks, pairs, units) # Devuelve la especificación de la escena con las referencias, marcas y pares analizados

# Función para formatear la distancia con las unidades adecuadas, mostrando en mm, cm o m según el valor de la distancia y las unidades del mundo real.
def format_distance(dist, units):
    if units.startswith('m'):
        if dist < 0.01:
            return f'{dist * 1000:.0f} mm'
        if dist < 1.0:
            return f'{dist * 100:.1f} cm'
        return f'{dist:.2f} m'

    if dist < 1.0:
        return f'{dist * 10:.0f} mm'
    return f'{dist:.2f} cm'


# Función para calcular la homografía a partir de los puntos de referencia.
def compute_homography(refs):
    src = np.array([r.image for r in refs], np.float32) # Coordenadas de los puntos de referencia en la imagen (x, y)
    dst = np.array([r.world for r in refs], np.float32) # Coordenadas de los puntos de referencia en el mundo real (X, Y)

    # Si hay exactamente 4 puntos de referencia, se puede usar getPerspectiveTransform para obtener la homografía exacta.
    if len(refs) == 4:
        return cv.getPerspectiveTransform(src, dst)

    H, mask = cv.findHomography(src, dst, cv.RANSAC, 3.0) # Calcula la homografía usando RANSAC para manejar posibles puntos de referencia erróneos
    # Si no se pudo calcular la homografía o si RANSAC rechazó demasiados puntos de referencia, se lanza una excepción.
    if H is None:
        raise RuntimeError('No se pudo calcular la homografía')
    if mask is not None and mask.sum() < 4:
        raise RuntimeError('La estimación rechazó demasiados puntos de referencia')
    
    return H # Devuelve la matriz de homografía calculada a partir de los puntos de referencia


# Función para calcular los límites del mundo a partir de los puntos de referencia.
def world_bounds_from_refs(spec):
    world = np.array([r.world for r in spec.refs], np.float32) # Coordenadas de los puntos de referencia en el mundo real (X, Y)
    min_xy = world.min(axis=0) # Encuentra las coordenadas mínimas entre los puntos de referencia
    max_xy = world.max(axis=0) # Encuentra las coordenadas máximas entre los puntos de referencia
    return float(min_xy[0]), float(min_xy[1]), float(max_xy[0]), float(max_xy[1]) # Devuelve los límites del mundo


# Función para calcular los límites del mundo a partir de la imagen y la homografía.
def world_bounds_from_image(image, H):
    h, w = image.shape[:2] # Obtiene las dimensiones de la imagen (altura y ancho)
    # Define las coordenadas de las esquinas de la imagen en el espacio de la imagen (x, y)
    corners = np.array([
        [0.0, 0.0],
        [w - 1.0, 0.0],
        [w - 1.0, h - 1.0],
        [0.0, h - 1.0],
    ], np.float32)
    # Transforma las coordenadas de las esquinas de la imagen al espacio del mundo usando la homografía
    world = np.array([htrans(H, corner) for corner in corners], np.float32)
    min_xy = world.min(axis=0) # Encuentra las coordenadas mínimas entre las esquinas transformadas
    max_xy = world.max(axis=0) # Encuentra las coordenadas máximas entre las esquinas transformadas
    return float(min_xy[0]), float(min_xy[1]), float(max_xy[0]), float(max_xy[1]) # Devuelve los límites del mundo basados en la imagen y la homografía


# Función para calcular la transformación de rectificación a partir de los límites del mundo, la escala y el margen.
def rectification_transform(bounds, scale, margin):
    min_x, min_y, max_x, max_y = bounds # Desempaqueta los límites del mundo (mínimo y máximo en X e Y)
    
    # Calcula el ancho y la altura de la imagen rectificada basado en la escala y el margen
    width = int(np.ceil((max_x - min_x) * scale + 2 * margin))
    height = int(np.ceil((max_y - min_y) * scale + 2 * margin))
    
    # Asegura que el ancho y la altura sean al menos 1 píxel para evitar errores en la creación de la imagen rectificada
    width = max(width, 1)
    height = max(height, 1)
    
    # Calcula la matriz de transformación de rectificación que mapea las coordenadas del mundo a las coordenadas de la imagen rectificada, teniendo en cuenta la escala y el margen.
    T = np.array([
        [scale, 0.0, margin - scale * min_x],
        [0.0, scale, margin - scale * min_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    return T, (width, height) # Devuelve la matriz de transformación de rectificación y el tamaño de la imagen rectificada (ancho, altura)


# Función para que la imagen rectificada quepa dentro de una ventana de visualización, manteniendo la relación de aspecto.
def fit_to_window(img, max_width, max_height):
    height, width = img.shape[:2] # Obtiene las dimensiones de la imagen (altura y ancho)
    # Si la imagen ya cabe dentro de las dimensiones máximas, se devuelve sin cambios.
    if width <= max_width and height <= max_height:
        return img

    scale = min(max_width / float(width), max_height / float(height)) # Calcula la escala necesaria para que la imagen quepa dentro de las dimensiones máximas, manteniendo la relación de aspecto
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale)))) # Calcula el nuevo tamaño de la imagen escalada, asegurando que sea al menos 1 píxel en cada dimensión
    
    return cv.resize(img, new_size, interpolation=cv.INTER_AREA) # Devuelve la imagen escalada para que quepa dentro de las dimensiones máximas


# Función para guardar las imágenes original y rectificada en el directorio de salida.
def save_outputs(output_dir, base_name, original, rectified):
    # Obtiene las rutas de los archivos de salida para las imágenes original y rectificada.
    original_path = os.path.join(output_dir, f'{base_name}_original.png')
    rectified_path = os.path.join(output_dir, f'{base_name}_rectified.png')
    # Guarda las imagen original y la imagen rectificada con las marcas y anotaciones.
    cv.imwrite(original_path, original)
    cv.imwrite(rectified_path, rectified)
    # Imprime las rutas de los archivos guardados.
    print(f'saved: {original_path}')
    print(f'saved: {rectified_path}')


# Función para dibujar un punto con su etiqueta en la imagen.
def draw_point(img, pt, color, label, offset=(6, -6)):
    p = tuple(np.round(pt).astype(int)) # Convierte las coordenadas del punto a enteros para dibujar en la imagen
    cv.circle(img, p, 5, color, -1, lineType=cv.LINE_AA) # Dibuja un círculo en la imagen en la posición del punto
    putText(img, label, (p[0] + offset[0], p[1] + offset[1]), color=color, scale=0.9, thickness=1) # Dibuja la etiqueta del punto cerca del círculo, con un desplazamiento para evitar superposición


# Función para dibujar la imagen rectificada con las marcas y anotaciones.
def draw_rectified(spec, H, T, size, image):
    # Aplica la transformación de perspectiva combinada (T @ H) a la imagen original para obtener la imagen rectificada
    rectified = cv.warpPerspective(image, T @ H, size) 

    # Crea un diccionario de marcas para acceder rápidamente a las posiciones de las marcas por su nombre.
    marks = {mark.name: mark for mark in spec.marks}

    # Para cada punto de referencia
    for ref in spec.refs:
        p = htrans(T, htrans(H, ref.image)) # Transforma las coordenadas del punto de referencia desde la imagen original al espacio del mundo usando H, y luego al espacio de la imagen rectificada usando T
        draw_point(rectified, p, (0, 220, 0), ref.name) # Dibuja el punto de referencia en la imagen rectificada con su nombre

    # Para cada marca
    for mark in spec.marks:
        p = htrans(T, htrans(H, mark.image)) # Transforma las coordenadas de la marca desde la imagen original al espacio del mundo usando H, y luego al espacio de la imagen rectificada usando T
        draw_point(rectified, p, (0, 180, 255), mark.name) # Dibuja la marca en la imagen rectificada con su nombre

    # Para cada par de marcas
    for pair in spec.pairs:
        # Verifica que ambas marcas del par estén definidas en el diccionario de marcas.
        if pair.first not in marks or pair.second not in marks:
            raise ValueError(f'Par "{pair.first}" / "{pair.second}" no definido en las marcas')

        # Transforma las coordenadas de ambas marcas del par desde la imagen original al espacio del mundo usando H, y luego al espacio de la imagen rectificada usando T.
        p1 = htrans(T, htrans(H, marks[pair.first].image))
        p2 = htrans(T, htrans(H, marks[pair.second].image))
        
        # Calcula la distancia entre las dos marcas en el espacio del mundo usando la homografía H, obteniendo la distancia en las unidades del mundo real.
        dist = float(np.linalg.norm(htrans(H, marks[pair.first].image) - htrans(H, marks[pair.second].image)))
        
        # Convierte las coordenadas de los puntos transformados a enteros.
        q1 = tuple(np.round(p1).astype(int))
        q2 = tuple(np.round(p2).astype(int))

        cv.line(rectified, q1, q2, (0, 255, 255), 2, lineType=cv.LINE_AA) # Dibuja una línea entre las dos marcas del par en la imagen rectificada
        mid = ((q1[0] + q2[0]) / 2.0, (q1[1] + q2[1]) / 2.0) # Calcula el punto medio entre las dos marcas
        putText(rectified, f'{pair.label}: {format_distance(dist, spec.units)}', (int(mid[0]), int(mid[1])), color=(0, 255, 255), scale=1.0, thickness=1) # Dibuja la etiqueta de la distancia entre las dos marcas del par en la imagen rectificada

    return rectified # Devuelve la imagen rectificada con las marcas y anotaciones dibujadas


# Función para manejar eventos de raton en la ventana de la imagen original, permitiendo al usuario seleccionar puntos para medir distancias.
def on_mouse(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        points.append((x, y))
        if len(points) > 2:
            del points[:-2] # Mantiene solo los dos últimos puntos seleccionados para medir la distancia entre ellos.


# Definición de argumentos de línea de comandos para configuración y opciones de visualización.
def my_arguments(parser):
    parser.add_argument('--ref', required=True, help='archivo de texto con referencias y marcas')



# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)
# Analiza el archivo de especificación para obtener las referencias, marcas y pares definidos por el usuario.
spec = parse_spec(args.ref)

# Carga la imagen original desde la ruta especificada en los argumentos.
image_path = os.path.abspath(os.path.expanduser(args.dev))
image = cv.imread(image_path)
if image is None:
    raise FileNotFoundError(image_path)

# Calcula la homografía a partir de los puntos de referencia definidos en la especificación.
H = compute_homography(spec.refs)
# Calcula el error de reproyección entre las posiciones transformadas de los puntos de referencia y sus posiciones reales en el mundo.
reprojection = np.array([htrans(H, ref.image) for ref in spec.refs], np.float32)
# Calcula la raíz del error cuadrático medio (RMS) de la reproyección para evaluar la calidad de la homografía calculada.
rms = float(np.sqrt(np.mean((reprojection - np.array([ref.world for ref in spec.refs], np.float32)).reshape(-1) ** 2)))

# Calcula los límites del mundo a partir de la imagen y la homografía.
bounds = world_bounds_from_image(image, H)
# Calcula la transformación de rectificación a partir de los límites del mundo.
T, size = rectification_transform(bounds, SCALE, MARGIN)


points = [] # Lista para almacenar los puntos seleccionados por el usuario para medir distancias en la imagen original.

# Crea una ventana para mostrar la imagen original y establece la función para manejar los eventos de ratón en esa ventana.
cv.namedWindow('original')
cv.setMouseCallback('original', on_mouse)

# Dibuja la imagen rectificada con las marcas y anotaciones.
rectified = draw_rectified(spec, H, T, size, image)
# Calcula la máscara de píxeles válidos en la imagen original que corresponden al área rectificada, utilizando la transformación de perspectiva combinada (T @ H) para mapear los píxeles de la imagen original al espacio del mundo y luego al espacio de la imagen rectificada.
valid_mask = cv.warpPerspective(np.full(image.shape[:2], 255, np.uint8), T @ H, size)

# Dibuja los puntos de referencia y las marcas en la imagen original para mostrar su posición al usuario, junto con sus nombres y coordenadas en el mundo real.
for ref in spec.refs:
    draw_point(image, ref.image, (0, 220, 0), f'{ref.name} ({ref.world[0]:.1f},{ref.world[1]:.1f})')
for mark in spec.marks:
    draw_point(image, mark.image, (0, 180, 255), mark.name)

# Dibuja un polígono que conecta los puntos de referencia transformados en la imagen rectificada para mostrar el área del plano que se ha rectificado.
quad = [tuple(np.round(htrans(T, htrans(H, r.image))).astype(int)) for r in spec.refs]
cv.polylines(rectified, [np.array(quad, dtype=int)], isClosed=True, color=(0, 220, 0), thickness=2)

# Dibuja el error de reproyección (RMS) en ambas imágenes para mostrar la calidad de la homografía calculada.
putText(image, f'rms={rms:.3f}', (10, 20), color=(255, 255, 0), scale=1.0, thickness=1)
putText(rectified, f'rms={rms:.3f}', (10, 20), color=(255, 255, 0), scale=1.0, thickness=1)

# Bucle principal para mostrar las imágenes original y rectificada, manejar la interacción del usuario para seleccionar puntos y medir distancias, y guardar los resultados cuando el usuario lo solicite.
while True:
    disp_orig = image.copy() # Crea una copia de la imagen original para dibujar las marcas y anotaciones sin modificar la imagen original cargada.
    disp_rect = fit_to_window(rectified, disp_orig.shape[1], disp_orig.shape[0]) # Escala la imagen rectificada para que quepa dentro de la ventana de visualización, manteniendo la relación de aspecto.

    # Dibuja los puntos de referencia en la imagen original con su nombre.
    for ref in spec.refs:
        draw_point(disp_orig, ref.image, (0, 220, 0), ref.name)
        
        # Dibuja un polígono que conecta los puntos de referencia en la imagen original
        ref_poly = np.array([np.round(ref.image).astype(int) for ref in spec.refs], dtype=int)
        cv.polylines(disp_orig, [ref_poly], isClosed=True, color=(0, 220, 0), thickness=2)

    # Dibuja los puntos seleccionados por el usuario para medir distancias en la imagen original.
    for p in points:
        cv.circle(disp_orig, tuple(p), 4, (0, 0, 255), -1)
    
    # Si se han seleccionado dos puntos
    if len(points) == 2:
        # Dibuja una línea entre los dos puntos seleccionados en la imagen original.
        cv.line(disp_orig, points[0], points[1], (0, 0, 255), 2)
        
        # Transforma los puntos seleccionados desde la imagen original al espacio del mundo usando la homografía H para calcular la distancia entre ellos en unidades del mundo real.
        w1 = htrans(H, np.array(points[0], np.float32))
        w2 = htrans(H, np.array(points[1], np.float32))

        # Calcula la distancia entre los dos puntos seleccionados en el espacio del mundo usando la homografía H.
        dist = float(np.linalg.norm(w1 - w2))

        # Formatea la distancia usando las unidades declaradas en el fichero de referencia.
        disp_text = format_distance(dist, spec.units)

        # Dibuja la distancia entre los dos puntos seleccionados en la imagen original, cerca del punto medio entre ellos.
        mid = tuple(np.round(np.mean(points, axis=0)).astype(int))
        putText(disp_orig, disp_text, (mid[0] + 6, mid[1] - 6), color=(0, 0, 255), scale=1.0, thickness=1)

    # Muestra las imágenes original y rectificada en ventanas separadas.
    cv.imshow('original', disp_orig)
    cv.imshow('rectified', disp_rect)
    
    key = cv.waitKey(20) & 0xFF # Espera a que el usuario presione una tecla.
    if key == 27 or key == ord('q'): # 'Esc' o 'q' se sale del bucle y se cierra la aplicación.
        break
    if key == ord('s'): # 's' guarda las imágenes original y rectificada con las marcas y anotaciones.
        save_outputs(os.path.dirname(image_path), os.path.splitext(os.path.basename(image_path))[0], disp_orig, rectified)

cv.destroyAllWindows()