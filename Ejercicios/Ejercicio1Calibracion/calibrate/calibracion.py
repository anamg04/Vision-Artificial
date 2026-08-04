#!/usr/bin/env python3

# Script de calibración que superpone una cuadrícula de medida sobre la imagen 
# para un plano perpendicular al eje de la cámara, a una distancia seleccionable por el usuario. 


import cv2 as cv
import numpy as np
from collections import deque
from umucv.stream import autoStream
from umucv.util import Slider, putText, read_arguments

# Constantes para el nombre de la ventana y resolución de la cámara (para cálculo de FOV)
WIN_NAME = "medidor"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480


# Proyecta un punto 3D a píxeles 2D usando la matriz de calibración K.
# Retorna None si el punto está detrás de la cámara para evitar proyecciones inválidas.
def project_point(K, X, Y, Z):
    p3d = np.array([X, Y, Z], dtype=np.float64) # Convierte las coordenadas a un array de tipo float64
    if p3d[2] <= 1e-9: # Comprueba que no esté detrás o demasiado cerca de la cámara
        return None
    p = K @ p3d # Multiplica la matriz K por el punto 3D para obtener las coordenadas homogéneas
    return int(round(p[0] / p[2])), int(round(p[1] / p[2])) # Retorna las coordenadas de píxeles 2D como enteros redondeados


# Convierte un punto de imagen en un punto 3D sobre el plano Z=z_plane.
def pixel_to_plane_point(Kinv, point, z_plane):
    ray = Kinv @ np.array([point[0], point[1], 1.0], dtype=np.float64) # Convierte el punto de imagen a coordenadas homogéneas y multiplica por la inversa de K para obtener un rayo 3D
    if ray[2] <= 1e-9: # Comprueba que el rayo no esté paralelo al plano Z para evitar divisiones por cero
        return None
    return ray * (z_plane / ray[2]) # Escala el rayo para que su componente Z sea igual a z_plane, obteniendo así el punto 3D sobre el plano


# Devuelve la distancia real entre dos puntos de imagen proyectados sobre el plano Z=z_plane.
def plane_distance(Kinv, p1, p2, z_plane):
    # Convierte ambos puntos de imagen a puntos 3D sobre el plano
    P1 = pixel_to_plane_point(Kinv, p1, z_plane)
    P2 = pixel_to_plane_point(Kinv, p2, z_plane)
    if P1 is None or P2 is None:
        return None
    return float(np.linalg.norm(P2 - P1)) # Calcula la distancia euclidia entre los dos puntos


# Formatea longitudes en metros o centímetros para mayor legibilidad.
def format_length(length_m):
    if length_m < 1.0:
        return f"{length_m * 100:.0f} cm"
    return f"{length_m:.2f} m"


# Recorta un segmento para que la rejilla quede por encima o por debajo de la línea horizontal de la altura de la cámara.
def clip_line_y(p1, p2, y_cut, keep_above=True):
    # Extremos del segmento
    x1, y1 = p1
    x2, y2 = p2

    # Determina si cada extremo está por encima o por debajo de la línea de corte según el parámetro keep_above
    if keep_above: # Debe estar por encima de la línea de corte
        in1 = y1 <= y_cut
        in2 = y2 <= y_cut
    else: # Debe estar por debajo de la línea de corte
        in1 = y1 >= y_cut
        in2 = y2 >= y_cut

    if in1 and in2: # Ambos extremos están dentro de la región deseada, no es necesario recortar
        return p1, p2
    if (not in1) and (not in2): # Ambos extremos están fuera de la región deseada, el segmento no se muestra
        return None
    if y1 == y2: # El segmento es horizontal, si estuviera dentro de la región deseada se habría devuelto antes, si llega aquí, no se muestra
        return None

    # Recorta el segmento si solo uno de los extremos está fuera de la región deseada.
    # Calcula el punto de corte con la línea horizontal
    t = (y_cut - y1) / (y2 - y1) 
    x_cut = int(round(x1 + t * (x2 - x1)))
    y_cut_i = int(round(y_cut))
    p_cut = (x_cut, y_cut_i) # Punto de corte entre el segmento y la línea horizontal

    # Devuelve el segmento recortado, con el extremo que estaba dentro de la región deseada y el punto de corte.
    if in1:
        return p1, p_cut
    return p_cut, p2


# Calcula el campo visual (FOV) horizontal y vertical en grados
# a partir de la matriz de calibración K y resolución de imagen.
def fovK(K, width, height):  
    fx = K[0, 0]    # Extrae la distancia focal en píxeles en horizontal desde la matriz K (f)
    fy = K[1, 1]    # Extrae la distancia focal en píxeles en vertical desde la matriz K (fr)
    # Calcula el FOV horizontal y vertical usando la fórmula pinhole
    fov_h = 2 * np.degrees(np.arctan(width / (2 * fx)))
    fov_v = 2 * np.degrees(np.arctan(height / (2 * fy)))
    return fov_h, fov_v


# Definición de argumentos de línea de comandos para personalizar la cuadrícula y los parámetros iniciales
def my_arguments(parser):
    parser.add_argument("--grid-step", type=float, default=0.5, help="grid step in meters")
    parser.add_argument("--grid-range", dest="grid_range", metavar="GRID_RANGE", type=float, default=8.0, help="half size of grid in meters")
    parser.add_argument("--fov", type=float, default=None, help="initial fov value in degrees")
    parser.add_argument("--z", type=float, default=3.2, help="initial distance to plane in meters")
    parser.add_argument("--altm", type=float, default=0.8, help="initial camera height in meters")
    parser.add_argument("--x", type=float, default=0.0, help="initial lateral offset in meters")


# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)

# Carga matriz de calibración intrínseca desde calib.txt y calcula su inversa
calibdata = np.loadtxt("calib.txt")
K = calibdata[:9].reshape(3, 3)
Kinv = np.linalg.inv(K)

# Calcula el FOV horizontal inicial a partir de K y la resolución, si no se especifica el valor como argumento de línea de comandos
if args.fov is not None:
    fov_h_init = args.fov
else: 
    fov_h_init, _ = fovK(K, DEFAULT_WIDTH, DEFAULT_HEIGHT)

# Configuración de sliders de control
# FOV: para comparar el ajuste visual con el FOV calculado de la calibración
# Z: distancia al plano frontal
# A: altura de la cámara (para marcar línea de suelo)
# X: desplazamiento lateral de la cuadrícula
FOV = Slider("fov", WIN_NAME, value=float(np.clip(fov_h_init, 1, 120)), start=1.0, stop=120.0, step=1.0)
Z = Slider("Z", WIN_NAME, value=max(0.1, args.z), start=0.1, stop=30.0, step=0.1)
A = Slider("A", WIN_NAME, value=max(0.0, args.altm), start=0.0, stop=4.0, step=0.1)
X = Slider("X", WIN_NAME, value=np.clip(args.x, -5.0, 5.0), start=-5.0, stop=5.0, step=0.1)

# Parámetros de la cuadrícula métrica (en metros)
step = max(0.05, args.grid_step)
grid_range = max(step, args.grid_range)

# Estado de medida interactiva sobre la imagen
points = deque(maxlen=2)
main_grid_labels = []

# Función de util/medidor.py para manejar eventos de ratón y almacenar puntos para la medición interactiva.
def fun(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        points.append((x, y))

# Configura la ventana y el callback de ratón para la medición interactiva
cv.setMouseCallback(WIN_NAME, fun)

# Bucle principal de procesamiento de vídeo en tiempo real
for key, frame in autoStream():
    # Obtiene dimensiones de la imagen para cálculos de proyección y FOV
    h, w = frame.shape[:2]

    # Lee valores actuales de los sliders
    fov_act = FOV.value
    z_act = max(0.1, Z.value)
    a_act = A.value
    x_act = X.value

    x0 = -grid_range + x_act # Coordenada X del borde izquierdo de la cuadrícula
    x1 = +grid_range + x_act # Coordenada X del borde derecho de la cuadrícula


    # Línea de referencia del suelo, la altura de la cámara
    ps1 = project_point(K, x0, a_act, z_act) # Proyecta el punto del borde izquierdo de la cuadrícula a la altura de la cámara para marcar la línea del suelo
    ps2 = project_point(K, x1, a_act, z_act) # Proyecta el punto del borde derecho de la cuadrícula a la altura de la cámara para marcar la línea del suelo
    ground_y = None # Coordenada vertical de la línea del suelo
    if ps1 is not None and ps2 is not None:
        ground_y = int(round(0.5 * (ps1[1] + ps2[1]))) # Calcula la coordenada Y promedio de los puntos proyectados para determinar la posición de la línea del suelo


    # Dibuja líneas verticales de la cuadrícula en el plano frontal Z=z_m
    for x in np.arange(-grid_range, grid_range + 0.5 * step, step): # Agrega un pequeño margen para incluir la última línea
        p1 = project_point(K, x + x_act, -grid_range, z_act) # Calcula la proyección del punto en el borde inferior de la cuadrícula
        p2 = project_point(K, x + x_act, +grid_range, z_act) # Calcula la proyección del punto en el borde superior de la cuadrícula
        if p1 is not None and p2 is not None:
            # Recorta las líneas de la cuadrícula para que no se dibujen por debajo de la línea del suelo
            if ground_y is not None:
                seg = clip_line_y(p1, p2, ground_y, keep_above=True)
            else:
                seg = (p1, p2)
            # Dibuja la línea vertical
            if seg is not None:
                cv.line(img=frame, pt1=seg[0], pt2=seg[1], color=(185, 185, 185), thickness=1) 


    # Dibuja líneas horizontales de la cuadrícula en el plano frontal Z=z_m
    for y in np.arange(-grid_range, grid_range + 0.5 * step, step): # Agrega un pequeño margen para incluir la última línea
        p1 = project_point(K, x0, y, z_act) # Calcula la proyección del punto en el borde izquierdo de la cuadrícula
        p2 = project_point(K, x1, y, z_act) # Calcula la proyección del punto en el borde derecho de la cuadrícula
        if p1 is not None and p2 is not None:
            # Recorta las líneas de la cuadrícula para que no se dibujen por debajo de la línea del suelo
            if ground_y is not None:
                seg = clip_line_y(p1, p2, ground_y, keep_above=True)
            else:
                seg = (p1, p2)
            # Dibuja la línea horizontal
            if seg is not None:
                cv.line(img=frame, pt1=seg[0], pt2=seg[1], color=(185, 185, 185), thickness=1) 
            
            # Etiquetas de la rejilla principal, cada step metros, con su valor relativo a la altura de la cámara (suelo = 0)
            rel_to_ground = a_act - y
            if rel_to_ground >= -0.5 * step:
                label_val = int(round(rel_to_ground))
                if abs(rel_to_ground - label_val) <= 0.5 * step:
                    anchor = project_point(K, x_act, y, z_act)
                    if anchor is not None and (ground_y is None or anchor[1] <= ground_y - 2):
                        main_grid_labels.append((anchor, f"{label_val}"))

    
    # Cuadrícula del suelo, en otra dirección y con perspectiva.
    z_min = max(step, 0.1) # Distancia mínima para evitar proyecciones inválidas
    z_max = z_act # Distancia máxima igual a la distancia al plano frontal
    # Asegura que z_max sea mayor que z_min para evitar problemas de proyección
    if z_max <= z_min:
        z_max = z_min + step
    # Dibuja las líneas verticales de la cuadrícula del suelo
    for x in np.arange(-grid_range, grid_range + 0.5 * step, step): # Agrega un pequeño margen para incluir la última línea
        p1 = project_point(K, x + x_act, a_act, z_min) # Calcula la proyección del punto en el borde inferior de la cuadrícula
        p2 = project_point(K, x + x_act, a_act, z_max) # Calcula la proyección del punto en el borde superior de la cuadrícula
        if p1 is not None and p2 is not None:
            # Recorta las líneas de la cuadrícula para que no se dibujen por encima de la línea del suelo
            if ground_y is not None:
                seg = clip_line_y(p1, p2, ground_y, keep_above=False)
            else:
                seg = (p1, p2)
            # Dibuja la línea vertical
            if seg is not None:
                cv.line(img=frame, pt1=seg[0], pt2=seg[1], color=(150, 150, 150), thickness=1)

    # Dibuja las líneas horizontales de la cuadrícula del suelo
    for z in np.arange(z_min, z_max + 0.5 * step, step): # Agrega un pequeño margen para incluir la última línea
        p1 = project_point(K, -grid_range + x_act, a_act, z) # Calcula la proyección del punto en el borde izquierdo de la cuadrícula
        p2 = project_point(K, +grid_range + x_act, a_act, z) # Calcula la proyección del punto en el borde derecho de la cuadrícula
        if p1 is not None and p2 is not None:
            # Recorta las líneas de la cuadrícula para que no se dibujen por encima de la línea del suelo
            if ground_y is not None:
                seg = clip_line_y(p1, p2, ground_y, keep_above=False)
            else:
                seg = (p1, p2)
            # Dibuja la línea horizontal
            if seg is not None:
                cv.line(img=frame, pt1=seg[0], pt2=seg[1], color=(150, 150, 150), thickness=1)

    # Línea de referencia del suelo en y = a_act
    if ps1 is not None and ps2 is not None:
        cv.line(img=frame, pt1=ps1, pt2=ps2, color=(255, 255, 255), thickness=3) # Dibuja la línea del suelo

    # Línea horizontal del centro óptico (horizonte)
    cy = int(round(K[1, 2])) # Coordenada Y del centro óptico extraída de la matriz K
    cv.line(img=frame, pt1=(0, cy), pt2=(w, cy), color=(110, 110, 110), thickness=1) # Dibuja la línea del horizonte

    # Etiquetas de la rejilla principal, dibujadas al final para que queden por encima.
    for anchor, label in main_grid_labels:
        ax = int(np.clip(anchor[0] + 6, 2, w - 28))
        ay = int(np.clip(anchor[1] - 6, 16, h - 4))
        cv.putText(frame, label, (ax, ay), cv.FONT_HERSHEY_PLAIN, 0.9, (255, 255, 255), 1, cv.LINE_AA)
    main_grid_labels.clear()

    # Línea de medida interactiva sobre el plano de la rejilla.
    if len(points) >= 1:
        cv.circle(frame, points[0], 4, (0, 0, 255), -1) # Dibuja un círculo rojo en el primer punto seleccionado
    if len(points) == 2:
        cv.circle(frame, points[1], 4, (0, 0, 255), -1) # Dibuja un círculo rojo en el segundo punto seleccionado
        cv.line(frame, points[0], points[1], (0, 0, 255), 2) # Dibuja una línea roja entre los dos puntos seleccionados
        length_m = plane_distance(Kinv, points[0], points[1], z_act) # Calcula la distancia real entre los dos puntos seleccionados proyectados sobre el plano frontal
        if length_m is not None:
            midpoint = np.mean(points, axis=0).astype(int) # Calcula el punto medio entre los dos puntos seleccionados para colocar la etiqueta de la medida
            putText(frame, format_length(length_m), orig=(midpoint[0] + 6, midpoint[1] - 6), color=(0, 0, 255), scale=0.9, thickness=1) # Dibuja la etiqueta de la medida con la distancia formateada en metros o centímetros

    # Información de calibración y estado mostrada en pantalla
    fov_h, fov_v = fovK(K, w, h)
    putText(
        frame,
        f"FOV={fov_act:.1f} deg (FOV_h={fov_h:.1f}, FOV_v={fov_v:.1f})  f={K[0,0]:.0f}px  fr={K[1,1]:.0f}px ({w}x{h})",
        orig=(10, 25), color=(255, 255, 255), scale=0.9, thickness=1,
    )
    putText(frame, f"Z={z_act:.1f} m", orig=(10, 50), color=(255, 255, 255), scale=0.9, thickness=1)
    putText(frame, f"alt={a_act:.1f} m", orig=(10, 75), color=(255, 255, 255), scale=0.9, thickness=1)

    # Muestra frame procesado en la ventana
    cv.imshow(WIN_NAME, frame)

cv.destroyAllWindows()
