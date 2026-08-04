#!/usr/bin/env python3

# Herramienta para seleccionar puntos de referencia en una imagen 
# y generar un archivo de texto con sus coordenadas de imagen y mundo.
# Permite dos modos: 'generic' para puntos de referencia arbitrarios,
# y 'rectangle' para marcar las esquinas de un rectángulo con medidas conocidas.

import os

import cv2 as cv
import numpy as np
from umucv.util import putText, read_arguments

# Función para solicitar al usuario que ingrese un número real, hasta que se ingrese un valor válido.
def ask_float(prompt):
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print('Enter a valid number.')


def ask_units():
    while True:
        value = input('Unidad de medida [cm/m] (por defecto cm): ').strip().lower()
        if not value or value in ('cm', 'centimetros', 'centímetros'):
            return 'centímetros'
        if value in ('m', 'metro', 'metros'):
            return 'metros'
        print('Introduce cm o m.')


# Función para dibujar una caja de ayuda con instrucciones en la imagen, mostrando cada línea de texto en la parte superior izquierda de la imagen.
def draw_help_info(img, lines):
    x = 14
    y = 20
    for text in lines:
        putText(img, text, orig=(x, y), color=(100, 255, 100), scale=1, thickness=1)
        y += 22


# Función para dibujar los puntos de referencia seleccionados en la imagen.
def draw_points(img, points, label_values=None):
    # Define una paleta de colores para los puntos de referencia
    palette = [
        (0, 255, 0),
        (0, 200, 255),
        (255, 180, 0),
        (0, 0, 255),
    ]

    # Dibuja cada punto de referencia en la imagen con un círculo y su nombre, usando colores de la paleta.
    for idx, (x, y, name) in enumerate(points):
        color = palette[idx % len(palette)]
        center = (int(round(x)), int(round(y)))
        cv.circle(img, center, 6, color, -1, lineType=cv.LINE_AA)
        putText(img, name, (center[0] + 8, center[1] - 8), color=color, scale=1, thickness=2)
        #  Si se proporcionan valores de etiqueta, también muestra las coordenadas del mundo junto al nombre del punto.
        if label_values and name in label_values:
            X, Y = label_values[name]
            putText(img, f'({X:g}, {Y:g})', (center[0] + 8, center[1] + 12), color=color, scale=1, thickness=1)


# Función para dibujar líneas entre pares de puntos de referencia.
def draw_pairs(img, points, pairs):
    # Crea un diccionario para mapear los nombres de los puntos a sus coordenadas de imagen, redondeando las coordenadas a enteros para dibujar las líneas.
    point_map = {name: (int(round(x)), int(round(y))) for x, y, name in points}
    # Para cada par de puntos definido en 'pairs'
    for left, right, pair_name in pairs:
        # Si alguno de los puntos del par no está presente en el mapa de puntos, se omite ese par.
        if left not in point_map or right not in point_map:
            continue
        # Obtiene las coordenadas de imagen de los dos puntos del par usando el mapa de puntos.
        p1 = point_map[left]
        p2 = point_map[right]
        # Dibuja una línea entre los dos puntos del par en la imagen
        cv.line(img, p1, p2, (100, 255, 100), 2, lineType=cv.LINE_AA)
        # Calcula el punto medio entre los dos puntos del par para colocar la etiqueta del par cerca de la línea que los conecta.
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        label = f'{pair_name:g}' if isinstance(pair_name, (int, float)) else str(pair_name)
        putText(img, label, orig=(mid[0] + 6, mid[1] - 6), color=(100, 255, 100), scale=0.9, thickness=1)


# Función para encontrar el punto de referencia más cercano a una coordenada dada (x, y) dentro de una distancia máxima.
def nearest_point(points, x, y, max_dist=14):
    best = None # Variable para almacenar el punto más cercano encontrado
    best_d2 = max_dist * max_dist # Distancia máxima al cuadrado para comparar con las distancias de los puntos
    # Recorre cada punto de referencia en la lista de puntos
    for px, py, name in points:
        d2 = (px - x) * (px - x) + (py - y) * (py - y) # Calcula la distancia al cuadrado entre el punto actual y la coordenada dada (x, y)
        # Si la distancia al cuadrado es menor o igual a la mejor distancia encontrada hasta ahora
        if d2 <= best_d2:
            best = (px, py, name) # Actualiza el punto más cercano encontrado
            best_d2 = d2 # Actualiza la mejor distancia al cuadrado con la distancia del punto actual
    return best


# Función para generar las líneas de texto para el archivo de salida en formato de rectángulo.
def rectangle_pairs(refs):
    si, sd, id, ii = refs # Asumiendo que refs está en el orden correcto: si (esquina superior izquierda), sd (esquina superior derecha), id (esquina inferior derecha), ii (esquina inferior izquierda)
    # Genera las líneas de texto para los pares de puntos de referencia que representan el ancho y alto del rectángulo, usando los nombres de las esquinas para identificar cada par.
    return [
        (si[4], sd[4], 'ancho_sup'),
        (si[4], ii[4], 'alto_izq'),
        (sd[4], id[4], 'alto_dcha'),
        (id[4], ii[4], 'ancho_inf'),
    ]


# Función para escribir la salida en formato genérico.
def write_generic_output(output_path, image_path, refs, pairs, units):
    # Genera las líneas de texto para el archivo de salida, incluyendo las referencias de los puntos, las marcas y los pares definidos por el usuario.
    lines = [
        '# Generado por referencias.py',
        f'# Imagen: {os.path.basename(image_path)}.',
        f'# Unidades: {units}.',
        '',
    ]
    for x, y, X, Y, name in refs:
        lines.append(f'ref {x:.0f} {y:.0f} {X:g} {Y:g} {name}')
    if refs:
        lines.append('')
    for x, y, X, Y, name in refs:
        lines.append(f'mark {name} {x:.0f} {y:.0f}')
    if refs and pairs:
        lines.append('')
    for left, right, distance in pairs:
        lines.append(f'pair {left} {right} {distance:g}')
    # Escribe las líneas generadas en el archivo de salida especificado.
    with open(output_path, 'w', encoding='utf-8') as output_file:
        output_file.write('\n'.join(lines) + '\n')


# Función para escribir la salida en formato de rectángulo.
def write_rectangle_output(output_path, image_path, refs, units):
    si, sd, id, ii = refs # Asumiendo que refs está en el orden correcto: si (esquina superior izquierda), sd (esquina superior derecha), id (esquina inferior derecha), ii (esquina inferior izquierda)
    # Genera las líneas de texto para el archivo de salida, incluyendo las referencias de las esquinas, las marcas y los pares para ancho y alto.
    lines = [
        '# Generado por referencias.py',
        f'# Imagen: {os.path.basename(image_path)}.',
        f'# Unidades: {units}.',
        '',
        '# Esquinas del rectángulo en la imagen.',
        '# Orden: esquina superior izquierda, superior derecha, inferior derecha, inferior izquierda.',
        '',
        f'ref {si[0]:.0f} {si[1]:.0f} {si[2]:g} {si[3]:g} {si[4]}',
        f'ref {sd[0]:.0f} {sd[1]:.0f} {sd[2]:g} {sd[3]:g} {sd[4]}',
        f'ref {id[0]:.0f} {id[1]:.0f} {id[2]:g} {id[3]:g} {id[4]}',
        f'ref {ii[0]:.0f} {ii[1]:.0f} {ii[2]:g} {ii[3]:g} {ii[4]}',
        '',
        f'mark {si[4]} {si[0]:.0f} {si[1]:.0f}',
        f'mark {sd[4]} {sd[0]:.0f} {sd[1]:.0f}',
        f'mark {id[4]} {id[0]:.0f} {id[1]:.0f}',
        f'mark {ii[4]} {ii[0]:.0f} {ii[1]:.0f}',
        '',
        *[f'pair {a} {b} {name}' for a, b, name in rectangle_pairs(refs)],
    ]
    # Escribe las líneas generadas en el archivo de salida especificado.
    with open(output_path, 'w', encoding='utf-8') as output_file:
        output_file.write('\n'.join(lines) + '\n')


# Función para manejar eventos de raton en la ventana de la imagen, permitiendo al usuario seleccionar puntos haciendo clic con el botón izquierdo del ratón.
def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            pending_click[0] = (float(x), float(y))


# Definición de argumentos de línea de comandos para configuración y opciones de visualización.
def my_arguments(parser):
    parser.add_argument('--output', default=None, help='archivo de texto de salida (por defecto, mismo nombre que la imagen con extensión .txt)')
    parser.add_argument('--mode', choices=['rectangle', 'generic'], default='rectangle', help='modo de selección de referencias: "rectangle" para marcar las esquinas de un rectángulo con medidas conocidas, "generic" para puntos de referencia arbitrarios')
    return parser



# Lee los argumentos de línea de comandos usando la función definida y la utilidad de umucv para manejar argumentos
args = read_arguments(my_arguments)
# Obtiene la ruta absoluta de la imagen a procesar
image_path = os.path.abspath(os.path.expanduser(args.dev))

# Determina la ruta del archivo de salida, usando el argumento proporcionado o generando uno con el nombre de la imagen
if args.output:
    output_path = os.path.abspath(os.path.expanduser(args.output))
else:
    output_path = os.path.join(
        os.path.dirname(image_path),
        os.path.splitext(os.path.basename(image_path))[0] + '.txt',
    )

# Pregunta una sola vez la unidad para escribirla en el encabezado del archivo generado.
units = ask_units()

# Carga la imagen 
image = cv.imread(image_path)
# Si la imagen no se encuentra, lanza un error
if image is None:
    raise FileNotFoundError(image_path)

# Crea una ventana para mostrar la imagen
window_name = 'refs'
cv.namedWindow(window_name)

# Si el modo seleccionado es 'generic', permite al usuario hacer clic para agregar puntos de referencia arbitrarios
if args.mode == 'generic':
    pending_click = [None] # Variable para almacenar el clic pendiente del usuario
    refs = [] # Lista para almacenar las referencias de los puntos seleccionados por el usuario
    pairs = [] # Lista para almacenar los pares de puntos definidos por el usuario
    pair_mode = False # Variable para indicar si el usuario está en modo de selección de pares
    pair_selection = [] # Lista para almacenar los puntos seleccionados para formar un par

    # Establece la función de manejo de eventos de ratón para la ventana
    cv.setMouseCallback(window_name, on_mouse)
    
    # Muestra instrucciones para el modo genérico, indicando cómo agregar puntos, definir pares y guardar las referencias.
    print('Modo genérico: clic izquierdo para agregar un punto, luego ingresa X/Y en el terminal.')
    print('Presiona p para alternar el modo de selección de pares, u para deshacer, r para reiniciar, s para guardar o q/esc para salir sin guardar.')
    print(f'Archivo de salida: {output_path}')

    save_requested = False

    # Bucle principal para mostrar la imagen y manejar la interacción del usuario
    while True:
        disp = image.copy() # Crea una copia de la imagen para dibujar las marcas y las líneas de los pares sin modificar la imagen original
        
        # Dibuja los puntos de referencia seleccionados en la imagen, mostrando sus nombres y las coordenadas del mundo si se han introducido medidas.
        draw_points(disp, [(x, y, name) for x, y, _, _, name in refs], {name: (X, Y) for _, _, X, Y, name in refs})
        
        # Si se han definido pares de puntos, dibuja las líneas de los pares en la imagen.
        if pairs:
            draw_pairs(disp, [(x, y, name) for x, y, _, _, name in refs], pairs)
        
        # Si el usuario está en modo de selección de puntos, muestra un mensaje de ayuda en la imagen
        if not pair_mode:
            draw_help_info(disp, [
                f'puntos {len(refs)} | pares {len(pairs)}',
                'clic izq: marcar puntos y coordenadas mundo',
                'p modo pares | u Deshacer | r Repetir',
                's Guardar | q/esc Cancelar',
            ])
        
        # Si el usuario está en modo de selección de pares, indica cómo seleccionar los puntos para formar un par y cuántos puntos ha seleccionado.
        if pair_mode:
            draw_help_info(disp, [
                'modo pares: clic en 2 puntos existentes',
                f'seleccionados {len(pair_selection)}/2',
            ])

        # Muestra la imagen con las marcas, las líneas de los pares y el mensaje de ayuda
        cv.imshow(window_name, disp)

        # Controla la interacción del usuario con el teclado
        key = cv.waitKey(20) & 0xFF
        if key in (27, ord('q')): # Si 'q' o 'Esc', cancela la operación y cierra la ventana sin guardar
            cv.destroyAllWindows()
            print('Cancelado, no se ha guardado.')
            break
        if key == ord('s'): # Si 's', guarda las referencias en el archivo de salida y cierra la ventana
            write_generic_output(output_path, image_path, refs, pairs, units)
            cv.destroyAllWindows()
            print(f'Refercencias guardadas: {len(refs)} puntos y {len(pairs)} pares en {output_path}')
            break
        if key == ord('r'): # Si 'r', reinicia las referencias y los pares, permitiendo al usuario comenzar de nuevo
            refs.clear()
            pairs.clear()
            pair_selection.clear()
            pair_mode = False
            pending_click[0] = None
            print('Reiniciado.')
            continue
        if key == ord('p'): # Si 'p', alterna el modo de selección de pares, permitiendo al usuario seleccionar puntos para formar pares o volver al modo de selección de puntos.
            pair_mode = not pair_mode
            pair_selection.clear()
            print('Modo pares activado.' if pair_mode else 'Modo pares desactivado.')
            continue
        if key == ord('u'): # Si 'u', deshace la última acción, ya sea quitando el último punto seleccionado, el último par definido o el último punto seleccionado para formar un par, dependiendo del contexto actual.
            if pair_mode and pair_selection:
                removed = pair_selection.pop()
                print(f'Elimina el par de la selección: {removed}')
            elif pairs:
                removed = pairs.pop()
                print(f'Elimina el par: {removed[0]} {removed[1]} {removed[2]}')
            elif refs:
                removed = refs.pop()
                print(f'Elimina el punto: {removed[2]}')
                pairs = [p for p in pairs if p[0] != removed[2] and p[1] != removed[2]]
            continue

        # Si hay un clic pendiente del usuario, procesa ese clic para agregar un nuevo punto de referencia o seleccionar puntos para formar un par, dependiendo del modo actual.
        if pending_click[0] is None:
            continue

        # Obtiene las coordenadas del clic pendiente y lo marca como procesado
        x, y = pending_click[0]
        pending_click[0] = None
        # Si el usuario está en modo de selección de pares
        if pair_mode:
            # Busca el punto de referencia más cercano al clic del usuario para seleccionar ese punto como parte de un par.
            hit = nearest_point([(px, py, name) for px, py, _, _, name in refs], x, y)
            # Si no se encuentra ningún punto cercano al clic del usuario, muestra un mensaje indicando que debe hacer clic cerca de un punto existente para seleccionarlo para un par.
            if hit is None:
                print('No se ha seleccionado ningún punto. Haz clic cerca de un punto existente.')
                continue
            # Si el punto seleccionado ya está en la selección actual para formar un par, muestra un mensaje indicando que ese punto ya ha sido seleccionado para el par y no lo agrega de nuevo.
            if hit[2] in pair_selection:
                print(f'Punto ya seleccionado: {hit[2]}')
                continue
            # Si el punto seleccionado es válido, lo agrega a la selección actual para formar un par.
            pair_selection.append(hit[2])
            print(f'Seleccionado para el par: {hit[2]}')
            # Si se han seleccionado dos puntos para formar un par
            if len(pair_selection) == 2:
                left, right = pair_selection # Obtiene los nombres de los dos puntos seleccionados para formar el par
                distance = ask_float(f'Distancia {left} - {right}: ') # Solicita al usuario que ingrese la distancia entre los dos puntos seleccionados para el par
                pairs.append((left, right, float(distance))) # Agrega el nuevo par a la lista de pares definidos por el usuario
                print(f'Par agregado: {left} {right} {distance:g}')
                pair_selection.clear() # limpia la selección para permitir seleccionar un nuevo par
            continue

        # Si el usuario está en modo de selección de puntos
        name = f'ref{len(refs) + 1}' # Genera un nombre para el nuevo punto de referencia basado en el número de puntos ya seleccionados
        # Solicita al usuario que ingrese las coordenadas del mundo para el nuevo punto de referencia
        X = ask_float(f'Coordenada X para {name}: ')
        Y = ask_float(f'Coordenada Y para {name}: ')
        # Agrega el nuevo punto de referencia a la lista de referencias
        refs.append((x, y, float(X), float(Y), name))
        print(f'Punto agregado: {name} en ({x:.0f}, {y:.0f}) -> ({X:g}, {Y:g})')

    
else: # Si el modo seleccionado es 'rectangle', permite al usuario marcar las esquinas de un rectángulo con medidas conocidas
    # Muestra instrucciones para el modo de rectangle, indicando cómo marcar las esquinas y guardar las referencias.
    print('Modo rectangle: clic izquierdo para marcar las esquinas del rectángulo en orden: superior izquierda, superior derecha, inferior derecha, inferior izquierda.')
    print('Presiona u para deshacer la última esquina y r para repetir la selección completa.')
    print('Presiona s para guardar las referencias en el archivo de salida, o q/esc para cancelar sin guardar.')
    print(f'Archivo de salida: {output_path}')

    pending_click = [None] # Variable con el clic pendiente del usuario
    corner_clicks = [] # Lista con las coordenadas de las esquinas marcadas por el usuario, en el orden: superior izquierda, superior derecha, inferior derecha, inferior izquierda
    refs = [] # Lista con las referencias finales que se guardarán en el archivo de salida
    width = None # Variable con el ancho real del rectángulo
    height = None # Variable con el alto real del rectángulo
    measures = False # Variable que indica si se han introducido las medidas reales y se están mostrando las referencias en la vista previa
    request_measures = False # Variable que indica si se han marcado las 4 esquinas y se requieren las medidas

    # Establece la función de manejo de eventos de ratón para la ventana
    cv.setMouseCallback(window_name, on_mouse)

    # Bucle principal para mostrar la imagen y manejar la interacción del usuario
    while True:
        disp = image.copy() # Crea una copia de la imagen

        # Si se han marcado esquinas
        if corner_clicks:
            names = ['si', 'sd', 'id', 'ii'] # Nombres para las esquinas: superior izquierda (si), superior derecha (sd), inferior derecha (id), inferior izquierda (ii)
            preview_points = [(x, y, f'{os.path.splitext(os.path.basename(image_path))[0]}_{name}') for (x, y), name in zip(corner_clicks, names)] # Prepara los puntos de vista previa para dibujar en la imagen, con sus nombres basados en el nombre de la imagen y la esquina
            label_values = {} # Diccionario para las coordenadas del mundo que se mostrarán junto a los puntos de vista previa
            # Si se han introducido las medidas reales, asigna las coordenadas del mundo a cada esquina en el orden correcto, usando el nombre de la imagen como prefijo
            if width is not None and height is not None:
                stem = os.path.splitext(os.path.basename(image_path))[0]
                label_values = {
                    f'{stem}_si': (0.0, 0.0),
                    f'{stem}_sd': (width, 0.0),
                    f'{stem}_id': (width, height),
                    f'{stem}_ii': (0.0, height),
                }
            # Dibuja los puntos de vista previa en la imagen, mostrando sus nombres y las coordenadas del mundo si se han introducido las medidas
            draw_points(disp, preview_points, label_values)
            
            # Si se han preparado las referencias con las medidas, también dibuja las líneas de los pares para ancho y alto en la vista previa
            if measures and len(refs) == 4:
                pair_preview = rectangle_pairs(refs)
                draw_pairs(disp, [(x, y, name) for x, y, _, _, name in refs], pair_preview)

        # Muestra un mensaje de ayuda en la imagen, indicando qué esquina se deben marcar
        draw_help_info(disp, [
            'Selecciona las esquinas del rectangulo en orden:',
            'superior izquierda, superior derecha, inferior derecha, inferior izquierda.',
            'u Deshacer | r Repetir | s Guardar | q/esc Cancelar',
        ])
        # Muestra la imagen con las marcas y el mensaje de ayuda
        cv.imshow(window_name, disp)

        # Si se han marcado las 4 esquinas pero aún no se han introducido las medidas
        if request_measures:
            cv.waitKey(1) # Espera un momento para que la imagen se actualice antes de solicitar las medidas
            request_measures = False # Resetea la variable de solicitud de medidas
            # Solicita al usuario que ingrese el ancho real del rectángulo (borde superior) y el alto real del rectángulo (borde izquierdo)
            width = ask_float('Ancho real (borde superior, si->sd): ')
            height = ask_float('Alto real (borde izquierdo, si->ii): ')
            names = ['si', 'sd', 'id', 'ii']
            coords = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
            stem = os.path.splitext(os.path.basename(image_path))[0]
            refs = [(x_i, y_i, X, Y, f'{stem}_{corner}') for (x_i, y_i), (X, Y), corner in zip(corner_clicks, coords, names)]
            measures = True
            print('Medidas introducidas. Presiona s para guardar las referencias, o r para repetir.')
            continue

        # Controla la interacción del usuario con el teclado
        key = cv.waitKey(20) & 0xFF
        if key in (27, ord('q')): # Si 'q' o 'Esc', cancela la operación y cierra la ventana sin guardar
            cv.destroyAllWindows()
            print('Cancelado, no se ha guardado.')
            break

        if key == ord('r'): # Si 'r', reinicia la selección de esquinas y las referencias
            corner_clicks.clear()
            refs.clear()
            width = None
            height = None
            measures = False
            pending_click[0] = None
            print('Reiniciado. Haz clic en las cuatro esquinas de nuevo.')
            continue

        if key == ord('u') and corner_clicks: # Si 'u' y hay esquinas marcadas, deshace la última esquina marcada y reinicia las referencias y medidas
            removed = corner_clicks.pop()
            refs.clear()
            width = None
            height = None
            measures = False
            pending_click[0] = None
            print(f'Esquina eliminada: ({removed[0]:.0f}, {removed[1]:.0f})')
            continue

        if key == ord('s') and len(refs) == 4 and measures: # Si 's' y se han preparado las referencias con las medidas, guarda las referencias en el archivo de salida y cierra la ventana
            write_rectangle_output(output_path, image_path, refs, units)
            cv.destroyAllWindows()
            print(f'Referencias guardadas en {output_path}')
            break

        # Si hay un clic pendiente del usuario
        if pending_click[0] is None:
            continue

        # Obtiene las coordenadas del clic pendiente y lo marca como procesado
        x, y = pending_click[0]
        pending_click[0] = None

        # Si ya se han marcado las 4 esquinas pero aún no se han introducido las medidas, no permite agregar más puntos
        if len(corner_clicks) >= 4 and not measures:
            print('Ya se han marcado las 4 esquinas. Presiona i para introducir medidas, o r para repetir.')
            continue
        elif len(corner_clicks) >= 4 and measures:
            print('Ya se han marcado las 4 esquinas y se han introducido las medidas. Presiona s para guardar, o r para repetir.')
            continue

        # Agrega el clic actual a la lista de esquinas marcadas, mostrando un mensaje con el número de esquina y sus coordenadas
        corner_clicks.append((x, y))
        print(f'Esquina {len(corner_clicks)}/4 añadida: ({x:.0f}, {y:.0f})')

        # Si se han marcado las 4 esquinas,
        if len(corner_clicks) == 4:
            request_measures = True