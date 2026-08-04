import numpy as np


# Clase para mantener la identidad de los vehículos a lo largo de los frames
class CentroidTracker:
    # Inicializa el tracker con parametros de asociacion y conteo.
    def __init__(self, max_dist=60, max_miss=12, min_hits=3, cooldown=12):
        self.max_dist = float(max_dist) # distancia maxima para asociar detecciones a tracks existentes
        self.max_miss = int(max_miss) # frames maximos sin verse antes de eliminar un track
        self.min_hits = int(min_hits) # apariciones minimas antes de considerar un track como valido para conteo
        self.cooldown = int(cooldown) # frames minimos entre dos conteos del mismo track para evitar conteos multiples por un mismo vehiculo
        self.next_id = 0 # ID incremental para nuevos tracks
        self.tracks = {} # diccionario de tracks activos y su estado

    # Crea un track nuevo con estado minimo para seguimiento y conteo.
    def _new_track(self, pt, frame_idx):
        tid = self.next_id # asigna el siguiente ID disponible
        self.next_id += 1 # incrementa el ID para el siguiente track
        self.tracks[tid] = { # crea la entrada del track en el diccionario de tracks activos
            "pt": pt,               # posición actual del centro
            "prev": pt,             # posición anterior del centro, inicializada igual a la actual
            "vel": (0.0, 0.0),      # velocidad estimada, inicializada a cero
            "miss": 0,              # contador de frames sin verse, inicializado a cero
            "hits": 1,              # contador de apariciones, inicializado a 1, detectado en este frame
            "born": frame_idx,      # frame de nacimiento del track, para análisis de duración
            "last_seen": frame_idx, # frame del último avistamiento, para análisis de actividad
            "last_count": -10**9,   # frame del último conteo, para evitar conteos múltiples
            "bbox": None,           # bounding box asociada a la detección, inicialmente vacía
        }

    # Actualiza el estado de los tracks con las detecciones del frame actual.
    def update(self, detections, frame_idx):
        tids = list(self.tracks.keys()) # IDs de tracks activos antes de la actualización
        used_tracks = set() # IDs de tracks que han sido asociados a una detección en este frame
        used_dets = set() # IDs de las nuevas detecciones que han sido asociadas a un track en este frame

        # Si hay tracks exisitentes y detecciones nuevas
        if tids and detections:
            pred = [] # lista de posiciones predichas para los tracks activos
            for t in tids: # para cada track activo, calcula la posición predicha para este frame
                tr = self.tracks[t] # recupae el estado del track actual
                px, py = tr["pt"] # lee la posición actual del track
                vx, vy = tr["vel"] # lee la velocidad estimada del track
                pred.append((px + vx, py + vy)) # añade la posición predicha a la lista de predicciones, sumando la velocidad a la posición actual
            tpts = np.array(pred, dtype=np.float32) # convierte la lista de posiciones predichas a un array de numpy para cálculos vectorizados
            dpts = np.array([d["pt"] for d in detections], dtype=np.float32) # extrae las posiciones de las detecciones nuevas y las convierte a un array de numpy
            diff = tpts[:, None, :] - dpts[None, :, :] # calcula la diferencia vectorial entre cada posición predicha y cada detección
            dist = np.sqrt((diff * diff).sum(axis=2)) # calcula la matriz de distancias euclidianas

            pairs = np.dstack(np.unravel_index(np.argsort(dist.ravel()), dist.shape))[0] # obtiene los índices de los pares track-detección ordenados por distancia creciente
            for it, idet in pairs: # recorre los pares ordenados del más cercano al más lejano
                if it in used_tracks or idet in used_dets: # si el track o la detección ya han sido asociados, los ignora
                    continue

                miss_i = self.tracks[tids[it]]["miss"] # número de frames que el track lleva sin verse
                # Acepta algo más de salto cuando el track lleva frames sin verse.
                max_d = self.max_dist * (1.0 + 0.35 * miss_i) # aumenta la distancia máxima permitida para asociar un track a una detección si el track lleva varios frames sin verse
                if dist[it, idet] > max_d: # si la distancia entre la posición predicha y la detección es mayor que la distancia máxima permitida, no los asocia
                    continue

                tid = tids[it] # obtiene el ID del track asociado a este par
                tr = self.tracks[tid] # recupera el estado del track asociado
                tr["prev"] = tr["pt"] # actualiza la posición anterior del track con la posición actual antes de actualizarla
                tr["pt"] = detections[idet]["pt"] # actualiza la posición actual del track con la posición de la detección asociada
                tr["vel"] = (tr["pt"][0] - tr["prev"][0], tr["pt"][1] - tr["prev"][1]) # actualiza la velocidad estimada del track como el desplazamiento entre frames
                tr["bbox"] = detections[idet]["bbox"] # actualiza la bounding box del track con la de la detección asociada
                tr["miss"] = 0 # resetea el contador de frames sin verse
                tr["hits"] += 1 # incrementa el contador de apariciones
                tr["last_seen"] = frame_idx # actualiza el frame del último avistamiento
                used_tracks.add(it) # marca este track como asociado a una detección en este frame
                used_dets.add(idet) # marca esta detección como asociada a un track en este frame

        # recorre los tracks activos antes de la actualización para actualizar el estado de los no asociados
        for i, tid in enumerate(tids):
            if i not in used_tracks:
                self.tracks[tid]["miss"] += 1 # incrementa el contador de frames sin verse
                vx, vy = self.tracks[tid]["vel"] # lee la velocidad estimada del track
                self.tracks[tid]["vel"] = (0.85 * vx, 0.85 * vy) # decae la velocidad para no predecir saltos grandes si el track se pierde

        # recorre las detecciones para crear tracks nuevos para las no asociadas
        for j, det in enumerate(detections):
            if j not in used_dets:
                self._new_track(det["pt"], frame_idx) # crea un nuevo track
                self.tracks[self.next_id - 1]["bbox"] = det["bbox"] # asigna la bounding box al nuevo track

        stale = [tid for tid, tr in self.tracks.items() if tr["miss"] > self.max_miss] # identifica los tracks que llevan más frames sin verse que el máximo permitido
        for tid in stale:
            del self.tracks[tid] # elimina tracks que llevan demasiados frames sin verse
