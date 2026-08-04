from collections import defaultdict
from datetime import datetime


# Clase para acumular conteos de vehículos por ventanas temporales y generar series temporales para análisis.
class FlowBins:
    # Inicializa el acumulador de conteos
    def __init__(self, bin_sec):
        self.bin_sec = int(bin_sec) # tamaño de la ventana temporal en segundos para acumular los conteos
        self.bins = defaultdict(lambda: [0, 0]) # diccionario que mapea cada ventana temporal a una lista de conteos, inicializados a cero

    # Registra un cruce de vehículo
    def add(self, epoch_s, direction_idx):
        k = int(epoch_s // self.bin_sec) # calcula la clave de la ventana temporal a la que corresponde el timestamp del evento
        self.bins[k][direction_idx] += 1 # incrementa el conteo para la dirección correspondiente en esa ventana temporal

    # Transforma el diccionario de conteos en listas temporales ordenadas para las gráficas
    def series(self):
        # si no hay eventos registrados, devuelve listas vacías
        if not self.bins:
            return [], [], []

        ks = sorted(self.bins.keys()) # ordena las claves de las ventanas temporales
        ts = [datetime.fromtimestamp(k * self.bin_sec) for k in ks] # convierte las claves de las ventanas temporales a objetos datetime para las gráficas
        a = [self.bins[k][0] for k in ks] # extrae la serie temporal de conteos para el sentido A
        b = [self.bins[k][1] for k in ks] # extrae la serie temporal de conteos para el sentido B
        return ts, a, b
