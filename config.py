"""Todos los parámetros ajustables del proyecto en un solo lugar.

Cambia valores aquí para experimentar: población, mutación, sensores, física...
"""
from pathlib import Path

# --- Rutas ---
ROOT = Path(__file__).resolve().parent
TRACKS_DIR = ROOT / "tracks"
SAVES_DIR = ROOT / "saves"
CHAMPIONS_DIR = SAVES_DIR / "champions"
HISTORY_FILE = SAVES_DIR / "history.csv"
PLOT_FILE = SAVES_DIR / "fitness.png"
N_CHAMPIONS = 5             # cuántos mejores modelos se guardan
AUTOSAVE_GENS = 20          # en la web, los campeones se guardan solos cada N generaciones
CHAMPION_TRACKS = 6         # en cuántas pistas (como máximo) se prueba a la población para elegirlos

# --- Servidor web ---
HOST = "127.0.0.1"          # solo accesible desde tu computadora
PORT = 8000

# --- Ventana ---
TRACK_AREA_WIDTH = 1100     # zona donde se dibuja la pista
PANEL_WIDTH = 300           # panel derecho con estadísticas y la red
WIDTH = TRACK_AREA_WIDTH + PANEL_WIDTH
HEIGHT = 800
FPS = 60                    # 1 paso de simulación = 1/60 s de "tiempo de carrera"

# --- Pista ---
PX_PER_M = 4                # escala real: 4 px = 1 metro (coche de 5 m, pista de 15 m)
TRACK_WIDTH = 60            # ancho por defecto (cada pista puede definir el suyo)
CHECKPOINT_SPACING = 30     # píxeles entre checkpoints (se reparten a lo largo de la pista)

# --- Coche (unidades: píxeles y frames) ---
CAR_LENGTH = 20
CAR_WIDTH = 10
MAX_SPEED = 7.0             # px por frame
ACCELERATION = 0.15
BRAKE = 0.30
DRAG = 0.01                 # rozamiento: se pierde 1% de velocidad por frame
TURN_RATE_DEG = 5.0         # grados por frame con el volante a tope

# --- Sensores ---
SENSOR_ANGLES_DEG = [-90, -60, -30, 0, 30, 60, 90]   # relativos al frente del coche
SENSOR_LENGTH = 200         # alcance máximo de cada rayo

# --- Red neuronal ---
# entradas = un valor por sensor + la velocidad actual
# salidas = [volante (-1 izq, +1 der), acelerador (-1 freno, +1 gas)]
LAYERS = [len(SENSOR_ANGLES_DEG) + 1, 12, 8, 2]

# --- Algoritmo genético ---
POPULATION = 100
ELITE = 4                   # los mejores pasan intactos a la siguiente generación
TOURNAMENT_SIZE = 5
CROSSOVER_RATE = 0.5        # probabilidad de mezclar dos padres (si no, se clona uno)
MUTATION_RATE = 0.10        # probabilidad de mutar cada peso
MUTATION_STRENGTH = 0.30    # desviación estándar del ruido de mutación
SEED = None                 # pon un número para resultados reproducibles

# --- Reglas de cada generación ---
CHECKPOINT_TIMEOUT = 90     # frames sin alcanzar checkpoint nuevo -> el coche queda fuera
MAX_FRAMES = 60 * 45        # duración mínima del tope de una generación (45 s)
MIN_AVG_SPEED = 2.5         # px/frame: el tope crece con el largo de la pista (Spa ~3 min)
