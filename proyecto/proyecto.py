"""
===============================================================================
  TANDA DE PENALES - El portero predice tus tiros con Regresión Lineal
  Álgebra Lineal - Proyecto de Unidad
-------------------------------------------------------------------------------
  El jugador apunta con el MOUSE, carga la potencia manteniendo la tecla W y
  patea con CLIC. El portero se ENTRENA con un millón de penales usando
  REGRESIÓN LINEAL por mínimos cuadrados, B = (XᵀX)⁻¹·Xᵀy:
      x = posición lateral del balón cuando ha recorrido 2 m
      y = punto donde cruza la línea de gol
  Durante el juego lee x, predice ŷ = b + m·x y se lanza ahí.

  Coordenadas internas de la cancha para la física del balón (en METROS):
    distancia a la línea de gol  (punto penal = 11 m, arco = 0 m)
    posición a lo ancho del arco (poste izquierdo = 0 m, derecho = 7.32 m)

  Requisitos:   pip install pygame-ce numpy
  Ejecutar:     python3 penales.py
===============================================================================
"""

import csv
import math
import os
import random
import sys
from datetime import datetime

import numpy as np
import pygame

# =============================================================================
#  MEDIDAS OFICIALES DE LA CANCHA (metros)
# =============================================================================
ANCHO_ARCO = 7.32
ALTO_ARCO = 2.44
DIST_PENAL = 11.0
RADIO_BALON = 0.11
CENTRO = ANCHO_ARCO / 2

# =============================================================================
#  PANTALLA Y CÁMARA (vista de transmisión, detrás del pateador)
# =============================================================================
ANCHO, ALTO = 1000, 700
FPS = 60
CAM_X = 15.0          # la cámara está 4 m detrás del punto penal
CAM_H = 1.6           # altura de la cámara (m)
FOCAL = 1000          # distancia focal (px)
HORIZONTE = 210       # línea del horizonte en la pantalla (px)
TRIBUNA = (18, HORIZONTE - 36)   # franja vertical de la tribuna (px)

VEL_MIN, VEL_MAX = 15.0, 30.0   # velocidad del tiro: 54 a 108 km/h

ARCHIVO_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "registro_tiros.csv")

# Características del portero (sus límites físicos):
#   ruido    -> error de su vista al leer la posición del balón (m)
#   reaccion -> tiempo entre que decide y empieza a moverse (s)
#   vel      -> velocidad lateral máxima al lanzarse (m/s)
#   alcance  -> distancia que cubre estirándose desde su centro (m)
NIVELES = {"Portero": dict(ruido=0.04, reaccion=0.12, vel=8.0, alcance=0.80)}
ORDEN_NIVELES = ["Portero"]
NIVEL_PRUEBA = "Portero"

# Datos de entrenamiento del portero
N_DATOS = 1_000_000            # penales simulados con los que aprende
X_LECTURA = 9.0                # el portero "lee" el balón a 9 m del arco (2 m tras el disparo)
KMH_PRUEBA = 90.0              # velocidad usada en la prueba manual
ARCHIVO_MUESTRA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muestra_datos_penales.csv")

TIEMPO_CARGA = 1.1        # segundos manteniendo W para llegar al 100 %
ZONA_IDEAL = (0.55, 0.80)  # franja verde de la barra: potencia con precisión
CURVA = 60.0              # intensidad del efecto (m/s³)
PROB_GOL_RIVAL = 0.72     # probabilidad de que el rival convierta su penal


# Selecciones: solo nombre y colores de camiseta (sin escudos ni logos)
#   c1, c2 = colores de la camiseta    gk, gk2 = uniforme del portero
def _eq(nombre, codigo, c1, c2, gk, gk2):
    return dict(nombre=nombre, codigo=codigo, c1=c1, c2=c2, gk=gk, gk2=gk2)


_NEGRO, _BL = (25, 25, 30), (245, 245, 245)
EQUIPOS = [
    _eq("Ecuador", "ECU", (250, 205, 0), (25, 60, 160), (60, 210, 90), _NEGRO),
    _eq("Argentina", "ARG", (120, 185, 235), _BL, (130, 60, 190), _NEGRO),
    _eq("Brasil", "BRA", (250, 215, 0), (0, 150, 70), (40, 40, 45), (250, 215, 0)),
    _eq("Uruguay", "URU", (100, 170, 230), _NEGRO, (250, 130, 0), _NEGRO),
    _eq("Colombia", "COL", (250, 210, 0), (20, 50, 140), (200, 30, 90), _NEGRO),
    _eq("Perú", "PER", _BL, (210, 20, 40), (40, 40, 45), _BL),
    _eq("Chile", "CHI", (210, 20, 40), (25, 50, 140), (60, 210, 90), _NEGRO),
    _eq("Paraguay", "PAR", (210, 30, 40), _BL, (250, 200, 0), _NEGRO),
    _eq("Bolivia", "BOL", (0, 140, 70), _BL, (250, 130, 0), _NEGRO),
    _eq("Venezuela", "VEN", (130, 20, 40), _BL, (60, 210, 90), _NEGRO),
    _eq("México", "MEX", (0, 110, 70), _BL, (240, 90, 160), _NEGRO),
    _eq("Estados Unidos", "USA", _BL, (20, 40, 110), (250, 130, 0), _NEGRO),
    _eq("España", "ESP", (200, 20, 30), (250, 200, 0), (60, 210, 90), _NEGRO),
    _eq("Francia", "FRA", (20, 40, 110), _BL, (250, 200, 0), _NEGRO),
    _eq("Alemania", "ALE", _BL, _NEGRO, (60, 210, 90), _NEGRO),
    _eq("Portugal", "POR", (150, 20, 40), (0, 110, 60), (250, 200, 0), _NEGRO),
    _eq("Inglaterra", "ING", _BL, (20, 40, 110), (60, 210, 90), _NEGRO),
    _eq("Italia", "ITA", (20, 80, 180), _BL, (250, 130, 0), _NEGRO),
    _eq("Países Bajos", "NED", (250, 120, 0), _BL, (40, 40, 45), (250, 120, 0)),
    _eq("Japón", "JPN", (20, 40, 120), _BL, (250, 200, 0), _NEGRO),
    _eq("Marruecos", "MAR", (190, 20, 30), (0, 110, 60), (60, 210, 90), _NEGRO),
]

# Colores
BLANCO = (245, 245, 245)
NEGRO = (12, 12, 18)
AMARILLO = (255, 214, 0)
ROJO = (230, 60, 60)
CIAN = (0, 200, 230)
NARANJA = (255, 140, 0)
GRIS = (170, 170, 170)
PANEL = (10, 18, 30)
CESPED_1 = (48, 140, 60)
CESPED_2 = (58, 156, 70)


# =============================================================================
#  NÚCLEO MATEMÁTICO: REGRESIÓN LINEAL POR MÍNIMOS CUADRADOS
# =============================================================================
def regresion_lineal(xs, ys):
    """
    Regresión lineal por mínimos cuadrados.  Recta:  y = b + m·x

        X = | 1  x1 |        y = | y1 |
            | 1  x2 |            | y2 |
            | ...   |            | .. |
            | 1  xn |            | yn |

        B = [b, m]ᵀ = (XᵀX)⁻¹ · Xᵀy
    """
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    if len(x) < 2:
        return None

    # 1) Matriz X: columna de unos (para b) y columna con los valores de x (para m)
    X = np.column_stack((np.ones_like(x), x))

    # 2) Producto XᵀX (matriz 2x2) y vector Xᵀy (2x1)
    XtX = X.T @ X
    Xty = X.T @ y

    # 3) Determinante: si es 0, la matriz no tiene inversa
    det = float(np.linalg.det(XtX))
    if abs(det) < 1e-9:
        return None

    # 4) Inversa (XᵀX)⁻¹ y coeficientes B = (XᵀX)⁻¹ · Xᵀy
    inversa = np.linalg.inv(XtX)
    b, m = inversa @ Xty

    # 5) Coeficiente de determinación R² (qué tan bien se ajusta la recta)
    y_gorro = X @ np.array([b, m])
    ss_res = float(np.sum((y - y_gorro) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    return {"A": X, "AtA": XtX, "Aty": Xty, "inv": inversa, "det": det,
            "b": float(b), "m": float(m), "r2": r2, "x": x, "y": y}


def predecir(modelo, x):
    """Predicción: evalúa la recta  ŷ = b + m·x."""
    return modelo["m"] * x + modelo["b"]


# =============================================================================
#  UTILIDADES
# =============================================================================
def limitar(v, a, b):
    return max(a, min(b, v))


def fmt(v, dec=4):
    s = f"{v:.{dec}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def proyectar(x, y, z=0.0):
    """Punto 3D de la cancha (m) -> píxel en pantalla (perspectiva)."""
    d = max(CAM_X - x, 0.5)
    return (ANCHO / 2 + FOCAL * (y - CENTRO) / d, HORIZONTE + FOCAL * (CAM_H - z) / d)


def escala(x):
    """Píxeles por metro a una distancia x de la línea de gol."""
    return FOCAL / max(CAM_X - x, 0.5)


SY_APUNTE = proyectar(0, CENTRO, 1.0)[1]   # altura inicial de la mira


# =============================================================================
#  DEL APUNTADO (mouse) Y LA POTENCIA (tecla W) AL TIRO
# =============================================================================
def apuntado_a_arco(sx, sy):
    """Convierte la mira de la pantalla (px) a un punto del plano del arco (m)."""
    y = CENTRO + (sx - ANCHO / 2) * CAM_X / FOCAL
    z = CAM_H - (sy - HORIZONTE) * CAM_X / FOCAL
    return y, max(RADIO_BALON, z)


def imprecision(potencia):
    """
    Error del tiro según la potencia (funciona con números o vectores NumPy).
    Dentro de la zona ideal (55 % - 80 %) casi no hay error; pasado el 80 %
    el error crece rápido y al 100 % el tiro es casi una lotería.
    Devuelve (desvío lateral, cuánto sube, desvío vertical) en metros.
    """
    exceso = np.clip((potencia - ZONA_IDEAL[1]) / (1 - ZONA_IDEAL[1]), 0, 1)
    return 0.06 + 0.9 * exceso ** 1.5, 1.4 * exceso, 0.05 + 0.5 * exceso


def tiro_apuntado(y_obj, z_obj, potencia, efecto):
    """
    y_obj, z_obj : punto del arco al que apunta el jugador (m)
    potencia     : 0..1 (tiempo que mantuvo la tecla W)
    efecto       : -1 (curva a la izquierda), 0 (sin efecto), 1 (a la derecha)
    """
    rapidez = VEL_MIN + (VEL_MAX - VEL_MIN) * potencia

    # Fuera de la ZONA IDEAL de la barra se pierde precisión: el balón se
    # desvía hacia los lados y tiende a irse por arriba (como en la realidad)
    sy, sube, sz = imprecision(potencia)
    y_obj += random.gauss(0, sy)
    z_obj += random.gauss(0, sz) + sube
    z_obj = max(RADIO_BALON, z_obj)

    # Efecto: el balón se curva cada vez más (como el efecto Magnus real).
    # La velocidad inicial se corrige para que TERMINE donde se apuntó, pero
    # al principio parece ir hacia otro lado: eso engaña a la regresión
    # lineal del portero, que asume que el balón viaja en línea recta.
    ay = efecto * CURVA
    T = DIST_PENAL / rapidez
    vy = (y_obj - CENTRO - ay * T ** 3 / 6) / T
    vx = -math.sqrt(max(rapidez ** 2 - vy ** 2, 25.0))
    return dict(vx=vx, vy=vy, ay=ay, z_obj=z_obj, potencia=potencia, rapidez=rapidez)



# =============================================================================
#  OBJETOS DEL JUEGO
# =============================================================================
class Balon:
    def __init__(self):
        self.reiniciar()

    def reiniciar(self, x=DIST_PENAL, y=CENTRO):
        self.x0 = x
        self.x, self.y, self.z = x, y, RADIO_BALON
        self.vx = self.vy = self.ay = 0.0
        self.z_obj = RADIO_BALON
        self.arco = 0.0
        self.cruce = None          # (y, z) donde cruzó la línea de gol
        self.detenido = False
        self.giro = 0.0
        self.t = 0.0
        self.rebote = False
        self.vz = 0.0

    def lanzar(self, vx, vy, ay, z_obj, potencia=0.5):
        self.vx, self.vy, self.ay = vx, vy, ay
        self.z_obj = z_obj
        self.arco = 0.1 + 0.3 * (1 - potencia)

    def actualizar(self, dt):
        if self.detenido:
            return
        x0, y0, z0 = self.x, self.y, self.z
        self.t += dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += self.ay * self.t * dt      # efecto: la curva crece con el tiempo
        self.giro += dt * 15
        if self.rebote:
            self.vz -= 9.8 * dt
            self.z = max(RADIO_BALON, self.z + self.vz * dt)
            self.vx *= 0.985
            self.vy *= 0.985
        else:
            p = limitar(1 - self.x / self.x0, 0, 1)
            self.z = RADIO_BALON + (self.z_obj - RADIO_BALON) * p + self.arco * math.sin(math.pi * p)
        if self.cruce is None and self.x <= 0 < x0:
            f = x0 / (x0 - self.x)
            self.cruce = (y0 + (self.y - y0) * f, z0 + (self.z - z0) * f)
        if self.x < -1.7:           # tocó el fondo de la red
            self.detenido = True
            self.z = RADIO_BALON


class Arquero:
    """
    El portero usa una recta APRENDIDA de un millón de penales:
        x = posición lateral del balón cuando ha recorrido 2 m (a 9 m del arco)
        y = punto donde el balón cruza la línea de gol
    Al ver el balón en x, predice ŷ = m·x + b y se lanza ahí.
    """

    def __init__(self, nivel, modelo):
        self.nivel = nivel
        self.cfg = NIVELES[nivel]
        self.modelo = modelo
        self.reiniciar()

    def reiniciar(self):
        self.y = CENTRO
        self.objetivo = CENTRO
        self.x_vista = None         # posición del balón que leyó a los 2 m
        self.prediccion = None
        self.t_decision = None
        self.moviendo = False
        self.altura = 0.95          # altura a la que se lanza (solo visual)
        self.reaccion = self.cfg["reaccion"]

    def observar(self, t, bx, by):
        """Cuando el balón pasa por x = 9 m, el portero lo lee y predice."""
        if self.prediccion is not None or bx > X_LECTURA:
            return
        self.x_vista = round(by + random.gauss(0, self.cfg["ruido"]), 2)
        # Ante un balón muy rápido el portero está más alerta y reacciona antes
        self.reaccion = reaccion_ante(self.cfg, (DIST_PENAL - X_LECTURA) / max(t, 1e-3))
        self.decidir(predecir(self.modelo, self.x_vista), t)

    def decidir(self, prediccion, t):
        self.prediccion = prediccion
        self.objetivo = limitar(prediccion, -0.4, ANCHO_ARCO + 0.4)
        self.t_decision = t

    def actualizar(self, t, dt):
        if self.t_decision is None or t < self.t_decision + self.reaccion:
            return
        self.moviendo = True
        dif = self.objetivo - self.y
        paso = self.cfg["vel"] * dt
        self.y += limitar(dif, -paso, paso)

    def postura(self):
        """Devuelve (ángulo de lanzamiento en radianes, apertura de brazos 0..1)."""
        if not self.moviendo:
            return 0.0, 0.0
        desp = self.objetivo - CENTRO
        prog = limitar(abs(self.y - CENTRO) / 1.4, 0, 1)
        if abs(desp) < 0.4:
            return 0.0, 1.0
        return math.copysign(prog * math.radians(78), desp), 1.0


def reaccion_ante(cfg, v):
    """Tiempo de reacción: normal hasta 90 km/h y hasta la mitad a 108 km/h."""
    return cfg["reaccion"] * (1 - 0.5 * limitar((v - 25.0) / 5.0, 0, 1))


def resultado_tiro(cruce, arquero_y, alcance):
    if cruce is None:
        return "AFUERA"
    cy, cz = cruce
    if abs(cz - ALTO_ARCO) < RADIO_BALON and -RADIO_BALON < cy < ANCHO_ARCO + RADIO_BALON:
        return "POSTE"
    if abs(cy) < RADIO_BALON or abs(cy - ANCHO_ARCO) < RADIO_BALON:
        return "POSTE"
    if cy < 0 or cy > ANCHO_ARCO or cz > ALTO_ARCO:
        return "AFUERA"
    if abs(cy - arquero_y) <= alcance:
        return "ATAJADA"
    return "GOL"


# =============================================================================
#  DATOS A GRAN ESCALA: UN MILLÓN DE PENALES
# =============================================================================
def generar_penales(n, semilla=2026):
    """
    Simula n penales con NumPy (vectorizado, tarda menos de un segundo).
    Cada penal tiene dirección, potencia, efecto e imprecisión distintos.
    Devuelve dos vectores: x (posición a los 2 m) e y (cruce en la línea de gol).
    """
    rng = np.random.default_rng(semilla)
    y_obj = rng.uniform(-0.6, ANCHO_ARCO + 0.6, n)
    pot = rng.uniform(0.35, 1.0, n)
    efecto = rng.choice([-1, 0, 1], n, p=[0.2, 0.6, 0.2])
    rapidez = VEL_MIN + (VEL_MAX - VEL_MIN) * pot
    sy, _, _ = imprecision(pot)
    y_obj = y_obj + rng.normal(0, 1, n) * sy
    ay = efecto * CURVA
    T = DIST_PENAL / rapidez
    vy = (y_obj - CENTRO - ay * T ** 3 / 6) / T
    vx = np.sqrt(np.maximum(rapidez ** 2 - vy ** 2, 25.0))
    t9 = (DIST_PENAL - X_LECTURA) / vx
    t0 = DIST_PENAL / vx
    x = CENTRO + vy * t9 + ay * t9 ** 3 / 6
    y = CENTRO + vy * t0 + ay * t0 ** 3 / 6
    return x, y


def guardar_muestra(x, y, n=1000):
    """Guarda las primeras n filas en un CSV legible (para el documento)."""
    if os.path.exists(ARCHIVO_MUESTRA):
        return
    try:
        with open(ARCHIVO_MUESTRA, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["x_posicion_a_2m", "y_cruce_linea_gol"])
            for i in range(min(n, len(x))):
                w.writerow([f"{x[i]:.2f}", f"{y[i]:.2f}"])
    except OSError:
        pass


class DatosPortero:
    """
    Datos de entrenamiento del portero: 1 000 000 de penales simulados.
        x = posición del balón tras el disparo (cuando ha recorrido 2 m)
        y = punto donde llega a la línea de gol
    El portero aprende UNA sola vez, al iniciar el programa, con todos ellos.
    """

    def __init__(self):
        self.x, self.y = generar_penales(N_DATOS)
        guardar_muestra(self.x, self.y)
        # Regresión lineal con TODOS los datos: X es de n x 2, pero XᵀX sigue siendo 2x2
        self.modelo = regresion_lineal(self.x, self.y)
        self.error_medio = float(np.mean(np.abs(self.y - predecir(self.modelo, self.x))))

    @property
    def n(self):
        return len(self.x)


def regla_prueba(modelo, x, y_real, kmh=KMH_PRUEBA, nivel=NIVEL_PRUEBA):
    """
    Regla del cálculo manual (la misma física del juego):
      1) El portero predice  ŷ = m·x + b
      2) Solo puede desplazarse 'movilidad' metros desde el centro
      3) Ataja si el balón cruza a menos de 'alcance' de donde quedó
    """
    cfg = NIVELES[nivel]
    v = kmh / 3.6
    movilidad = cfg["vel"] * max(0.0, X_LECTURA / v - reaccion_ante(cfg, v))
    pred = predecir(modelo, x)
    destino = CENTRO + limitar(limitar(pred, -0.4, ANCHO_ARCO + 0.4) - CENTRO, -movilidad, movilidad)
    res = resultado_tiro((y_real, 1.0), destino, cfg["alcance"])
    return pred, destino, res, movilidad


# =============================================================================
#  SONIDOS GENERADOS CON NUMPY
# =============================================================================
def crear_sonidos():
    s = {}
    try:
        pygame.mixer.init(44100, -16, 1, 512)
        frec, _, canales = pygame.mixer.get_init()

        def hacer(onda):
            arr = (np.clip(onda, -1, 1) * 32000).astype(np.int16)
            if canales > 1:
                arr = np.repeat(arr[:, None], canales, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(arr))

        def t(seg):
            return np.linspace(0, seg, int(frec * seg), False)

        def ruido(n, k):
            return np.convolve(np.random.uniform(-1, 1, n), np.ones(k) / k, mode="same")

        tt = t(0.45)
        s["silbato"] = hacer(0.45 * np.sin(2 * np.pi * 2300 * tt) *
                             (0.7 + 0.3 * np.sin(2 * np.pi * 30 * tt)) * np.minimum(1, (0.45 - tt) * 20))
        tt = t(0.09)
        s["patada"] = hacer(ruido(len(tt), 6) * np.exp(-tt * 45) * 2.5)
        tt = t(2.2)
        s["gol"] = hacer(ruido(len(tt), 14) * np.minimum(1, tt * 6) * np.exp(-tt * 0.9) * 2.2)
        tt = t(1.2)
        s["atajada"] = hacer(ruido(len(tt), 40) * np.minimum(1, tt * 4) * np.exp(-tt * 2.0) * 3.0)
        tt = t(0.3)
        s["poste"] = hacer(0.6 * np.sin(2 * np.pi * 880 * tt) * np.exp(-tt * 12))
        tt = t(4.0)
        amb = ruido(len(tt), 60) * 1.6
        amb *= np.minimum(1, np.minimum(tt, 4.0 - tt) * 4)
        s["ambiente"] = hacer(amb)
        s["ambiente"].set_volume(0.35)
    except Exception:
        s = {}
    return s


# =============================================================================
#  JUEGO
# =============================================================================
class Juego:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Tanda de Penales - Regresión Lineal")
        try:
            self.pantalla = pygame.display.set_mode((ANCHO, ALTO), pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.pantalla = pygame.display.set_mode((ANCHO, ALTO))
        self.reloj = pygame.time.Clock()
        fuente = "segoeui,arial,dejavusans,freesans"
        self.f_ch = pygame.font.SysFont(fuente, 16)
        self.f_md = pygame.font.SysFont(fuente, 20)
        self.f_gr = pygame.font.SysFont(fuente, 30, bold=True)
        self.f_xl = pygame.font.SysFont(fuente, 80, bold=True)
        self.f_mono = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", 16)
        self.sonidos = crear_sonidos()
        if "ambiente" in self.sonidos:
            self.sonidos["ambiente"].play(loops=-1)
        self.capa = pygame.Surface((ANCHO, ALTO), pygame.SRCALPHA)

        # Pantalla de carga mientras el portero aprende de un millón de penales
        self.pantalla.fill((14, 24, 38))
        self.texto("Entrenando al portero con 1.000.000 de penales...", self.f_gr, AMARILLO,
                   (ANCHO / 2, ALTO / 2), True)
        pygame.display.flip()
        self.datos = DatosPortero()
        self.cache_disp = None

        self.sprite_balon = self.crear_sprite_balon()
        self.vineta = self.crear_vineta()
        self.botones = []            # botones clicables de la pantalla actual
        self.raton = (0, 0)
        self.guia = True             # guía paso a paso del primer tiro
        self.mov_mouse = 0.0
        self.estela = []
        self.fade = 0.0
        self.estado_previo = None
        self.equipo_idx = 0          # Ecuador
        self.rival_idx = 1           # Argentina
        self.sel_columna = 0         # columna activa en la pantalla de equipos
        self.fondo = self.crear_fondo()

        self.estado = "MENU"
        self.nivel_idx = 0
        self.balon = Balon()
        self.arquero = Arquero(ORDEN_NIVELES[self.nivel_idx], self.datos.modelo)
        self.particulas = []
        self.flashes = 0.0
        self.aviso = 0.0
        self.tiempo = 0.0
        self.temblor = 0.0
        self.prueba = Prueba(self)
        self.ver = VerDatos(self)
        self.sim_prueba = None
        self.mira = (ANCHO / 2, SY_APUNTE)
        self.nueva_tanda()

    @property
    def equipo(self):
        return EQUIPOS[self.equipo_idx]

    @property
    def rival(self):
        return EQUIPOS[self.rival_idx]

    # ------------------------------------------------------------------ util
    def sonar(self, nombre):
        s = self.sonidos.get(nombre)
        if s:
            s.play()

    def texto(self, txt, fuente, color, pos, centro=False, sombra=True):
        img = fuente.render(txt, True, color)
        som = fuente.render(txt, True, NEGRO) if sombra else None
        # Si el texto no cabe en la pantalla (otras fuentes son más anchas), se achica
        if img.get_width() > ANCHO - 30:
            f = (ANCHO - 30) / img.get_width()
            tam = (int(img.get_width() * f), int(img.get_height() * f))
            img = pygame.transform.smoothscale(img, tam)
            if som:
                som = pygame.transform.smoothscale(som, tam)
        r = img.get_rect()
        if centro:
            r.center = pos
        else:
            r.topleft = pos
        if som:
            self.pantalla.blit(som, r.move(2, 2))
        self.pantalla.blit(img, r)
        return r

    def caja(self, rect, alfa=210, color=PANEL):
        sup = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(sup, (*color, alfa), sup.get_rect(), border_radius=10)
        self.pantalla.blit(sup, rect.topleft)

    def bandera(self, eq, rect):
        """Rectángulo con los colores de la camiseta (sin escudos ni logos)."""
        pygame.draw.rect(self.pantalla, eq["c1"], rect, border_radius=4)
        franja = rect.copy()
        franja.h = rect.h // 3
        franja.centery = rect.centery
        pygame.draw.rect(self.pantalla, eq["c2"], franja)
        pygame.draw.rect(self.pantalla, NEGRO, rect, 1, border_radius=4)

    # ------------------------------------------------------------------ estadio
    def crear_fondo(self):
        s = pygame.Surface((ANCHO, ALTO))
        rng = random.Random(7)
        # Cielo nocturno con resplandor de los reflectores
        for yy in range(HORIZONTE):
            k = yy / HORIZONTE
            s.fill((int(8 + 22 * k), int(12 + 28 * k), int(34 + 44 * k)), (0, yy, ANCHO, 1))
        tope, base = TRIBUNA
        # Techo del estadio
        pygame.draw.polygon(s, (24, 26, 34), [(0, 0), (ANCHO, 0), (ANCHO, tope + 4), (0, tope + 4)])
        for xx in range(0, ANCHO, 50):
            pygame.draw.line(s, (40, 44, 56), (xx, 0), (xx + 25, tope + 4), 2)
        # Tribuna (fase 0 de la animación del público)
        self.tribuna = [self.crear_tribuna(0), self.crear_tribuna(1)]
        s.blit(self.tribuna[0], (0, tope))
        # Vallas publicitarias con brillo
        anuncios = [self.equipo["nombre"].upper(), "ŷ = mx + b", "ÁLGEBRA LINEAL",
                    self.rival["nombre"].upper(), "MÍNIMOS CUADRADOS", "REGRESIÓN LINEAL"]
        fuente = pygame.font.SysFont("segoeui,arial,dejavusans", 17, bold=True)
        ancho_v = 210
        for i, xx in enumerate(range(-40, ANCHO, ancho_v)):
            c = [(20, 60, 160), (180, 30, 40), (20, 120, 70)][i % 3]
            pygame.draw.rect(s, c, (xx, base, ancho_v - 4, 34))
            pygame.draw.rect(s, tuple(min(255, v + 50) for v in c), (xx, base, ancho_v - 4, 6))
            img = fuente.render(anuncios[i % len(anuncios)], True, BLANCO)
            s.blit(img, img.get_rect(center=(xx + ancho_v / 2, base + 19)))
        # Césped con franjas en perspectiva
        s.fill(CESPED_1, (0, HORIZONTE, ANCHO, ALTO - HORIZONTE))
        x0, i = -9.0, 0
        while x0 < CAM_X - 0.6:
            x1 = min(x0 + 1.5, CAM_X - 0.6)
            lat = lambda x: (ANCHO / 2 + 400) * (CAM_X - x) / FOCAL
            pts = [proyectar(x0, CENTRO - lat(x0)), proyectar(x0, CENTRO + lat(x0)),
                   proyectar(x1, CENTRO + lat(x1)), proyectar(x1, CENTRO - lat(x1))]
            pygame.draw.polygon(s, CESPED_2 if i % 2 else CESPED_1, pts)
            x0, i = x1, i + 1
        # Textura del pasto (puntitos claros y oscuros)
        textura = pygame.Surface((ANCHO, ALTO - HORIZONTE), pygame.SRCALPHA)
        for _ in range(9000):
            yy = rng.randint(0, ALTO - HORIZONTE - 1)
            tam = 1 if yy < 120 else 2
            c = (255, 255, 255, rng.randint(6, 18)) if rng.random() < 0.5 else (0, 40, 0, rng.randint(10, 30))
            textura.fill(c, (rng.randint(0, ANCHO), yy, tam, tam))
        s.blit(textura, (0, HORIZONTE))
        # Luz: el césped más lejano se ve más oscuro
        luz = pygame.Surface((ANCHO, ALTO - HORIZONTE), pygame.SRCALPHA)
        for yy in range(0, ALTO - HORIZONTE, 2):
            a = int(70 * (1 - yy / (ALTO - HORIZONTE)) ** 2)
            luz.fill((0, 10, 20, a), (0, yy, ANCHO, 2))
        s.blit(luz, (0, HORIZONTE))
        # Líneas de cal
        self.linea_suelo(s, 0, -40, 0, 47)
        a = ANCHO_ARCO / 2 + 9.16
        self.linea_suelo(s, 5.5, CENTRO - a, 5.5, CENTRO + a)
        self.linea_suelo(s, 0, CENTRO - a, 5.5, CENTRO - a)
        self.linea_suelo(s, 0, CENTRO + a, 5.5, CENTRO + a)
        c = proyectar(DIST_PENAL, CENTRO)
        w = 0.2 * escala(DIST_PENAL)
        h = proyectar(DIST_PENAL - 0.1, CENTRO)[1] - proyectar(DIST_PENAL + 0.1, CENTRO)[1]
        pygame.draw.ellipse(s, BLANCO, (c[0] - w / 2, c[1] - abs(h) / 2, w, abs(h)))
        # Reflectores (destellos)
        for xr in (70, ANCHO - 70):
            for rad, al in ((60, 18), (34, 40), (14, 140)):
                g = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                pygame.draw.circle(g, (255, 250, 220, al), (rad, rad), rad)
                s.blit(g, (xr - rad, 6 - rad + 6))
            pygame.draw.rect(s, (230, 230, 210), (xr - 22, 2, 44, 10), border_radius=3)
        return s
    @staticmethod
    def linea_suelo(s, x0, y0, x1, y1, w=0.12):
        L = math.hypot(x1 - x0, y1 - y0)
        nx, ny = -(y1 - y0) / L * w / 2, (x1 - x0) / L * w / 2
        pts = [proyectar(x0 + nx, y0 + ny), proyectar(x1 + nx, y1 + ny),
               proyectar(x1 - nx, y1 - ny), proyectar(x0 - nx, y0 - ny)]
        pygame.draw.polygon(s, (235, 240, 235), pts)

    def dibujar_red(self, golpe=None, fuerza=0.0):
        c = self.capa
        c.fill((0, 0, 0, 0))
        fondo_x, alto_fondo = -1.9, 2.1
        col = (255, 255, 255, 120)

        def hundir(y, z):
            if not golpe or fuerza <= 0:
                return fondo_x
            gy, gz = golpe
            return fondo_x - fuerza * 0.7 * math.exp(-((y - gy) ** 2 + (z - gz) ** 2) / 0.6)

        for y in np.arange(0, ANCHO_ARCO + 0.01, 0.3):
            pygame.draw.lines(c, col, False, [proyectar(hundir(y, z), y, z)
                                              for z in np.linspace(0, alto_fondo, 8)], 1)
        for z in np.arange(0, alto_fondo + 0.01, 0.3):
            pygame.draw.lines(c, col, False, [proyectar(hundir(y, z), y, z)
                                              for y in np.linspace(0, ANCHO_ARCO, 14)], 1)
        for y in np.arange(0, ANCHO_ARCO + 0.01, 0.3):
            pygame.draw.line(c, col, proyectar(0, y, ALTO_ARCO), proyectar(fondo_x, y, alto_fondo), 1)
        for lado in (0, ANCHO_ARCO):
            for z in np.arange(0, alto_fondo + 0.01, 0.3):
                pygame.draw.line(c, col, proyectar(0, lado, min(z, ALTO_ARCO)),
                                 proyectar(fondo_x, lado, z), 1)
        self.pantalla.blit(c, (0, 0))

    def dibujar_postes(self):
        w = max(3, int(0.12 * escala(0)))
        a, b = proyectar(0, 0, 0), proyectar(0, 0, ALTO_ARCO)
        c, d = proyectar(0, ANCHO_ARCO, ALTO_ARCO), proyectar(0, ANCHO_ARCO, 0)
        for p, q in ((a, b), (b, c), (c, d)):
            pygame.draw.line(self.pantalla, (20, 60, 30), (p[0] + 3, p[1] + 3), (q[0] + 3, q[1] + 3), w)
            pygame.draw.line(self.pantalla, (205, 205, 210), p, q, w)
        # Brillo (efecto de tubo redondo)
        off = max(1, w // 4)
        pygame.draw.line(self.pantalla, BLANCO, (a[0] - off, a[1]), (b[0] - off, b[1] - off), max(1, w // 2))
        pygame.draw.line(self.pantalla, BLANCO, (b[0], b[1] - off), (c[0], c[1] - off), max(1, w // 2))
        pygame.draw.line(self.pantalla, BLANCO, (c[0] - off, c[1] - off), (d[0] - off, d[1]), max(1, w // 2))
    def dibujar_arquero(self, y, angulo, brazos):
        """Portero articulado con el uniforme de arquero del rival."""
        color, short = self.rival["gk"], self.rival["gk2"]
        oscuro = tuple(int(v * 0.6) for v in color)
        x_arq = 0.15
        esc = escala(x_arq)
        prog = min(1.0, abs(angulo) / math.radians(78))
        piv = 0.95 + (self.arquero.altura - 0.95) * prog
        largo_brazo = 0.9 * self.arquero.cfg["alcance"]

        def P(lx, lz):
            rx = lx * math.cos(angulo) + (lz - 0.95) * math.sin(angulo)
            rz = piv + (lz - 0.95) * math.cos(angulo) - lx * math.sin(angulo)
            return proyectar(x_arq, y + rx, rz)

        def grosor(m):
            return max(2, int(m * esc))

        sc = proyectar(x_arq, y + math.sin(angulo) * 0.7, 0)
        pygame.draw.ellipse(self.pantalla, (30, 90, 40), (sc[0] - 0.6 * esc, sc[1] - 5, 1.2 * esc, 10))
        for s in (-1, 1):
            pie = (s * (0.22 + 0.1 * brazos), 0.02)
            rod = (s * 0.17, 0.48)
            pygame.draw.line(self.pantalla, short, P(s * 0.11, 0.95), P(*rod), grosor(0.17))
            pygame.draw.line(self.pantalla, color, P(*rod), P(*pie), grosor(0.13))
            pygame.draw.circle(self.pantalla, NEGRO, P(*pie), grosor(0.07))
        torso = [P(-0.2, 0.92), P(0.2, 0.92), P(0.27, 1.5), P(-0.27, 1.5)]
        pygame.draw.polygon(self.pantalla, color, torso)
        pygame.draw.polygon(self.pantalla, oscuro, torso, 2)
        n = self.f_ch.render("1", True, short)
        self.pantalla.blit(n, n.get_rect(center=P(0, 1.22)))
        for s in (-1, 1):
            espera = (s * 0.55, 1.15)
            estirado = (s * 0.25, 0.95 + largo_brazo)
            mano = (espera[0] + (estirado[0] - espera[0]) * brazos,
                    espera[1] + (estirado[1] - espera[1]) * brazos)
            codo = ((s * 0.27 + mano[0]) / 2 + s * 0.08 * (1 - brazos), (1.45 + mano[1]) / 2)
            pygame.draw.line(self.pantalla, color, P(s * 0.25, 1.45), P(*codo), grosor(0.11))
            pygame.draw.line(self.pantalla, color, P(*codo), P(*mano), grosor(0.1))
            pygame.draw.circle(self.pantalla, BLANCO, P(*mano), grosor(0.09))
            pygame.draw.circle(self.pantalla, (120, 120, 120), P(*mano), grosor(0.09), 1)
        pygame.draw.circle(self.pantalla, (225, 180, 140), P(0, 1.68), grosor(0.13))
        pygame.draw.circle(self.pantalla, (40, 25, 15), P(0, 1.74), grosor(0.11))

    def dibujar_balon(self, x, y, z, giro=0.0):
        r = max(3, RADIO_BALON * escala(x))
        sx, sy = proyectar(x, y, 0)
        sombra = pygame.Surface((int(r * 2.6) + 2, int(r * 0.9) + 2), pygame.SRCALPHA)
        alfa = int(limitar(150 - z * 40, 40, 150))
        pygame.draw.ellipse(sombra, (0, 30, 0, alfa), sombra.get_rect())
        self.pantalla.blit(sombra, sombra.get_rect(center=(sx, sy)))
        px, py = proyectar(x, y, z)
        d = max(6, int(r * 2))
        img = pygame.transform.rotate(pygame.transform.smoothscale(self.sprite_balon, (d, d)),
                                      math.degrees(giro) % 360)
        self.pantalla.blit(img, img.get_rect(center=(px, py)))
    def dibujar_escena(self, bx, by, bz, giro, ky, angulo, brazos, golpe=None, fuerza=0.0):
        dx = random.uniform(-1, 1) * self.temblor * 8
        dy = random.uniform(-1, 1) * self.temblor * 8
        self.pantalla.blit(self.fondo, (dx, dy))
        # Público animado: salta más rápido cuando hay gol
        ritmo = 0.12 if self.flashes > 0 else 0.7
        if int(self.tiempo / ritmo) % 2:
            self.pantalla.blit(self.tribuna[1], (dx, TRIBUNA[0] + dy))
        self.dibujar_red(golpe, fuerza)
        if bx < 0.15:
            self.dibujar_estela()
            self.dibujar_balon(bx, by, bz, giro)
            self.dibujar_postes()
            self.dibujar_arquero(ky, angulo, brazos)
        else:
            self.dibujar_postes()
            self.dibujar_arquero(ky, angulo, brazos)
            self.dibujar_estela()
            self.dibujar_balon(bx, by, bz, giro)
        self.pantalla.blit(self.vineta, (0, 0))
    def crear_tribuna(self, fase):
        """Público con los colores de ambas selecciones. La fase 1 es la misma
        tribuna con parte del público saltando y con los brazos arriba."""
        tope, base = TRIBUNA
        s = pygame.Surface((ANCHO, base - tope))
        s.fill((36, 38, 48))
        rng = random.Random(11)
        neutros = [(240, 240, 240), (90, 90, 100), (60, 60, 70)]
        for fila, yy in enumerate(range(6, base - tope - 2, 8)):
            pygame.draw.line(s, (26, 28, 36), (0, yy + 4), (ANCHO, yy + 4), 1)
            for xx in range(fila % 2 * 4, ANCHO, 8):
                if rng.random() < 0.88:
                    eq = self.equipo if (xx < ANCHO / 2) ^ (rng.random() < 0.15) else self.rival
                    c = rng.choice([eq["c1"], eq["c1"], eq["c2"]] + neutros[:1]) \
                        if rng.random() < 0.85 else rng.choice(neutros)
                    piel = (225, 185, 150) if rng.random() < 0.7 else (120, 80, 55)
                    salta = fase == 1 and rng.random() < 0.45
                    dy = -2 if salta else 0
                    pygame.draw.rect(s, c, (xx, yy + dy, 6, 4))
                    pygame.draw.circle(s, piel, (xx + 3, yy - 1 + dy), 2)
                    if salta:                      # brazos arriba
                        pygame.draw.line(s, c, (xx, yy + dy), (xx - 1, yy - 4 + dy), 1)
                        pygame.draw.line(s, c, (xx + 5, yy + dy), (xx + 6, yy - 4 + dy), 1)
        return s

    def crear_sprite_balon(self):
        """Balón con sombreado esférico (se dibuja una vez y se escala)."""
        n = 96
        s = pygame.Surface((n, n), pygame.SRCALPHA)
        c = n / 2
        for r in range(int(c), 0, -1):
            k = r / c
            v = int(255 - 70 * k ** 3)
            pygame.draw.circle(s, (v, v, v + 0 if v < 255 else 255), (c - 6 * (1 - k), c - 6 * (1 - k)), r)
        for k in range(5):
            a = k * 2 * math.pi / 5
            px, py = c + 0.55 * c * math.cos(a), c + 0.55 * c * math.sin(a)
            pts = [(px + 0.2 * c * math.cos(a + j * 2 * math.pi / 5), py + 0.2 * c * math.sin(a + j * 2 * math.pi / 5))
                   for j in range(5)]
            pygame.draw.polygon(s, (25, 25, 30), pts)
        pts = [(c + 0.22 * c * math.cos(j * 2 * math.pi / 5 + 0.6), c + 0.22 * c * math.sin(j * 2 * math.pi / 5 + 0.6))
               for j in range(5)]
        pygame.draw.polygon(s, (25, 25, 30), pts)
        pygame.draw.circle(s, (70, 70, 75), (c, c), c - 1, 2)
        brillo = pygame.Surface((n, n), pygame.SRCALPHA)
        pygame.draw.circle(brillo, (255, 255, 255, 120), (c - 0.35 * c, c - 0.35 * c), 0.25 * c)
        s.blit(brillo, (0, 0))
        mascara = pygame.Surface((n, n), pygame.SRCALPHA)
        pygame.draw.circle(mascara, (255, 255, 255, 255), (c, c), c)
        s.blit(mascara, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        return s

    def crear_vineta(self):
        """Oscurece suavemente los bordes de la pantalla (efecto de transmisión)."""
        v = pygame.Surface((ANCHO, ALTO), pygame.SRCALPHA)
        for i in range(60):
            a = int(110 * (1 - i / 60) ** 2)
            pygame.draw.rect(v, (0, 0, 0, a), (i * 3, i * 2, ANCHO - i * 6, ALTO - i * 4), 3)
        return v

    def dibujar_estela(self):
        """Rastro del balón en vuelo (sensación de velocidad)."""
        if self.estado not in ("VUELO", "SIM_PRUEBA") or len(self.estela) < 2:
            return
        capa = self.capa
        capa.fill((0, 0, 0, 0))
        n = len(self.estela)
        for i, (px, py, r) in enumerate(self.estela[:-1]):
            a = int(90 * (i + 1) / n)
            pygame.draw.circle(capa, (255, 255, 255, a), (px, py), max(2, r * (0.4 + 0.6 * i / n)))
        self.pantalla.blit(capa, (0, 0))

    def boton(self, rect, texto, accion, fuente=None, principal=False):
        """Botón que se puede presionar con clic (se ilumina al pasar el mouse)."""
        fuente = fuente or self.f_md
        encima = rect.collidepoint(self.raton)
        base = (30, 150, 75) if principal else (38, 60, 95)
        if encima:
            base = tuple(min(255, c + 40) for c in base)
        pygame.draw.rect(self.pantalla, (0, 0, 0), rect.move(0, 4), border_radius=12)
        pygame.draw.rect(self.pantalla, base, rect, border_radius=12)
        pygame.draw.rect(self.pantalla, tuple(min(255, c + 60) for c in base),
                         (rect.x + 4, rect.y + 3, rect.w - 8, rect.h // 3), border_radius=10)
        pygame.draw.rect(self.pantalla, AMARILLO if encima else (210, 210, 220), rect, 2, border_radius=12)
        # Las flechas se dibujan como triángulos (no todas las fuentes traen esos símbolos)
        flechas = {"ARRIBA": (0, -1), "ABAJO": (0, 1), "IZQ": (-1, 0), "DER": (1, 0)}
        if texto in flechas:
            dx, dy = flechas[texto]
            cx, cy = rect.center
            t = min(rect.w, rect.h) * 0.25
            if dy:
                pts = [(cx, cy + dy * t), (cx - t, cy - dy * t), (cx + t, cy - dy * t)]
            else:
                pts = [(cx + dx * t, cy), (cx - dx * t, cy - t), (cx - dx * t, cy + t)]
            pygame.draw.polygon(self.pantalla, BLANCO, pts)
        else:
            self.texto(texto, fuente, BLANCO, rect.center, True)
        self.botones.append((rect, accion))

    def clic_boton(self, ev):
        """Si el clic cayó sobre un botón de la pantalla actual, ejecuta su acción."""
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, accion in reversed(self.botones):
                if rect.collidepoint(ev.pos):
                    self.sonar("patada")
                    accion()
                    return True
        return False

    def partido_rapido(self):
        self.fondo = self.crear_fondo()
        self.nueva_tanda()
        self.estado = "APUNTANDO"
        self.sonar("silbato")

    def ir(self, estado):
        """Devuelve una función que cambia de pantalla (para los botones)."""
        def f():
            self.estado = estado
        return f

    def cambiar_equipo(self, columna, paso):
        def f():
            if columna == 0:
                self.equipo_idx = (self.equipo_idx + paso) % len(EQUIPOS)
                if self.equipo_idx == self.rival_idx:
                    self.equipo_idx = (self.equipo_idx + (1 if paso >= 0 else -1)) % len(EQUIPOS)
            else:
                self.rival_idx = (self.rival_idx + paso) % len(EQUIPOS)
                if self.rival_idx == self.equipo_idx:
                    self.rival_idx = (self.rival_idx + (1 if paso >= 0 else -1)) % len(EQUIPOS)
            self.sel_columna = columna
        return f

    def dibujar_guia(self, bx, by, bh):
        """Guía paso a paso del primer tiro."""
        if self.mov_mouse < 60:
            paso, msg = 1, "Mueve el MOUSE para apuntar al arco"
        elif self.potencia == 0 and not self.cargando:
            paso, msg = 2, "Mantén presionada la tecla W para cargar la potencia"
        elif self.cargando:
            paso, msg = 3, "Suelta W cuando la barra esté en la zona VERDE"
        else:
            paso, msg = 4, "¡Haz CLIC para patear!"
        if self.aviso > 0:
            msg = "Primero carga la potencia manteniendo W"
        r = pygame.Rect(ANCHO / 2 - 330, ALTO - 122, 660, 70)
        brillo = int(40 * (1 + math.sin(self.tiempo * 5)))
        self.caja(r, 230, (20 + brillo // 2, 40 + brillo // 2, 70 + brillo))
        pygame.draw.rect(self.pantalla, AMARILLO, r, 2, border_radius=10)
        pygame.draw.circle(self.pantalla, AMARILLO, (r.x + 40, r.centery), 22)
        self.texto(str(paso), self.f_gr, NEGRO, (r.x + 40, r.centery), True, sombra=False)
        self.texto(msg, self.f_md, BLANCO, (r.x + 76, r.centery - 12), sombra=False)
        for k in range(1, 5):
            pygame.draw.circle(self.pantalla, AMARILLO if k <= paso else (90, 90, 100),
                               (r.right - 90 + k * 16, r.bottom - 12), 5)
        if paso in (2, 3):                        # flecha hacia la barra
            pygame.draw.line(self.pantalla, AMARILLO, (r.right, r.centery), (bx - 30, by + bh / 2), 3)
            pygame.draw.circle(self.pantalla, AMARILLO, (bx - 30, by + bh / 2), 6)

    # ------------------------------------------------------------------ tanda
    def nueva_tanda(self):
        self.tanda_tu = []           # "GOL" / "FALLO" de tu selección
        self.tanda_rival = []
        self.goles = 0
        self.tiro_num = 0
        self.preparar_tiro()

    def preparar_tiro(self):
        self.balon.reiniciar()
        self.arquero = Arquero(ORDEN_NIVELES[self.nivel_idx], self.datos.modelo)
        self.t_vuelo = 0.0
        self.resultado = None
        self.cuadros = []
        self.potencia = 0.0
        self.cargando = False
        self.efecto = 0
        self.rapidez = 0.0
        self.t_resultado = 0.0
        self.red = 0.0
        self.x9_real = None
        self.estela = []

    def fin_de_tanda(self):
        """Reglas reales: 5 tiros por lado y luego muerte súbita."""
        nt, nr = len(self.tanda_tu), len(self.tanda_rival)
        gt, gr = self.tanda_tu.count("GOL"), self.tanda_rival.count("GOL")
        if nt <= 5 and nr <= 5:
            if gt + (5 - nt) < gr or gr + (5 - nr) < gt:
                return True
        return nt == nr and nt >= 5 and gt != gr

    # ------------------------------------------------------------------ bucle
    def ejecutar(self):
        while True:
            dt = min(self.reloj.tick(FPS) / 1000.0, 0.05)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.salir()
                self.manejar_evento(ev)
            self.actualizar(dt)
            self.dibujar()
            pygame.display.flip()

    def salir(self):
        pygame.quit()
        sys.exit()

    def manejar_evento(self, ev):
        e = self.estado
        if ev.type == pygame.MOUSEMOTION:
            self.mira = ev.pos
            self.raton = ev.pos
            if e == "APUNTANDO":
                self.mov_mouse += abs(ev.rel[0]) + abs(ev.rel[1])
        if e == "PRUEBA":
            if self.prueba.manejar_evento(ev) == "SALIR":
                self.estado = "MENU"
            return
        if e == "DATOS":
            if self.ver.manejar_evento(ev) == "SALIR":
                self.estado = "MENU"
            return
        if e != "APUNTANDO" and self.clic_boton(ev):
            return

        if ev.type == pygame.KEYDOWN:
            k = ev.key
            if e == "EQUIPOS":
                self.evento_equipos(k)
                return
            if e == "SIM_PRUEBA":
                if k in (pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_RETURN):
                    self.estado = "PRUEBA"
                return
            if k == pygame.K_ESCAPE:
                if e == "MENU":
                    self.salir()
                self.estado = "MENU"
                return
            if e == "MENU":
                if k in (pygame.K_1, pygame.K_KP1, pygame.K_RETURN, pygame.K_SPACE):
                    self.partido_rapido()
                elif k in (pygame.K_2, pygame.K_KP2):
                    self.estado = "EQUIPOS"
                elif k in (pygame.K_3, pygame.K_KP3):
                    self.estado = "PRUEBA"
                elif k in (pygame.K_4, pygame.K_KP4):
                    self.estado = "DATOS"
            elif e == "APUNTANDO":
                if k == pygame.K_w:                 # empezar a cargar (siempre desde 0)
                    self.potencia = 0.0
                    self.cargando = True
                elif k in (pygame.K_s, pygame.K_BACKSPACE):   # reiniciar la barra
                    self.potencia = 0.0
                    self.cargando = False
                elif k == pygame.K_q:
                    self.efecto = 0 if self.efecto == -1 else -1
                elif k == pygame.K_e:
                    self.efecto = 0 if self.efecto == 1 else 1
            elif e == "RESULTADO":
                if k in (pygame.K_SPACE, pygame.K_RETURN):
                    self.turno_rival()
                elif k == pygame.K_r:
                    self.ver_repeticion()
            elif e == "REPETICION":
                if k in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_r):
                    self.estado = "RESULTADO"
            elif e == "RIVAL":
                if k in (pygame.K_SPACE, pygame.K_RETURN) and self.t_rival > 1.6:
                    self.despues_del_rival()
            elif e == "FIN":
                if k in (pygame.K_SPACE, pygame.K_RETURN):
                    self.partido_rapido()

        if ev.type == pygame.KEYUP and ev.key == pygame.K_w and self.cargando:
            self.cargando = False                   # la potencia queda fija

        if e == "APUNTANDO" and ev.type == pygame.MOUSEBUTTONDOWN:
            if ev.button == 1:
                self.patear()
            elif ev.button == 3:                    # clic derecho también reinicia
                self.potencia, self.cargando = 0.0, False

    def evento_equipos(self, k):
        if k == pygame.K_ESCAPE:
            self.estado = "MENU"
        elif k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_TAB):
            self.sel_columna = 1 - self.sel_columna
        elif k in (pygame.K_UP, pygame.K_DOWN):
            self.cambiar_equipo(self.sel_columna, -1 if k == pygame.K_UP else 1)()
        elif k in (pygame.K_RETURN, pygame.K_SPACE):
            self.partido_rapido()
    def ver_repeticion(self):
        self.estado = "REPETICION"
        self.t_rep = 0.0

    def patear(self):
        if self.potencia < 0.05:
            self.aviso = 1.5
            return
        y_obj, z_obj = apuntado_a_arco(*self.mira_actual())
        d = tiro_apuntado(y_obj, z_obj, self.potencia, self.efecto)
        self.cargando = False
        self.rapidez = d["rapidez"]
        self.balon.lanzar(d["vx"], d["vy"], d["ay"], d["z_obj"], d["potencia"])
        self.arquero.altura = limitar(d["z_obj"], 0.45, 1.5)
        self.t_vuelo = 0.0
        self.temblor = 0.4 + 0.6 * self.potencia
        self.estela = []
        self.guia = False                 # la guía solo aparece en el primer tiro
        self.estado = "VUELO"
        self.sonar("patada")
    def mira_actual(self):
        """La mira tiembla un poco al cargar y MUCHO pasada la zona ideal."""
        exceso = max(0.0, (self.potencia - ZONA_IDEAL[1]) / (1 - ZONA_IDEAL[1]))
        amp = 2 + 8 * self.potencia + 38 * exceso ** 2
        mx, my = self.mira
        return (mx + amp * math.sin(self.tiempo * 7.3), my + amp * math.sin(self.tiempo * 5.1 + 1))
    def turno_rival(self):
        if self.fin_de_tanda():
            self.terminar()
            return
        self.estado = "RIVAL"
        self.t_rival = 0.0
        self.balon.reiniciar()                       # escena limpia mientras patea el rival
        self.arquero = Arquero(ORDEN_NIVELES[self.nivel_idx], self.datos.modelo)
        self.resultado = None
        r = random.random()
        self.res_rival = "GOL" if r < PROB_GOL_RIVAL else ("ATAJADA" if r < 0.92 else "AFUERA")

    def despues_del_rival(self):
        if self.fin_de_tanda():
            self.terminar()
        else:
            self.preparar_tiro()
            self.estado = "APUNTANDO"

    def terminar(self):
        self.estado = "FIN"
        self.sonar("silbato")
        if self.tanda_tu.count("GOL") > self.tanda_rival.count("GOL"):
            self.sonar("gol")
            self.flashes = 3.0

    # ------------------------------------------------------------------ lógica
    def actualizar(self, dt):
        self.tiempo += dt
        if self.estado != self.estado_previo:       # transición suave entre pantallas
            if self.estado_previo is not None and not (
                    {self.estado, self.estado_previo} <= {"APUNTANDO", "VUELO", "RESULTADO", "REPETICION"}):
                self.fade = 1.0
            self.estado_previo = self.estado
        self.fade = max(0.0, self.fade - dt * 3.5)
        if self.estado in ("VUELO", "SIM_PRUEBA") and not self.balon.detenido:
            px, py = proyectar(self.balon.x, self.balon.y, self.balon.z)
            self.estela = (self.estela + [(px, py, RADIO_BALON * escala(self.balon.x))])[-8:]
        self.aviso = max(0.0, self.aviso - dt)
        self.flashes = max(0.0, self.flashes - dt)
        self.red = max(0.0, self.red - dt * 1.2)
        self.temblor = max(0.0, self.temblor - dt * 3)
        for p in self.particulas:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += 120 * dt
            p[5] -= dt
        self.particulas = [p for p in self.particulas if p[5] > 0]

        if self.estado == "APUNTANDO":
            self.arquero.y = CENTRO + 0.12 * math.sin(self.tiempo * 2.2)
            if self.cargando:
                self.potencia = min(1.0, self.potencia + dt / TIEMPO_CARGA)
        elif self.estado == "VUELO":
            self.paso_fisica(dt)
            if self.resultado and (self.balon.detenido or self.t_vuelo - self.t_resultado > 1.3):
                self.estado = "RESULTADO"
        elif self.estado == "REPETICION":
            self.t_rep += dt * 0.3
            if self.t_rep * FPS >= len(self.cuadros) + 40:
                self.t_rep = 0.0
        elif self.estado == "RIVAL":
            antes = self.t_rival
            self.t_rival += dt
            if antes < 1.2 <= self.t_rival:
                self.tanda_rival.append("GOL" if self.res_rival == "GOL" else "FALLO")
                self.sonar("gol" if self.res_rival == "GOL" else "atajada")
            if self.t_rival > 3.2:
                self.despues_del_rival()
        elif self.estado == "SIM_PRUEBA":
            self.paso_sim_prueba(dt)

    def paso_fisica(self, dt):
        for _ in range(4):
            h = dt / 4
            self.t_vuelo += h
            x_antes, y_antes = self.balon.x, self.balon.y
            self.arquero.observar(self.t_vuelo, self.balon.x, self.balon.y)
            if self.balon.cruce is None:              # tras cruzar la línea ya no se mueve
                self.arquero.actualizar(self.t_vuelo, h)
            antes = self.balon.cruce
            self.balon.actualizar(h)
            # Posición real del balón a los 2 m (dato que se suma al entrenamiento)
            if self.x9_real is None and self.balon.x <= X_LECTURA < x_antes:
                f = (x_antes - X_LECTURA) / (x_antes - self.balon.x)
                self.x9_real = y_antes + (self.balon.y - y_antes) * f
            if antes is None and self.balon.cruce is not None:
                self.decidir()
            if self.balon.cruce is None and self.t_vuelo > 4:
                self.decidir()
        ang, br = self.arquero.postura()
        self.cuadros.append((self.balon.x, self.balon.y, self.balon.z, self.balon.giro,
                             self.arquero.y, ang, br, self.red))

    def decidir(self):
        if self.resultado is not None:
            return
        a = self.arquero
        self.resultado = resultado_tiro(self.balon.cruce, a.y, a.cfg["alcance"])
        self.t_resultado = self.t_vuelo
        self.tiro_num += 1
        self.efectos_resultado()
        self.tanda_tu.append("GOL" if self.resultado == "GOL" else "FALLO")
        if self.resultado == "GOL":
            self.goles += 1
        self.guardar_csv()

    def efectos_resultado(self):
        r = self.resultado
        b = self.balon
        if r == "GOL":
            self.red = 1.0
            self.flashes = 2.0
            self.sonar("gol")
            colores = [self.equipo["c1"], self.equipo["c2"], BLANCO]
            for _ in range(140):
                self.particulas.append([random.uniform(0, ANCHO), random.uniform(-80, 0),
                                        random.uniform(-40, 40), random.uniform(60, 220),
                                        random.choice(colores), random.uniform(1.5, 3.0)])
        elif r == "ATAJADA":
            b.rebote = True
            b.vx = abs(b.vx) * 0.35
            b.vy = random.uniform(-4, 4)
            b.vz = random.uniform(2, 4)
            b.ay = 0
            self.sonar("atajada")
        elif r == "POSTE":
            b.rebote = True
            b.vx = abs(b.vx) * 0.5
            b.vy = -b.vy * 0.5
            b.vz = 1.5
            b.ay = 0
            self.sonar("poste")
        else:
            self.sonar("atajada")

    def guardar_csv(self):
        a = self.arquero
        try:
            nuevo = not os.path.exists(ARCHIVO_CSV)
            with open(ARCHIVO_CSV, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if nuevo:
                    w.writerow(["fecha", "nivel_portero", "tiro", "x_vista_a_2m", "prediccion_y",
                                "cruce_real_y", "velocidad_kmh", "efecto", "resultado", "datos_entrenamiento"])
                w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), a.nivel, self.tiro_num,
                            f"{a.x_vista:.2f}" if a.x_vista is not None else "",
                            f"{a.prediccion:.3f}" if a.prediccion is not None else "",
                            f"{self.balon.cruce[0]:.3f}" if self.balon.cruce else "",
                            f"{self.rapidez * 3.6:.0f}", ["izquierda", "no", "derecha"][self.efecto + 1],
                            self.resultado, self.datos.n])
        except OSError:
            pass

    def iniciar_sim_prueba(self):
        """Anima el penal elegido en la prueba manual con su x y su ŷ exactos."""
        p = self.prueba
        fila = p.filas[p.sel]
        if fila.get("pred") is None:
            p.aviso = 2.0
            return
        x9, y_dest = fila["xv"], fila["pred"]
        v = KMH_PRUEBA / 3.6
        t9 = (DIST_PENAL - X_LECTURA) / v
        t0 = DIST_PENAL / v
        # Trayectoria que pasa por (9 m, x) y llega al arco en ŷ:
        #   y(t) = C + vy·t + k·t³/6   ->  sistema 2x2 para vy y k
        M = np.array([[t9, t9 ** 3 / 6], [t0, t0 ** 3 / 6]])
        vy, k = np.linalg.solve(M, np.array([x9 - CENTRO, y_dest - CENTRO]))
        self.balon.reiniciar()
        self.balon.lanzar(-v, vy, k, 1.0, 0.6)
        self.arquero = Arquero(NIVEL_PRUEBA, self.datos.modelo)
        self.sim_prueba = dict(x=x9, pred=y_dest, modelo=self.datos.modelo, num=p.sel + 1)
        self.t_vuelo = 0.0
        self.resultado = None
        self.red = 0.0
        self.estela = []
        self.estado = "SIM_PRUEBA"
        self.sonar("patada")

    def paso_sim_prueba(self, dt):
        s = self.sim_prueba
        for _ in range(4):
            h = dt / 4
            self.t_vuelo += h
            a = self.arquero
            if a.prediccion is None and self.balon.x <= X_LECTURA:
                a.x_vista = s["x"]                      # sin error: los datos del cálculo manual
                a.decidir(s["pred"], self.t_vuelo)
            if self.balon.cruce is None:
                a.actualizar(self.t_vuelo, h)
            antes = self.balon.cruce
            self.balon.actualizar(h)
            if antes is None and self.balon.cruce is not None and self.resultado is None:
                self.resultado = resultado_tiro(self.balon.cruce, a.y, a.cfg["alcance"])
                self.efectos_resultado()

    def dibujar(self):
        self.botones = []
        self.dibujar_pantalla()
        if self.fade > 0:
            capa = pygame.Surface((ANCHO, ALTO), pygame.SRCALPHA)
            capa.fill((0, 0, 0, int(220 * self.fade)))
            self.pantalla.blit(capa, (0, 0))

    def dibujar_pantalla(self):
        e = self.estado
        if e == "PRUEBA":
            self.prueba.dibujar()
            return
        if e == "DATOS":
            self.ver.dibujar()
            return

        if e == "REPETICION":
            self.dibujar_repeticion()
        else:
            b, a = self.balon, self.arquero
            ang, br = a.postura()
            golpe = b.cruce if self.resultado == "GOL" else None
            self.dibujar_escena(b.x, b.y, b.z, b.giro, a.y, ang, br, golpe, self.red)

        self.dibujar_efectos()

        if e == "MENU":
            self.dibujar_menu()
            return
        if e == "EQUIPOS":
            self.dibujar_equipos()
            return
        if e == "SIM_PRUEBA":
            self.dibujar_hud_sim()
            return

        self.dibujar_marcador()
        if e == "APUNTANDO":
            self.dibujar_apuntado()
        if e in ("VUELO", "RESULTADO"):
            self.dibujar_valores_xy()
        if e in ("VUELO", "RESULTADO") and self.resultado:
            self.dibujar_cartel(self.resultado)
        if e == "RESULTADO":
            self.boton(pygame.Rect(372, ALTO - 72, 220, 52), "Continuar",
                       self.turno_rival, principal=True)
            self.boton(pygame.Rect(608, ALTO - 72, 180, 52), "Repetición",
                       self.ver_repeticion)
        if e == "RIVAL":
            self.dibujar_turno_rival()
        if e == "FIN":
            self.dibujar_fin()

    def dibujar_efectos(self):
        if self.flashes > 0:
            for _ in range(int(25 * self.flashes)):
                pygame.draw.circle(self.pantalla, BLANCO,
                                   (random.randint(0, ANCHO), random.randint(20, HORIZONTE - 40)), 2)
        for p in self.particulas:
            pygame.draw.rect(self.pantalla, p[4], (int(p[0]), int(p[1]), 5, 3))

    def dibujar_cartel(self, res, y=430):
        colores = {"GOL": AMARILLO, "ATAJADA": CIAN, "POSTE": NARANJA, "AFUERA": ROJO}
        textos = {"GOL": "¡GOOOL!", "ATAJADA": "¡ATAJADA!", "POSTE": "¡AL PALO!", "AFUERA": "¡AFUERA!"}
        esc = 1.0 + 0.06 * math.sin(self.tiempo * 8)
        img = pygame.transform.rotozoom(self.f_xl.render(textos[res], True, colores[res]), 0, esc)
        som = pygame.transform.rotozoom(self.f_xl.render(textos[res], True, NEGRO), 0, esc)
        r = img.get_rect(center=(ANCHO / 2, y))
        self.pantalla.blit(som, r.move(4, 4))
        self.pantalla.blit(img, r)

    def oscurecer(self, alfa=150):
        capa = pygame.Surface((ANCHO, ALTO), pygame.SRCALPHA)
        capa.fill((0, 0, 0, alfa))
        self.pantalla.blit(capa, (0, 0))

    def dibujar_menu(self):
        self.oscurecer(140)
        self.texto("TANDA DE PENALES", self.f_xl, AMARILLO, (ANCHO / 2, 110), True)
        self.texto("¿Podrás vencer a un portero que predice tus tiros con Regresión Lineal?",
                   self.f_md, BLANCO, (ANCHO / 2, 170), True)
        r = pygame.Rect(ANCHO / 2 - 230, 198, 460, 44)
        self.caja(r, 200)
        self.bandera(self.equipo, pygame.Rect(r.x + 14, r.y + 10, 36, 24))
        self.bandera(self.rival, pygame.Rect(r.right - 50, r.y + 10, 36, 24))
        self.texto(f"{self.equipo['nombre']}  vs  {self.rival['nombre']}", self.f_md, BLANCO,
                   r.center, True, sombra=False)
        self.boton(pygame.Rect(ANCHO / 2 - 170, 262, 340, 66), "JUGAR", self.partido_rapido,
                   self.f_gr, principal=True)
        self.boton(pygame.Rect(ANCHO / 2 - 170, 344, 340, 48), "Cambiar selecciones", self.ir("EQUIPOS"))
        self.boton(pygame.Rect(ANCHO / 2 - 170, 404, 340, 48), "Prueba manual", self.ir("PRUEBA"))
        self.boton(pygame.Rect(ANCHO / 2 - 170, 464, 340, 48), "Ver datos", self.ir("DATOS"))
        self.boton(pygame.Rect(ANCHO / 2 - 80, 534, 160, 42), "Salir", self.salir, self.f_ch)
        self.texto(f"El portero aprendió de {self.datos.n:,} penales".replace(",", "."),
                   self.f_ch, GRIS, (ANCHO / 2, 640), True)

    def dibujar_equipos(self):
        self.oscurecer(185)
        self.texto("ELIGE LAS SELECCIONES", self.f_gr, AMARILLO, (ANCHO / 2, 40), True)
        self.texto("Haz clic en una selección o usa las flechas del teclado", self.f_ch, GRIS, (ANCHO / 2, 74), True)
        for col, (titulo, idx) in enumerate((("TU SELECCIÓN (patea)", self.equipo_idx),
                                             ("RIVAL (su portero ataja)", self.rival_idx))):
            x0 = 110 + col * 460
            activo = col == self.sel_columna
            self.texto(titulo, self.f_md, CIAN if activo else GRIS, (x0 + 160, 108), True)
            self.boton(pygame.Rect(x0 + 130, 128, 60, 34), "ARRIBA", self.cambiar_equipo(col, -1))
            for k in range(-3, 4):
                eq = EQUIPOS[(idx + k) % len(EQUIPOS)]
                yy = 340 + k * 46
                r = pygame.Rect(x0, yy - 20, 320, 40)
                if k == 0:
                    pygame.draw.rect(self.pantalla, (40, 70, 110), r, border_radius=10)
                    pygame.draw.rect(self.pantalla, AMARILLO if activo else BLANCO, r, 3, border_radius=10)
                elif r.collidepoint(self.raton):
                    pygame.draw.rect(self.pantalla, (30, 45, 70), r, border_radius=10)
                if k:
                    self.botones.append((r, self.cambiar_equipo(col, k)))
                self.bandera(eq, pygame.Rect(x0 + 14, yy - 12, 38, 24))
                self.texto(eq["nombre"], self.f_md if k else self.f_gr,
                           BLANCO if k == 0 else GRIS, (x0 + 66, yy - (18 if k == 0 else 11)),
                           sombra=k == 0)
            self.boton(pygame.Rect(x0 + 130, 520, 60, 34), "ABAJO", self.cambiar_equipo(col, 1))
        self.texto("VS", self.f_xl, AMARILLO, (ANCHO / 2, 340), True)
        self.boton(pygame.Rect(ANCHO / 2 - 150, 586, 300, 60), "¡A JUGAR!", self.partido_rapido,
                   self.f_gr, principal=True)
        self.boton(pygame.Rect(30, ALTO - 64, 130, 42), "Volver", self.ir("MENU"), self.f_ch)
    def dibujar_marcador(self):
        r = pygame.Rect(14, 12, 440, 100)
        self.caja(r, 230)
        filas = ((self.equipo, self.tanda_tu), (self.rival, self.tanda_rival))
        total = max(5, len(self.tanda_tu), len(self.tanda_rival))
        for i, (eq, tanda) in enumerate(filas):
            yy = 20 + i * 32
            self.bandera(eq, pygame.Rect(24, yy + 2, 30, 20))
            self.texto(eq["codigo"], self.f_md, BLANCO, (62, yy), sombra=False)
            self.texto(str(tanda.count("GOL")), self.f_gr, AMARILLO, (112, yy - 6), sombra=False)
            for k in range(min(total, 8)):
                c = (90, 90, 100)
                if k < len(tanda):
                    c = (60, 200, 90) if tanda[k] == "GOL" else ROJO
                pygame.draw.circle(self.pantalla, c, (160 + k * 22, yy + 12), 7)
        self.texto(f"El portero aprendió de {self.datos.n:,} penales".replace(",", "."),
                   self.f_ch, CIAN, (24, 86), sombra=False)

    def dibujar_valores_xy(self):
        b = self.balon
        self.caja(pygame.Rect(14, ALTO - 96, 330, 58), 210)
        self.texto("POSICIÓN DEL BALÓN", self.f_ch, AMARILLO, (28, ALTO - 92), sombra=False)
        if b.cruce is None:
            txt = f"x = {max(b.x, 0):5.2f} m      y = {b.y:5.2f} m"
        else:
            txt = f"Cruzó en  y = {b.cruce[0]:.2f} m   ·   {self.rapidez * 3.6:.0f} km/h"
        self.texto(txt, self.f_md, BLANCO, (28, ALTO - 70), sombra=False)

    def dibujar_apuntado(self):
        p = self.potencia
        en_zona = ZONA_IDEAL[0] <= p <= ZONA_IDEAL[1]
        # Mira: verde en la zona ideal, naranja/roja si te pasas
        mx, my = self.mira_actual()
        col = (60, 230, 110) if en_zona else (ROJO if p > ZONA_IDEAL[1] else BLANCO)
        pygame.draw.circle(self.pantalla, NEGRO, (mx + 1, my + 2), 17, 3)
        pygame.draw.circle(self.pantalla, col, (mx, my), 16, 3)
        pygame.draw.circle(self.pantalla, col, (mx, my), 3)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(self.pantalla, col, (mx + dx * 10, my + dy * 10), (mx + dx * 26, my + dy * 26), 3)

        # Barra de potencia con ZONA IDEAL
        x, y, w, h = ANCHO - 70, 360, 34, 250
        self.caja(pygame.Rect(x - 26, y - 56, w + 52, h + 112), 200)
        pygame.draw.rect(self.pantalla, (20, 24, 32), (x, y, w, h), border_radius=8)
        z0 = y + h * (1 - ZONA_IDEAL[1])
        z1 = y + h * (1 - ZONA_IDEAL[0])
        pygame.draw.rect(self.pantalla, (25, 90, 45), (x, z0, w, z1 - z0))
        pygame.draw.rect(self.pantalla, (90, 25, 25), (x, y, w, z0 - y), border_radius=8)
        lleno = int(h * p)
        if p > ZONA_IDEAL[1]:
            c = (240, 70, 50)
        elif en_zona:
            c = (60, 230, 110)
        else:
            c = (240, 200, 60)
        if p >= 1.0 and int(self.tiempo * 8) % 2:
            c = BLANCO
        pygame.draw.rect(self.pantalla, c, (x + 4, y + h - lleno, w - 8, lleno), border_radius=5)
        pygame.draw.rect(self.pantalla, (200, 200, 210), (x, y, w, h), 2, border_radius=8)
        pygame.draw.rect(self.pantalla, (90, 230, 130), (x - 2, z0, w + 4, z1 - z0), 2)
        for k in range(1, 10):
            yy = y + h * k / 10
            pygame.draw.line(self.pantalla, (120, 120, 130), (x, yy), (x + 6, yy), 1)
        pygame.draw.polygon(self.pantalla, (90, 230, 130), [(x - 8, (z0 + z1) / 2 - 7),
                                                             (x - 8, (z0 + z1) / 2 + 7), (x - 1, (z0 + z1) / 2)])
        self.texto("W", self.f_gr, AMARILLO if self.cargando else BLANCO, (x + w / 2, y - 30), True)
        self.texto(f"{int(p * 100)}%", self.f_md, BLANCO, (x + w / 2, y + h + 18), True)
        km = (VEL_MIN + (VEL_MAX - VEL_MIN) * p) * 3.6
        self.texto(f"{km:.0f} km/h", self.f_ch, GRIS, (x + w / 2, y + h + 40), True)

        if self.guia:
            self.dibujar_guia(x, y, h)
            return
        # Efecto (solo se muestra después del primer tiro)
        efx = {-1: "< Efecto izquierda", 0: "Sin efecto (Q / E)", 1: "Efecto derecha >"}[self.efecto]
        self.caja(pygame.Rect(14, ALTO - 96, 240, 34), 200)
        self.texto(efx, self.f_md, AMARILLO if self.efecto else BLANCO, (134, ALTO - 79), True,
                   sombra=False)
        if self.aviso > 0:
            msg, col = "Primero carga la potencia manteniendo W", ROJO
        elif p >= 1.0:
            msg, col = "¡Demasiado fuerte! Puede irse afuera. Presiona S para reiniciar", NARANJA
        elif p > ZONA_IDEAL[1]:
            msg, col = "Te pasaste de la zona verde: el tiro será impreciso (S para reiniciar)", NARANJA
        elif en_zona:
            msg, col = "¡Potencia ideal! Haz CLIC para patear", (90, 230, 130)
        else:
            msg, col = "Apunta con el mouse  ·  Mantén W para cargar  ·  CLIC para patear", BLANCO
        self.texto(msg, self.f_md, col, (ANCHO / 2, ALTO - 22), True)
    def dibujar_turno_rival(self):
        self.oscurecer(120)
        r = pygame.Rect(ANCHO / 2 - 300, 240, 600, 210)
        self.caja(r, 235)
        pygame.draw.rect(self.pantalla, self.rival["c1"], r, 3, border_radius=10)
        self.bandera(self.rival, pygame.Rect(r.x + 24, r.y + 22, 54, 36))
        self.texto(f"Patea {self.rival['nombre']}...", self.f_gr, BLANCO, (r.x + 96, r.y + 22),
                   sombra=False)
        if self.t_rival >= 1.2:
            txt = {"GOL": f"¡Gol de {self.rival['nombre']}!",
                   "ATAJADA": "¡Tu portero lo ataja!", "AFUERA": "¡La tiró afuera!"}[self.res_rival]
            col = ROJO if self.res_rival == "GOL" else (60, 220, 100)
            self.texto(txt, self.f_gr, col, (ANCHO / 2, r.y + 100), True)
        else:
            puntos = "." * (1 + int(self.t_rival * 4) % 3)
            self.texto("Toma carrera" + puntos, self.f_md, GRIS, (ANCHO / 2, r.y + 100), True)
        if self.t_rival > 1.6:
            self.boton(pygame.Rect(ANCHO / 2 - 100, r.bottom - 66, 200, 46), "Continuar",
                       self.despues_del_rival, principal=True)
    def dibujar_repeticion(self):
        if not self.cuadros:
            return
        i = min(int(self.t_rep * FPS), len(self.cuadros) - 1)
        bx, by, bz, giro, ky, ang, br, red = self.cuadros[i]
        golpe = self.balon.cruce if self.resultado == "GOL" else None
        self.dibujar_escena(bx, by, bz, giro, ky, ang, br, golpe, red)
        pts = [proyectar(c[0], c[1], 0) for c in self.cuadros[:i + 1] if c[0] > -1.7]
        if len(pts) > 1:
            pygame.draw.lines(self.pantalla, AMARILLO, False, pts, 3)
        a = self.arquero
        if a.prediccion is not None and bx <= X_LECTURA:
            # Lo que "pensó" el portero: desde donde vio el balón hasta su predicción
            for k in range(0, 20, 2):
                xa, xb = X_LECTURA * (1 - k / 20), X_LECTURA * (1 - (k + 1) / 20)
                ya = a.x_vista + (a.prediccion - a.x_vista) * k / 20
                yb = a.x_vista + (a.prediccion - a.x_vista) * (k + 1) / 20
                pygame.draw.line(self.pantalla, CIAN, proyectar(xa, ya, 0), proyectar(xb, yb, 0), 3)
            pygame.draw.circle(self.pantalla, CIAN, proyectar(X_LECTURA, a.x_vista, 0), 6)
        self.caja(pygame.Rect(ANCHO / 2 - 270, ALTO - 110, 540, 56), 200)
        self.texto("REPETICIÓN", self.f_gr, BLANCO, (ANCHO / 2, ALTO - 94), True, sombra=False)
        self.texto("Amarillo: camino real del balón   ·   Celeste: lo que predijo el portero",
                   self.f_ch, BLANCO, (ANCHO / 2, ALTO - 68), True, sombra=False)
        self.texto("[R] Volver", self.f_md, BLANCO, (ANCHO / 2, ALTO - 22), True)

    def dibujar_fin(self):
        self.oscurecer(170)
        gt, gr = self.tanda_tu.count("GOL"), self.tanda_rival.count("GOL")
        ganador = self.equipo if gt > gr else self.rival
        self.bandera(ganador, pygame.Rect(ANCHO / 2 - 60, 100, 120, 80))
        self.texto(f"¡{ganador['nombre'].upper()} GANA!", self.f_xl, AMARILLO, (ANCHO / 2, 250), True)
        self.texto(f"{self.equipo['nombre']}  {gt}  -  {gr}  {self.rival['nombre']}", self.f_gr,
                   BLANCO, (ANCHO / 2, 330), True)
        msg = ("¡Le ganaste al portero de la regresión lineal!" if gt > gr else
               "La regresión lineal del portero te leyó los tiros...")
        self.texto(msg, self.f_md, CIAN, (ANCHO / 2, 380), True)
        self.boton(pygame.Rect(ANCHO / 2 - 160, 440, 320, 60), "Revancha", self.partido_rapido,
                   self.f_gr, principal=True)
        self.boton(pygame.Rect(ANCHO / 2 - 160, 516, 155, 46), "Selecciones", self.ir("EQUIPOS"), self.f_ch)
        self.boton(pygame.Rect(ANCHO / 2 + 5, 516, 155, 46), "Menú", self.ir("MENU"), self.f_ch)
    def dibujar_hud_sim(self):
        s = self.sim_prueba
        m = s["modelo"]
        self.caja(pygame.Rect(14, 12, 640, 62), 220)
        self.texto(f"PRUEBA MANUAL - Penal {s['num']}     ŷ = {m['b']:.3f} + {m['m']:.3f}x",
                   self.f_md, AMARILLO, (28, 16), sombra=False)
        self.texto(f"El portero ve el balón en x = {fmt(s['x'])} m  →  predice ŷ = {s['pred']:.2f} m",
                   self.f_md, BLANCO, (28, 44), sombra=False)
        b = self.balon
        self.caja(pygame.Rect(14, ALTO - 96, 330, 58), 210)
        self.texto("POSICIÓN DEL BALÓN", self.f_ch, AMARILLO, (28, ALTO - 92), sombra=False)
        txt = (f"x = {max(b.x, 0):5.2f} m      y = {b.y:5.2f} m" if b.cruce is None
               else f"Llegó al arco en  y = {b.cruce[0]:.2f} m")
        self.texto(txt, self.f_md, BLANCO, (28, ALTO - 70), sombra=False)
        if self.resultado:
            self.dibujar_cartel(self.resultado)
            self.boton(pygame.Rect(ANCHO / 2 - 140, ALTO - 72, 280, 52), "Volver a la prueba",
                       self.ir("PRUEBA"), principal=True)

# =============================================================================
#  GRÁFICAS
# =============================================================================
def _ejes(j, rect, xr, yr, titulo_x, titulo_y):
    p = j.pantalla
    pygame.draw.rect(p, (22, 36, 56), rect, border_radius=8)
    area = pygame.Rect(rect.x + 46, rect.y + 34, rect.w - 60, rect.h - 78)
    pygame.draw.rect(p, (30, 48, 72), area)

    def P(x, y):
        return (area.x + (x - xr[0]) / (xr[1] - xr[0]) * area.w,
                area.bottom - (y - yr[0]) / (yr[1] - yr[0]) * area.h)

    for k in range(5):
        vx = xr[0] + (xr[1] - xr[0]) * k / 4
        vy = yr[0] + (yr[1] - yr[0]) * k / 4
        px, _ = P(vx, yr[0])
        _, py = P(xr[0], vy)
        pygame.draw.line(p, (45, 65, 95), (px, area.y), (px, area.bottom), 1)
        pygame.draw.line(p, (45, 65, 95), (area.x, py), (area.right, py), 1)
        j.texto(f"{vx:.2f}", j.f_ch, GRIS, (px, area.bottom + 12), True, sombra=False)
        j.texto(f"{vy:.1f}", j.f_ch, GRIS, (area.x - 22, py), True, sombra=False)
    j.texto(titulo_x, j.f_ch, CIAN, (area.centerx, rect.bottom - 18), True, sombra=False)
    j.texto(titulo_y, j.f_ch, CIAN, (rect.x + 10, rect.y + 8), sombra=False)
    return P, area


def dibujar_nube(j, rect):
    """Muestra de 6000 de los datos de entrenamiento + la recta aprendida (se dibuja una vez)."""
    d = j.datos
    if getattr(j, "cache_nube", None) is None or j.cache_nube[0] != rect.topleft:
        sup = pygame.Surface(rect.size, pygame.SRCALPHA)
        guardar = j.pantalla
        j.pantalla = sup
        xr, yr = (2.6, 4.7), (-1.5, 8.8)
        P, area = _ejes(j, sup.get_rect(), xr, yr, "x: posición del balón tras el disparo (m)",
                        "y: llegada al arco (m)")
        idx = np.random.default_rng(1).choice(d.n, 6000, replace=False)
        for i in idx:
            pygame.draw.circle(sup, (120, 170, 230, 90), P(d.x[i], d.y[i]), 1)
        m = d.modelo
        sup.set_clip(area)
        pygame.draw.line(sup, AMARILLO, P(xr[0], predecir(m, xr[0])), P(xr[1], predecir(m, xr[1])), 3)
        sup.set_clip(None)
        j.texto("Muestra de 6.000 datos · amarillo: recta", j.f_ch, BLANCO, (52, 38))
        j.pantalla = guardar
        j.cache_nube = (rect.topleft, sup)
    j.pantalla.blit(j.cache_nube[1], rect.topleft)


# =============================================================================
#  VER DATOS: el millón de penales con los que aprendió el portero
# =============================================================================
class VerDatos:
    VISIBLES = 15

    def __init__(self, juego):
        self.j = juego
        self.inicio = 0          # primera fila visible (índice desde 0)
        self.ir_txt = ""

    def mover(self, d):
        self.inicio = int(limitar(self.inicio + d, 0, self.j.datos.n - self.VISIBLES))

    def ir_a(self, fila):
        self.inicio = 0
        self.mover(fila - 1 - self.VISIBLES // 2)
        self.resaltada = fila - 1

    def accion_ir(self, fila):
        def f():
            self.ir_a(fila)
        return f

    def manejar_evento(self, ev):
        if self.j.clic_boton(ev):
            return None
        if ev.type == pygame.MOUSEWHEEL:
            self.mover(-ev.y * 3)
        if ev.type != pygame.KEYDOWN:
            return None
        k = ev.key
        if k == pygame.K_ESCAPE:
            return "SALIR"
        if k == pygame.K_UP:
            self.mover(-1)
        elif k == pygame.K_DOWN:
            self.mover(1)
        elif k == pygame.K_PAGEUP:
            self.mover(-self.VISIBLES)
        elif k == pygame.K_PAGEDOWN:
            self.mover(self.VISIBLES)
        elif k == pygame.K_HOME:
            self.ir_a(1)
        elif k == pygame.K_END:
            self.ir_a(self.j.datos.n)
        elif k == pygame.K_BACKSPACE:
            self.ir_txt = self.ir_txt[:-1]
        elif k in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.ir_txt:
            self.ir_a(int(limitar(int(self.ir_txt), 1, self.j.datos.n)))
        elif ev.unicode and ev.unicode.isdigit() and len(self.ir_txt) < 7:
            self.ir_txt += ev.unicode
        return None

    def dibujar(self):
        j = self.j
        p = j.pantalla
        d = j.datos
        t = j.texto
        p.fill((14, 24, 38))
        t("VER DATOS - Con estos penales aprendió el portero", j.f_gr, AMARILLO, (20, 12))
        t(f"Total: {d.n:,} penales simulados. Cada fila es un penal.".replace(",", "."),
          j.f_md, BLANCO, (20, 52), sombra=False)

        # ---- Tabla navegable ----
        x0, y0, h = 20, 92, 30
        cols = [("N°", x0 + 10), ("x: posición tras el disparo (m)", x0 + 110),
                ("y: llegada al arco (m)", x0 + 330)]
        pygame.draw.rect(p, (35, 60, 95), (x0, y0, 520, h), border_radius=6)
        for txt, xx in cols:
            t(txt, j.f_ch, CIAN, (xx, y0 + 6), sombra=False)
        res = getattr(self, "resaltada", None)
        for i in range(self.VISIBLES):
            fila = self.inicio + i
            if fila >= d.n:
                break
            yy = y0 + h + i * h
            color = (30, 45, 65) if i % 2 else (22, 34, 52)
            if fila == res:
                color = (90, 80, 20)
            pygame.draw.rect(p, color, (x0, yy, 520, h))
            t(f"{fila + 1:,}".replace(",", "."), j.f_mono, GRIS, (cols[0][1], yy + 6), sombra=False)
            t(f"{d.x[fila]:.3f}", j.f_mono, BLANCO, (cols[1][1] + 60, yy + 6), sombra=False)
            t(f"{d.y[fila]:.3f}", j.f_mono, BLANCO, (cols[2][1] + 50, yy + 6), sombra=False)
        # Barra de desplazamiento
        bx, by, bh = x0 + 528, y0, h * (self.VISIBLES + 1)
        pygame.draw.rect(p, (30, 45, 65), (bx, by, 10, bh), border_radius=5)
        pos = by + (bh - 20) * self.inicio / max(1, d.n - self.VISIBLES)
        pygame.draw.rect(p, AMARILLO, (bx, pos, 10, 20), border_radius=5)

        # ---- Controles ----
        yc = y0 + h * (self.VISIBLES + 1) + 14
        t("Ir a la fila:", j.f_md, BLANCO, (x0, yc + 8), sombra=False)
        caja = pygame.Rect(x0 + 120, yc + 4, 130, 32)
        pygame.draw.rect(p, (30, 45, 65), caja, border_radius=5)
        pygame.draw.rect(p, AMARILLO, caja, 2, border_radius=5)
        cur = "|" if (pygame.time.get_ticks() // 500) % 2 else ""
        t(self.ir_txt + cur, j.f_md, BLANCO, (caja.x + 8, caja.y + 3), sombra=False)
        t("y presiona ENTER", j.f_ch, GRIS, (caja.right + 10, yc + 12), sombra=False)
        j.boton(pygame.Rect(x0, yc + 48, 120, 38), "Primera", self.accion_ir(1), j.f_ch)
        j.boton(pygame.Rect(x0 + 130, yc + 48, 120, 38), "Mitad", self.accion_ir(d.n // 2), j.f_ch)
        j.boton(pygame.Rect(x0 + 260, yc + 48, 120, 38), "Última", self.accion_ir(d.n), j.f_ch)
        j.boton(pygame.Rect(x0 + 410, yc + 48, 120, 38), "Volver", j.ir("MENU"), j.f_ch)
        t("Rueda del mouse o flechas: desplazarse  ·  RePág / AvPág: de 15 en 15", j.f_ch, GRIS,
          (x0, ALTO - 24), sombra=False)

        # ---- Lo que aprendió el portero ----
        m = d.modelo
        xr = 575
        t("LO QUE APRENDIÓ EL PORTERO", j.f_md, CIAN, (xr, 92), sombra=False)
        n_txt = f"{d.n:,}".replace(",", ".")
        lineas = [
            (f"X es una matriz de {n_txt} × 2", False, BLANCO),
            ("X^T·X = [{:>13} {:>13} ]".format(fmt(m['AtA'][0, 0], 1), fmt(m['AtA'][0, 1], 1)), True, BLANCO),
            ("        [{:>13} {:>13} ]".format(fmt(m['AtA'][1, 0], 1), fmt(m['AtA'][1, 1], 1)), True, BLANCO),
            ("X^T·y = [{:>13} ]".format(fmt(m['Aty'][0], 1)), True, BLANCO),
            ("        [{:>13} ]".format(fmt(m['Aty'][1], 1)), True, BLANCO),
            (f"B = [b, m] = (X^T·X)^-1 · X^T·y", False, GRIS),
            (f"b = {fmt(m['b'])}     m = {fmt(m['m'])}", False, BLANCO),
            (f"Recta: ŷ = {m['b']:.3f} + {m['m']:.3f}x", False, AMARILLO),
            (f"R² = {m['r2']:.4f}", False, BLANCO),
        ]
        for i, (txt, mono, col) in enumerate(lineas):
            t(txt, j.f_mono if mono else j.f_md, col, (xr, 122 + i * 25), sombra=False)
        dibujar_nube(j, pygame.Rect(xr, 360, ANCHO - xr - 15, 300))


# =============================================================================
#  PRUEBA MANUAL: el usuario escribe x y el programa predice y
# =============================================================================
class Prueba:
    MAX_FILAS = 10

    def __init__(self, juego):
        self.j = juego
        self.filas = [{"x": ""} for _ in range(6)]
        self.foco = 0
        self.sel = 0
        self.aviso = 0.0
        self.movilidad = 0.0
        self.calcular()

    def rect_campo(self, i):
        return pygame.Rect(90, 196 + i * 38, 110, 30)

    def calcular(self):
        """Para cada x escrita: ŷ con la recta del millón de datos y el resultado del penal."""
        m = self.j.datos.modelo
        for f in self.filas:
            f["pred"] = f["dest"] = f["res"] = None
            try:
                xv = float(f["x"])
            except ValueError:
                continue
            f["xv"] = xv
            pred = predecir(m, xv)
            _, dest, res, self.movilidad = regla_prueba(m, xv, pred)
            f.update(pred=pred, dest=dest, res=res)
        if not self.movilidad:
            self.movilidad = regla_prueba(m, CENTRO, CENTRO)[3]

    def agregar_fila(self):
        if len(self.filas) < self.MAX_FILAS:
            self.filas.append({"x": ""})
            self.calcular()

    def limpiar(self):
        self.filas = [{"x": ""} for _ in range(6)]
        self.foco = self.sel = 0
        self.calcular()

    def manejar_evento(self, ev):
        j = self.j
        if j.clic_boton(ev):
            return None
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for i in range(len(self.filas)):
                if self.rect_campo(i).collidepoint(ev.pos):
                    self.foco = self.sel = i
                elif pygame.Rect(20, 196 + i * 38, 500, 32).collidepoint(ev.pos):
                    self.sel = i
            return None
        if ev.type != pygame.KEYDOWN:
            return None
        k = ev.key
        f = self.filas[self.foco]
        if k == pygame.K_ESCAPE:
            return "SALIR"
        if k == pygame.K_F5:
            j.iniciar_sim_prueba()
            return None
        if k in (pygame.K_TAB, pygame.K_RETURN, pygame.K_DOWN, pygame.K_KP_ENTER):
            self.foco = (self.foco + 1) % len(self.filas)
        elif k == pygame.K_UP:
            self.foco = (self.foco - 1) % len(self.filas)
        elif k == pygame.K_BACKSPACE:
            f["x"] = f["x"][:-1]
        elif k == pygame.K_DELETE:
            f["x"] = ""
        elif ev.unicode and ev.unicode in "0123456789.,-" and len(f["x"]) < 7:
            f["x"] += "." if ev.unicode == "," else ev.unicode
        self.sel = self.foco
        self.calcular()
        return None

    def dibujar(self):
        j = self.j
        p = j.pantalla
        t = j.texto
        m = j.datos.modelo
        p.fill((14, 24, 38))
        self.aviso = max(0.0, self.aviso - 1 / FPS)
        t("PRUEBA MANUAL - ¿Atajada o gol?", j.f_gr, AMARILLO, (20, 12))
        t("Escribe x (posición del balón tras el disparo, en m) y el programa predice y (llegada al "
          "arco, en m) con la recta aprendida de 1.000.000 de penales.", j.f_ch, BLANCO, (20, 54), sombra=False)
        caja = pygame.Rect(20, 80, 520, 74)
        j.caja(caja, 255, (24, 40, 62))
        t(f"Recta del portero:  ŷ = {m['b']:.3f} + {m['m']:.3f}x", j.f_md, AMARILLO,
          (34, 86), sombra=False)
        # Zona de atajada = lo que se desplaza el portero + el largo de sus brazos
        alc = NIVELES[NIVEL_PRUEBA]["alcance"]
        lo = CENTRO - self.movilidad - alc
        hi = CENTRO + self.movilidad + alc
        t(f"ATAJADA: ŷ entre {lo:.2f} y {hi:.2f} m (hasta donde llega el portero)",
          j.f_ch, CIAN, (34, 112), sombra=False)
        t(f"GOL: ŷ dentro del arco (0 a {ANCHO_ARCO} m) pero fuera de esa zona",
          j.f_ch, CIAN, (34, 132), sombra=False)

        # ---- Tabla ----
        cab = [("N°", 30), ("x (escribes)", 96), ("ŷ predicha (m)", 236), ("Resultado", 388)]
        for txt, xx in cab:
            t(txt, j.f_ch, GRIS, (xx, 170), sombra=False)
        colores = {"GOL": AMARILLO, "ATAJADA": (60, 220, 100), "POSTE": NARANJA, "AFUERA": ROJO}
        for i, f in enumerate(self.filas):
            yy = 196 + i * 38
            if i == self.sel:
                pygame.draw.rect(p, (35, 60, 95), (20, yy - 2, 520, 34), border_radius=6)
            t(f"{i + 1}", j.f_md, GRIS, (34, yy + 2), sombra=False)
            r = self.rect_campo(i)
            pygame.draw.rect(p, (30, 45, 65), r, border_radius=5)
            pygame.draw.rect(p, AMARILLO if i == self.foco else GRIS, r, 2, border_radius=5)
            cur = "|" if i == self.foco and (pygame.time.get_ticks() // 500) % 2 else ""
            t(f["x"] + cur, j.f_md, BLANCO, (r.x + 8, r.y + 2), sombra=False)
            if f.get("res"):
                t(f"{f['pred']:.2f}", j.f_md, AMARILLO, (250, yy + 2), sombra=False)
                t(f["res"], j.f_md, colores[f["res"]], (388, yy + 2), sombra=False)
        yb = 196 + len(self.filas) * 38 + 10
        if len(self.filas) < self.MAX_FILAS:
            j.boton(pygame.Rect(20, yb, 130, 38), "+ Fila", self.agregar_fila, j.f_ch)
        j.boton(pygame.Rect(160, yb, 130, 38), "Limpiar", self.limpiar, j.f_ch)
        atajadas = sum(1 for f in self.filas if f.get("res") == "ATAJADA")
        goles = sum(1 for f in self.filas if f.get("res") == "GOL")
        t(f"{atajadas} atajadas  ·  {goles} goles", j.f_md, BLANCO, (310, yb + 8), sombra=False)

        # ---- Botones ----
        j.boton(pygame.Rect(20, ALTO - 66, 300, 50), f"EJECUTAR PENAL {self.sel + 1}  (F5)",
                j.iniciar_sim_prueba, j.f_md, principal=True)
        j.boton(pygame.Rect(340, ALTO - 66, 140, 50), "Volver", j.ir("MENU"))
        if self.aviso > 0:
            t("Primero escribe un valor de x en esa fila", j.f_md, ROJO, (500, ALTO - 52), sombra=False)

        # ---- Gráfica ----
        rect = pygame.Rect(560, 80, ANCHO - 575, 520)
        xr, yr = (3.0, 4.5), (-1.0, 8.5)
        P, area = _ejes(j, rect, xr, yr, "x: posición del balón tras el disparo (m)", "y: llegada al arco (m)")
        capa = pygame.Surface(area.size, pygame.SRCALPHA)
        y_hi, y_lo = P(xr[0], ANCHO_ARCO)[1], P(xr[0], 0)[1]
        capa.fill((255, 255, 255, 18), (0, y_hi - area.y, area.w, y_lo - y_hi))       # arco
        z_hi, z_lo = P(xr[0], hi)[1], P(xr[0], lo)[1]
        capa.fill((0, 200, 230, 45), (0, z_hi - area.y, area.w, z_lo - z_hi))          # zona del portero
        p.blit(capa, area.topleft)
        p.set_clip(area)
        pygame.draw.line(p, AMARILLO, P(xr[0], predecir(m, xr[0])), P(xr[1], predecir(m, xr[1])), 3)
        for i, f in enumerate(self.filas):
            if f.get("res"):
                c = colores[f["res"]]
                pt = P(f["xv"], f["pred"])
                pygame.draw.circle(p, c, pt, 8 if i == self.sel else 6)
                t(str(i + 1), j.f_ch, c, (pt[0] + 8, pt[1] - 20), sombra=False)
        p.set_clip(None)
        t("Celeste: zona donde el portero ataja  ·  Gris: el arco", j.f_ch, BLANCO,
          (rect.x + 8, rect.bottom + 6), sombra=False)


if __name__ == "__main__":
    Juego().ejecutar()