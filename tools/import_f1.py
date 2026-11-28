"""Importa los circuitos de F1 desde datos reales.

Trazados: repositorio bacinger/f1-circuits (GeoJSON, licencia MIT)
          https://github.com/bacinger/f1-circuits
Elevación: Open Topo Data, dataset SRTM 30 m (https://www.opentopodata.org)

Uso:
    git clone --depth 1 https://github.com/bacinger/f1-circuits.git <carpeta>
    python tools/import_f1.py <carpeta>

Qué hace con cada circuito:
  1. Convierte longitud/latitud a metros y luego a píxeles (escala real: 4 px = 1 m).
  2. Reparte puntos cada 10 m y suaviza un poco el trazado.
  3. Pide la altura del terreno de cada punto (con caché en tools/.cache para no repetir).
  4. Agrega puentes donde la pista se cruza consigo misma (Suzuka).
  5. Guarda tracks/train|test/<nombre>.json y comprueba que la pista sea válida.
"""
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.track import Track  # noqa: E402

PX_PER_M = config.PX_PER_M
CACHE = ROOT / "tools" / ".cache"
API = "https://api.opentopodata.org/v1/srtm30m"
SPACING_M = 10          # distancia entre puntos de control
BRIDGE_HEIGHT_M = 9     # altura del puente sobre la pista de abajo
BRIDGE_RAMP_M = 220     # largo de cada rampa del puente

# Calendario 2026: id del archivo -> (archivo de salida, nombre, país, carpeta, ancho px, puente)
CALENDAR = {
    "au-1953": ("albert_park", "Albert Park", "Australia", "train"),
    "cn-2004": ("shanghai", "Shanghái", "China", "train"),
    "jp-1962": ("suzuka", "Suzuka", "Japón", "test"),
    "bh-2002": ("bahrain", "Baréin", "Baréin", "train"),
    "sa-2021": ("jeddah", "Jeddah", "Arabia Saudita", "train"),
    "us-2022": ("miami", "Miami", "Estados Unidos", "train"),
    "ca-1978": ("montreal", "Gilles Villeneuve", "Canadá", "train"),
    "mc-1929": ("monaco", "Mónaco", "Mónaco", "test"),
    "es-1991": ("barcelona", "Barcelona-Catalunya", "España", "train"),
    "at-1969": ("red_bull_ring", "Red Bull Ring", "Austria", "train"),
    "gb-1948": ("silverstone", "Silverstone", "Gran Bretaña", "train"),
    "be-1925": ("spa", "Spa-Francorchamps", "Bélgica", "train"),
    "hu-1986": ("hungaroring", "Hungaroring", "Hungría", "test"),
    "nl-1948": ("zandvoort", "Zandvoort", "Países Bajos", "test"),
    "it-1922": ("monza", "Monza", "Italia", "train"),
    "es-2026": ("madring", "Madring", "España", "train"),
    "az-2016": ("baku", "Bakú", "Azerbaiyán", "train"),
    "sg-2008": ("marina_bay", "Marina Bay", "Singapur", "test"),
    "us-2012": ("cota", "Circuito de las Américas", "Estados Unidos", "train"),
    "mx-1962": ("mexico", "Hermanos Rodríguez", "México", "test"),
    "br-1940": ("interlagos", "Interlagos", "Brasil", "train"),
    "us-2023": ("las_vegas", "Las Vegas", "Estados Unidos", "test"),
    "qa-2004": ("lusail", "Lusail", "Catar", "test"),
    "ae-2009": ("yas_marina", "Yas Marina", "Emiratos Árabes", "train"),
}
WIDTH_PX = {"mc-1929": 44, "az-2016": 44}   # Mónaco y el castillo de Bakú son muy angostos (11 m)
REVERSE = {"sg-2008"}               # los datos vienen al revés del sentido real de carrera
SEPARATE = {"az-2016"}              # en los datos, la salida del castillo de Bakú quedó encima de la recta
BRIDGES = {"jp-1962": "later"}      # en el cruce, el tramo que va por ARRIBA es el que llega después


def project(coords):
    """lon/lat -> metros (x hacia el este, y hacia el SUR, como en pantalla)."""
    c = np.asarray(coords, dtype=float)
    lon0, lat0 = c[:, 0].mean(), c[:, 1].mean()
    x = (c[:, 0] - lon0) * 111_320 * math.cos(math.radians(lat0))
    y = -(c[:, 1] - lat0) * 110_540
    return np.column_stack([x, y])


def resample(poly, spacing, closed=True):
    pts = np.vstack([poly, poly[:1]]) if closed else poly
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(cum[-1] // spacing), 8)
    s = np.linspace(0, cum[-1], n, endpoint=False)
    return np.column_stack([np.interp(s, cum, pts[:, k]) for k in range(pts.shape[1])]), cum[-1]


def smooth_closed(a, window):
    """Promedio móvil circular (suaviza el ruido del trazado y de la elevación)."""
    k = np.ones(window) / window
    pad = window // 2
    ext = np.concatenate([a[-pad:], a, a[:pad]])
    if a.ndim == 1:
        return np.convolve(ext, k, mode="valid")[: len(a)]
    return np.column_stack([np.convolve(ext[:, j], k, mode="valid")[: len(a)] for j in range(a.shape[1])])


def separate(xy, width, iterations=200):
    """Aparta tramos de la pista que en los datos quedaron demasiado juntos.

    Para cada par de puntos lejanos en el recorrido pero cercanos en el mapa, los empuja en
    direcciones opuestas un poco en cada iteración, suavizando para no deformar la curva.
    """
    xy = xy.copy()
    n = len(xy)
    idx = np.arange(n)
    gap = np.abs(idx[:, None] - idx[None])
    gap = np.minimum(gap, n - gap) * SPACING_M * PX_PER_M
    far = gap > width * 3
    need = width * 1.45
    for _ in range(iterations):
        diff = xy[:, None] - xy[None]
        d = np.linalg.norm(diff, axis=2)
        close = far & (d < need) & (d > 1e-6)
        if not close.any():
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            push = np.where(close, (need - d) / d, 0)[:, :, None] * diff * 0.25
        xy += push.sum(axis=1)
        # Suavizar solo alrededor de los puntos que se movieron (el resto queda intacto)
        moved = close.any(axis=1)
        zone = np.convolve(np.concatenate([moved[-6:], moved, moved[:6]]).astype(float),
                           np.ones(13), mode="valid")[:n] > 0
        xy[zone] = smooth_closed(xy, 3)[zone]
    return xy


def fetch_elevation(key, latlon):
    """Altura (m) de cada punto, con caché local."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{key}.json"
    if cache.exists():
        data = json.loads(cache.read_text())
        if len(data) == len(latlon):
            return np.array(data)
    out = []
    for i in range(0, len(latlon), 100):
        chunk = latlon[i:i + 100]
        locs = "|".join(f"{lat:.6f},{lon:.6f}" for lat, lon in chunk)
        req = urllib.request.Request(f"{API}?locations={urllib.parse.quote(locs, safe=',|.')}",
                                     headers={"User-Agent": "coches-ia-importer"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    res = json.loads(r.read())
                break
            except Exception as e:      # límite de la API: esperar y reintentar
                print(f"    reintento {attempt + 1}: {e}")
                time.sleep(3)
        else:
            raise RuntimeError(f"No se pudo obtener la elevación de {key}")
        out += [p["elevation"] if p["elevation"] is not None else np.nan for p in res["results"]]
        time.sleep(1.1)                 # la API pública permite 1 consulta por segundo
    out = np.array(out, dtype=float)
    if np.isnan(out).any():
        good = ~np.isnan(out)
        out = np.interp(np.arange(len(out)), np.flatnonzero(good), out[good])
    cache.write_text(json.dumps(out.round(2).tolist()))
    return out


def find_crossing(xy):
    """Índices (i, j) de dos segmentos que se cruzan (i < j), o None."""
    n = len(xy)
    a, b = xy, np.roll(xy, -1, axis=0)
    for i in range(n):
        p, r = a[i], b[i] - a[i]
        q, s = a, b - a
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / den
            u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / den
        hit = (den != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        idx = np.arange(n)
        gap = np.minimum(np.abs(idx - i), n - np.abs(idx - i))
        hit &= gap > 3
        js = np.flatnonzero(hit)
        if js.size:
            return i, int(js[0])
    return None


def bridge_profile(n, center, spacing_m):
    """Altura extra (m) para levantar el tramo alrededor del índice `center` (rampas suaves)."""
    idx = np.arange(n)
    d = np.minimum(np.abs(idx - center), n - np.abs(idx - center)) * spacing_m
    flat = 40          # tramo plano sobre el puente (m)
    h = np.where(d <= flat, 1.0, np.clip(1 - (d - flat) / BRIDGE_RAMP_M, 0, 1))
    h = 0.5 - 0.5 * np.cos(np.pi * h)          # rampa suave (coseno)
    return BRIDGE_HEIGHT_M * h


def import_circuit(src_dir, key, meta):
    slug, name, country, split = meta
    gj = json.loads((src_dir / "circuits" / f"{key}.geojson").read_text(encoding="utf-8"))
    feat = gj["features"][0]
    coords = feat["geometry"]["coordinates"]
    if coords[0] == coords[-1]:
        coords = coords[:-1]
    if key in REVERSE:                     # invertir el sentido manteniendo la meta en el mismo lugar
        coords = [coords[0]] + coords[1:][::-1]
    xy_m = project(coords)
    xy_m, length_m = resample(xy_m, SPACING_M)
    xy_m = smooth_closed(xy_m, 3)

    # Elevación: de vuelta a lat/lon para consultar la API
    c = np.asarray(coords, dtype=float)
    lon0, lat0 = c[:, 0].mean(), c[:, 1].mean()
    lon = xy_m[:, 0] / (111_320 * math.cos(math.radians(lat0))) + lon0
    lat = -xy_m[:, 1] / 110_540 + lat0
    elev = fetch_elevation(key, list(zip(lat, lon)))
    ground = smooth_closed(elev, 9)
    ground -= ground.min()

    bridge = np.zeros(len(xy_m))
    if key in BRIDGES:
        cross = find_crossing(xy_m)
        if cross is None:
            print(f"  ¡No encontré el cruce de {name}!")
        else:
            over = cross[1] if BRIDGES[key] == "later" else cross[0]
            bridge = bridge_profile(len(xy_m), over, SPACING_M)
            print(f"  puente en el punto {over} (cruce {cross})")

    # Píxeles, con margen y origen en 0
    width = WIDTH_PX.get(key, config.TRACK_WIDTH)
    px = xy_m * PX_PER_M
    if key in SEPARATE:
        px = separate(px, width)
    px -= px.min(axis=0) - 150
    data = {
        "name": name, "country": country,
        "source": f"bacinger/f1-circuits {key} (MIT) + SRTM 30 m (Open Topo Data)",
        "length_m": int(feat["properties"].get("length") or round(length_m)),
        "width": width, "fit": False,
        "points": np.round(px, 1).tolist(),
        "ground": np.round(ground, 2).tolist(),
        "bridge": np.round(bridge, 2).tolist(),
    }
    track = Track(data)
    problems = track.problems()
    area = 0.5 * np.sum(xy_m[:, 0] * np.roll(xy_m[:, 1], -1) - np.roll(xy_m[:, 0], -1) * xy_m[:, 1])
    print(f"  {name:28} {length_m / 1000:5.2f} km | {len(px):4d} pts | desnivel {ground.max():5.1f} m | "
          f"{'horario' if area > 0 else 'antihorario'} | {problems or 'OK'}")
    out = ROOT / "tracks" / split / f"{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return problems


def main():
    src = Path(sys.argv[1])
    only = sys.argv[2:] or list(CALENDAR)
    bad = {}
    for key in only:
        print(f"{key}:")
        probs = import_circuit(src, key, CALENDAR[key])
        if probs:
            bad[key] = probs
    print(f"\n{len(only) - len(bad)}/{len(only)} pistas válidas")
    for k, p in bad.items():
        print(" ", k, p)


if __name__ == "__main__":
    main()
