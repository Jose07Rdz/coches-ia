"""Servidor web local (aiohttp): sirve la página y manda el estado de la simulación por WebSocket.

  GET  /                 la app (web/index.html)
  GET  /api/tracks       lista de pistas
  GET  /api/track?key=   geometría de una pista
  POST /api/preview      calcula una pista del editor sin guardarla (y sus problemas)
  POST /api/tracks       guarda una pista del editor
  DELETE /api/track?key= borra una pista
  GET  /api/history      historial del entrenamiento actual
  GET  /api/results      último resultado (campeones / evaluación)
  GET  /ws               WebSocket: comandos del navegador -> motor, fotos del motor -> navegador
"""
import asyncio
import json
import webbrowser

from aiohttp import WSMsgType, web

import config
from src.engine import Engine, all_tracks, load_track, save_track, track_path
from src import stats
from src.genetics import PRESETS
from src.track import Track

WEB_DIR = config.ROOT / "web"
engine = Engine()


def _error(msg, status=400):
    return web.json_response({"error": msg}, status=status)


async def index(_request):
    return web.FileResponse(WEB_DIR / "index.html")


async def tracks(_request):
    return web.json_response(all_tracks())


async def track(request):
    try:
        t = load_track(request.query.get("key"))
    except ValueError as e:
        return _error(str(e), 404)
    return web.json_response({**t.geometry(), "problems": t.problems()})


async def preview(request):
    body = await request.json()
    try:
        t = Track({"width": body.get("width", config.TRACK_WIDTH), "points": body["points"], "fit": False})
    except Exception as e:
        return web.json_response({"problems": [str(e)]})
    return web.json_response({**t.geometry(), "problems": t.problems()})


async def create_track(request):
    body = await request.json()
    try:
        key, problems = save_track(body.get("name", ""), body.get("split", "custom"),
                                   body.get("width", config.TRACK_WIDTH), body.get("points", []),
                                   bool(body.get("overwrite")))
    except (ValueError, KeyError, TypeError) as e:
        return _error(str(e))
    if problems:
        return web.json_response({"problems": problems}, status=400)
    return web.json_response({"key": key})


async def delete_track(request):
    try:
        path = track_path(request.query.get("key"))
    except ValueError as e:
        return _error(str(e))
    if not path.exists():
        return _error("No existe", 404)
    path.unlink()
    return web.json_response({"ok": True})


async def history(_request):
    return web.json_response(engine.history())


async def results(_request):
    return web.json_response(engine.results or {})


COMMANDS = {
    "train": lambda m: engine.start_training(m.get("tracks", []), bool(m.get("resume"))),
    "watch": lambda m: engine.watch(m.get("track")),
    "manual": lambda m: engine.manual(m.get("track")),
    "stop": lambda m: engine.stop(),
    "pause": lambda m: engine.toggle_pause(),
    "speed": lambda m: engine.set_speed(m.get("value", 1)),
    "next_gen": lambda m: engine.next_generation(),
    "keys": lambda m: engine.set_keys(m.get("steer", 0), m.get("throttle", 0)),
    "restart": lambda m: engine.restart_manual(),
    "champions": lambda m: engine.save_champions(),
    "evaluate": lambda m: engine.evaluate_test(m.get("tracks")),
    "settings": lambda m: engine.set_settings(m.get("values", {})),
    "preset": lambda m: engine.apply_preset(m.get("name")),
}


async def stats_meta(_request):
    """Nombres de las estadísticas y de los modos de mutación (para la web)."""
    return web.json_response({
        "keys": list(stats.KEYS), "names": stats.NAMES, "modes": list(stats.MODES),
        "mode_names": stats.MODE_NAMES, "budget": stats.BUDGET, "max": stats.MAX_POINTS,
        "default": stats.DEFAULT,
    })


async def presets(_request):
    return web.json_response({k: {"label": v["label"], "help": v["help"], "values": v["values"]}
                              for k, v in PRESETS.items()})


async def ws_handler(request):
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)

    async def sender():
        while not ws.closed:
            await ws.send_str(json.dumps(engine.snapshot()))
            await asyncio.sleep(1 / 30)

    task = asyncio.create_task(sender())
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
                COMMANDS[data["cmd"]](data)
            except Exception as e:      # errores de uso -> se muestran en la web
                await ws.send_str(json.dumps({"type": "error", "message": str(e)}))
    finally:
        task.cancel()
    return ws


def make_app():
    app = web.Application()
    app.add_routes([
        web.get("/", index),
        web.get("/api/tracks", tracks),
        web.get("/api/track", track),
        web.post("/api/preview", preview),
        web.post("/api/tracks", create_track),
        web.delete("/api/track", delete_track),
        web.get("/api/history", history),
        web.get("/api/results", results),
        web.get("/api/presets", presets),
        web.get("/api/stats-meta", stats_meta),
        web.get("/ws", ws_handler),
        web.static("/static", WEB_DIR),
    ])
    return app


def run_server(open_browser=True):
    url = f"http://localhost:{config.PORT}"
    app = make_app()

    async def on_ready(_app):
        print(f"App lista en {url}  (Ctrl+C para salir)", flush=True)
        if open_browser:
            webbrowser.open(url)
    app.on_startup.append(on_ready)
    web.run_app(app, host=config.HOST, port=config.PORT, print=None)
