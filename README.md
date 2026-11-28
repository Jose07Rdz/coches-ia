# Coches IA 🏎️🧠

Coches que **aprenden solos a correr una pista** usando redes neuronales y un algoritmo genético
(neuroevolución), escrito desde cero en Python con `numpy` y `pygame`.

Cada coche tiene 7 **sensores** (rayos que miden la distancia a la pared) y una pequeña **red neuronal**
que decide cómo girar y acelerar. Se sueltan 100 coches con redes aleatorias; los que avanzan más
(y más rápido) "se reproducen" y sus hijos heredan sus redes con pequeñas mutaciones.
Generación tras generación, los coches completan la vuelta y bajan su tiempo.

## Cómo funciona

```
 sensores (7) + velocidad ──► [ red 8 → 12 → 8 → 2 ] ──► volante, acelerador
```

- **Fitness:** +1 por cada checkpoint cruzado en orden; si completa la vuelta, un bonus extra que es
  mayor cuanto menos tarde.
- **Queda fuera** si choca con una pared o pasa 1.5 s sin alcanzar un checkpoint nuevo.
- **Evolución:** los 4 mejores pasan intactos (élite); el resto son hijos elegidos por torneo,
  cruzados y mutados.

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

| Comando | Qué hace |
|---|---|
| `python main.py --manual` | Conduces tú con las flechas (ves lo que miden los sensores) |
| `python main.py --train` | Entrena viendo la simulación |
| `python main.py --headless --gens 50` | Entrena sin ventana (mucho más rápido) |
| `python main.py --train --resume` | Continúa desde el mejor cerebro guardado |
| `python main.py --best` | Mira correr al campeón guardado |
| `python main.py --plot` | Gráfica de fitness y tiempo de vuelta por generación |
| `pytest` | Pruebas |

Controles en entrenamiento: `+`/`-` velocidad de simulación, `ESPACIO` pausa, `N` siguiente
generación, `S` sensores, `V` mostrar/ocultar todos los coches, `ESC` salir.

## Estructura

```
config.py          parámetros (población, mutación, sensores, física...)
main.py            punto de entrada y modos
src/geometry.py    intersecciones rayo/segmento vectorizadas
src/track.py       pista a partir de puntos de control (spline + bordes + checkpoints)
src/car.py         física, sensores y choques de todos los coches a la vez
src/brain.py       red neuronal en numpy (forward, mutar, cruzar, guardar)
src/evolution.py   algoritmo genético
src/simulation.py  una generación: checkpoints, vueltas, fitness
src/render.py      dibujo con pygame (pista, coches, sensores, red neuronal)
tracks/*.json      pistas
```

## Crear una pista nueva

Copia `tracks/pista1.json`, cambia los `points` (línea central, cerrada, dentro de 1100×800 px) y
el `width`, y ejecútala con `python main.py --train --track tracks/mi_pista.json`.

## Ideas para seguir

- Editor de pistas con el mouse
- Probar el campeón en una pista que nunca vio
- Pistas más exigentes (más velocidad máxima, curvas cerradas) para que aprenda a frenar
- Comparar con NEAT-python o con aprendizaje por refuerzo (PPO)
