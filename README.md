# Coches IA 🏎️🧠

Coches que **aprenden solos a manejar** en circuitos inspirados en la Fórmula 1, usando redes neuronales y
un algoritmo genético (neuroevolución) escritos desde cero en Python con `numpy`. Todo se ve y se
controla desde el navegador.

Cada coche tiene 7 **sensores** (rayos que miden la distancia a la pared) y una pequeña **red neuronal**
que decide cómo girar y acelerar. Se sueltan 100 coches con redes aleatorias; los que avanzan más
(y más rápido) "se reproducen" y sus hijos heredan sus redes con pequeñas mutaciones.

**La pista cambia en cada generación**, así la red no se aprende un circuito de memoria: tiene que
aprender a *manejar*. Al final se prueba a los mejores en **circuitos que nunca vieron**.

## Cómo funciona

```
 sensores (7) + velocidad ──► [ red 8 → 12 → 8 → 2 ] ──► volante, acelerador
```

- **Fitness (0 a 2):** de 0 a 1 según cuánto de la vuelta completó; si termina la vuelta, de 1 a 2
  (más alto cuanto más rápido). Está normalizado, así que se puede comparar entre pistas de distinto largo.
- **Queda fuera** si choca con una pared o pasa 1.5 s sin avanzar.
- **Evolución:** los 4 mejores pasan intactos (élite); el resto son hijos elegidos por torneo,
  cruzados y mutados.
- **Campeones:** se corre a toda la población en *todas* las pistas de entrenamiento y se guardan
  los 5 con mejor promedio (los más "todoterreno"). En la web se guardan **solos**: al terminar,
  cada 20 generaciones y antes de ir a Campeones o Manejar.

## 📊 Estadísticas del coche

Además de su cerebro, cada coche tiene un "cuerpo" que también evoluciona: reparte **100 puntos**
(máximo 60 por estadística) entre **Velocidad**, **Aceleración**, **Frenos**, **Agarre** (qué tan
cerrado gira) y **Visión** (alcance de los sensores). Con 20 en cada una es el coche clásico.

- La primera generación empieza con estadísticas **al azar** (o iguales, si lo prefieres).
- Los hijos heredan una **mezcla** de las de sus padres y luego **mutan**.
- Para cada estadística eliges cómo muta: 🔒 bloqueada, poca, normal, mucha o 🎲 al azar.
- La web muestra el promedio del 10% mejor, la ficha del líder, una gráfica por generación y
  las mini-barras de cada campeón.

Dato curioso: sin restricciones, la evolución suele inventar coches con **mucho agarre y
velocidad, y casi sin frenos ni visión**: en vez de frenar, giran muy cerrado.

## 🧬 Laboratorio genético

En la pestaña **Entrenar** puedes cambiar cómo evoluciona la población, incluso en pleno
entrenamiento (se aplica al crear la siguiente generación):

| Ajuste | Opciones |
|---|---|
| Población | coches por generación, **élite** (cuántos pasan intactos), **inmigrantes** aleatorios |
| Selección de padres | **torneo** (tamaño), **ruleta** (proporcional al fitness), **solo los mejores** (top %) |
| Cómo son los hijos | mezcla **peso por peso**, mezcla **por neurona**, **promedio** de los padres o **clon**; % de hijos con dos padres |
| Mutación | % de conexiones que mutan, **empujón** (con fuerza) o **reinicio**, y **mutación adaptativa** (sube sola si una pista se estanca, hasta x2) |

Presets: **Normal**, **Conservador**, **Explorador** y **Caos**. Cada cambio queda marcado en la
gráfica de progreso (línea morada), para que veas si ayudó o empeoró.
Desde la consola: `python main.py --headless --preset explorador`.

## Pistas

Los **24 circuitos del calendario 2026 de F1**, con su **trazado real**, a **escala real**
(4 px = 1 m: el coche mide 5 m y la pista 15 m) y con su **elevación real**:

| Entrenamiento (`tracks/train/`, 16) | Prueba, nunca vistas (`tracks/test/`, 8) |
|---|---|
| Albert Park · Shanghái · Baréin · Jeddah · Miami · Gilles Villeneuve · Barcelona-Catalunya · Red Bull Ring · Silverstone · Spa-Francorchamps · Monza · Madring · Bakú · Circuito de las Américas · Interlagos · Yas Marina | Suzuka · Mónaco · Hungaroring · Zandvoort · Marina Bay · Hermanos Rodríguez · Las Vegas · Lusail |

- **Trazados:** [bacinger/f1-circuits](https://github.com/bacinger/f1-circuits) (GeoJSON, licencia MIT).
- **Elevación:** satelital SRTM 30 m vía [Open Topo Data](https://www.opentopodata.org): Spa tiene ~106 m
  de desnivel (Eau Rouge / Raidillon), Red Bull Ring ~61 m, Interlagos y Suzuka ~43 m.
- **Puentes:** el cruce de **Suzuka** es un puente de verdad: el tramo de abajo pasa por debajo y, como
  cada coche solo choca con las paredes de su propio tramo, nadie se estrella contra el puente.
- Se regeneran con `python tools/import_f1.py <carpeta con f1-circuits>` (usa caché en `tools/.cache/`).
- Ajustes hechos a los datos: Mónaco y Bakú con 11 m de ancho (son muy angostas), la salida del
  castillo de Bakú separada de la recta (en los datos estaba encimada) y Marina Bay en su sentido real.

Puedes crear pistas propias con el **editor de la web** (se guardan en `tracks/custom/`, `train/` o
`test/`). Un validador revisa que no tengan curvas imposibles ni tramos encimados.

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

> En Windows, si `pip` o `pytest` aparecen como "bloqueados por Device Guard", úsalos a través de
> Python: `python -m pip ...`, `python -m pytest`.

## Uso

```powershell
python main.py
```

Abre **http://localhost:8000** en tu navegador, con 4 pestañas:

| Pestaña | Qué haces |
|---|---|
| **Entrenar** | **▶ Empezar de cero** o **↻ Continuar desde los campeones**, luego **⏸ Pausar** / **⏹ Terminar**. Un resumen te cuenta en palabras qué pasa. Eliges el *estilo de evolución* y la velocidad; las pistas, los ajustes avanzados, los récords y la red del líder están en secciones plegables. |
| **Campeones** | Los 5 campeones corren juntos (cada uno con su color) en la pista que elijas. **Evaluar en pistas de prueba** muestra la tabla de resultados en circuitos no vistos. |
| **Manejar** | Manejas tú con las flechas y ves lo que mide cada sensor. |
| **Editor de pistas** | Dibujas una pista con clics, la ajustas arrastrando y la guardas. También puedes cargar y modificar las existentes. |

### Vista 3D

En **2D** la cámara puede **seguir al líder** (rueda del mouse para acercar o alejar) o mostrar la
pista **completa**.

Con los botones **2D / 3D** (arriba a la derecha de la pista) cambias a una vista 3D hecha con
[Three.js](https://threejs.org): **terreno con el relieve real** (exagerado ×1.5 para que se aprecie),
la pista subiendo y bajando las colinas, el puente de Suzuka con sus pilares, pianos, barreras,
árboles, sombras y coches 3D. Cámaras:

- **TV:** cámara alta que sigue al líder desde fuera del circuito
- **Persecución:** detrás del líder
- **Cenital:** toda la pista desde arriba
- **Libre:** arrastra para girar, rueda para zoom, clic derecho para mover

Three.js se descarga de internet (CDN) al abrir la página; sin conexión la app sigue en 2D.
El editor de pistas siempre es 2D.

Sin interfaz (mucho más rápido):

| Comando | Qué hace |
|---|---|
| `python main.py --headless --gens 100` | Entrena, guarda campeones y los evalúa en las pistas de prueba |
| `python main.py --headless --gens 100 --resume` | Continúa desde los campeones guardados |
| `python main.py --test` | Solo evalúa a los campeones en las pistas de prueba |
| `python main.py --plot` | Gráfica de fitness y tiempos por generación |
| `python -m pytest` | Pruebas |

## Estructura

```
config.py          parámetros (población, mutación, sensores, física, puerto...)
main.py            punto de entrada: servidor web o modos de consola
src/geometry.py    intersecciones rayo/segmento vectorizadas
src/track.py       pista: spline, bordes, checkpoints, alturas, paredes cercanas y validador
tools/import_f1.py importa los circuitos reales (trazado + elevación + puentes)
src/car.py         física, sensores y choques de todos los coches a la vez
src/brain.py       red neuronal en numpy (forward, mutar, cruzar, guardar)
src/evolution.py   algoritmo genético (selección, cruce, mutación, adaptativa)
src/genetics.py    ajustes del laboratorio genético y presets
src/stats.py       estadísticas del coche: presupuesto, física, herencia y mutación
src/simulation.py  una carrera: checkpoints, vueltas, fitness
src/trainer.py     generaciones rotando pistas, campeones y evaluación
src/engine.py      motor de la web: corre la simulación en un hilo
src/server.py      servidor local (aiohttp) + WebSocket
web/               la interfaz (HTML, CSS, JavaScript; view3d.js = vista 3D con Three.js)
tracks/            pistas: train/, test/, custom/
saves/             campeones e historial (no se sube a git)
```

## Ideas para seguir

- Más sensores o más neuronas, y comparar cómo generalizan
- Evaluar cada generación en varias pistas a la vez (más lento, pero más robusto)
- Comparar con NEAT-python o con aprendizaje por refuerzo (PPO)
