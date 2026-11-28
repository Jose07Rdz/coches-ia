// Vista 3D con Three.js. Recibe las mismas "fotos" que la vista 2D (x, y, ángulo y altura de cada
// coche) y las dibuja en 3D con el relieve real del circuito.
// Unidades: 1 unidad = 1 píxel de la pista 2D (4 px = 1 m). El eje Y es "arriba".
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const COLORS = {
  car: 0x38bdf8, leader: 0xfacc15, finished: 0x22c55e,   // misma paleta que la vista 2D
  asphalt: 0x34363d, sky: 0x9cc7ee, deck: 0x8a8f99, pillar: 0x9aa0a8,
};
const MAX_CARS = 400;
const EXAGGERATION = 1.5;   // las alturas se exageran un poco para que el relieve se aprecie
const ROAD_LIFT = 0.8;      // el asfalto va apenas por encima del terreno
let PX_PER_M = 4;

let renderer, scene, camera, controls, container, sun, basePlane;
let trackGroup = null, trackKey = null;
let trackCenter = new THREE.Vector3(550, 0, 400), trackSize = [1100, 800];
let terrain = null;           // { heightAt(x, z) } del circuito actual
let cars, sensorLines, sensorDots, leaderMarker;
let cameraMode = localStorage.getItem("cam3d") || "tv";
let prev = null, cur = null, curAt = 0;
const camPos = new THREE.Vector3(), camLook = new THREE.Vector3();
let lastCamAt = 0;
const tmpObj = new THREE.Object3D(), tmpColor = new THREE.Color();

const yOf = (meters) => meters * PX_PER_M * EXAGGERATION;   // metros -> unidades 3D

// ------------------------------------------------------------------ montaje

function mount(el) {
  container = el;
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  el.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.sky);
  scene.fog = new THREE.Fog(COLORS.sky, 3000, 12000);

  camera = new THREE.PerspectiveCamera(50, 1, 2, 60000);
  camera.position.set(550, 700, 1150);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(trackCenter);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 40;
  controls.maxDistance = 20000;

  scene.add(new THREE.HemisphereLight(0xdff0ff, 0x3a5a30, 1.1));
  // El sol sigue a la cámara: su sombra cubre la zona que se está mirando
  sun = new THREE.DirectionalLight(0xfff2dd, 2.2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -900, right: 900, top: 900, bottom: -900, near: 50, far: 4000 });
  sun.shadow.bias = -0.0006;
  scene.add(sun, sun.target);

  // Plano lejano hasta el horizonte (el relieve detallado es la malla de cada circuito)
  basePlane = new THREE.Mesh(new THREE.PlaneGeometry(200000, 200000),
    new THREE.MeshStandardMaterial({ color: 0x3f8a47, roughness: 1 }));
  basePlane.rotation.x = -Math.PI / 2;
  scene.add(basePlane);

  buildCars();
  buildSensors();

  new ResizeObserver(resize).observe(el);
  resize();
}

function resize() {
  const w = container.clientWidth, h = container.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

function grassTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  for (let i = 0; i < 8; i++) {   // franjas de pasto cortado
    g.fillStyle = i % 2 ? "#3b8a45" : "#43954d";
    g.fillRect(0, i * 32, 256, 32);
  }
  for (let i = 0; i < 1500; i++) {
    g.fillStyle = `rgba(${20 + Math.random() * 40},${90 + Math.random() * 60},${30 + Math.random() * 30},0.35)`;
    g.fillRect(Math.random() * 256, Math.random() * 256, 2, 2);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function checkerTexture() {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 16;
  const g = c.getContext("2d"), n = 16, s = c.width / n;
  for (let i = 0; i < n; i++) for (let j = 0; j < 2; j++) {
    g.fillStyle = (i + j) % 2 ? "#111" : "#f5f5f5";
    g.fillRect(i * s, j * 8, s, 8);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.magFilter = THREE.NearestFilter;
  return t;
}

function seededRandom(seed) {
  let s = 0;
  for (const ch of seed) s = (s * 31 + ch.charCodeAt(0)) >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

// ------------------------------------------------------------------ terreno

// Malla de relieve alrededor de la pista. La altura de cada punto se interpola de las alturas
// reales de la pista (promedio ponderado por cercanía) y se baja un poco bajo el asfalto.
function buildTerrain(geo) {
  const { center: C, ground } = geo;
  const [x0, y0, x1, y1] = geo.bbox;
  const margin = 1200;
  const minX = x0 - margin, minZ = y0 - margin, maxX = x1 + margin, maxZ = y1 + margin;
  const cell = Math.max(24, Math.max(maxX - minX, maxZ - minZ) / 300);
  const nx = Math.ceil((maxX - minX) / cell) + 1, nz = Math.ceil((maxZ - minZ) / cell) + 1;

  // Muestras de la pista: todas para el "más cercano", una de cada 3 para el promedio (más rápido)
  const sx = [], sz = [], sh = [];
  for (let i = 0; i < C.length; i++) { sx.push(C[i][0]); sz.push(C[i][1]); sh.push(ground[i]); }
  const base = sh.reduce((a, b) => a + b, 0) / sh.length;
  const near2 = (geo.width * 1.5) ** 2;      // franja que nunca puede quedar por encima del asfalto

  const heights = new Float32Array(nx * nz);
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const x = minX + i * cell, z = minZ + j * cell;
      let wsum = 0, hsum = 0, dmin = Infinity, hmin = 0;
      for (let k = 0; k < sx.length; k++) {
        const dx = x - sx[k], dz = z - sz[k], d2 = dx * dx + dz * dz;
        if (d2 < dmin) { dmin = d2; hmin = sh[k]; }
        if (k % 3) continue;
        const q = d2 + 2.5e5, w = 1 / (q * Math.sqrt(q));
        wsum += w; hsum += w * sh[k];
      }
      // Junto a la pista: la altura del tramo más cercano (a nivel, como una carretera real);
      // al alejarse se mezcla con el promedio de la zona, y muy lejos vuelve a la altura media
      const dist = Math.sqrt(dmin);
      let s = Math.min(1, Math.max(0, (dist - geo.width * 0.6) / 320));
      s = s * s * (3 - 2 * s);
      let h = hmin * (1 - s) + (hsum / wsum) * s;
      const far = Math.min(1, dist / (margin * 0.9));
      h = h * (1 - far * 0.6) + base * far * 0.6;
      if (dmin < near2) h = Math.min(h, hmin - 0.8);      // nunca tapar el asfalto
      heights[j * nx + i] = h;
    }
  }

  const geom = new THREE.PlaneGeometry(maxX - minX, maxZ - minZ, nx - 1, nz - 1);
  geom.rotateX(-Math.PI / 2);
  geom.translate((minX + maxX) / 2, 0, (minZ + maxZ) / 2);
  const pos = geom.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  let hmax = -Infinity, hmin0 = Infinity;
  for (const h of heights) { if (h > hmax) hmax = h; if (h < hmin0) hmin0 = h; }
  for (let v = 0; v < pos.count; v++) {
    const i = Math.round((pos.getX(v) - minX) / cell), j = Math.round((pos.getZ(v) - minZ) / cell);
    const h = heights[Math.min(nz - 1, j) * nx + Math.min(nx - 1, i)];
    pos.setY(v, yOf(h));
    // Más alto = verde más claro y amarillento (se nota la colina)
    const t = (h - hmin0) / Math.max(1, hmax - hmin0);
    tmpColor.setRGB(0.55 + 0.35 * t, 0.85 + 0.1 * t, 0.55 + 0.1 * t);
    colors.set([tmpColor.r, tmpColor.g, tmpColor.b], v * 3);
  }
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();
  const tex = grassTexture();
  tex.repeat.set((maxX - minX) / 600, (maxZ - minZ) / 600);
  const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ map: tex, vertexColors: true, roughness: 1 }));
  mesh.receiveShadow = true;

  const heightAt = (x, z) => {          // altura (m) del terreno, interpolada
    const fi = (x - minX) / cell, fj = (z - minZ) / cell;
    const i = Math.max(0, Math.min(nx - 2, Math.floor(fi))), j = Math.max(0, Math.min(nz - 2, Math.floor(fj)));
    const u = Math.min(1, Math.max(0, fi - i)), w = Math.min(1, Math.max(0, fj - j));
    const h = (a, b) => heights[b * nx + a];
    return h(i, j) * (1 - u) * (1 - w) + h(i + 1, j) * u * (1 - w) + h(i, j + 1) * (1 - u) * w + h(i + 1, j + 1) * u * w;
  };
  return { mesh, heightAt, base, low: hmin0 };
}

// ------------------------------------------------------------------ pista

function ribbon(A, B, yA, yB, colorFn) {
  // Malla entre dos bordes cerrados A[i] y B[i], cada punto con su propia altura
  const n = A.length, pos = [], col = [], idx = [];
  for (let i = 0; i < n; i++) {
    pos.push(A[i][0], yA[i], A[i][1], B[i][0], yB[i], B[i][1]);
    const c = colorFn ? colorFn(i) : [1, 1, 1];
    col.push(...c, ...c);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, a = 2 * i, b = 2 * i + 1, c = 2 * j, d = 2 * j + 1;
    idx.push(a, c, b, b, c, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

function offset(border, center, d) {
  // Puntos del borde desplazados d unidades hacia el centro de la pista
  return border.map((p, i) => {
    const c = center[i], dx = c[0] - p[0], dy = c[1] - p[1], L = Math.hypot(dx, dy) || 1;
    return [p[0] + dx / L * d, p[1] + dy / L * d];
  });
}

// Cada circuito se construye una sola vez (el relieve tarda un poco) y se guarda para reusarlo
const built = new Map();

function setTrack(key, geo) {
  if (trackGroup) scene.remove(trackGroup);
  trackKey = key;
  PX_PER_M = geo.px_per_m || 4;
  const cached = built.get(key);
  if (cached && cached.geo === geo) {
    ({ group: trackGroup, terrain, center: trackCenter, size: trackSize } = cached);
    scene.add(trackGroup);
    afterTrackChange();
    return;
  }
  if (cached) cached.group.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose?.(); o.material?.dispose?.(); });
  trackGroup = new THREE.Group();
  const { left: L, right: R, center: C } = geo;
  const n = C.length;
  const ground = geo.ground || new Array(n).fill(0);
  const bridge = geo.bridge || new Array(n).fill(0);
  const roadY = ground.map((g, i) => yOf(g + bridge[i]) + ROAD_LIFT);

  // Terreno
  terrain = buildTerrain({ ...geo, ground });
  trackGroup.add(terrain.mesh);

  // Asfalto
  // polygonOffset: si el terreno queda casi a la misma altura, gana el asfalto
  const onTop = { polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 };
  const road = new THREE.Mesh(ribbon(L, R, roadY, roadY),
    new THREE.MeshStandardMaterial({ color: COLORS.asphalt, roughness: 0.92, side: THREE.DoubleSide, ...onTop }));
  road.receiveShadow = true;
  trackGroup.add(road);

  // Pianos rojo y blanco pegados a cada borde
  const kerbMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, side: THREE.DoubleSide,
                                                   polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -6 });
  const kerbColor = (i) => (i % 2 ? [0.85, 0.1, 0.12] : [0.95, 0.95, 0.95]);
  const kerbY = roadY.map((y) => y + 0.15);
  for (const B of [L, R]) {
    const k = new THREE.Mesh(ribbon(B, offset(B, C, 5), kerbY, kerbY, kerbColor), kerbMat);
    k.receiveShadow = true;
    trackGroup.add(k);
  }

  // Barreras (siguen la altura de la pista)
  const wallMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide });
  const wallColor = (i) => (Math.floor(i / 3) % 2 ? [0.92, 0.92, 0.92] : [0.18, 0.35, 0.8]);
  const wallTop = roadY.map((y) => y + 7);
  for (const B of [L, R]) {
    const W = offset(B, C, -3);
    const m = new THREE.Mesh(ribbon(W, W, roadY.map((y) => y - 1), wallTop, wallColor), wallMat);
    m.castShadow = true; m.receiveShadow = true;
    trackGroup.add(m);
  }

  // Puentes: tablero por debajo del asfalto y pilares hasta el suelo
  const onBridge = bridge.map((b) => b > 1.5);
  if (onBridge.some(Boolean)) {
    const deckY = roadY.map((y, i) => (onBridge[i] ? y - 6 : y - 0.5));
    const deckL = offset(L, C, -6), deckR = offset(R, C, -6);
    const deck = new THREE.Mesh(ribbon(deckL, deckR, deckY, deckY),
      new THREE.MeshStandardMaterial({ color: COLORS.deck, roughness: 0.8, side: THREE.DoubleSide }));
    deck.castShadow = true;
    trackGroup.add(deck);
    for (const side of [deckL, deckR]) {            // costados del tablero
      const m = new THREE.Mesh(ribbon(side, side, deckY, roadY), deck.material);
      m.castShadow = true;
      trackGroup.add(m);
    }
    const pillarMat = new THREE.MeshStandardMaterial({ color: COLORS.pillar, roughness: 0.7 });
    for (let i = 0; i < n; i += 4) {
      if (bridge[i] < 4) continue;
      for (const side of [L, R]) {
        const p = offset([side[i]], [C[i]], 8)[0];
        const bottom = yOf(terrain.heightAt(p[0], p[1])) - 2, top = deckY[i];
        const pil = new THREE.Mesh(new THREE.BoxGeometry(6, top - bottom, 6), pillarMat);
        pil.position.set(p[0], (top + bottom) / 2, p[1]);
        pil.castShadow = true;
        trackGroup.add(pil);
      }
    }
  }

  // Línea de meta a cuadros + arco
  const a = L[0], b = R[0], dx = b[0] - a[0], dy = b[1] - a[1], width = Math.hypot(dx, dy);
  const ang = Math.atan2(dy, dx);
  const flag = new THREE.Mesh(new THREE.PlaneGeometry(width, 8),
    new THREE.MeshStandardMaterial({ map: checkerTexture(), roughness: 0.8 }));
  flag.rotation.x = -Math.PI / 2;
  flag.rotation.z = -ang;
  flag.position.set((a[0] + b[0]) / 2, roadY[0] + 0.25, (a[1] + b[1]) / 2);
  trackGroup.add(flag);
  const gantryMat = new THREE.MeshStandardMaterial({ color: 0x2b2d33, metalness: 0.3, roughness: 0.5 });
  const mid = [[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]];
  for (const p of [offset([a], mid, -6)[0], offset([b], mid, -6)[0]]) {
    const post = new THREE.Mesh(new THREE.BoxGeometry(3, 40, 3), gantryMat);
    post.position.set(p[0], roadY[0] + 20, p[1]);
    post.castShadow = true;
    trackGroup.add(post);
  }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(width + 18, 7, 4),
    new THREE.MeshStandardMaterial({ map: checkerTexture(), roughness: 0.6 }));
  beam.position.set(mid[0][0], roadY[0] + 40, mid[0][1]);
  beam.rotation.y = -ang;
  beam.castShadow = true;
  trackGroup.add(beam);

  trackGroup.add(trees(key, C, geo));
  scene.add(trackGroup);

  // Centro y tamaño (para las cámaras, la niebla y el sol)
  const [x0, y0, x1, y1] = geo.bbox;
  trackCenter = new THREE.Vector3((x0 + x1) / 2, yOf(terrain.base), (y0 + y1) / 2);
  trackSize = [x1 - x0, y1 - y0];
  built.set(key, { geo, group: trackGroup, terrain, center: trackCenter, size: trackSize });
  afterTrackChange();
}

function afterTrackChange() {
  basePlane.position.y = yOf(terrain.low) - 2;
  const big = Math.max(...trackSize);
  scene.fog.near = big * 0.9;
  scene.fog.far = big * 3.5;
  controls.target.copy(trackCenter);
  prev = cur = null;
  camPos.set(0, 0, 0);
}

function trees(key, center, geo) {
  const rand = seededRandom(key);
  const [x0, y0, x1, y1] = geo.bbox;
  const minD = geo.width / 2 + 40;
  const count = Math.min(900, Math.round(((x1 - x0) * (y1 - y0)) / 60000));
  const spots = [];
  for (let tries = 0; tries < count * 6 && spots.length < count; tries++) {
    const x = x0 - 600 + rand() * (x1 - x0 + 1200), z = y0 - 600 + rand() * (y1 - y0 + 1200);
    let ok = true;
    for (let i = 0; i < center.length; i += 2) {
      const dx = center[i][0] - x, dz = center[i][1] - z;
      if (dx * dx + dz * dz < minD * minD) { ok = false; break; }
    }
    if (ok) spots.push([x, z, 0.8 + rand() * 1.1]);
  }
  const group = new THREE.Group();
  const trunk = new THREE.InstancedMesh(new THREE.CylinderGeometry(2, 2.5, 12, 6),
    new THREE.MeshStandardMaterial({ color: 0x6b4a2b, roughness: 1 }), spots.length);
  const crown = new THREE.InstancedMesh(new THREE.ConeGeometry(11, 30, 7),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9, flatShading: true }), spots.length);
  spots.forEach(([x, z, s], i) => {
    const y = yOf(terrain.heightAt(x, z));
    tmpObj.position.set(x, y + 6 * s, z); tmpObj.rotation.set(0, 0, 0); tmpObj.scale.setScalar(s);
    tmpObj.updateMatrix(); trunk.setMatrixAt(i, tmpObj.matrix);
    tmpObj.position.set(x, y + 26 * s, z);
    tmpObj.updateMatrix(); crown.setMatrixAt(i, tmpObj.matrix);
    tmpColor.setHSL(0.3 + rand() * 0.06, 0.45, 0.25 + rand() * 0.1);
    crown.setColorAt(i, tmpColor);
  });
  trunk.castShadow = crown.castShadow = true;
  group.add(trunk, crown);
  return group;
}

// ------------------------------------------------------------------ coches

function part(geo, color, x, y, z) {
  geo.translate(x, y, z);
  const n = geo.attributes.position.count, c = new THREE.Color(color), arr = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) arr.set([c.r, c.g, c.b], i * 3);
  geo.setAttribute("color", new THREE.BufferAttribute(arr, 3));
  return geo.index ? geo.toNonIndexed() : geo;
}

function buildCars() {
  // Un coche = varias piezas fusionadas en una sola malla. Las partes blancas toman el color
  // de cada coche (instanceColor); las oscuras (cabina, ruedas) se quedan oscuras.
  const W = 0xffffff, DARK = 0x1a1c22, GLASS = 0x2a3a55;
  const pieces = [
    part(new THREE.BoxGeometry(20, 3.2, 8), W, 0, 2.6, 0),             // chasis
    part(new THREE.BoxGeometry(7, 3, 5.6), GLASS, -1.5, 5.4, 0),        // cabina
    part(new THREE.BoxGeometry(5, 1.2, 4), W, 9, 2.2, 0),               // morro
    part(new THREE.BoxGeometry(2.2, 0.8, 10), W, 10.5, 1.4, 0),         // alerón delantero
    part(new THREE.BoxGeometry(2.5, 0.8, 10), W, -10, 6.2, 0),          // alerón trasero
    part(new THREE.BoxGeometry(1, 3, 6), DARK, -9.6, 4.4, 0),           // soporte alerón
  ];
  for (const [x, z] of [[6.5, 5], [6.5, -5], [-6.5, 5], [-6.5, -5]]) {
    const wheel = new THREE.CylinderGeometry(2.2, 2.2, 2.4, 12);
    wheel.rotateX(Math.PI / 2);
    pieces.push(part(wheel, DARK, x, 2.2, z));
  }
  const geo = mergeGeometries(pieces);
  geo.computeVertexNormals();
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.15 });
  cars = new THREE.InstancedMesh(geo, mat, MAX_CARS);
  cars.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  cars.castShadow = true;
  cars.frustumCulled = false;
  cars.count = 0;
  for (let i = 0; i < MAX_CARS; i++) cars.setColorAt(i, tmpColor.set(COLORS.car));
  scene.add(cars);

  leaderMarker = new THREE.Mesh(new THREE.ConeGeometry(4, 9, 4),
    new THREE.MeshStandardMaterial({ color: COLORS.leader, emissive: 0x664d00 }));
  leaderMarker.rotation.x = Math.PI;
  scene.add(leaderMarker);
}

function buildSensors() {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(16 * 6), 3));
  sensorLines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0xff7a3c }));
  sensorLines.frustumCulled = false;
  scene.add(sensorLines);
  sensorDots = new THREE.InstancedMesh(new THREE.SphereGeometry(1.8, 8, 6),
    new THREE.MeshBasicMaterial({ color: 0xff7a3c }), 16);
  sensorDots.frustumCulled = false;
  scene.add(sensorDots);
}

// ------------------------------------------------------------------ actualización por cuadro

function lerpAngle(a, b, t) {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

function update(frame, geo) {
  if (!renderer) return;
  if (!frame || !frame.track || !geo) {
    cars.count = 0; leaderMarker.visible = false; sensorLines.visible = false; sensorDots.count = 0;
    controls.update();
    renderer.render(scene, camera);
    return;
  }
  if (frame.track !== trackKey) setTrack(frame.track, geo);

  // Interpolación: dibujamos entre la foto anterior y la actual para que se vea fluido
  if (frame !== cur) {
    const restart = !cur || frame.cars.length !== cur.cars.length || frame.time < cur.time ||
                    frame.track !== cur.track;
    prev = restart ? frame : cur;
    cur = frame;
    curAt = performance.now();
  }
  const t = Math.min(1, (performance.now() - curAt) / (1000 / 30));
  const P = prev.cars, Cc = cur.cars;
  const racerColors = cur.racers ? cur.racers.map((r) => r.color) : null;

  let leaderPos = null, leaderAng = 0, leaderY = 0;
  cars.count = Cc.length;
  for (let i = 0; i < Cc.length; i++) {
    const [x1, y1, a1, s, h1 = 0] = Cc[i];
    const [x0, y0, a0, , h0 = h1] = P[i] || Cc[i];
    const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t, a = lerpAngle(a0, a1, t);
    const h = yOf(h0 + (h1 - h0) * t) + ROAD_LIFT;
    const isLeader = i === cur.leader;
    const visible = s !== 0 || (cur.mode === "manual" && isLeader);
    tmpObj.position.set(x, h, y);
    tmpObj.rotation.set(0, -a, 0);
    tmpObj.scale.setScalar(visible ? 1 : 0);
    tmpObj.updateMatrix();
    cars.setMatrixAt(i, tmpObj.matrix);
    const color = racerColors ? racerColors[i]
      : isLeader ? COLORS.leader : s === 2 ? COLORS.finished : COLORS.car;
    cars.setColorAt(i, tmpColor.set(color));
    if (isLeader) { leaderPos = [x, y]; leaderAng = a; leaderY = h; }
  }
  cars.instanceMatrix.needsUpdate = true;
  cars.instanceColor.needsUpdate = true;

  // Marcador y sensores del líder
  const leaderAlive = Cc[cur.leader] && Cc[cur.leader][3] === 1;
  leaderMarker.visible = !!leaderPos && (leaderAlive || cur.mode === "manual");
  if (leaderPos) {
    leaderMarker.position.set(leaderPos[0], leaderY + 22 + Math.sin(performance.now() / 250) * 1.5, leaderPos[1]);
    leaderMarker.rotation.y += 0.03;
  }
  sensorLines.visible = leaderAlive;
  sensorDots.count = leaderAlive ? cur.sensor_angles.length : 0;
  if (leaderAlive) {
    const arr = sensorLines.geometry.attributes.position.array;
    const sy = leaderY + 4;
    cur.sensor_angles.forEach((deg, k) => {
      const ang = leaderAng + deg * Math.PI / 180, d = cur.sensors[k] * cur.sensor_length;
      const ex = leaderPos[0] + Math.cos(ang) * d, ez = leaderPos[1] + Math.sin(ang) * d;
      arr.set([leaderPos[0], sy, leaderPos[1], ex, sy, ez], k * 6);
      tmpObj.position.set(ex, sy, ez); tmpObj.rotation.set(0, 0, 0); tmpObj.scale.setScalar(1);
      tmpObj.updateMatrix(); sensorDots.setMatrixAt(k, tmpObj.matrix);
    });
    sensorLines.geometry.setDrawRange(0, cur.sensor_angles.length * 2);
    sensorLines.geometry.attributes.position.needsUpdate = true;
    sensorDots.instanceMatrix.needsUpdate = true;
  }

  updateCamera(leaderPos, leaderAng, leaderY);
  renderer.render(scene, camera);
}

// ------------------------------------------------------------------ cámaras

function updateCamera(leaderPos, leaderAng, leaderY) {
  controls.enabled = cameraMode === "free";
  if (cameraMode === "free") {
    controls.update();
  } else {
    const target = leaderPos ? new THREE.Vector3(leaderPos[0], leaderY, leaderPos[1]) : trackCenter.clone();
    const dir = new THREE.Vector3(Math.cos(leaderAng), 0, Math.sin(leaderAng));
    let pos, look, k = 0.08;
    if (cameraMode === "chase" && leaderPos) {
      pos = target.clone().addScaledVector(dir, -70).add(new THREE.Vector3(0, 28, 0));
      look = target.clone().addScaledVector(dir, 40).add(new THREE.Vector3(0, 4, 0));
      k = 0.12;
    } else if (cameraMode === "top") {
      // Altura justa para que quepa toda la pista según el tamaño de la ventana
      const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const height = 1.08 * Math.max(trackSize[1] / 2 / tan, trackSize[0] / 2 / (tan * camera.aspect));
      pos = trackCenter.clone().add(new THREE.Vector3(0, height, 1));
      look = trackCenter.clone();
    } else {   // "tv": cámara alta que sigue al líder desde el borde del circuito
      const away = target.clone().sub(trackCenter).setY(0);
      if (away.lengthSq() < 1) away.set(0, 0, 1);
      away.normalize();
      pos = target.clone().addScaledVector(away, 260).add(new THREE.Vector3(0, 230, 0));
      // que la cámara nunca quede bajo una colina
      if (terrain) pos.y = Math.max(pos.y, yOf(terrain.heightAt(pos.x, pos.z)) + 60);
      look = target.clone();
      k = 0.05;
    }
    // Suavizado independiente de los FPS: k es "cuánto se acerca por cuadro a 60 fps"
    const now = performance.now();
    const dt = Math.min(0.25, (now - (lastCamAt || now)) / 1000);
    lastCamAt = now;
    const smooth = (kk) => 1 - Math.pow(1 - kk, dt * 60);
    if (camPos.lengthSq() === 0) { camPos.copy(pos); camLook.copy(look); }
    camPos.lerp(pos, smooth(k));
    camLook.lerp(look, smooth(cameraMode === "tv" ? 0.15 : k * 1.5));
    camera.position.copy(camPos);
    camera.lookAt(camLook);
    controls.target.copy(camLook);   // al pasar a "libre" se parte de aquí
  }
  // El sol (y su sombra) acompaña a lo que se está mirando
  const focus = controls.target;
  sun.target.position.copy(focus);
  sun.position.copy(focus).add(new THREE.Vector3(600, 1800, 400));
  const shadow = cameraMode === "top" ? Math.max(...trackSize) * 0.6 : 900;
  if (sun.shadow.camera.right !== shadow) {
    Object.assign(sun.shadow.camera, { left: -shadow, right: shadow, top: shadow, bottom: -shadow });
    sun.shadow.camera.updateProjectionMatrix();
  }
}

function setCamera(mode) {
  cameraMode = mode;
  localStorage.setItem("cam3d", mode);
  if (mode === "free") controls.target.copy(camLook.lengthSq() ? camLook : trackCenter);
}

window.View3D = {
  ready: true, mount, update, setCamera, resize,
  get cameraMode() { return cameraMode; },
  // Para depurar desde la consola del navegador: View3D.debug.camera, View3D.debug.controls
  get debug() { return { camera, controls, scene }; },
};
window.dispatchEvent(new Event("view3d-ready"));
