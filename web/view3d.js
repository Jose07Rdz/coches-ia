// Vista 3D con Three.js. Recibe las mismas "fotos" que la vista 2D (x, y, ángulo de cada coche)
// y las dibuja en 3D. Unidades: 1 unidad = 1 píxel de la pista 2D; el eje Y es "arriba".
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const COLORS = {
  car: 0x38bdf8, leader: 0xfacc15, finished: 0x22c55e,   // misma paleta que la vista 2D
  asphalt: 0x3a3b42, grass: 0x3d8b47, wall: 0xe8e8e8, sky: 0x9cc7ee,
};
const MAX_CARS = 400;
const ROAD_Y = 0.6;

let renderer, scene, camera, controls, container;
let trackGroup = null, trackKey = null, trackGeo = null, trackCenter = new THREE.Vector3(550, 0, 400);
let trackSize = [1100, 800];
let cars, sensorLines, sensorDots, leaderMarker;
let cameraMode = localStorage.getItem("cam3d") || "tv";
let prev = null, cur = null, curAt = 0;
const camPos = new THREE.Vector3(), camLook = new THREE.Vector3();
let lastCamAt = 0;
const tmpObj = new THREE.Object3D(), tmpColor = new THREE.Color();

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
  scene.fog = new THREE.Fog(COLORS.sky, 1400, 3200);

  camera = new THREE.PerspectiveCamera(50, 1, 1, 9000);
  camera.position.set(550, 700, 1150);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(trackCenter);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 40;
  controls.maxDistance = 2500;

  scene.add(new THREE.HemisphereLight(0xdff0ff, 0x3a5a30, 1.1));
  const sun = new THREE.DirectionalLight(0xfff2dd, 2.2);
  sun.position.set(300, 900, 200);
  sun.target.position.copy(trackCenter);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -750, right: 750, top: 750, bottom: -750, near: 100, far: 2000 });
  sun.shadow.bias = -0.0005;
  scene.add(sun, sun.target);

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(8000, 8000),
    new THREE.MeshStandardMaterial({ map: grassTexture(), roughness: 1 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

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
  t.repeat.set(40, 40);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ------------------------------------------------------------------ pista

const v3 = (p, y = ROAD_Y) => new THREE.Vector3(p[0], y, p[1]);

function ribbon(A, B, y, colorFn) {
  // Malla entre dos bordes cerrados A[i] y B[i]
  const n = A.length, pos = [], col = [], idx = [];
  for (let i = 0; i < n; i++) {
    pos.push(A[i][0], y, A[i][1], B[i][0], y, B[i][1]);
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

function wall(border, h, colorFn) {
  // Barrera vertical a lo largo de un borde
  const n = border.length, pos = [], col = [], idx = [];
  for (let i = 0; i < n; i++) {
    pos.push(border[i][0], 0, border[i][1], border[i][0], h, border[i][1]);
    const c = colorFn(i);
    col.push(...c, ...c);
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, a = 2 * i, b = 2 * i + 1, c = 2 * j, d = 2 * j + 1;
    idx.push(a, c, b, b, c, d);   // el material es de doble cara
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

function seededRandom(seed) {
  let s = 0;
  for (const ch of seed) s = (s * 31 + ch.charCodeAt(0)) >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

function setTrack(key, geo) {
  if (trackGroup) {
    scene.remove(trackGroup);
    trackGroup.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
  }
  trackKey = key; trackGeo = geo;
  trackGroup = new THREE.Group();
  const { left: L, right: R, center: C } = geo;

  // Asfalto
  const road = new THREE.Mesh(ribbon(L, R, ROAD_Y),
    new THREE.MeshStandardMaterial({ color: COLORS.asphalt, roughness: 0.92, side: THREE.DoubleSide }));
  road.receiveShadow = true;
  trackGroup.add(road);

  // Pianos (kerbs) rojo y blanco pegados a cada borde
  const kerbMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, side: THREE.DoubleSide });
  const kerbColor = (i) => (i % 2 ? [0.85, 0.1, 0.12] : [0.95, 0.95, 0.95]);
  for (const B of [L, R]) {
    const k = new THREE.Mesh(ribbon(B, offset(B, C, 5), ROAD_Y + 0.15, kerbColor), kerbMat);
    k.receiveShadow = true;
    trackGroup.add(k);
  }

  // Barreras
  const wallMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6, side: THREE.DoubleSide });
  const wallColor = (i) => (Math.floor(i / 3) % 2 ? [0.92, 0.92, 0.92] : [0.18, 0.35, 0.8]);
  for (const B of [L, R]) {
    const m = new THREE.Mesh(wall(offset(B, C, -3), 7, wallColor), wallMat);
    m.castShadow = true; m.receiveShadow = true;
    trackGroup.add(m);
  }

  // Línea de meta a cuadros + arco
  const a = L[0], b = R[0], dx = b[0] - a[0], dy = b[1] - a[1], width = Math.hypot(dx, dy);
  const ang = Math.atan2(dy, dx);
  const flag = new THREE.Mesh(new THREE.PlaneGeometry(width, 8),
    new THREE.MeshStandardMaterial({ map: checkerTexture(), roughness: 0.8 }));
  flag.rotation.x = -Math.PI / 2;
  flag.rotation.z = -ang;
  flag.position.set((a[0] + b[0]) / 2, ROAD_Y + 0.2, (a[1] + b[1]) / 2);
  trackGroup.add(flag);
  const gantryMat = new THREE.MeshStandardMaterial({ color: 0x2b2d33, metalness: 0.3, roughness: 0.5 });
  for (const p of [offset([a], [[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]], -6)[0],
                   offset([b], [[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]], -6)[0]]) {
    const post = new THREE.Mesh(new THREE.BoxGeometry(3, 40, 3), gantryMat);
    post.position.set(p[0], 20, p[1]);
    post.castShadow = true;
    trackGroup.add(post);
  }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(width + 18, 7, 4),
    new THREE.MeshStandardMaterial({ map: checkerTexture(true), roughness: 0.6 }));
  beam.position.set((a[0] + b[0]) / 2, 40, (a[1] + b[1]) / 2);
  beam.rotation.y = -ang;
  beam.castShadow = true;
  trackGroup.add(beam);

  // Árboles alrededor (siempre los mismos para cada pista)
  trackGroup.add(trees(key, C, geo.width));

  scene.add(trackGroup);

  // Centro de la pista (para las cámaras)
  const xs = [...L, ...R].map((p) => p[0]), ys = [...L, ...R].map((p) => p[1]);
  trackCenter.set((Math.min(...xs) + Math.max(...xs)) / 2, 0, (Math.min(...ys) + Math.max(...ys)) / 2);
  trackSize = [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)];
  controls.target.copy(trackCenter);
  prev = cur = null;
}

function checkerTexture(small = false) {
  const c = document.createElement("canvas");
  c.width = 128; c.height = small ? 16 : 16;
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

function trees(key, center, width) {
  const rand = seededRandom(key);
  const spots = [];
  const minD = width / 2 + 28;
  for (let tries = 0; tries < 1500 && spots.length < 170; tries++) {
    const x = -200 + rand() * 1500, z = -150 + rand() * 1100;
    let ok = true;
    for (let i = 0; i < center.length; i += 2) {
      if (Math.hypot(center[i][0] - x, center[i][1] - z) < minD) { ok = false; break; }
    }
    if (ok) spots.push([x, z, 0.7 + rand() * 0.8]);
  }
  const group = new THREE.Group();
  const trunk = new THREE.InstancedMesh(new THREE.CylinderGeometry(2, 2.5, 12, 6),
    new THREE.MeshStandardMaterial({ color: 0x6b4a2b, roughness: 1 }), spots.length);
  const crown = new THREE.InstancedMesh(new THREE.ConeGeometry(11, 30, 7),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9, flatShading: true }), spots.length);
  spots.forEach(([x, z, s], i) => {
    tmpObj.position.set(x, 6 * s, z); tmpObj.rotation.set(0, 0, 0); tmpObj.scale.setScalar(s);
    tmpObj.updateMatrix(); trunk.setMatrixAt(i, tmpObj.matrix);
    tmpObj.position.set(x, (12 + 14) * s, z);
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

  let leaderPos = null, leaderAng = 0;
  cars.count = Cc.length;
  for (let i = 0; i < Cc.length; i++) {
    const [x1, y1, a1, s] = Cc[i];
    const [x0, y0, a0] = P[i] || Cc[i];
    const x = x0 + (x1 - x0) * t, y = y0 + (y1 - y0) * t, a = lerpAngle(a0, a1, t);
    const isLeader = i === cur.leader;
    const visible = s !== 0 || (cur.mode === "manual" && isLeader);
    tmpObj.position.set(x, ROAD_Y, y);
    tmpObj.rotation.set(0, -a, 0);
    tmpObj.scale.setScalar(visible ? 1 : 0);
    tmpObj.updateMatrix();
    cars.setMatrixAt(i, tmpObj.matrix);
    const color = racerColors ? racerColors[i]
      : isLeader ? COLORS.leader : s === 2 ? COLORS.finished : COLORS.car;
    cars.setColorAt(i, tmpColor.set(color));
    if (isLeader) { leaderPos = [x, y]; leaderAng = a; }
  }
  cars.instanceMatrix.needsUpdate = true;
  cars.instanceColor.needsUpdate = true;

  // Marcador y sensores del líder
  const leaderAlive = Cc[cur.leader] && Cc[cur.leader][3] === 1;
  leaderMarker.visible = !!leaderPos && (leaderAlive || cur.mode === "manual");
  if (leaderPos) {
    leaderMarker.position.set(leaderPos[0], 22 + Math.sin(performance.now() / 250) * 1.5, leaderPos[1]);
    leaderMarker.rotation.y += 0.03;
  }
  sensorLines.visible = leaderAlive;
  sensorDots.count = leaderAlive ? cur.sensor_angles.length : 0;
  if (leaderAlive) {
    const arr = sensorLines.geometry.attributes.position.array;
    cur.sensor_angles.forEach((deg, k) => {
      const ang = leaderAng + deg * Math.PI / 180, d = cur.sensors[k] * cur.sensor_length;
      const ex = leaderPos[0] + Math.cos(ang) * d, ez = leaderPos[1] + Math.sin(ang) * d;
      arr.set([leaderPos[0], 4, leaderPos[1], ex, 4, ez], k * 6);
      tmpObj.position.set(ex, 4, ez); tmpObj.rotation.set(0, 0, 0); tmpObj.scale.setScalar(1);
      tmpObj.updateMatrix(); sensorDots.setMatrixAt(k, tmpObj.matrix);
    });
    sensorLines.geometry.setDrawRange(0, cur.sensor_angles.length * 2);
    sensorLines.geometry.attributes.position.needsUpdate = true;
    sensorDots.instanceMatrix.needsUpdate = true;
  }

  updateCamera(leaderPos, leaderAng);
  renderer.render(scene, camera);
}

// ------------------------------------------------------------------ cámaras

function updateCamera(leaderPos, leaderAng) {
  controls.enabled = cameraMode === "free";
  if (cameraMode === "free") { controls.update(); return; }

  const target = leaderPos ? new THREE.Vector3(leaderPos[0], 0, leaderPos[1]) : trackCenter.clone();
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
  camLook.lerp(look, smooth(cameraMode === "tv" ? 0.15 : k * 1.5));   // la TV apunta rápido al líder
  camera.position.copy(camPos);
  camera.lookAt(camLook);
  controls.target.copy(camLook);   // al pasar a "libre" se parte de aquí
}

function setCamera(mode) {
  cameraMode = mode;
  localStorage.setItem("cam3d", mode);
  if (mode === "free") controls.target.copy(camLook.lengthSq() ? camLook : trackCenter);
}

window.View3D = { ready: true, mount, update, setCamera, resize, get cameraMode() { return cameraMode; } };
window.dispatchEvent(new Event("view3d-ready"));
