/**
 * Drosophila Connectome Neuro-Robotics Laboratory — Frontend Controller
 * Handles Window 1 (2D Arena), Window 2 (3D Connectome & Inspector), Window 3 (Timeline),
 * Window 4 (Learning & Teleop), Window 5 (Affect), and Window 6 (Lifecycle & Checkpoints).
 */

"use strict";

// Global state exposed for browser instrumentation and telemetry continuity
let latestState = null;
let selectedFeedbackMag = 1.00;
let selectedNeuropil = "all";
let inspectedFlywireId = "720575940644438551";

const arenaCanvas = document.getElementById("arenaCanvas");
const arenaCtx = arenaCanvas ? arenaCanvas.getContext("2d") : null;

const arenaCamera = {
  x: 0.0,              // Camera focal center X in world meters
  y: -6.0,             // Camera focal center Y in world meters
  scale: 16.0,         // Pixels per meter
  minScale: 2.0,
  maxScale: 120.0,
  followRobot: true,
  isDragging: false,
  dragStartX: 0,
  dragStartY: 0,
  camStartX: 0,
  camStartY: 0,
  layers: {
    rays: true,
    hits: true,
    trail: true,
    grid: true,
    walls: true,
    footprint: true,
  },
};

function setElText(id, txt) {
  const el = document.getElementById(id);
  if (el) el.textContent = String(txt);
}

function updateFollowBtnUI() {
  const btn = document.getElementById("btnFollowRobot");
  const modeHud = document.getElementById("hudMode");
  if (btn) {
    btn.textContent = arenaCamera.followRobot ? "Follow: ON" : "Follow: OFF";
    btn.classList.toggle("active", arenaCamera.followRobot);
  }
  if (modeHud) {
    modeHud.textContent = arenaCamera.followRobot ? "Follow: ON" : "Free Pan";
  }
}

function arenaZoomIn() {
  arenaCamera.scale = Math.min(arenaCamera.maxScale, arenaCamera.scale * 1.25);
  setElText("hudScale", arenaCamera.scale.toFixed(1));
  drawArena(latestState);
}

function arenaZoomOut() {
  arenaCamera.scale = Math.max(arenaCamera.minScale, arenaCamera.scale / 1.25);
  setElText("hudScale", arenaCamera.scale.toFixed(1));
  drawArena(latestState);
}

function worldToScreen(xw, yw) {
  const dpr = window.devicePixelRatio || 1;
  const w = arenaCanvas ? (arenaCanvas.width / dpr) : 600;
  const h = arenaCanvas ? (arenaCanvas.height / dpr) : 300;
  return {
    x: (w / 2) + (xw - arenaCamera.x) * arenaCamera.scale,
    y: (h / 2) - (yw - arenaCamera.y) * arenaCamera.scale,
  };
}

function screenToWorld(xs, ys) {
  const dpr = window.devicePixelRatio || 1;
  const w = arenaCanvas ? (arenaCanvas.width / dpr) : 600;
  const h = arenaCanvas ? (arenaCanvas.height / dpr) : 300;
  return {
    x: arenaCamera.x + (xs - w / 2) / arenaCamera.scale,
    y: arenaCamera.y - (ys - h / 2) / arenaCamera.scale,
  };
}

function arenaResetView() {
  arenaCamera.x = 0.0;
  arenaCamera.y = -6.0;
  arenaCamera.scale = 16.0;
  arenaCamera.followRobot = true;
  updateFollowBtnUI();
  setElText("hudScale", arenaCamera.scale.toFixed(1));
  drawArena(latestState);
}

function arenaCenterRobot() {
  if (latestState) {
    arenaCamera.x = (latestState.x !== undefined) ? latestState.x : 0.0;
    arenaCamera.y = (latestState.y !== undefined) ? latestState.y : -6.0;
  }
  drawArena(latestState);
}

function arenaToggleFollow(forceState) {
  arenaCamera.followRobot = (forceState !== undefined) ? Boolean(forceState) : !arenaCamera.followRobot;
  if (arenaCamera.followRobot && latestState) {
    arenaCamera.x = (latestState.x !== undefined) ? latestState.x : 0.0;
    arenaCamera.y = (latestState.y !== undefined) ? latestState.y : -6.0;
  }
  updateFollowBtnUI();
  drawArena(latestState);
}

function arenaFitArena() {
  if (!arenaCanvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = arenaCanvas.width / dpr;
  const h = arenaCanvas.height / dpr;
  arenaCamera.x = 0.0;
  arenaCamera.y = 0.0;
  const arenaSpan = 22.0; // 20m arena + 2m margin
  const fitScale = Math.min((w - 40) / arenaSpan, (h - 40) / arenaSpan);
  arenaCamera.scale = Math.max(arenaCamera.minScale, Math.min(arenaCamera.maxScale, fitScale));
  arenaCamera.followRobot = false;
  updateFollowBtnUI();
  setElText("hudScale", arenaCamera.scale.toFixed(1));
  drawArena(latestState);
}

function arenaToggleLayer(layerName) {
  if (arenaCamera.layers[layerName] === undefined) return;
  arenaCamera.layers[layerName] = !arenaCamera.layers[layerName];
  const btnId = "btnLayer" + layerName.charAt(0).toUpperCase() + layerName.slice(1);
  const btn = document.getElementById(btnId);
  if (btn) btn.classList.toggle("active", arenaCamera.layers[layerName]);
  drawArena(latestState);
}

if (arenaCanvas) {
  arenaCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const dpr = window.devicePixelRatio || 1;
    const rect = arenaCanvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;
    const w = arenaCanvas.width / dpr;
    const h = arenaCanvas.height / dpr;
    const cx = w / 2;
    const cy = h / 2;

    const worldX = arenaCamera.x + (mouseX - cx) / arenaCamera.scale;
    const worldY = arenaCamera.y - (mouseY - cy) / arenaCamera.scale;

    const zoomFactor = e.deltaY < 0 ? 1.15 : (1.0 / 1.15);
    const newScale = Math.max(arenaCamera.minScale, Math.min(arenaCamera.maxScale, arenaCamera.scale * zoomFactor));

    arenaCamera.x = worldX - (mouseX - cx) / newScale;
    arenaCamera.y = worldY + (mouseY - cy) / newScale;
    arenaCamera.scale = newScale;

    setElText("hudScale", arenaCamera.scale.toFixed(1));
    drawArena(latestState);
  }, { passive: false });

  arenaCanvas.addEventListener("pointerdown", (e) => {
    arenaCamera.isDragging = true;
    arenaCamera.dragStartX = e.clientX;
    arenaCamera.dragStartY = e.clientY;
    arenaCamera.camStartX = arenaCamera.x;
    arenaCamera.camStartY = arenaCamera.y;
    arenaCanvas.style.cursor = "grabbing";
    try { arenaCanvas.setPointerCapture(e.pointerId); } catch (_) {}
  });

  arenaCanvas.addEventListener("pointermove", (e) => {
    if (!arenaCamera.isDragging) return;
    const dx = e.clientX - arenaCamera.dragStartX;
    const dy = e.clientY - arenaCamera.dragStartY;

    if (Math.hypot(dx, dy) > 4 && arenaCamera.followRobot) {
      arenaCamera.followRobot = false;
      updateFollowBtnUI();
    }

    arenaCamera.x = arenaCamera.camStartX - dx / arenaCamera.scale;
    arenaCamera.y = arenaCamera.camStartY + dy / arenaCamera.scale;
    drawArena(latestState);
  });

  function stopArenaDrag(e) {
    if (arenaCamera.isDragging) {
      arenaCamera.isDragging = false;
      arenaCanvas.style.cursor = "grab";
      try { arenaCanvas.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  }
  arenaCanvas.addEventListener("pointerup", stopArenaDrag);
  arenaCanvas.addEventListener("pointerleave", stopArenaDrag);
  arenaCanvas.addEventListener("pointercancel", stopArenaDrag);

  arenaCanvas.addEventListener("dblclick", (e) => {
    const dpr = window.devicePixelRatio || 1;
    const rect = arenaCanvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;
    const w = arenaCanvas.width / dpr;
    const h = arenaCanvas.height / dpr;
    const clickedWorldX = arenaCamera.x + (mouseX - w / 2) / arenaCamera.scale;
    const clickedWorldY = arenaCamera.y - (mouseY - h / 2) / arenaCamera.scale;

    const rx = latestState ? (latestState.x ?? 0.0) : 0.0;
    const ry = latestState ? (latestState.y ?? -6.0) : -6.0;
    if (Math.hypot(clickedWorldX - rx, clickedWorldY - ry) < 2.0) {
      arenaCamera.x = rx;
      arenaCamera.y = ry;
      arenaCamera.followRobot = true;
      updateFollowBtnUI();
    } else {
      arenaCamera.x = clickedWorldX;
      arenaCamera.y = clickedWorldY;
    }
    drawArena(latestState);
  });

  window.addEventListener("keydown", (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA")) return;
    const key = e.key.toLowerCase();
    if (key === "+" || key === "=") arenaZoomIn();
    else if (key === "-" || key === "_") arenaZoomOut();
    else if (key === "f") arenaToggleFollow();
    else if (key === "c") arenaCenterRobot();
    else if (key === "r") arenaResetView();
    else if (key === "a") arenaFitArena();
  });
}

// ---------------------------------------------------------------------------
// Window 3: Timeline Strip Chart State & Resize Management
// ---------------------------------------------------------------------------
const timelineCanvas = document.getElementById("timelineCanvas");
const timeCtx = timelineCanvas ? timelineCanvas.getContext("2d") : null;
const timelineHistory = [];

function resizeCanvases() {
  const dpr = window.devicePixelRatio || 1;
  if (arenaCanvas && arenaCanvas.clientWidth > 0 && arenaCanvas.clientHeight > 0) {
    arenaCanvas.width = Math.round(arenaCanvas.clientWidth * dpr);
    arenaCanvas.height = Math.round(arenaCanvas.clientHeight * dpr);
    drawArena(latestState);
  }
  if (timelineCanvas && timelineCanvas.clientWidth > 0 && timelineCanvas.clientHeight > 0) {
    timelineCanvas.width = Math.round(timelineCanvas.clientWidth * dpr);
    timelineCanvas.height = Math.round(timelineCanvas.clientHeight * dpr);
    drawTimeline();
  }
}
window.addEventListener("resize", resizeCanvases);

// ---------------------------------------------------------------------------
// Window 2: Three.js 3D Whole-Brain Connectome Viewer
// ---------------------------------------------------------------------------
const viewerContainer = document.getElementById("viewer3dContainer");
let scene, camera, renderer, pointsMesh, spikePointsMesh;
let rawCoords = null;       // Float32Array [x, y, z, neuropil_id] * 138639
let activeSpikesList = [];  // {x, y, z, intensity}
let controls = null;
let markerMesh = null;
let viewerResizeObserver = null;

class SimpleOrbitControls {
  constructor(cam, dom) {
    this.camera = cam;
    this.dom = dom;
    this.target = new THREE.Vector3(0, 0, 0);
    this.radius = 290;
    this.theta = 0.35;
    this.phi = 1.15;
    this.isDragging = false;
    this.isPanning = false;
    this.prev = { x: 0, y: 0 };
    this.downPos = { x: 0, y: 0 };

    this.dom.addEventListener("mousedown", (e) => {
      this.downPos = { x: e.clientX, y: e.clientY };
      if (e.button === 2 || e.shiftKey) this.isPanning = true;
      else this.isDragging = true;
      this.prev = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging && !this.isPanning) return;
      const dx = e.clientX - this.prev.x;
      const dy = e.clientY - this.prev.y;
      this.prev = { x: e.clientX, y: e.clientY };

      if (this.isDragging) {
        this.theta -= dx * 0.008;
        this.phi = Math.max(0.1, Math.min(Math.PI - 0.1, this.phi + dy * 0.008));
      } else if (this.isPanning) {
        const factor = this.radius * 0.0016;
        const fwd = new THREE.Vector3().subVectors(this.target, this.camera.position).normalize();
        const right = new THREE.Vector3().crossVectors(fwd, this.camera.up).normalize();
        const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
        this.target.addScaledVector(right, -dx * factor);
        this.target.addScaledVector(up, dy * factor);
      }
      this.update();
    });
    window.addEventListener("mouseup", () => {
      this.isDragging = false;
      this.isPanning = false;
    });
    this.dom.addEventListener("wheel", (e) => {
      e.preventDefault();
      const zoom = e.deltaY > 0 ? 1.08 : 0.92;
      this.radius = Math.max(30, Math.min(600, this.radius * zoom));
      this.update();
    }, { passive: false });
    this.dom.addEventListener("contextmenu", (e) => e.preventDefault());
    this.update();
  }

  update() {
    this.camera.position.x = this.target.x + this.radius * Math.sin(this.phi) * Math.sin(this.theta);
    this.camera.position.y = this.target.y + this.radius * Math.cos(this.phi);
    this.camera.position.z = this.target.z + this.radius * Math.sin(this.phi) * Math.cos(this.theta);
    this.camera.lookAt(this.target);
  }

  focusOn(x, y, z, dist = 80) {
    this.target.set(x, y, z);
    this.radius = dist;
    this.update();
  }
}

const NEUROPIL_PALETTE = {
  1: [0.12, 0.72, 0.98], // OL_L
  2: [0.12, 0.95, 0.88], // OL_R
  3: [0.98, 0.78, 0.12], // CX
  4: [0.75, 0.38, 0.96], // AL_JO
  5: [0.97, 0.40, 0.24], // SEZ
  6: [0.15, 0.95, 0.46], // DN
  7: [0.42, 0.50, 0.65], // CB
};

function init3DViewer() {
  if (!viewerContainer) return;
  if (typeof THREE === "undefined") {
    const errEl = document.createElement("div");
    errEl.style.color = "#fb7185";
    errEl.style.padding = "20px";
    errEl.textContent = "WebGL Three.js library (/static/three.min.js) could not be loaded.";
    viewerContainer.appendChild(errEl);
    return;
  }

  const width = Math.max(200, viewerContainer.clientWidth);
  const height = Math.max(200, viewerContainer.clientHeight);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d);

  camera = new THREE.PerspectiveCamera(45, width / height, 1, 1500);
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  viewerContainer.appendChild(renderer.domElement);

  controls = new SimpleOrbitControls(camera, renderer.domElement);

  // Target Inspection Marker Ring
  const ringGeo = new THREE.RingGeometry(3.0, 4.0, 24);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, side: THREE.DoubleSide });
  markerMesh = new THREE.Mesh(ringGeo, ringMat);
  markerMesh.position.set(-12, -25, -30);
  scene.add(markerMesh);

  // Anatomical Floor Reference Grid
  const grid = new THREE.GridHelper(300, 20, 0x232c3b, 0x121720);
  grid.position.y = -90;
  scene.add(grid);

  // Click-to-Select Raycasting on 138k Connectome Cloud
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 4.2;
  renderer.domElement.addEventListener("click", (e) => {
    if (!controls || !pointsMesh || !rawCoords) return;
    const distMoved = Math.hypot(e.clientX - controls.downPos.x, e.clientY - controls.downPos.y);
    if (distMoved > 5) return; // Ignore orbit drags
    const rect = renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObject(pointsMesh);
    if (hits && hits.length > 0 && hits[0].index !== undefined) {
      const idx = hits[0].index;
      const inputEl = document.getElementById("neuronSearchInput");
      if (inputEl) inputEl.value = String(idx);
      searchNeuron();
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    viewerResizeObserver = new ResizeObserver(() => {
      if (!renderer || !camera || !viewerContainer) return;
      const w = viewerContainer.clientWidth;
      const h = viewerContainer.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    viewerResizeObserver.observe(viewerContainer);
  }

  loadSpatialAtlas();
  animate3D();
}

async function loadSpatialAtlas() {
  try {
    const resp = await fetch("/api/connectome/spatial_coords_bin");
    if (!resp.ok) throw new Error("Binary coords HTTP " + resp.status);
    const buffer = await resp.arrayBuffer();
    rawCoords = new Float32Array(buffer);
    buildPointCloud(rawCoords);
  } catch (err) {
    console.warn("Unable to load spatial coordinates binary:", err);
  }
}

function disposeMesh(mesh) {
  if (!mesh) return;
  scene.remove(mesh);
  if (mesh.geometry) mesh.geometry.dispose();
  if (mesh.material) mesh.material.dispose();
}

function buildPointCloud(coords) {
  const N = Math.floor(coords.length / 4);
  const positions = new Float32Array(N * 3);
  const colors = new Float32Array(N * 3);

  for (let i = 0; i < N; i++) {
    const x = coords[i * 4];
    const y = coords[i * 4 + 1];
    const z = coords[i * 4 + 2];
    const nid = Math.round(coords[i * 4 + 3]);

    positions[i * 3] = x;
    positions[i * 3 + 1] = z;
    positions[i * 3 + 2] = -y;

    const col = NEUROPIL_PALETTE[nid] || [0.42, 0.50, 0.65];
    colors[i * 3] = col[0];
    colors[i * 3 + 1] = col[1];
    colors[i * 3 + 2] = col[2];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const material = new THREE.PointsMaterial({
    size: 1.6,
    vertexColors: true,
    transparent: true,
    opacity: 0.65,
  });

  disposeMesh(pointsMesh);
  pointsMesh = new THREE.Points(geometry, material);
  scene.add(pointsMesh);

  // Active Spike Overlay Buffer
  const maxSpikes = 400;
  const spikeGeo = new THREE.BufferGeometry();
  spikeGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(maxSpikes * 3), 3));
  spikeGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(maxSpikes * 3), 3));
  spikeGeo.setDrawRange(0, 0);

  const spikeMat = new THREE.PointsMaterial({
    size: 4.8,
    vertexColors: true,
    transparent: true,
    opacity: 0.95,
  });
  disposeMesh(spikePointsMesh);
  spikePointsMesh = new THREE.Points(spikeGeo, spikeMat);
  scene.add(spikePointsMesh);
}

function animate3D() {
  requestAnimationFrame(animate3D);
  if (!renderer || !scene || !camera) return;

  if (markerMesh) {
    markerMesh.rotation.z += 0.02;
    markerMesh.lookAt(camera.position);
  }

  if (spikePointsMesh) {
    const posAttr = spikePointsMesh.geometry.attributes.position;
    const colAttr = spikePointsMesh.geometry.attributes.color;
    let count = 0;
    for (let i = activeSpikesList.length - 1; i >= 0; i--) {
      const sp = activeSpikesList[i];
      sp.intensity *= 0.90;
      if (sp.intensity < 0.05) {
        activeSpikesList.splice(i, 1);
        continue;
      }
      if (count < 400) {
        posAttr.setXYZ(count, sp.x, sp.z, -sp.y);
        colAttr.setXYZ(count, 1.0 * sp.intensity, 0.95 * sp.intensity, 0.3 * sp.intensity);
        count++;
      }
    }
    spikePointsMesh.geometry.setDrawRange(0, count);
    if (count > 0) {
      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
    }
  }

  renderer.render(scene, camera);
}

function registerLiveSpike(x, y, z) {
  if (activeSpikesList.length >= 600) {
    activeSpikesList.shift();
  }
  activeSpikesList.push({ x: x, y: y, z: z, intensity: 1.0 });
}

function setNeuropilFilter(filterName, btnEl) {
  selectedNeuropil = filterName;
  document.querySelectorAll(".btn-layer").forEach(b => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  if (!rawCoords || !pointsMesh) return;

  const N = Math.floor(rawCoords.length / 4);
  const colors = pointsMesh.geometry.attributes.color.array;

  for (let i = 0; i < N; i++) {
    const nid = Math.round(rawCoords[i * 4 + 3]);
    let visible = true;
    if (filterName === "optic") visible = (nid === 1 || nid === 2);
    else if (filterName === "cx") visible = (nid === 3);
    else if (filterName === "sez") visible = (nid === 5);
    else if (filterName === "motor") visible = (nid === 6);

    const col = NEUROPIL_PALETTE[nid] || [0.42, 0.50, 0.65];
    const alpha = visible ? 1.0 : 0.08;
    colors[i * 3] = col[0] * alpha;
    colors[i * 3 + 1] = col[1] * alpha;
    colors[i * 3 + 2] = col[2] * alpha;
  }
  pointsMesh.geometry.attributes.color.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// REST API Controls
// ---------------------------------------------------------------------------
async function requestSleep() {
  try {
    await fetch("/api/lifecycle/sleep", { method: "POST" });
    updateLifecycleBadge("ASLEEP");
    fetchState();
  } catch (err) {
    console.error("Sleep request error:", err);
  }
}

async function requestWake() {
  try {
    await fetch("/api/lifecycle/wake", { method: "POST" });
    updateLifecycleBadge("AWAKE");
    fetchState();
  } catch (err) {
    console.error("Wake request error:", err);
  }
}

async function setControlMode(mode) {
  try {
    await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state: mode }),
    });
    const btnAuto = document.getElementById("btnAuto");
    const btnTeach = document.getElementById("btnTeach");
    if (btnAuto) btnAuto.classList.toggle("active", mode === "auto");
    if (btnTeach) btnTeach.classList.toggle("active", mode === "teach");
    fetchState();
  } catch (err) {
    console.error("Control mode update failed:", err);
  }
}

async function sendTeleop(command) {
  try {
    await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ command: command }),
    });
    const btnAuto = document.getElementById("btnAuto");
    const btnTeach = document.getElementById("btnTeach");
    if (btnAuto) btnAuto.classList.remove("active");
    if (btnTeach) btnTeach.classList.add("active");
    fetchState();
  } catch (err) {
    console.error("Teleop command failed:", err);
  }
}

function setMag(mag, btnEl) {
  selectedFeedbackMag = mag;
  document.querySelectorAll(".mag-btn").forEach(b => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
}

async function sendReward() {
  const input = document.getElementById("reinforceNote");
  const note = (input && input.value.trim()) ? input.value.trim() : "Manual appetitive reward";
  try {
    await fetch("/api/learning/reward", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ magnitude: selectedFeedbackMag, note: note }),
    });
    if (input) input.value = "";
    fetchState();
  } catch (err) {
    console.error("Reward post failed:", err);
  }
}

async function sendPunish() {
  const input = document.getElementById("reinforceNote");
  const note = (input && input.value.trim()) ? input.value.trim() : "Manual aversive punishment";
  try {
    await fetch("/api/learning/punish", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ magnitude: selectedFeedbackMag, note: note }),
    });
    if (input) input.value = "";
    fetchState();
  } catch (err) {
    console.error("Punish post failed:", err);
  }
}

async function resetLearningState() {
  try {
    await fetch("/api/learning/reset", { method: "POST" });
    fetchState();
  } catch (err) {
    console.error("Learning reset failed:", err);
  }
}

async function consolidateMemory() {
  try {
    await fetch("/api/memory/consolidate", { method: "POST" });
    fetchState();
  } catch (err) {
    console.error("Memory consolidation failed:", err);
  }
}

function selectLandmark(flywireId) {
  if (!flywireId) return;
  const inputEl = document.getElementById("neuronSearchInput");
  if (inputEl) inputEl.value = flywireId;
  searchNeuron();
}

function renderSynapseRows(containerId, list, prefix, emptyMessage, accentColor) {
  const container = document.getElementById(containerId);
  if (!container) return;
  container.replaceChildren();

  if (!Array.isArray(list) || list.length === 0) {
    const emptyEl = document.createElement("span");
    emptyEl.className = "syn-empty";
    emptyEl.textContent = emptyMessage;
    container.appendChild(emptyEl);
    return;
  }

  for (const syn of list) {
    const row = document.createElement("div");
    row.className = "syn-row";

    const nameSpan = document.createElement("span");
    const fidStr = String(syn.flywire_id ?? "");
    if (fidStr) nameSpan.title = fidStr;
    nameSpan.textContent = String(syn.name || fidStr || "Unknown");

    const weightSpan = document.createElement("span");
    weightSpan.style.color = accentColor;
    const wNum = Number(syn.weight ?? 0);
    weightSpan.textContent = `${prefix}${Number.isFinite(wNum) ? wNum.toFixed(2) : syn.weight}`;

    row.appendChild(nameSpan);
    row.appendChild(weightSpan);
    container.appendChild(row);
  }
}

async function searchNeuron() {
  const inputEl = document.getElementById("neuronSearchInput");
  const q = inputEl ? inputEl.value.trim() : "";
  if (!q) return;

  try {
    const res = await fetch("/api/neuron/" + encodeURIComponent(q));
    const data = await res.json();
    if (!res.ok || data.error) {
      setElText("insId", "NOT FOUND");
      setElText("insName", q);
      setElText("insGroup", "--");
      setElText("insVoltage", "--");
      setElText("insRole", data.error || "Neuron query returned HTTP " + res.status);
      renderSynapseRows("insPreTable", [], "+", "No presynaptic inputs recorded.", "var(--sig-emerald)");
      renderSynapseRows("insPostTable", [], "", "No postsynaptic targets recorded.", "var(--sig-cyan)");
      return;
    }

    const exactFid = String(data.flywire_id ?? q);
    inspectedFlywireId = exactFid;
    setElText("insId", exactFid);
    setElText("insName", data.name || "Connectome Neuron");
    setElText("insGroup", data.functional_group || "Connectome Interneuron");
    setElText("insRole", "Role: " + (data.role || "Recurrent LIF connectome interneuron"));

    const mv = data.membrane_voltage_mv ?? data.voltage ?? -52.0;
    setElText("insVoltage", Number(mv).toFixed(2) + " mV");

    // Position 3D highlight ring cleanly using real spatial coordinates or local_index lookup
    let sx = data.x;
    let sy = data.y;
    let sz = data.z;
    if ((sx === undefined || sy === undefined || sz === undefined) && rawCoords && data.local_index !== undefined) {
      const li = Number(data.local_index);
      const maxN = Math.floor(rawCoords.length / 4);
      if (Number.isInteger(li) && li >= 0 && li < maxN) {
        sx = rawCoords[li * 4];
        sy = rawCoords[li * 4 + 1];
        sz = rawCoords[li * 4 + 2];
      }
    }
    if (controls && markerMesh && sx !== undefined && sy !== undefined && sz !== undefined) {
      markerMesh.position.set(sx, sz, -sy);
      controls.focusOn(sx, sz, -sy, 75);
    }

    const preList = data.top_presynaptic_inputs ?? data.presynaptic ?? [];
    const postList = data.top_postsynaptic_targets ?? data.postsynaptic ?? [];
    renderSynapseRows("insPreTable", preList, "+", "No presynaptic inputs recorded.", "var(--sig-emerald)");
    renderSynapseRows("insPostTable", postList, "", "No postsynaptic targets recorded.", "var(--sig-cyan)");
  } catch (err) {
    console.error("Neuron query failed:", err);
  }
}

function updateLifecycleBadge(state) {
  const badge = document.getElementById("badgeLifecycle");
  if (!badge) return;
  if (state === "ASLEEP" || state === "SLEEPING") {
    badge.className = "badge badge-sleep";
    badge.textContent = "ASLEEP (HALTED)";
  } else {
    badge.className = "badge badge-awake";
    badge.textContent = "AWAKE";
  }
}

// ---------------------------------------------------------------------------
// Main Telemetry Polling & Multi-Window UI Updates
// ---------------------------------------------------------------------------
async function fetchState() {
  try {
    const res = await fetch("/api/state");
    if (!res.ok) return;
    latestState = await res.json();
    updateUI(latestState);
    recordTimelineSample(latestState);
    drawArena(latestState);
    drawTimeline();
    renderOpticAndPlasticity(latestState);
  } catch (err) {
    console.warn("Telemetry fetch error:", err);
  }
}

function setAffectMeter(name, rawVal, minVal = 0.0, maxVal = 1.0, signed = false) {
  const numeric = Number(rawVal);
  const safeVal = Number.isFinite(numeric) ? Math.max(minVal, Math.min(maxVal, numeric)) : minVal;
  const pct = maxVal > minVal ? ((safeVal - minVal) / (maxVal - minVal)) * 100.0 : 0.0;
  const elVal = document.getElementById("val" + name);
  const elBar = document.getElementById("bar" + name);
  if (elVal) {
    const prefix = (signed && safeVal > 0) ? "+" : "";
    elVal.textContent = prefix + safeVal.toFixed(2);
  }
  if (elBar) elBar.style.width = Math.max(0, Math.min(100, pct)).toFixed(0) + "%";
}

function updateUI(st) {
  if (!st) return;

  const isAsleep = Boolean(
    st.status === "ASLEEP" || st.is_asleep || st.lifecycle_state === "ASLEEP" || st.lifecycle_state === "SLEEPING"
  );
  updateLifecycleBadge(isAsleep ? "ASLEEP" : "AWAKE");

  // Source & Control Mode Pills
  const srcBadge = document.getElementById("badgeSourceMode");
  if (srcBadge) {
    srcBadge.textContent = st.is_ros ? "ROS 2 LIVE" : "STANDALONE";
    srcBadge.className = st.is_ros ? "badge badge-awake" : "badge";
  }

  const btnAuto = document.getElementById("btnAuto");
  const btnTeach = document.getElementById("btnTeach");
  if (btnAuto && btnTeach) {
    const isTeach = Boolean(st.control_mode === "TELEOP" || st.is_teaching);
    btnAuto.classList.toggle("active", !isTeach);
    btnTeach.classList.toggle("active", isTeach);
  }

  // Safety & Motion Badge
  const sBadge = document.getElementById("badgeSafety");
  const mState = st.motion_state || (isAsleep ? "ASLEEP" : (st.status || "NOMINAL"));
  if (sBadge) {
    if (mState === "MOVING" || mState === "NOMINAL") sBadge.className = "badge badge-awake";
    else if (mState === "WAITING_FOR_SENSORS" || mState === "AWAKE_NO_MOTOR_OUTPUT" || mState.includes("SLOWDOWN") || mState.includes("AVOIDANCE")) sBadge.className = "badge badge-warn";
    else sBadge.className = "badge badge-danger";
    sBadge.textContent = mState;
  }

  // Kinematics Readout
  const vx = Number(st.safe_vx ?? st.v ?? 0);
  const wz = Number(st.safe_wz ?? st.omega ?? 0);
  setElText("kinematicsReadout", `v: ${vx.toFixed(2)} m/s \u2022 \u03c9: ${wz.toFixed(2)} rad/s`);

  // Distances
  if (st.sector_distances) {
    setElText("valDistFront", `${Number(st.sector_distances.front ?? 10).toFixed(1)}m`);
    setElText("valDistLeft", `${Number(st.sector_distances.left ?? 10).toFixed(1)}m`);
    setElText("valDistRight", `${Number(st.sector_distances.right ?? 10).toFixed(1)}m`);
    setElText("valDistMin", `${Number(st.sector_distances.min ?? 10).toFixed(1)}m`);
  }

  // Learning Meters & XSS-safe Episodic Memory Log
  if (st.learning) {
    const l = st.learning;
    setElText("meterDeltaSteer", `+${Number(l.delta_steer_dist ?? 0).toFixed(2)}m`);
    setElText("meterDirBias", Number(l.w_dir_bias ?? 0).toFixed(2));
    setElText("meterSpeedFactor", Number(l.speed_factor ?? 1.0).toFixed(2));
    setElText("learningUpdatesBadge", `Updates: ${l.total_learning_steps ?? 0}`);
  }

  if (Array.isArray(st.episodic_memory_recent) && st.episodic_memory_recent.length > 0) {
    const histEl = document.getElementById("episodeHistoryList");
    if (histEl) {
      histEl.replaceChildren();
      const recent = st.episodic_memory_recent.slice().reverse();
      for (const ep of recent) {
        const row = document.createElement("div");
        row.className = "ep-row";

        const badgeSpan = document.createElement("span");
        badgeSpan.style.fontWeight = "700";
        badgeSpan.style.fontFamily = "var(--font-mono)";
        const rewNum = Number(ep.reward ?? 0);
        badgeSpan.style.color = rewNum > 0 ? "var(--sig-emerald)" : (rewNum < 0 ? "var(--sig-rose)" : "var(--text-secondary)");
        badgeSpan.textContent = `${ep.outcome ?? "EVENT"} (${rewNum > 0 ? "+" : ""}${rewNum})`;

        const lessonSpan = document.createElement("span");
        lessonSpan.style.color = "var(--text-secondary)";
        lessonSpan.textContent = String(ep.lesson ?? "");

        row.appendChild(badgeSpan);
        row.appendChild(lessonSpan);
        histEl.appendChild(row);
      }
    }
  }

  // Affect & Internal State (nullish coalescing so genuine zeros render accurately)
  if (st.internal_state) {
    const af = st.internal_state;
    setAffectMeter("Surprise", af.sensory_surprise ?? 0.0);
    setAffectMeter("Vigilance", af.environmental_vigilance ?? af.vigilance ?? 0.0);
    setAffectMeter("Fatigue", af.computational_fatigue ?? 0.0);
    setAffectMeter("Confidence", af.confidence ?? 1.0);
    setAffectMeter("Uncertainty", af.uncertainty ?? 0.0);
    setAffectMeter("Valence", af.valence_affect ?? af.valence ?? 0.5, -1.0, 1.0, true);
    setElText("valMemoryLesson", af.memory_lesson ?? "Nominal open terrain.");
  }

  // Real Whole-Brain Spike Visualization & Per-Neuropil Firing Bars
  const sub = st.subnetwork || {};
  const net = st.network_activity || {};
  const totalSpikes = Number(sub.total_spikes ?? net.active_spike_count ?? 0);
  const activeCount = Array.isArray(sub.active_nodes) ? sub.active_nodes.length : 0;
  setElText("viewerStats", `138,639 Neurons \u2022 Active: ${totalSpikes > 0 ? totalSpikes : activeCount}`);

  if (Array.isArray(sub.active_nodes) && sub.active_nodes.length > 0 && rawCoords) {
    const N = Math.floor(rawCoords.length / 4);
    for (const node of sub.active_nodes) {
      const li = Number(node.local_index);
      if (Number.isInteger(li) && li >= 0 && li < N) {
        registerLiveSpike(rawCoords[li * 4], rawCoords[li * 4 + 1], rawCoords[li * 4 + 2]);
      } else if (node.x !== undefined && node.y !== undefined && node.z !== undefined) {
        registerLiveSpike(node.x, node.y, node.z);
      }
    }
  }

  const NP_CODES = ["", "OL_L", "OL_R", "CX", "AL_JO", "SEZ", "DN", "CB"];
  const npSpikes = sub.neuropil_spikes || sub.neuropil_activity || net.neuropil_spikes || net.neuropil_activity || {};
  let maxNp = 1;
  for (let id = 1; id <= 7; id++) {
    const v = Number(npSpikes[String(id)] ?? npSpikes[id] ?? npSpikes[NP_CODES[id]] ?? 0);
    if (v > maxNp) maxNp = v;
  }
  for (let id = 1; id <= 7; id++) {
    const v = Number(npSpikes[String(id)] ?? npSpikes[id] ?? npSpikes[NP_CODES[id]] ?? 0);
    setElText("npCnt" + id, v);
    const bar = document.getElementById("npBar" + id);
    if (bar) bar.style.width = `${Math.min(100, (v / maxNp) * 100).toFixed(0)}%`;
  }

  // Checkpoint Header Badge & Window 6 Lifecycle Console
  if (st.lifecycle) {
    const lc = st.lifecycle;
    const cpEl = document.getElementById("badgeCheckpoint");
    if (cpEl) {
      if (lc.checkpoint_exists) {
        cpEl.textContent = "CP: PERSISTENT";
        cpEl.className = "badge badge-awake";
      } else {
        cpEl.textContent = "CP: UNINITIALIZED";
        cpEl.className = "badge badge-warn";
      }
    }
    setElText("lifecycleStateVal", lc.lifecycle_state ?? (isAsleep ? "SLEEPING" : "AWAKE"));
    setElText("lifecycleSimVal", lc.is_sim_running ? "RUNNING" : (st.is_ros ? "EXTERNAL" : "STANDALONE"));
    setElText("lifecycleSleepCount", lc.sleep_cycle_count ?? 0);
    setElText("lifecycleCpPath", lc.checkpoint_path ?? "~/.ros/fly_brain_checkpoint.json");
    setElText("lifecycleCpIntegrity", lc.checkpoint_exists ? "VERIFIED ON DISK" : "PENDING FIRST FLUSH");

    if (Array.isArray(lc.transition_history) && lc.transition_history.length > 0) {
      const logEl = document.getElementById("lifecycleTransitionsList");
      if (logEl) {
        logEl.replaceChildren();
        for (const tr of lc.transition_history.slice().reverse()) {
          const row = document.createElement("div");
          row.className = "lc-row";
          row.textContent = `[${tr.state}] ${tr.reason || ""}`;
          logEl.appendChild(row);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Window 1: 2D Arena Map Canvas Rendering
// ---------------------------------------------------------------------------
function drawArena(st) {
  if (!arenaCanvas || !arenaCtx) return;
  const dpr = window.devicePixelRatio || 1;
  const w = arenaCanvas.width / dpr;
  const h = arenaCanvas.height / dpr;
  if (w <= 0 || h <= 0) return;

  arenaCtx.save();
  arenaCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  arenaCtx.clearRect(0, 0, w, h);

  arenaCtx.fillStyle = "#07090d";
  arenaCtx.fillRect(0, 0, w, h);

  const rx = st ? (st.x ?? 0.0) : 0.0;
  const ry = st ? (st.y ?? -6.0) : -6.0;
  const th = st ? (st.theta ?? (Math.PI / 2)) : (Math.PI / 2);
  const isAsleep = st ? Boolean(st.is_asleep || st.status === "ASLEEP") : false;
  const motionState = st ? (st.motion_state || "WAITING_FOR_SENSORS") : "WAITING_FOR_SENSORS";

  if (arenaCamera.followRobot && !arenaCamera.isDragging) {
    arenaCamera.x = rx;
    arenaCamera.y = ry;
  }

  const cx = w / 2;
  const cy = h / 2;
  const scale = arenaCamera.scale;

  function toScreen(xw, yw) {
    return [cx + (xw - arenaCamera.x) * scale, cy - (yw - arenaCamera.y) * scale];
  }

  // 1. Dynamic World Grid & Coordinate Axis Labels
  if (arenaCamera.layers.grid) {
    let minorStep = 1.0;
    let majorStep = 5.0;
    if (scale < 6) { minorStep = 5.0; majorStep = 20.0; }
    else if (scale < 12) { minorStep = 2.0; majorStep = 10.0; }
    else if (scale > 45) { minorStep = 0.5; majorStep = 2.0; }

    const minWorldX = arenaCamera.x - w / (2 * scale);
    const maxWorldX = arenaCamera.x + w / (2 * scale);
    const minWorldY = arenaCamera.y - h / (2 * scale);
    const maxWorldY = arenaCamera.y + h / (2 * scale);

    arenaCtx.lineWidth = 1;
    arenaCtx.font = "9px monospace";
    arenaCtx.textAlign = "center";
    arenaCtx.textBaseline = "top";

    const startX = Math.floor(minWorldX / minorStep) * minorStep;
    for (let gx = startX; gx <= maxWorldX + minorStep; gx += minorStep) {
      const sx = cx + (gx - arenaCamera.x) * scale;
      const isMajor = Math.abs(Math.round(gx / minorStep) % Math.round(majorStep / minorStep)) === 0;
      arenaCtx.strokeStyle = isMajor ? "#1c2433" : "#0e131c";
      arenaCtx.beginPath();
      arenaCtx.moveTo(sx, 0);
      arenaCtx.lineTo(sx, h);
      arenaCtx.stroke();

      if (isMajor && sx >= 25 && sx <= w - 25) {
        arenaCtx.fillStyle = "#5b6b84";
        arenaCtx.fillText((gx >= 0 ? "+" : "") + gx.toFixed(0) + "m", sx, h - 14);
      }
    }

    arenaCtx.textAlign = "left";
    arenaCtx.textBaseline = "middle";
    const startY = Math.floor(minWorldY / minorStep) * minorStep;
    for (let gy = startY; gy <= maxWorldY + minorStep; gy += minorStep) {
      const sy = cy - (gy - arenaCamera.y) * scale;
      const isMajor = Math.abs(Math.round(gy / minorStep) % Math.round(majorStep / minorStep)) === 0;
      arenaCtx.strokeStyle = isMajor ? "#1c2433" : "#0e131c";
      arenaCtx.beginPath();
      arenaCtx.moveTo(0, sy);
      arenaCtx.lineTo(w, sy);
      arenaCtx.stroke();

      if (isMajor && sy >= 15 && sy <= h - 15) {
        arenaCtx.fillStyle = "#5b6b84";
        arenaCtx.fillText((gy >= 0 ? "+" : "") + gy.toFixed(0) + "m", 4, sy);
      }
    }

    const [originX, originY] = toScreen(0, 0);
    arenaCtx.lineWidth = 1.3;
    arenaCtx.strokeStyle = "rgba(251, 113, 133, 0.55)";
    arenaCtx.beginPath();
    arenaCtx.moveTo(originX, originY);
    arenaCtx.lineTo(originX + 32, originY);
    arenaCtx.stroke();

    arenaCtx.strokeStyle = "rgba(52, 211, 153, 0.55)";
    arenaCtx.beginPath();
    arenaCtx.moveTo(originX, originY);
    arenaCtx.lineTo(originX, originY - 32);
    arenaCtx.stroke();

    arenaCtx.fillStyle = "#76859b";
    arenaCtx.beginPath();
    arenaCtx.arc(originX, originY, 3, 0, Math.PI * 2);
    arenaCtx.fill();
    arenaCtx.font = "8px monospace";
    arenaCtx.fillText("(0,0)", originX + 5, originY + 12);
  }

  // 2. Arena Boundary Walls & Geometry (preserving Sugar/Shock/Center/Left/Right circle omission)
  const bounds = (st && st.arena_bounds) ? st.arena_bounds : {
    min_x: -10.0, max_x: 10.0, min_y: -10.0, max_y: 10.0,
    fixed_obstacles: [],
    zones: [],
  };

  if (arenaCamera.layers.walls) {
    const [nwX, nwY] = toScreen(bounds.min_x, bounds.max_y);
    const [seX, seY] = toScreen(bounds.max_x, bounds.min_y);
    arenaCtx.fillStyle = "rgba(15, 20, 29, 0.45)";
    arenaCtx.fillRect(nwX, nwY, seX - nwX, seY - nwY);

    if (bounds.zones) {
      const excludedZones = new Set(["sucrose_reward", "shock_hazard", "sugar", "shock"]);
      bounds.zones.forEach(z => {
        if (excludedZones.has(String(z.name || "").toLowerCase())) return;
        const [zx, zy] = toScreen(z.x, z.y);
        const zr = z.radius * scale;
        arenaCtx.fillStyle = z.color;
        arenaCtx.strokeStyle = z.border;
        arenaCtx.lineWidth = 1.2;
        arenaCtx.setLineDash([4, 4]);
        arenaCtx.beginPath();
        arenaCtx.arc(zx, zy, zr, 0, Math.PI * 2);
        arenaCtx.fill();
        arenaCtx.stroke();
        arenaCtx.setLineDash([]);
      });
    }

    if (bounds.fixed_obstacles) {
      const excludedObs = new Set(["center_pillar", "left_pillar", "right_pillar", "center", "left", "right"]);
      bounds.fixed_obstacles.forEach(obs => {
        if (excludedObs.has(String(obs.name || "").toLowerCase())) return;
        const [ox, oy] = toScreen(obs.x, obs.y);
        const rPx = obs.radius * scale;
        arenaCtx.fillStyle = "rgba(245, 158, 11, 0.22)";
        arenaCtx.strokeStyle = "#f59e0b";
        arenaCtx.lineWidth = 1.5;
        arenaCtx.beginPath();
        arenaCtx.arc(ox, oy, rPx, 0, Math.PI * 2);
        arenaCtx.fill();
        arenaCtx.stroke();
      });
    }

    arenaCtx.strokeStyle = "#323f54";
    arenaCtx.lineWidth = 2.0;
    arenaCtx.strokeRect(nwX, nwY, seX - nwX, seY - nwY);
  }

  // 3. Trajectory Trail
  if (arenaCamera.layers.trail && st && st.trail && st.trail.length > 1) {
    arenaCtx.strokeStyle = "rgba(34, 211, 238, 0.45)";
    arenaCtx.lineWidth = 1.5;
    arenaCtx.setLineDash([3, 3]);
    arenaCtx.beginPath();
    st.trail.forEach((pt, i) => {
      const [tx, ty] = toScreen(pt[0], pt[1]);
      if (i === 0) arenaCtx.moveTo(tx, ty);
      else arenaCtx.lineTo(tx, ty);
    });
    arenaCtx.stroke();
    arenaCtx.setLineDash([]);
  }

  // 4. LiDAR Beams & Obstacle Hits
  const sensorOffsetX = (st && st.lidar && st.lidar.sensor_offset_x !== undefined) ? st.lidar.sensor_offset_x : 0.10;
  const sensorWorldX = rx + sensorOffsetX * Math.cos(th);
  const sensorWorldY = ry + sensorOffsetX * Math.sin(th);
  const [sensorSx, sensorSy] = toScreen(sensorWorldX, sensorWorldY);

  if (st && st.rays && st.rays.length > 0) {
    if (arenaCamera.layers.rays) {
      st.rays.forEach(ray => {
        const [ex, ey] = toScreen(ray.rx, ray.ry);
        arenaCtx.lineWidth = 1;
        arenaCtx.strokeStyle = ray.hit ? "rgba(251, 113, 133, 0.38)" : "rgba(34, 211, 238, 0.09)";
        arenaCtx.beginPath();
        arenaCtx.moveTo(sensorSx, sensorSy);
        arenaCtx.lineTo(ex, ey);
        arenaCtx.stroke();
      });
    }

    if (arenaCamera.layers.hits) {
      st.rays.forEach(ray => {
        if (ray.hit) {
          const [ex, ey] = toScreen(ray.rx, ray.ry);
          arenaCtx.fillStyle = "#fb7185";
          arenaCtx.beginPath();
          arenaCtx.arc(ex, ey, Math.max(2.0, Math.min(4.5, 0.06 * scale)), 0, Math.PI * 2);
          arenaCtx.fill();
        }
      });
    }
  }

  // 5. 4-Wheel Skid-Steer Robot Chassis Footprint
  if (arenaCamera.layers.footprint) {
    const [robSx, robSy] = toScreen(rx, ry);
    arenaCtx.save();
    arenaCtx.translate(robSx, robSy);
    arenaCtx.rotate(-th);

    const wL = 0.17 * scale;
    const wW = 0.05 * scale;
    const wheelCoords = [
      [0.12 * scale, -0.18 * scale],
      [0.12 * scale, 0.18 * scale],
      [-0.12 * scale, -0.18 * scale],
      [-0.12 * scale, 0.18 * scale],
    ];
    arenaCtx.fillStyle = "#18202c";
    arenaCtx.strokeStyle = "#4b5b73";
    arenaCtx.lineWidth = 1;
    wheelCoords.forEach(wc => {
      arenaCtx.beginPath();
      if (arenaCtx.roundRect) {
        arenaCtx.roundRect(wc[0] - wL / 2, wc[1] - wW / 2, wL, wW, Math.max(1, 0.015 * scale));
      } else {
        arenaCtx.rect(wc[0] - wL / 2, wc[1] - wW / 2, wL, wW);
      }
      arenaCtx.fill();
      arenaCtx.stroke();
    });

    const cL = 0.40 * scale;
    const cW = 0.30 * scale;
    let bodyColor = "#0284c7";
    let bodyBorder = "#bae6fd";
    if (isAsleep) {
      bodyColor = "#6d28d9";
      bodyBorder = "#ddd6fe";
    } else if (motionState === "SAFETY_STOP") {
      bodyColor = "#e11d48";
      bodyBorder = "#fecdd3";
    } else if (motionState === "WAITING_FOR_SENSORS") {
      bodyColor = "#d97706";
      bodyBorder = "#fde68a";
    }

    arenaCtx.fillStyle = bodyColor;
    arenaCtx.strokeStyle = bodyBorder;
    arenaCtx.lineWidth = 1.5;
    arenaCtx.beginPath();
    if (arenaCtx.roundRect) {
      arenaCtx.roundRect(-cL / 2, -cW / 2, cL, cW, Math.max(2, 0.04 * scale));
    } else {
      arenaCtx.rect(-cL / 2, -cW / 2, cL, cW);
    }
    arenaCtx.fill();
    arenaCtx.stroke();

    // Forward heading nose triangle
    arenaCtx.fillStyle = "#f8fafc";
    arenaCtx.beginPath();
    arenaCtx.moveTo(cL / 2 + 0.08 * scale, 0);
    arenaCtx.lineTo(cL / 2 - 0.04 * scale, -0.06 * scale);
    arenaCtx.lineTo(cL / 2 - 0.04 * scale, 0.06 * scale);
    arenaCtx.closePath();
    arenaCtx.fill();

    // LiDAR turret origin
    arenaCtx.fillStyle = "#22d3ee";
    arenaCtx.beginPath();
    arenaCtx.arc(0.10 * scale, 0, Math.max(2.0, 0.035 * scale), 0, Math.PI * 2);
    arenaCtx.fill();

    arenaCtx.restore();
  }

  arenaCtx.restore();

  // 6. XSS-safe HUD Telemetry Updates
  const deg = (th * 180.0 / Math.PI).toFixed(1);
  setElText("hudPose", `X: ${rx >= 0 ? "+" : ""}${rx.toFixed(2)}m \u2022 Y: ${ry >= 0 ? "+" : ""}${ry.toFixed(2)}m \u2022 ${deg}\u00b0`);

  const vx = (st && st.safe_vx !== undefined) ? Number(st.safe_vx) : 0.0;
  const wz = (st && st.safe_wz !== undefined) ? Number(st.safe_wz) : 0.0;
  setElText("hudVel", `v: ${vx.toFixed(2)} m/s \u2022 \u03c9: ${wz.toFixed(2)} rad/s`);

  const stateEl = document.getElementById("hudState");
  if (stateEl) {
    stateEl.replaceChildren();
    const stSpan = document.createElement("span");
    stSpan.className = "badge-state " + (isAsleep ? "badge-sleep" : "badge-awake");
    stSpan.textContent = isAsleep ? "ASLEEP" : "AWAKE";
    const moSpan = document.createElement("span");
    moSpan.className = "badge-motion";
    moSpan.id = "hudMotionState";
    moSpan.textContent = " " + motionState;
    stateEl.appendChild(stSpan);
    stateEl.appendChild(moSpan);
  }

  const lidarEl = document.getElementById("hudLidar");
  if (lidarEl && st && st.lidar) {
    lidarEl.replaceChildren();
    const freshSpan = document.createElement("span");
    freshSpan.id = "hudLidarStatus";
    freshSpan.className = st.lidar.fresh ? "hud-fresh" : "hud-stale";
    freshSpan.textContent = st.lidar.fresh ? "ACTIVE" : `STALE (${st.lidar.age_sec}s)`;
    const hitsSpan = document.createElement("span");
    hitsSpan.id = "hudLidarHits";
    hitsSpan.textContent = ` \u2022 ${st.lidar.valid_hits} hits / ${st.lidar.total_rays} rays`;
    lidarEl.appendChild(freshSpan);
    lidarEl.appendChild(hitsSpan);
  }

  const safeStat = (st && st.status) ? st.status : "NOMINAL";
  const avoidDir = (st && st.avoidance_direction !== undefined) ? st.avoidance_direction : 0;
  setElText("hudSafety", safeStat + (avoidDir !== 0 ? ` (Avoidance: ${avoidDir > 0 ? "Left" : "Right"})` : ""));
}

// ---------------------------------------------------------------------------
// Window 3: Synchronized Strip Chart
// ---------------------------------------------------------------------------
function recordTimelineSample(st) {
  if (!st) return;
  const dFront = (st.sector_distances && st.sector_distances.front !== undefined) ? Number(st.sector_distances.front) : 10.0;
  const speed = Number(st.safe_vx ?? st.v ?? 0.0);
  const motorDrive = (st.motor_rates)
    ? Math.max(Number(st.motor_rates.fwd_left ?? 0), Number(st.motor_rates.fwd_right ?? 0), Number(st.motor_rates.p9 ?? 0))
    : 0.0;
  const brainSpikes = (st.subnetwork && st.subnetwork.total_spikes !== undefined)
    ? Number(st.subnetwork.total_spikes)
    : Number((st.network_activity && st.network_activity.active_spike_count) ?? 0);

  timelineHistory.push({ dFront, speed, motorDrive, brainSpikes });
  if (timelineHistory.length > 200) timelineHistory.shift();
}

function drawTimeline() {
  if (!timelineCanvas || !timeCtx) return;
  const dpr = window.devicePixelRatio || 1;
  const w = timelineCanvas.width / dpr;
  const h = timelineCanvas.height / dpr;
  if (w <= 0 || h <= 0) return;

  timeCtx.save();
  timeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  timeCtx.fillStyle = "#07090d";
  timeCtx.fillRect(0, 0, w, h);

  // Horizontal calibrated reference grid
  timeCtx.strokeStyle = "#161d29";
  timeCtx.lineWidth = 1;
  timeCtx.font = "9px monospace";
  timeCtx.fillStyle = "#5d6c84";
  const rows = 4;
  for (let i = 1; i < rows; i++) {
    const y = (i / rows) * h;
    timeCtx.beginPath();
    timeCtx.moveTo(0, y);
    timeCtx.lineTo(w, y);
    timeCtx.stroke();
  }

  const N = timelineHistory.length;
  if (N < 2) {
    timeCtx.restore();
    return;
  }

  function plot(fn, color, yMax, yMin = 0) {
    timeCtx.strokeStyle = color;
    timeCtx.lineWidth = 1.6;
    timeCtx.beginPath();
    for (let i = 0; i < N; i++) {
      const val = Math.max(yMin, Math.min(yMax, fn(timelineHistory[i])));
      const norm = (val - yMin) / (yMax - yMin);
      const x = (i / (N - 1)) * w;
      const y = h - norm * (h - 14) - 7;
      if (i === 0) timeCtx.moveTo(x, y);
      else timeCtx.lineTo(x, y);
    }
    timeCtx.stroke();
  }

  plot(p => p.dFront, "#22d3ee", 6.0, 0.0);
  plot(p => p.speed, "#34d399", 0.4, 0.0);
  plot(p => p.motorDrive, "#f59e0b", 30.0, 0.0);
  plot(p => p.brainSpikes, "#a78bfa", 2000.0, 0.0);

  timeCtx.restore();
}

// ---------------------------------------------------------------------------
// Window 7 (Fly's-Eye & Optic Lobe) & Window 8 (Plasticity & Growth)
// ---------------------------------------------------------------------------
let _lastCamFetchMs = 0;

function renderOpticAndPlasticity(st) {
  if (!st) return;
  const ol = st.optic_lobe || {};
  const pl = st.plasticity_dev || {};

  // W7: Camera feed vs Ommatidial panorama fallback
  setElText("flyEyeCueBadge", `CUE: ${ol.dominant_cue || "NONE"}`);
  setElText("valLc4Left", Number(ol.lc4_left ?? 0).toFixed(1));
  setElText("valLc4Right", Number(ol.lc4_right ?? 0).toFixed(1));
  setElText("valOpticFlow", Number(ol.flow_rotational ?? 0).toFixed(2));
  const gTot = Number(ol.green_left ?? 0) + Number(ol.green_right ?? 0);
  const rTot = Number(ol.red_left ?? 0) + Number(ol.red_right ?? 0);
  setElText("valColorBias", `${gTot.toFixed(1)}/${rTot.toFixed(1)}`);

  const imgEl = document.getElementById("flyEyeImg");
  const eyeCanvas = document.getElementById("flyEyeCanvas");
  if (ol.has_camera && imgEl && eyeCanvas) {
    imgEl.style.display = "block";
    eyeCanvas.style.display = "none";
    const nowMs = Date.now();
    if (nowMs - _lastCamFetchMs > 180) {
      _lastCamFetchMs = nowMs;
      imgEl.src = "/api/camera/fly_eye.jpg?t=" + nowMs;
    }
    setElText("flyEyeCaption", `RGB Camera + Flow (${ol.width || 160}x${ol.height || 120})`);
  } else if (eyeCanvas) {
    if (imgEl) imgEl.style.display = "none";
    eyeCanvas.style.display = "block";
    drawOmmatidiaPanorama(eyeCanvas, ol.ommatidia_loom || []);
    setElText("flyEyeCaption", "270\u00b0 Ommatidia / LiDAR Panorama");
  }

  const compass = ol.compass || {};
  const cxCanvas = document.getElementById("cxCompassCanvas");
  if (cxCanvas) drawCxCompass(cxCanvas, compass.epg_rates || [], compass.internal_heading ?? st.theta ?? 1.571);
  const deg = (((compass.internal_heading ?? st.theta ?? 1.571) * 180.0) / Math.PI).toFixed(1);
  setElText("cxHeadingVal", `${deg}\u00b0`);

  // W8: Plasticity & Developmental Stage
  const stage = pl.developmental_stage || "NAIVE";
  const stageEl = document.getElementById("badgeDevStage");
  if (stageEl) {
    stageEl.textContent = stage;
    stageEl.className = "badge " + (stage === "MATURE" ? "badge-awake" : (stage === "CONDITIONED" ? "badge-ready" : "badge-warn"));
  }
  setElText("valAgeCycles", pl.age_cycles ?? st.step ?? 0);
  setElText("valPlasticEdges", pl.num_plastic_synapses ?? 0);
  setElText("valMeanSynGain", `${Number(pl.mean_gain ?? 1.0).toFixed(3)}x`);
  setElText("valSynPotentiated", pl.potentiated_count ?? 0);
  setElText("valSynDepressed", pl.depressed_count ?? 0);
  setElText("valMbApp", Number(pl.mb_mean_w_app ?? 0.5).toFixed(2));
  setElText("valMbAv", Number(pl.mb_mean_w_av ?? 0.5).toFixed(2));

  const histCanvas = document.getElementById("plasticityHistCanvas");
  if (histCanvas) drawPlasticityHistogram(histCanvas, pl.weight_histogram || []);
}

function drawOmmatidiaPanorama(canvas, loomArr) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.clientWidth || 300;
  const h = canvas.clientHeight || 155;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);
  const n = Math.max(1, loomArr.length || 16);
  const bw = w / n;
  for (let i = 0; i < n; i++) {
    const val = Math.max(0, Math.min(1, Number(loomArr[i] ?? 0)));
    const barH = Math.max(4, val * (h - 24));
    ctx.fillStyle = val > 0.6 ? "#fb7185" : (val > 0.25 ? "#f59e0b" : "#22d3ee");
    ctx.fillRect(i * bw + 2, (h - barH) / 2, Math.max(2, bw - 4), barH);
  }
}

function drawCxCompass(canvas, epgRates, headingRad) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h / 2;
  const r = Math.min(cx, cy) - 10;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#232c3b";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  for (let i = 0; i < 16; i++) {
    const ang = (i / 16) * Math.PI * 2;
    const rate = Math.max(0, Math.min(1, Number(epgRates[i] ?? 0) * 3.0));
    const len = r * (0.35 + 0.55 * rate);
    ctx.strokeStyle = rate > 0.35 ? "#f59e0b" : "#323f54";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + len * Math.cos(ang), cy - len * Math.sin(ang));
    ctx.stroke();
  }

  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + r * Math.cos(headingRad), cy - r * Math.sin(headingRad));
  ctx.stroke();
}

function drawPlasticityHistogram(canvas, bins) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.clientWidth || 300;
  const h = canvas.clientHeight || 112;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);

  const n = Math.max(1, bins.length || 16);
  const maxV = Math.max(1, ...bins.map(v => Number(v || 0)));
  const bw = w / n;
  for (let i = 0; i < n; i++) {
    const v = Number(bins[i] || 0);
    const bh = Math.max(2, (v / maxV) * (h - 18));
    ctx.fillStyle = i > 7 ? "#34d399" : (i < 5 ? "#fb7185" : "#60a5fa");
    ctx.fillRect(i * bw + 2, h - bh - 6, Math.max(2, bw - 4), bh);
  }
}

// Startup Bootstrap
window.addEventListener("DOMContentLoaded", () => {
  resizeCanvases();
  init3DViewer();
  searchNeuron();
  fetchState();
  setInterval(fetchState, 100);

  const searchInput = document.getElementById("neuronSearchInput");
  if (searchInput) {
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") searchNeuron();
    });
  }
});
