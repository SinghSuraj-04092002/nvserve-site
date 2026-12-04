// NVserve landing page: a live 3D picture of what NVserve does, plus the animated sections.
//
// The scene: a tower of model layers stands on an SSD. Two RAM slots climb the tower: one
// holds the layer being computed, the other the layer being read. Particles stream from the
// SSD into the slot being filled. Each layer carries a grid of experts; the router picks a
// few per layer, lit teal when read from the SSD and amber when found in the expert cache.
// Every time the slots reach the top, a pass is done and one token is generated.

import * as THREE from '../vendor/three/three.module.min.js';

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const finePointer = window.matchMedia('(pointer: fine)').matches;

initTabs();
initCopy();
initReveal();
initCounters();
initBars();
initTilt();
initTerminal();
initScene();

// ---------------------------------------------------------------------------------------
// The 3D scene

function initScene() {
  const canvas = document.getElementById('nvl-canvas');
  if (!canvas) return;
  const hero = canvas.closest('.nvl-hero');

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch {
    document.getElementById('nvl')?.classList.add('nvl-nogl');
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const COLOR = {
    plate: new THREE.Color(0x2a2552),
    plateHot: new THREE.Color(0x8b5cf6),
    plateRead: new THREE.Color(0x1f9e92),
    expert: new THREE.Color(0x3d3577),
    disk: new THREE.Color(0x2ee6c5),
    cache: new THREE.Color(0xffb547),
    violet: new THREE.Color(0xc084fc),
  };

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x07070f, 0.04);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 120);

  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const key = new THREE.DirectionalLight(0xffffff, 1.1);
  key.position.set(4, 10, 6);
  scene.add(key);
  const slotLight = new THREE.PointLight(0xa78bfa, 25, 7, 1.6);
  scene.add(slotLight);
  const ssdLight = new THREE.PointLight(0x2ee6c5, 14, 6, 1.6);
  ssdLight.position.set(0, 0.9, 0);
  scene.add(ssdLight);

  const LAYERS = 16;
  const SHOWN_AS = 48; // the HUD describes Qwen3-30B-A3B's 48 layers
  const GAP = 0.34;
  const W = 3.4;
  const D = 2.3;
  const H = 0.045;
  const BASE = 0.62; // the first layer's height, just above the SSD
  const EX = 8;
  const EZ = 4;
  const PER_LAYER = EX * EZ;
  const ROUTED = 6; // experts chosen per layer
  const TOP = BASE + (LAYERS - 1) * GAP;
  const CENTER_Y = (BASE + TOP) / 2;

  const tower = new THREE.Group();
  scene.add(tower);

  // The SSD: a dark slab with glowing edges and a row of flash chips.
  const ssdGeo = new THREE.BoxGeometry(4.8, 0.45, 3.4);
  const ssd = new THREE.Mesh(ssdGeo, new THREE.MeshStandardMaterial({
    color: 0x0c0f1f, metalness: 0.7, roughness: 0.3, emissive: 0x05221d, emissiveIntensity: 0.8,
  }));
  ssd.position.y = 0.1;
  tower.add(ssd);
  const ssdEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(ssdGeo),
    new THREE.LineBasicMaterial({ color: 0x2ee6c5, transparent: true, opacity: 0.85 }),
  );
  ssdEdges.position.copy(ssd.position);
  tower.add(ssdEdges);
  const chipGeo = new THREE.BoxGeometry(0.62, 0.08, 0.9);
  const chips = new THREE.InstancedMesh(chipGeo, new THREE.MeshStandardMaterial({
    color: 0x10142a, metalness: 0.5, roughness: 0.4, emissive: 0x0e6b5d, emissiveIntensity: 0.6,
  }), 10);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < 10; i++) {
    const x = -1.9 + (i % 5) * 0.95;
    const z = i < 5 ? -0.65 : 0.65;
    chips.setMatrixAt(i, m4.makeTranslation(x, 0.36, z));
  }
  tower.add(chips);

  const grid = new THREE.GridHelper(26, 52, 0x6d28d9, 0x1b1640);
  grid.position.y = -0.14;
  grid.material.transparent = true;
  grid.material.opacity = 0.35;
  tower.add(grid);

  // The model's layers, as plates. Instance colors show which ones are in a RAM slot.
  const plateGeo = new THREE.BoxGeometry(W, H, D);
  const plates = new THREE.InstancedMesh(plateGeo, new THREE.MeshStandardMaterial({
    color: 0xffffff, metalness: 0.2, roughness: 0.4, transparent: true, opacity: 0.55, depthWrite: false,
  }), LAYERS);
  for (let i = 0; i < LAYERS; i++) {
    plates.setMatrixAt(i, m4.makeTranslation(0, BASE + i * GAP, 0));
    plates.setColorAt(i, COLOR.plate);
  }
  tower.add(plates);

  // Plate outlines, merged into one object.
  const edgeSrc = new THREE.EdgesGeometry(plateGeo).attributes.position.array;
  const edgePos = new Float32Array(edgeSrc.length * LAYERS);
  for (let i = 0; i < LAYERS; i++) {
    for (let j = 0; j < edgeSrc.length; j += 3) {
      const o = i * edgeSrc.length + j;
      edgePos[o] = edgeSrc[j];
      edgePos[o + 1] = edgeSrc[j + 1] + BASE + i * GAP;
      edgePos[o + 2] = edgeSrc[j + 2];
    }
  }
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute('position', new THREE.BufferAttribute(edgePos, 3));
  tower.add(new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({
    color: 0x9d7bff, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false,
  })));

  // Experts: a grid on top of every plate.
  const expertGeo = new THREE.BoxGeometry(0.25, 0.05, 0.3);
  const experts = new THREE.InstancedMesh(expertGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false }), LAYERS * PER_LAYER);
  for (let l = 0; l < LAYERS; l++) {
    for (let e = 0; e < PER_LAYER; e++) {
      const x = -W / 2 + 0.36 + (e % EX) * ((W - 0.72) / (EX - 1));
      const z = -D / 2 + 0.38 + Math.floor(e / EX) * ((D - 0.76) / (EZ - 1));
      experts.setMatrixAt(l * PER_LAYER + e, m4.makeTranslation(x, BASE + l * GAP + H / 2 + 0.03, z));
      experts.setColorAt(l * PER_LAYER + e, COLOR.expert);
    }
  }
  tower.add(experts);
  const glow = new Float32Array(LAYERS * PER_LAYER); // 0..1, how lit each expert is
  const fromCache = new Uint8Array(LAYERS * PER_LAYER); // 1 when its last use was a cache hit
  const cached = Array.from({ length: LAYERS }, () => new Set()); // the expert cache's contents

  // The two RAM slots: glowing frames around the layer being computed and the layer being read.
  const slotGeo = new THREE.BoxGeometry(W + 0.32, 0.22, D + 0.32);
  const makeSlot = (color, opacity) => {
    const group = new THREE.Group();
    group.add(new THREE.Mesh(slotGeo, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: opacity * 0.22, blending: THREE.AdditiveBlending, depthWrite: false,
    })));
    group.add(new THREE.LineSegments(new THREE.EdgesGeometry(slotGeo), new THREE.LineBasicMaterial({
      color, transparent: true, opacity, blending: THREE.AdditiveBlending,
    })));
    tower.add(group);
    return group;
  };
  const computeSlot = makeSlot(0xc084fc, 1);
  const readSlot = makeSlot(0x2ee6c5, 0.75);

  // Particles: data streaming from the SSD into the slot being filled.
  const dot = dotTexture();
  const P = 900;
  const pPos = new Float32Array(P * 3);
  const pCol = new Float32Array(P * 3);
  const pState = Array.from({ length: P }, () => newParticle(Math.random()));
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
  const particles = new THREE.Points(pGeo, new THREE.PointsMaterial({
    size: 0.24, map: dot, vertexColors: true, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, sizeAttenuation: true,
  }));
  // The particles move every frame, so their bounding sphere is never current.
  particles.frustumCulled = false;
  tower.add(particles);

  function newParticle(progress = 0) {
    return {
      p: progress,
      speed: 0.55 + Math.random() * 0.6,
      sx: (Math.random() - 0.5) * 4.2,
      sz: (Math.random() - 0.5) * 2.8,
      ex: (Math.random() - 0.5) * W,
      ez: (Math.random() - 0.5) * D,
      bulge: 0.6 + Math.random() * 1.1,
      side: Math.random() < 0.5 ? -1 : 1,
      teal: Math.random() < 0.8,
    };
  }

  // Ambient dust in the background, for depth.
  const DUST = 260;
  const dustPos = new Float32Array(DUST * 3);
  for (let i = 0; i < DUST; i++) {
    dustPos[i * 3] = (Math.random() - 0.5) * 30;
    dustPos[i * 3 + 1] = Math.random() * 14 - 2;
    dustPos[i * 3 + 2] = (Math.random() - 0.5) * 30;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
    size: 0.06, map: dot, color: 0x8b7cf6, transparent: true, opacity: 0.55, depthWrite: false,
    blending: THREE.AdditiveBlending,
  }));
  scene.add(dust);

  // A token rising from the top of the tower when a pass completes.
  const tokens = [];
  function emitToken() {
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: dot, color: 0x2ee6c5, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    sprite.position.set(0, TOP + 0.3, 0);
    sprite.scale.setScalar(0.6);
    tower.add(sprite);
    tokens.push({ sprite, age: 0 });
  }

  // ----- Simulation state -----
  const stream = createTokenStream(document.getElementById('nvl-stream'));
  const hudLayer = document.getElementById('nvl-layer');
  const hudPass = document.getElementById('nvl-pass');
  const SPEED = 6.5; // layers per second
  let layerPos = 0; // fractional position of the compute slot
  let lastLayer = -1;
  let pass = 1;
  let time = 0;
  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  const color = new THREE.Color();

  function routeLayer(l) {
    // The router picks ROUTED experts; some are already cached from earlier passes.
    const chosen = new Set();
    while (chosen.size < ROUTED) chosen.add(Math.floor(Math.random() * PER_LAYER));
    for (const e of chosen) {
      const i = l * PER_LAYER + e;
      const hit = cached[l].has(e);
      fromCache[i] = hit ? 1 : 0;
      glow[i] = 1;
      if (!hit && Math.random() < 0.55) {
        cached[l].add(e);
        if (cached[l].size > 10) cached[l].delete(cached[l].values().next().value);
      }
    }
  }

  function step(dt) {
    time += dt;
    layerPos += dt * SPEED;
    if (layerPos >= LAYERS) {
      layerPos -= LAYERS;
      pass += 1;
      emitToken();
      stream.next();
    }
    const layer = Math.floor(layerPos);
    if (layer !== lastLayer) {
      routeLayer(layer);
      lastLayer = layer;
      if (hudLayer) hudLayer.textContent = `${Math.min(SHOWN_AS, Math.floor((layerPos / LAYERS) * SHOWN_AS) + 1)} / ${SHOWN_AS}`;
      if (hudPass) hudPass.textContent = String(pass);
    }

    // Slots glide to their layers.
    const computeY = BASE + layerPos * GAP;
    const readY = BASE + ((layerPos + 1) % LAYERS) * GAP;
    computeSlot.position.y = computeY;
    readSlot.position.y = readY;
    const pulse = 1 + Math.sin(time * 6) * 0.015;
    computeSlot.scale.set(pulse, 1, pulse);
    slotLight.position.set(0, computeY + 0.4, 0);

    // Plates: lit while a slot holds them.
    for (let i = 0; i < LAYERS; i++) {
      const dc = Math.abs(i - layerPos);
      const dr = Math.abs(i - ((layerPos + 1) % LAYERS));
      color.copy(COLOR.plate);
      if (dr < 1) color.lerp(COLOR.plateRead, (1 - dr) * 0.8);
      if (dc < 1) color.lerp(COLOR.plateHot, 1 - dc);
      plates.setColorAt(i, color);
    }
    plates.instanceColor.needsUpdate = true;

    // Experts: routed ones flash and fade; cached ones keep a faint amber glow.
    const fade = Math.exp(-dt * 0.9);
    for (let l = 0; l < LAYERS; l++) {
      for (let e = 0; e < PER_LAYER; e++) {
        const i = l * PER_LAYER + e;
        glow[i] *= fade;
        color.copy(COLOR.expert);
        if (cached[l].has(e)) color.lerp(COLOR.cache, 0.22);
        if (glow[i] > 0.01) color.lerp(fromCache[i] ? COLOR.cache : COLOR.disk, Math.min(1, glow[i] * 1.2));
        experts.setColorAt(i, color);
      }
    }
    experts.instanceColor.needsUpdate = true;

    // Particles flow from the SSD to the slot being read.
    for (let k = 0; k < P; k++) {
      const s = pState[k];
      s.p += dt * s.speed;
      if (s.p >= 1) Object.assign(s, newParticle(0));
      const t = s.p;
      const ease = t * t * (3 - 2 * t);
      const out = Math.sin(Math.PI * t) * s.bulge * s.side;
      pPos[k * 3] = s.sx + (s.ex - s.sx) * ease + out;
      pPos[k * 3 + 1] = 0.35 + (readY - 0.35) * ease;
      pPos[k * 3 + 2] = s.sz + (s.ez - s.sz) * ease;
      const a = 0.35 + 0.9 * Math.sin(Math.PI * t);
      const c = s.teal ? COLOR.disk : COLOR.violet;
      pCol[k * 3] = c.r * a;
      pCol[k * 3 + 1] = c.g * a;
      pCol[k * 3 + 2] = c.b * a;
    }
    pGeo.attributes.position.needsUpdate = true;
    pGeo.attributes.color.needsUpdate = true;

    // Tokens rise and fade.
    for (let i = tokens.length - 1; i >= 0; i--) {
      const tk = tokens[i];
      tk.age += dt;
      tk.sprite.position.y = TOP + 0.3 + tk.age * 2.2;
      tk.sprite.position.x = Math.sin(tk.age * 3) * 0.2;
      tk.sprite.material.opacity = Math.max(0, 1 - tk.age / 1.6);
      if (tk.age > 1.6) {
        tower.remove(tk.sprite);
        tk.sprite.material.dispose();
        tokens.splice(i, 1);
      }
    }

    dust.rotation.y += dt * 0.01;
    ssdLight.intensity = 12 + Math.sin(time * 3) * 3;
  }

  // ----- Camera, layout and the render loop -----
  let width = 1;
  let height = 1;
  function layout() {
    const rect = hero.getBoundingClientRect();
    width = Math.max(1, rect.width);
    height = Math.max(1, rect.height);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // On wide screens the text is on the left, so shift the scene right; on narrow ones the
    // text is on top, so shift it down.
    if (width > 960) {
      camera.setViewOffset(width, height, -width * 0.16, -height * 0.05, width, height);
    } else {
      camera.setViewOffset(width, height, 0, -height * 0.24, width, height);
    }
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(layout).observe(hero);
  layout();

  function placeCamera() {
    pointer.x += (pointer.tx - pointer.x) * 0.05;
    pointer.y += (pointer.ty - pointer.y) * 0.05;
    const angle = 0.65 + time * 0.07 + pointer.x * 0.35;
    const radius = width > 960 ? 16.5 : 18.5;
    camera.position.set(Math.sin(angle) * radius, CENTER_Y + 3.6 + pointer.y * 1.4, Math.cos(angle) * radius);
    camera.lookAt(0, CENTER_Y - 0.6, 0);
  }

  if (finePointer) {
    hero.addEventListener('pointermove', (ev) => {
      const r = hero.getBoundingClientRect();
      pointer.tx = ((ev.clientX - r.left) / r.width - 0.5) * 2;
      pointer.ty = ((ev.clientY - r.top) / r.height - 0.5) * 2;
    });
    hero.addEventListener('pointerleave', () => { pointer.tx = 0; pointer.ty = 0; });
  }

  if (reduceMotion) {
    // One still frame, mid-pass.
    for (let i = 0; i < 9; i++) step(0.13);
    placeCamera();
    renderer.render(scene, camera);
    new ResizeObserver(() => { placeCamera(); renderer.render(scene, camera); }).observe(hero);
    stream.fill();
    return;
  }

  // Start mid-pass, so the first frame already shows data flowing and experts lit.
  for (let i = 0; i < 150; i++) step(1 / 60);
  placeCamera();
  renderer.render(scene, camera);

  let visible = true;
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }).observe(hero);
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = Math.min(clock.getDelta(), 0.05);
    if (!visible || document.hidden) return;
    step(dt);
    placeCamera();
    renderer.render(scene, camera);
  });
}

/** A soft round sprite for particles. */
function dotTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.25, 'rgba(255,255,255,0.85)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** The "generated tokens" panel: one word per completed pass. */
function createTokenStream(el) {
  const text = ' The sky appears blue because molecules in the air scatter short, blue wavelengths of sunlight much more than long, red ones, so blue light reaches your eyes from every part of the sky.';
  const words = text.match(/\s*\S+/g) || [];
  let i = 0;
  const caret = el?.querySelector('.nvl-caret');
  return {
    next() {
      if (!el) return;
      if (i >= words.length) {
        i = 0;
        el.querySelectorAll('.nvl-tok').forEach((n) => n.remove());
      }
      const span = document.createElement('span');
      span.className = 'nvl-tok';
      span.textContent = i === 0 ? words[i].trimStart() : words[i];
      el.insertBefore(span, caret);
      i += 1;
      // Keep the panel short: drop the oldest words.
      while (el.textContent.length > 150) el.querySelector('.nvl-tok')?.remove();
    },
    fill() {
      for (let k = 0; k < 14; k++) this.next();
    },
  };
}

// ---------------------------------------------------------------------------------------
// Interactive sections

function initTabs() {
  document.querySelectorAll('[data-tabs]').forEach((box) => {
    const tabs = box.querySelectorAll('[data-tab]');
    tabs.forEach((tab) => tab.addEventListener('click', () => {
      tabs.forEach((t) => t.setAttribute('aria-selected', String(t === tab)));
      box.querySelectorAll('[data-panel]').forEach((p) => { p.hidden = p.dataset.panel !== tab.dataset.tab; });
    }));
    // Show the visitor's own system first.
    if (/Linux|X11/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent)) {
      box.querySelector('[data-tab="linux"]')?.click();
    }
  });
}

function initCopy() {
  document.querySelectorAll('.nvl-copy').forEach((btn) => btn.addEventListener('click', async () => {
    const code = btn.parentElement.querySelector('code')?.textContent ?? '';
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(btn.parentElement.querySelector('code'));
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      btn.textContent = 'Selected';
    }
    btn.classList.add('is-done');
    setTimeout(() => { btn.textContent = 'Copy'; btn.classList.remove('is-done'); }, 1600);
  }));
}

function onVisible(elements, callback, threshold = 0.2) {
  const list = [...elements];
  if (!list.length) return;
  if (!('IntersectionObserver' in window)) {
    list.forEach((el) => callback(el));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        io.unobserve(entry.target);
        callback(entry.target);
      }
    });
  }, { threshold });
  list.forEach((el) => io.observe(el));
}

function initReveal() {
  const els = document.querySelectorAll('.nvl-reveal');
  // Stagger siblings that appear together.
  els.forEach((el) => {
    const siblings = [...el.parentElement.children].filter((c) => c.classList.contains('nvl-reveal'));
    el.style.transitionDelay = `${Math.min(siblings.indexOf(el), 5) * 90}ms`;
  });
  onVisible(els, (el) => el.classList.add('is-visible'), 0.12);
}

function initCounters() {
  onVisible(document.querySelectorAll('[data-count]'), (el) => {
    const target = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals || '0', 10);
    if (reduceMotion || target === 0) {
      el.textContent = target.toFixed(decimals);
      return;
    }
    const start = performance.now();
    const dur = 1500;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = (target * eased).toFixed(decimals);
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }, 0.5);
}

function initBars() {
  const bars = document.querySelectorAll('.nvl-bar');
  const max = Math.max(...[...bars].map((b) => parseFloat(b.dataset.value)));
  onVisible(document.querySelectorAll('.nvl-bench'), (bench) => {
    bench.querySelectorAll('.nvl-bar').forEach((bar, i) => {
      const frac = parseFloat(bar.dataset.value) / max;
      setTimeout(() => { bar.style.width = `calc((100% - 5.5rem) * ${frac.toFixed(4)})`; }, reduceMotion ? 0 : i * 120);
    });
  }, 0.3);
}

function initTilt() {
  if (reduceMotion || !finePointer) return;
  document.querySelectorAll('.nvl-tilt').forEach((el) => {
    el.addEventListener('pointermove', (ev) => {
      const r = el.getBoundingClientRect();
      const x = (ev.clientX - r.left) / r.width - 0.5;
      const y = (ev.clientY - r.top) / r.height - 0.5;
      el.style.setProperty('--ry', `${(x * 12).toFixed(2)}deg`);
      el.style.setProperty('--rx', `${(-y * 12).toFixed(2)}deg`);
    });
    el.addEventListener('pointerleave', () => {
      el.style.setProperty('--rx', '0deg');
      el.style.setProperty('--ry', '0deg');
    });
  });
}

/** The terminal: types commands, prints their output, then streams an answer. */
function initTerminal() {
  const body = document.getElementById('nvl-term-body');
  const term = document.getElementById('nvl-term');
  if (!body || !term) return;

  // [kind, text]: "cmd" is typed after a prompt; "out" lines appear one by one; "stream"
  // appears word by word.
  const script = [
    ['cmd', 'nvserve convert Qwen3-30B-A3B-Q4_K_M.gguf qwen3.nvpack'],
    ['out', '<span class="d">Converting: 100%  (17.3 GiB / 17.3 GiB)</span>'],
    ['out', 'Wrote qwen3.nvpack in 24.9 s'],
    ['out', '<span class="d">  qwen3moe · 48 layers · 128 experts per layer, 8 per token</span>'],
    ['cmd', 'nvserve serve qwen3.nvpack --mem-limit 4G --no-think'],
    ['out', '<span class="d">[memory plan]</span>'],
    ['out', '<span class="d">  weights (2 slots, 8 expert reads + 8 ahead)</span>  533.5 MiB'],
    ['out', '<span class="d">  expert cache</span>                          <span class="a">2.1 GiB</span>'],
    ['out', '<span class="d">  total</span>                                 <span class="g">3.3 GiB of 4.0 GiB</span>'],
    ['out', '[serving `qwen3` on <span class="p">http://127.0.0.1:8080/v1</span>]'],
    ['cmd', `curl -s localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}]}' | jq -r '.choices[0].message.content'`],
    ['stream', 'The sky looks blue because air molecules scatter short blue wavelengths of sunlight far more than red ones, so blue light reaches you from every direction.'],
  ];

  let run = 0;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function play() {
    const id = ++run;
    body.innerHTML = '';
    const live = () => id === run;
    for (const [kind, text] of script) {
      if (!live()) return;
      if (kind === 'cmd') {
        const line = document.createElement('div');
        line.innerHTML = '<span class="p">$ </span><span class="c"></span>';
        body.appendChild(line);
        const target = line.querySelector('.c');
        for (const ch of text) {
          if (!live()) return;
          target.textContent += ch;
          await sleep(reduceMotion ? 0 : 18 + Math.random() * 30);
        }
        await sleep(reduceMotion ? 0 : 380);
      } else if (kind === 'out') {
        const line = document.createElement('div');
        line.innerHTML = text;
        body.appendChild(line);
        await sleep(reduceMotion ? 0 : 140);
      } else {
        const line = document.createElement('div');
        line.className = 'g';
        body.appendChild(line);
        for (const word of text.match(/\s*\S+/g)) {
          if (!live()) return;
          line.textContent += word;
          await sleep(reduceMotion ? 0 : 90);
        }
      }
      body.scrollTop = body.scrollHeight;
    }
  }

  onVisible([term], () => play(), 0.35);
  term.querySelector('.nvl-term__replay')?.addEventListener('click', () => play());
}
