import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

import { CeremonyAudio } from './audio/ceremonyAudio.js';
import { createCeremonialCandle } from './scene/candleAndFlame.js';
import { createKuthuVilakku } from './scene/kuthuVilakku.js';
import { createInauguralHall } from './scene/inauguralHall.js';
import { loadSareeWoman } from './scene/sareeSystem.js';
import { CharacterAnimator } from './scene/characterAnimator.js';

const canvas = document.getElementById('webgl-canvas');
const welcomeOverlay = document.getElementById('welcome-overlay');
const btnStart = document.getElementById('btn-start');
const btnAudio = document.getElementById('btn-audio');
const btnAudioLabel = document.getElementById('btn-audio-label');
const btnReplay = document.getElementById('btn-replay');
const interactionHud = document.getElementById('interaction-hud');
const promptPill = document.getElementById('prompt-pill');
const promptText = document.getElementById('prompt-text');
const lampProgress = document.getElementById('lamp-progress');
const wicksCountEl = document.getElementById('wicks-count');
const wickDots = Array.from(document.querySelectorAll('.wick-dot'));
const btnGrabCandle = document.getElementById('btn-grab-candle');
const captionBox = document.getElementById('caption-box');
const captionText = document.getElementById('caption-text');
const celebrationBanner = document.getElementById('celebration-banner');

// Post-processed ACES Filmic WebGL renderer with golden UnrealBloomPass
const pixelRatio = Math.min(window.devicePixelRatio, 1.5);
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(pixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color('#2b1a12');
scene.fog = new THREE.FogExp2('#2b1a12', 0.014);

// Balanced warm temple environment reflection map (burnished 24k brass highlights + zero blackish dead zones!)
function createWarmBrassEnvMap() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createLinearGradient(0, 0, 0, 128);
  g.addColorStop(0, '#fff2c4');
  g.addColorStop(0.32, '#ffd078');
  g.addColorStop(0.55, '#b8763a');
  g.addColorStop(0.8, '#7d4a26');
  g.addColorStop(1, '#54321c');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 128);
  for (let i = 0; i < 8; i++) {
    ctx.fillStyle = 'rgba(255, 244, 210, 0.55)';
    ctx.beginPath();
    ctx.arc(18 + i * 32, 36 + (i % 2) * 20, 16, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
scene.environment = createWarmBrassEnvMap();

const camera = new THREE.PerspectiveCamera(
  44,
  window.innerWidth / window.innerHeight,
  0.04,
  40
);
camera.position.set(0.12, 1.50, 3.05);

// Balanced 360-degree temple illumination so rotating reveals organized warm stone & gleaming brass everywhere
const hemiLight = new THREE.HemisphereLight(0xfff0cc, 0x8f5630, 1.15);
scene.add(hemiLight);

const keyDir = new THREE.DirectionalLight(0xffe8c2, 1.45);
keyDir.position.set(-1.4, 3.2, 2.6);
scene.add(keyDir);

const fillDir = new THREE.DirectionalLight(0xffd6a0, 0.9);
fillDir.position.set(1.8, 2.2, 2.2);
scene.add(fillDir);

const rimDir = new THREE.DirectionalLight(0xffbe68, 1.0);
rimDir.position.set(0.0, 2.8, -2.8);
scene.add(rimDir);

const orbitControls = new OrbitControls(camera, canvas);
orbitControls.enableDamping = true;
orbitControls.enabled = false;
orbitControls.minDistance = 1.2;
orbitControls.maxDistance = 5.8;
orbitControls.maxPolarAngle = Math.PI * 0.50;

const composer = new EffectComposer(renderer);
composer.setPixelRatio(pixelRatio);
composer.setSize(window.innerWidth, window.innerHeight);

const renderPass = new RenderPass(scene, camera);
const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  0.26,
  0.56,
  0.86
);
bloomPass.bloomTintColors = [
  new THREE.Vector3(1.0, 0.98, 0.93),
  new THREE.Vector3(1.0, 0.94, 0.8),
  new THREE.Vector3(1.0, 0.88, 0.64),
  new THREE.Vector3(1.0, 0.81, 0.48),
  new THREE.Vector3(1.0, 0.74, 0.38),
];
const outputPass = new OutputPass();

composer.addPass(renderPass);
composer.addPass(bloomPass);
composer.addPass(outputPass);

// Scene assemblies (load Temple Hall, Kuthu Vilakku, & Saree Host in parallel)
const DEFAULT_LAMP_POS = new THREE.Vector3(0, 0.012, -0.35);
const DEFAULT_STAND_POS = new THREE.Vector3(-1.45, 0.72, 0.45);
let hall = null;
let kuthuVilakku = null;

const candle = createCeremonialCandle();
candle.root.position.copy(DEFAULT_STAND_POS);
candle.root.visible = true;
scene.add(candle.root);

// Invisible touch/click target sphere centered on the held candle for effortless grabbing
const candleGrabSphere = new THREE.Mesh(
  new THREE.SphereGeometry(0.16, 12, 10),
  new THREE.MeshBasicMaterial({ visible: false })
);
candleGrabSphere.position.set(0, 0.08, 0);
candle.root.add(candleGrabSphere);

const hallPromise = createInauguralHall().then((h) => {
  hall = h;
  scene.add(hall.root);
  if (currentPhase === PHASE.PRE_START || currentPhase === PHASE.WELCOME) {
    candle.root.position.copy(hall.candleMountPosition || DEFAULT_STAND_POS);
    candle.root.rotation.set(0, 0, 0);
    candle.root.visible = true;
  }
  return h;
});

const kuthuPromise = createKuthuVilakku().then((kv) => {
  kuthuVilakku = kv;
  kuthuVilakku.root.position.copy(DEFAULT_LAMP_POS);
  scene.add(kuthuVilakku.root);
  return kv;
});

const audio = new CeremonyAudio();

let woman = null;
let animator = null;
let womanPromise = null;

function ensureWomanLoaded() {
  if (!womanPromise) {
    womanPromise = loadSareeWoman()
      .then((loaded) => {
        woman = loaded;
        woman.model.position.set(-0.34, 0, 0.42);
        woman.model.rotation.y = 0.22;
        scene.add(woman.model);
        animator = new CharacterAnimator(woman);
        animator.update(0, 0.016, 'WELCOME', 0, 0);
        return loaded;
      })
      .catch((err) => {
        console.error('Character model failed to load:', err);
        return null;
      });
  }
  return womanPromise;
}

ensureWomanLoaded();

const PHASE = {
  PRE_START: 'PRE_START',
  WELCOME: 'WELCOME',
  FETCH_CANDLE: 'FETCH_CANDLE',
  APPROACH: 'APPROACH',
  OFFER_CANDLE: 'OFFER_CANDLE',
  LIGHT_LAMP: 'LIGHT_LAMP',
  CELEBRATION: 'CELEBRATION',
};

let currentPhase = PHASE.PRE_START;
let phaseStartTime = 0;
let celebrationBoost = 0;
let celebrationZoomProgress = 0;
let targetLampRotY = 0;
let pendingCelebrationTimer = null;
let candlePullbackUntil = 0;
let walkCycle = 0;
let pickedUpCandle = false;

const celebStartPos = new THREE.Vector3();
const celebStartLook = new THREE.Vector3();
const camTargetPos = new THREE.Vector3(0.12, 1.50, 3.05);
const camTargetLook = new THREE.Vector3(-0.28, 1.08, 0.05);
const currentLookAt = new THREE.Vector3(-0.28, 1.08, 0.05);

// User-controlled candle during LIGHT_LAMP
const userCandleTarget = new THREE.Vector3(-0.28, 0.72, 0.02);
const pointerNDC = new THREE.Vector2(0, 0);
const raycaster = new THREE.Raycaster();
const bowlPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.87);
const hitPoint = new THREE.Vector3();
let isDraggingCandle = false;
let pointerMoved = false;
const keysPressed = new Set();

const _handWorldPos = new THREE.Vector3();
const _handWorldQuat = new THREE.Quaternion();
const _candleOffsetLocal = new THREE.Vector3(0.008, 0.054, 0.032);
const _candleWorldOffset = new THREE.Vector3();
const _handAttachTarget = new THREE.Vector3();
const _camP1 = new THREE.Vector3();
const _camP2 = new THREE.Vector3();
const _camP3 = new THREE.Vector3();
const _camL1 = new THREE.Vector3();
const _camL2 = new THREE.Vector3();
const _camL3 = new THREE.Vector3();

function computeHandCandlePosition(handBoneName = 'RightHand', outPos = _handAttachTarget) {
  const bone = woman?.bones?.[handBoneName];
  if (!bone) return false;
  bone.getWorldPosition(_handWorldPos);
  bone.getWorldQuaternion(_handWorldQuat);

  _candleWorldOffset.copy(_candleOffsetLocal).applyQuaternion(_handWorldQuat);
  outPos.copy(_handWorldPos).add(_candleWorldOffset);
  outPos.y -= 0.09;
  return true;
}

function attachCandleToHand(handBoneName = 'RightHand', blendAlpha = 1.0) {
  if (!computeHandCandlePosition(handBoneName, _handAttachTarget)) return;
  if (blendAlpha >= 1.0) {
    candle.root.position.copy(_handAttachTarget);
  } else {
    candle.root.position.lerp(_handAttachTarget, blendAlpha);
  }
  candle.root.rotation.set(0.03, 0, -0.03);
}

function showCaption(text) {
  captionText.textContent = text;
  captionBox.hidden = false;
}

function hideCaption() {
  captionBox.hidden = true;
}

function updateWickProgressUI() {
  if (!kuthuVilakku) return;
  const litCount = kuthuVilakku.litCount;
  wicksCountEl.textContent = `${litCount} / 5`;
  kuthuVilakku.wicks.forEach((w, idx) => {
    wickDots[idx]?.classList.toggle('lit', w.lit);
  });
}

async function setPhase(nextPhase) {
  if (nextPhase === PHASE.WELCOME && (!woman || !kuthuVilakku || !hall)) {
    btnStart.disabled = true;
    btnStart.textContent = 'Preparing Hall, Host & Lamp...';
    await Promise.all([ensureWomanLoaded(), kuthuPromise, hallPromise]);
    btnStart.disabled = false;
    btnStart.textContent = 'Begin Inaugural Ceremony';
  }

  currentPhase = nextPhase;
  phaseStartTime = performance.now() * 0.001;
  canvas.classList.remove('candle-drag', 'candle-grab-ready');

  if (nextPhase === PHASE.WELCOME) {
    welcomeOverlay.hidden = true;
    celebrationBanner.hidden = true;
    interactionHud.hidden = true;
    lampProgress.hidden = true;
    btnGrabCandle.hidden = true;
    orbitControls.enabled = false;
    pickedUpCandle = false;

    const standPos = hall?.candleMountPosition || DEFAULT_STAND_POS;
    candle.root.position.copy(standPos);
    candle.root.rotation.set(0, 0, 0);
    candle.root.visible = true;

    if (woman) {
      woman.model.visible = true;
      woman.model.position.set(-0.34, 0, 0.42);
      woman.model.rotation.y = 0.22;
    }

    const welcomeLine =
      'Welcome, sir. Thank you for coming. Let us illuminate the auspicious lamp.';
    showCaption(welcomeLine);
    audio.playTempleBell(528, 2.4, 0.14);
    audio.speak(welcomeLine, {
      onViseme: (v, strength) => {
        animator?.setViseme(v, strength);
      },
      onEnd: () => {
        animator?.setViseme('viseme_sil', 0);
        if (currentPhase === PHASE.WELCOME) {
          setPhase(PHASE.FETCH_CANDLE);
        }
      },
    });
  } else if (nextPhase === PHASE.FETCH_CANDLE) {
    walkCycle = 0;
    pickedUpCandle = false;
    if (woman) {
      woman.model.visible = true;
    }
    const standPos = hall?.candleMountPosition || DEFAULT_STAND_POS;
    candle.root.position.copy(standPos);
    candle.root.rotation.set(0, 0, 0);
    candle.root.visible = true;
    showCaption('Taking the sacred candle from the brass stand...');
  } else if (nextPhase === PHASE.APPROACH) {
    walkCycle = 0;
    if (woman) {
      woman.model.visible = true;
    }
    candle.root.visible = true;
    showCaption('Bringing the sacred candle to you, sir...');
  } else if (nextPhase === PHASE.OFFER_CANDLE) {
    if (woman) {
      woman.model.visible = true;
      woman.model.position.set(-0.08, 0, 0.85);
      woman.model.rotation.y = 0.14;
    }
    candle.root.visible = true;
    canvas.classList.add('candle-grab-ready');

    interactionHud.classList.remove('lamp-mode');
    interactionHud.classList.add('offer-mode');
    interactionHud.hidden = false;
    promptPill.hidden = true;
    lampProgress.hidden = true;
    btnGrabCandle.hidden = false;

    const offerLine = 'Here is the sacred candle for you, sir. Please take it.';
    showCaption(offerLine);
    audio.speak(offerLine, {
      onViseme: (v, strength) => animator?.setViseme(v, strength),
      onEnd: () => animator?.setViseme('viseme_sil', 0),
    });
  } else if (nextPhase === PHASE.LIGHT_LAMP) {
    audio.playCandlePickup();
    audio.stopSpeech();
    // ZERO hand/host body once Sir grabs the candle
    if (woman) {
      woman.model.visible = false;
    }
    hideCaption();

    canvas.classList.add('candle-drag');
    interactionHud.classList.remove('offer-mode');
    interactionHud.classList.add('lamp-mode');
    interactionHud.hidden = true;
    promptPill.hidden = true;
    lampProgress.hidden = true;
    btnGrabCandle.hidden = true;

    if (pendingCelebrationTimer) {
      clearTimeout(pendingCelebrationTimer);
      pendingCelebrationTimer = null;
    }

    candlePullbackUntil = 0;
    pointerMoved = false;
    const lp = hall?.lampMountPosition || DEFAULT_LAMP_POS;
    userCandleTarget.set(lp.x - 0.34, 0.665, lp.z + 0.38);
    candle.root.position.copy(userCandleTarget);
    candle.root.rotation.set(0, 0, 0);
    candle.root.visible = true;
    swirlNextUnlitWick();
    updateWickProgressUI();
  } else if (nextPhase === PHASE.CELEBRATION) {
    canvas.classList.remove('candle-drag', 'candle-grab-ready');
    candle.root.visible = false;
    if (woman) {
      woman.model.visible = false;
    }
    interactionHud.hidden = true;
    promptPill.hidden = true;
    lampProgress.hidden = true;
    hideCaption();
    celebrationBanner.hidden = true;
    celebrationZoomProgress = 0;
    celebStartPos.copy(camera.position);
    celebStartLook.copy(currentLookAt);
    audio.playGrandFinale();

    orbitControls.target.set(0.0, 0.96, -0.45);
    orbitControls.enabled = false;
  }
}

function normalizeSignedAngle(a) {
  let x = a;
  while (x > Math.PI) x -= Math.PI * 2;
  while (x < -Math.PI) x += Math.PI * 2;
  return x;
}

/**
 * Smoothly rotates the Kuthu Vilakku target angle so the next unlit wick
 * turns gracefully toward the user's comfortable front lighting zone.
 */
function swirlNextUnlitWick() {
  if (!kuthuVilakku) return;
  const unlit = kuthuVilakku.wicks.filter((w) => !w.lit);
  if (!unlit.length) return;
  const frontAzimuth = -Math.PI / 2 - 0.14;
  let bestDelta = Infinity;
  for (const w of unlit) {
    const delta = normalizeSignedAngle(frontAzimuth - (w.theta + targetLampRotY));
    if (Math.abs(delta) < Math.abs(bestDelta)) {
      bestDelta = delta;
    }
  }
  if (Number.isFinite(bestDelta)) {
    targetLampRotY += bestDelta;
  }
}

function tryGrabCandle() {
  if (currentPhase !== PHASE.OFFER_CANDLE) return;
  setPhase(PHASE.LIGHT_LAMP);
}

/**
 * Gently pulls the candle back and slightly outward from the oil bowl rim
 * right after lighting a wick so the user cleanly moves back in for the next spout.
 */
function pullCandleBackFromLamp(now) {
  const lp = hall?.lampMountPosition || DEFAULT_LAMP_POS;
  const dx = userCandleTarget.x - lp.x;
  const dz = userCandleTarget.z - lp.z;
  const len = Math.hypot(dx, dz);
  let nx = len > 0.01 ? dx / len : -0.35;
  let nz = len > 0.01 ? dz / len : 0.93;
  if (nz < 0.25) {
    nz = 0.45;
    const renorm = Math.hypot(nx, nz);
    nx /= renorm;
    nz /= renorm;
  }
  userCandleTarget.set(
    THREE.MathUtils.clamp(lp.x + nx * 0.43, lp.x - 0.44, lp.x + 0.44),
    0.682,
    THREE.MathUtils.clamp(lp.z + nz * 0.43, lp.z + 0.20, lp.z + 0.46)
  );
  candlePullbackUntil = now + 0.28;
}

/**
 * Checks proximity of candle flame to each of the 5 Kuthu Vilakku wicks
 * and swirls the next unlit spout cleanly toward the user after each ignition.
 */
function checkDirectionalLighting(dt, now) {
  if (currentPhase !== PHASE.LIGHT_LAMP || !kuthuVilakku) return;
  const flameWorld = new THREE.Vector3();
  candle.root.updateMatrixWorld(true);
  flameWorld.copy(candle.flameTipLocal).applyMatrix4(candle.root.matrixWorld);

  let anyNew = false;
  let nearestUnlitDist = Infinity;
  let nearestUnlitPos = null;

  for (const w of kuthuVilakku.wicks) {
    if (w.lit) continue;
    const wickWorld = new THREE.Vector3();
    w.anchor.getWorldPosition(wickWorld);
    wickWorld.y += 0.02;

    const d = flameWorld.distanceTo(wickWorld);
    if (d < nearestUnlitDist) {
      nearestUnlitDist = d;
      nearestUnlitPos = wickWorld;
    }

    // Manual ignition: user brings candle flame genuinely close (0.125m) to each individual spout
    if (d < 0.125) {
      if (kuthuVilakku.lightWick(w.index)) {
        audio.playWickIgnite(w.index);
        anyNew = true;
      }
    }
  }

  // Very subtle magnet assist only when extremely close — skip while pulling back after ignition
  if (pointerMoved && now >= candlePullbackUntil && nearestUnlitPos && nearestUnlitDist < 0.08) {
    const magnetPull = Math.min(1, dt * 2.5);
    userCandleTarget.x = THREE.MathUtils.lerp(
      userCandleTarget.x,
      nearestUnlitPos.x,
      magnetPull * 0.08
    );
    userCandleTarget.z = THREE.MathUtils.lerp(
      userCandleTarget.z,
      nearestUnlitPos.z,
      magnetPull * 0.08
    );
  }

  if (anyNew) {
    updateWickProgressUI();
    const litCount = kuthuVilakku.wicks.filter((w) => w.lit).length;
    if (litCount >= 5) {
      // Short ignition spark beat then immediate smooth zoom-out (zero stall/trucking)
      if (!pendingCelebrationTimer) {
        pendingCelebrationTimer = setTimeout(() => {
          pendingCelebrationTimer = null;
          if (currentPhase === PHASE.LIGHT_LAMP) {
            setPhase(PHASE.CELEBRATION);
          }
        }, 150);
      }
    } else {
      pullCandleBackFromLamp(now);
      swirlNextUnlitWick();
    }
  }
}

// Event listeners
btnStart.addEventListener('click', () => {
  audio.unlock();
  setPhase(PHASE.WELCOME);
});

btnAudio.addEventListener('click', () => {
  audio.unlock();
  const nextMuted = !audio.muted;
  audio.setMuted(nextMuted);
  btnAudio.setAttribute('aria-pressed', String(nextMuted));
  btnAudioLabel.textContent = nextMuted ? 'Sound Off' : 'Sound On';
});

btnReplay.addEventListener('click', () => {
  audio.unlock();
  audio.stopSpeech();
  if (pendingCelebrationTimer) {
    clearTimeout(pendingCelebrationTimer);
    pendingCelebrationTimer = null;
  }
  kuthuVilakku?.resetWicks();
  if (kuthuVilakku) {
    kuthuVilakku.root.rotation.y = 0;
  }
  celebrationBoost = 0;
  targetLampRotY = 0;
  updateWickProgressUI();
  setPhase(PHASE.WELCOME);
});

btnGrabCandle.addEventListener('click', tryGrabCandle);

function updatePointerNDC(ev) {
  const rect = canvas.getBoundingClientRect();
  pointerNDC.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
}

function moveCandleToPointer() {
  raycaster.setFromCamera(pointerNDC, camera);
  if (raycaster.ray.intersectPlane(bowlPlane, hitPoint)) {
    const lp = hall?.lampMountPosition || DEFAULT_LAMP_POS;
    const cx = lp.x;
    const cz = lp.z;
    // Full 360° candle movement around the oil bowl so user can reach all 5 wick directions manually;
    // offset slightly so the leaned candle flame tip sits directly under the user's cursor!
    const dx = THREE.MathUtils.clamp(hitPoint.x - cx, -0.44, 0.44);
    const dz = THREE.MathUtils.clamp(hitPoint.z - cz, -0.40, 0.46);
    userCandleTarget.set(cx + dx - 0.022, 0.655, cz + dz + 0.024);
  }
}

canvas.addEventListener('pointerdown', (ev) => {
  updatePointerNDC(ev);
  if (currentPhase === PHASE.OFFER_CANDLE) {
    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObject(candle.root, true);
    if (hits.length > 0 || (pointerNDC.x > -0.6 && pointerNDC.x < 0.6)) {
      tryGrabCandle();
    }
    return;
  }
  if (currentPhase === PHASE.LIGHT_LAMP) {
    candlePullbackUntil = 0;
    isDraggingCandle = true;
    pointerMoved = true;
    moveCandleToPointer();
  }
});

canvas.addEventListener('pointermove', (ev) => {
  updatePointerNDC(ev);
  if (currentPhase === PHASE.LIGHT_LAMP && (ev.pointerType === 'mouse' || isDraggingCandle)) {
    if (performance.now() * 0.001 >= candlePullbackUntil) {
      pointerMoved = true;
      moveCandleToPointer();
    }
  }
});

window.addEventListener('pointerup', () => {
  isDraggingCandle = false;
});

window.addEventListener('keydown', (ev) => {
  keysPressed.add(ev.key.toLowerCase());
  if (currentPhase === PHASE.OFFER_CANDLE && (ev.key === 'Enter' || ev.key === ' ')) {
    ev.preventDefault();
    tryGrabCandle();
  }
});
window.addEventListener('keyup', (ev) => {
  keysPressed.delete(ev.key.toLowerCase());
});

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const pr = Math.min(window.devicePixelRatio, 1.5);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(pr);
  renderer.setSize(w, h);
  composer.setPixelRatio(pr);
  composer.setSize(w, h);
});

// Silky-smooth 60fps animation loop
let lastTime = performance.now() * 0.001;

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now() * 0.001;
  const dt = Math.min(0.05, now - lastTime);
  lastTime = now;

  const phaseElapsed = now - phaseStartTime;
  const litRatio = kuthuVilakku ? kuthuVilakku.litCount / 5 : 0;
  celebrationBoost = THREE.MathUtils.lerp(
    celebrationBoost,
    currentPhase === PHASE.CELEBRATION ? 1.0 : litRatio * 0.65,
    dt * 2.5
  );

  // Calibrated bloom strength: keep skin & rice-flour Kolam razor crisp while flames & halos radiate warmth
  const targetBloomStrength =
    currentPhase === PHASE.CELEBRATION
      ? 0.25 + celebrationBoost * 0.08
      : currentPhase === PHASE.LIGHT_LAMP
        ? 0.24 + litRatio * 0.08
        : 0.22;
  bloomPass.strength = THREE.MathUtils.lerp(
    bloomPass.strength,
    targetBloomStrength,
    Math.min(1, dt * 3.0)
  );
  renderer.toneMappingExposure = 1.00 + celebrationBoost * 0.03;

  const targetFov = currentPhase === PHASE.CELEBRATION ? 46 : 44;
  if (Math.abs(camera.fov - targetFov) > 0.005) {
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, Math.min(1, dt * 3.2));
    camera.updateProjectionMatrix();
  }

  hall?.update(now, dt, celebrationBoost);
  kuthuVilakku?.update(now, dt, currentPhase === PHASE.LIGHT_LAMP);

  if (kuthuVilakku) {
    if (currentPhase === PHASE.LIGHT_LAMP) {
      // Swirl next unlit wick slowly & smoothly into comfortable front zone
      kuthuVilakku.root.rotation.y = THREE.MathUtils.lerp(
        kuthuVilakku.root.rotation.y,
        targetLampRotY,
        Math.min(1, dt * 2.1)
      );
    } else if (currentPhase === PHASE.CELEBRATION) {
      kuthuVilakku.root.rotation.y += dt * 0.14;
    }
  }

  if (currentPhase === PHASE.LIGHT_LAMP) {
    const speed = 0.72 * dt;
    if (keysPressed.has('arrowleft') || keysPressed.has('a')) {
      userCandleTarget.x -= speed;
      pointerMoved = true;
    }
    if (keysPressed.has('arrowright') || keysPressed.has('d')) {
      userCandleTarget.x += speed;
      pointerMoved = true;
    }
    if (keysPressed.has('arrowup') || keysPressed.has('w')) {
      userCandleTarget.z -= speed;
      pointerMoved = true;
    }
    if (keysPressed.has('arrowdown') || keysPressed.has('s')) {
      userCandleTarget.z += speed;
      pointerMoved = true;
    }

    const lp = hall?.lampMountPosition || DEFAULT_LAMP_POS;
    if (!pointerMoved) {
      userCandleTarget.set(
        lp.x - 0.34,
        0.665 + Math.sin(now * 2.2) * 0.012,
        lp.z + 0.38
      );
    }

    candle.root.position.lerp(
      userCandleTarget,
      Math.min(1, dt * (now < candlePullbackUntil ? 10 : 14))
    );
    candle.root.rotation.set(
      -0.14 + THREE.MathUtils.clamp((userCandleTarget.z - candle.root.position.z) * 1.1, -0.18, 0.18),
      0,
      -0.16 + THREE.MathUtils.clamp((candle.root.position.x - userCandleTarget.x) * 1.1, -0.18, 0.18)
    );

    // Zero host hand/body during LIGHT_LAMP — Sir moves ONLY the clean beeswax candle manually
    checkDirectionalLighting(dt, now);

    camTargetPos.set(
      lp.x,
      1.52,
      lp.z + 1.56
    );
    camTargetLook.set(
      lp.x,
      0.78,
      lp.z
    );
  } else if (animator && woman?.model.visible) {
    if (currentPhase === PHASE.FETCH_CANDLE) {
      if (phaseElapsed < 1.35) {
        walkCycle += dt * 5.2;
        const moveP = Math.min(1, phaseElapsed / 1.35);
        const moveEase = moveP < 0.5 ? 2 * moveP * moveP : 1 - Math.pow(-2 * moveP + 2, 2) / 2;
        woman.model.position.set(
          THREE.MathUtils.lerp(-0.34, -1.04, moveEase),
          0,
          THREE.MathUtils.lerp(0.42, 0.45, moveEase)
        );
        const turnP = THREE.MathUtils.smoothstep(phaseElapsed, 0.0, 0.85);
        woman.model.rotation.y = THREE.MathUtils.lerp(0.22, -1.52, turnP);
      } else {
        woman.model.position.set(-1.04, 0, 0.45);
        const turnBackP = THREE.MathUtils.smoothstep(phaseElapsed, 2.50, 3.20);
        woman.model.rotation.y = THREE.MathUtils.lerp(-1.52, -0.68, turnBackP);
      }
    } else if (currentPhase === PHASE.APPROACH) {
      walkCycle += dt * 5.2;
      const walkP = Math.min(1, phaseElapsed / 2.10);
      const ease = walkP < 0.5 ? 2 * walkP * walkP : 1 - Math.pow(-2 * walkP + 2, 2) / 2;
      woman.model.position.set(
        THREE.MathUtils.lerp(-1.04, -0.08, ease),
        0,
        THREE.MathUtils.lerp(0.45, 0.85, ease)
      );
      woman.model.rotation.y = THREE.MathUtils.lerp(-0.68, 0.14, ease);
    }

    const animPhase =
      currentPhase === PHASE.PRE_START ? 'WELCOME' : currentPhase;
    animator.update(now, dt, animPhase, phaseElapsed, walkCycle);

    if (currentPhase === PHASE.FETCH_CANDLE) {
      const standPos = hall?.candleMountPosition || DEFAULT_STAND_POS;
      if (phaseElapsed < 1.95) {
        candle.root.position.copy(standPos);
        candle.root.rotation.set(0, 0, 0);
      } else {
        if (!pickedUpCandle) {
          pickedUpCandle = true;
          audio.playTempleBell(880, 0.9, 0.05);
        }
        const liftBlend = THREE.MathUtils.smoothstep(phaseElapsed, 1.95, 2.45);
        attachCandleToHand('RightHand', phaseElapsed < 2.45 ? Math.max(0.22, liftBlend) : 1.0);
      }
    } else if (currentPhase === PHASE.APPROACH || currentPhase === PHASE.OFFER_CANDLE) {
      attachCandleToHand('RightHand', 1.0);
    }
  }

  if (candle.root.visible) {
    candle.update(now);
  }

  const narrowPull = Math.max(0, 1.55 - camera.aspect) * 1.45;
  const narrowZoomPull = Math.max(0, 1.25 - camera.aspect) * 0.42;

  if (currentPhase === PHASE.PRE_START) {
    camTargetPos.set(0.12, 1.50, 3.05 + narrowPull);
    camTargetLook.set(-0.28, 1.08, 0.05);
  } else if (currentPhase === PHASE.WELCOME) {
    camTargetPos.set(0.06, 1.48, 2.72 + narrowPull * 0.85);
    camTargetLook.set(-0.26, 1.16, 0.14);
    if (phaseElapsed >= 6.8) {
      setPhase(PHASE.FETCH_CANDLE);
    }
  } else if (currentPhase === PHASE.FETCH_CANDLE) {
    const trackIn = THREE.MathUtils.smoothstep(phaseElapsed, 0.0, 1.65);
    const trackOut = THREE.MathUtils.smoothstep(phaseElapsed, 2.35, 3.20);
    _camP1.set(0.06, 1.48, 2.72 + narrowPull * 0.85);
    _camP2.set(-0.36, 1.38, 2.30 + narrowPull * 0.55);
    _camP3.set(-0.22, 1.46, 2.26 + narrowPull * 0.45);
    camTargetPos.copy(_camP1).lerp(_camP2, trackIn).lerp(_camP3, trackOut);

    _camL1.set(-0.26, 1.16, 0.14);
    _camL2.set(-1.14, 0.96, 0.45);
    _camL3.set(-0.82, 1.18, 0.50);
    camTargetLook.copy(_camL1).lerp(_camL2, trackIn).lerp(_camL3, trackOut);

    if (phaseElapsed >= 3.25) {
      setPhase(PHASE.APPROACH);
    }
  } else if (currentPhase === PHASE.APPROACH) {
    const t = THREE.MathUtils.smoothstep(phaseElapsed, 0.0, 2.10);
    camTargetPos.set(
      THREE.MathUtils.lerp(-0.22, 0.05, t),
      THREE.MathUtils.lerp(1.46, 1.48, t),
      THREE.MathUtils.lerp(2.26 + narrowPull * 0.45, 2.38 + narrowZoomPull, t)
    );
    camTargetLook.set(
      THREE.MathUtils.lerp(-0.82, -0.04, t),
      THREE.MathUtils.lerp(1.18, 1.38, t),
      THREE.MathUtils.lerp(0.50, 0.85, t)
    );
    if (phaseElapsed >= 2.15) {
      setPhase(PHASE.OFFER_CANDLE);
    }
  } else if (currentPhase === PHASE.OFFER_CANDLE) {
    // Full Host 3/4 portrait zoom-in: entire face, sindoor, jasmine flowers, saree, bangles, and extended candle unobstructed
    camTargetPos.set(0.05, 1.48, 2.38 + narrowZoomPull);
    camTargetLook.set(-0.04, 1.38, 0.85);
  } else if (currentPhase === PHASE.CELEBRATION) {
    celebrationZoomProgress = Math.min(1, celebrationZoomProgress + dt * 0.48);
    if (celebrationZoomProgress < 1) {
      const narrowPull = Math.max(0, 1.35 - camera.aspect) * 1.15;
      camTargetPos.set(0.0, 1.52, 4.06 + narrowPull);
      camTargetLook.set(0.0, 0.96, -0.45);
      const t = celebrationZoomProgress * celebrationZoomProgress * (3 - 2 * celebrationZoomProgress);
      camera.position.lerpVectors(celebStartPos, camTargetPos, t);
      currentLookAt.lerpVectors(celebStartLook, camTargetLook, t);
      camera.lookAt(currentLookAt);
      orbitControls.target.copy(currentLookAt);
    } else {
      orbitControls.enabled = true;
      orbitControls.update();
      // Keep camera safely inside the sculpted temple hall & clear of rear sanctum drapes (z = -3.92)
      camera.position.x = THREE.MathUtils.clamp(camera.position.x, -4.3, 4.3);
      camera.position.y = THREE.MathUtils.clamp(camera.position.y, 0.55, 3.25);
      camera.position.z = THREE.MathUtils.clamp(camera.position.z, -3.20, 4.55);
      camera.lookAt(orbitControls.target);
    }
  }

  if (window.__CAMERA_OVERRIDE__) {
    const p = window.__CAMERA_OVERRIDE__.pos;
    const l = window.__CAMERA_OVERRIDE__.look;
    if (Array.isArray(p)) camera.position.set(p[0], p[1], p[2]);
    else camera.position.copy(p);
    if (Array.isArray(l)) camera.lookAt(l[0], l[1], l[2]);
    else camera.lookAt(l);
  } else if (currentPhase !== PHASE.CELEBRATION) {
    camera.position.lerp(camTargetPos, Math.min(1, dt * 3.8));
    currentLookAt.lerp(camTargetLook, Math.min(1, dt * 4.2));
    camera.lookAt(currentLookAt);
  }

  composer.render(dt);
}

window.THREE = THREE;
window.__CEREMONY__ = {
  hallPromise,
  setPhase,
  PHASE,
  camTargetPos,
  camTargetLook,
  currentLookAt,
  camera,
  scene,
  get hall() { return hall; },
};

animate();
