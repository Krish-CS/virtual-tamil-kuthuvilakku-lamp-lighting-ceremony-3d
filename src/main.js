import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import brandLogoUrl from 'virtual:krish-logo';

import { CeremonyAudio } from './audio/ceremonyAudio.js';
import { createCeremonialCandle } from './scene/candleAndFlame.js';
import { createKuthuVilakku } from './scene/kuthuVilakku.js';
import { createInauguralHall } from './scene/inauguralHall.js';
import { loadSareeWoman } from './scene/sareeSystem.js';
import { CharacterAnimator } from './scene/characterAnimator.js';

const canvas = document.getElementById('webgl-canvas');
const ceremonyLoader = document.getElementById('ceremony-loader');
const loaderStatusEl = document.getElementById('loader-status');
const loaderProgressBar = document.getElementById('loader-progress-bar');
const loaderPercentEl = document.getElementById('loader-percent');
const btnAudio = document.getElementById('btn-audio');
const btnAudioLabel = document.getElementById('btn-audio-label');
const btnReplay = document.getElementById('btn-replay');
const btnUnmuteHint = document.getElementById('btn-unmute-hint');
const interactionHud = document.getElementById('interaction-hud');
const btnGrabCandle = document.getElementById('btn-grab-candle');

// Automatically wire Krish CS logo image if placed inside public/assets/logo/
function initBrandLogoSlots() {
  if (!brandLogoUrl) return;
  document.querySelectorAll('[data-logo-slot]').forEach((slot) => {
    const img = slot.querySelector('.krish-logo-img');
    const fallback = slot.querySelector('.krish-logo-fallback');
    if (img) {
      img.src = brandLogoUrl;
      img.hidden = false;
      slot.classList.add('krish-logo-frame--has-image');
      slot.parentElement?.classList.add('has-brand-logo');
      if (fallback) fallback.remove();
    }
  });
}
initBrandLogoSlots();

// Adaptive hardware tier: keep mobile & coarse-touch viewports fast (capped DPR, direct render pass)
const isMobileDevice =
  /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) ||
  (window.matchMedia?.('(pointer: coarse)')?.matches && window.innerWidth < 1024) ||
  Math.min(window.innerWidth, window.innerHeight) < 768;

let usePostBloom = !isMobileDevice;
const getPixelRatio = () =>
  isMobileDevice ? Math.min(window.devicePixelRatio || 1, 1.0) : Math.min(window.devicePixelRatio || 1, 1.25);

let pixelRatio = getPixelRatio();
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: !isMobileDevice,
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
  0.30,
  0.58,
  0.74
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

const DEFAULT_LAMP_POS = new THREE.Vector3(0, 0.012, -0.35);
const DEFAULT_STAND_POS = new THREE.Vector3(-1.45, 0.72, 0.45);
let hall = null;
let kuthuVilakku = null;

const candle = createCeremonialCandle();
candle.root.position.copy(DEFAULT_STAND_POS);
candle.root.visible = true;
scene.add(candle.root);

const candleGrabSphere = new THREE.Mesh(
  new THREE.SphereGeometry(0.16, 12, 10),
  new THREE.MeshBasicMaterial({ visible: false })
);
candleGrabSphere.position.set(0, 0.08, 0);
candle.root.add(candleGrabSphere);

// Track weighted load progress across Kuthu Vilakku (0.06), Temple Hall (0.40), Saree Host (0.54)
const loadProgress = { lamp: 0, hall: 0, host: 0 };
let loaderDismissed = false;

function updateLoaderUI(statusText) {
  if (loaderDismissed) return;
  const weighted =
    loadProgress.lamp * 0.06 +
    loadProgress.hall * 0.40 +
    loadProgress.host * 0.54;
  const pct = Math.max(5, Math.min(99, Math.round(weighted * 92 + 5)));
  if (loaderProgressBar) loaderProgressBar.value = pct;
  if (loaderPercentEl) loaderPercentEl.textContent = `${pct}%`;
  if (statusText && loaderStatusEl) loaderStatusEl.textContent = statusText;
}

const kuthuPromise = createKuthuVilakku((frac) => {
  loadProgress.lamp = frac;
  updateLoaderUI('Inauguration is beginning…');
}).then((kv) => {
  kuthuVilakku = kv;
  kuthuVilakku.root.position.copy(DEFAULT_LAMP_POS);
  scene.add(kuthuVilakku.root);
  loadProgress.lamp = 1;
  updateLoaderUI();
  return kv;
});

const hallPromise = createInauguralHall(
  (frac) => {
    loadProgress.hall = frac;
    updateLoaderUI('Inauguration is beginning…');
  },
  { isMobile: isMobileDevice }
).then((h) => {
  hall = h;
  scene.add(hall.root);
  if (currentPhase === PHASE.PRE_START || currentPhase === PHASE.WELCOME) {
    candle.root.position.copy(hall.candleMountPosition || DEFAULT_STAND_POS);
    candle.root.rotation.set(0, 0, 0);
    candle.root.visible = true;
  }
  loadProgress.hall = 1;
  updateLoaderUI();
  return h;
});

const audio = new CeremonyAudio();
let welcomeVoiceHoldUntil = 0;

audio.onAutoplayBlockedChange = (blocked) => {
  if (btnUnmuteHint) {
    btnUnmuteHint.hidden = !blocked || audio.muted;
  }
};

function handleAudioUnlockGesture(ev) {
  if (ev?.target?.closest?.('#btn-audio')) return;
  if (audio.unlock({ fromGesture: true })) {
    window.removeEventListener('pointerdown', handleAudioUnlockGesture, true);
    window.removeEventListener('touchstart', handleAudioUnlockGesture, true);
    window.removeEventListener('keydown', handleAudioUnlockGesture, true);
  }
}
window.addEventListener('pointerdown', handleAudioUnlockGesture, { capture: true, passive: true });
window.addEventListener('touchstart', handleAudioUnlockGesture, { capture: true, passive: true });
window.addEventListener('keydown', handleAudioUnlockGesture, { capture: true, passive: true });

btnUnmuteHint?.addEventListener('click', () => {
  handleAudioUnlockGesture();
});

let woman = null;
let animator = null;
let womanPromise = null;

function ensureWomanLoaded() {
  if (!womanPromise) {
    womanPromise = loadSareeWoman((pct) => {
      loadProgress.host = pct / 100;
      updateLoaderUI('Inauguration is beginning…');
    })
      .then((loaded) => {
        woman = loaded;
        woman.model.position.set(-0.34, 0, 0.42);
        woman.model.rotation.y = 0.22;
        scene.add(woman.model);
        animator = new CharacterAnimator(woman);
        animator.update(0, 0.016, 'WELCOME', 0, 0);
        loadProgress.host = 1;
        updateLoaderUI();
        return loaded;
      })
      .catch((err) => {
        console.error('Character model failed to load:', err);
        return null;
      });
  }
  return womanPromise;
}

const allAssetsPromise = Promise.all([
  kuthuPromise,
  hallPromise,
  ensureWomanLoaded(),
]).then(async () => {
  if (loaderStatusEl) loaderStatusEl.textContent = 'Preparing lighting & sacred stage…';
  if (loaderProgressBar) loaderProgressBar.value = 98;
  if (loaderPercentEl) loaderPercentEl.textContent = '98%';

  // Pre-warm hidden flame shaders & distant wide celebration angle before dismissing loader
  // so 5th-wick ignition -> CELEBRATION zoom-out has zero shader compilation hitch
  await new Promise((r) => requestAnimationFrame(r));
  kuthuVilakku?.setPrewarmVisible(true);
  camera.position.set(0.0, 1.52, 4.06);
  camera.lookAt(0.0, 0.96, -0.45);
  camera.updateMatrixWorld(true);
  renderer.compile(scene, camera);
  if (usePostBloom) {
    composer.render(0.016);
  } else {
    renderer.render(scene, camera);
  }
  kuthuVilakku?.setPrewarmVisible(false);

  camera.position.copy(camTargetPos);
  camera.lookAt(camTargetLook);
  camera.updateMatrixWorld(true);
  currentLookAt.copy(camTargetLook);
  if (usePostBloom) {
    composer.render(0.016);
  } else {
    renderer.render(scene, camera);
  }

  if (loaderProgressBar) loaderProgressBar.value = 100;
  if (loaderPercentEl) loaderPercentEl.textContent = '100%';
  loaderDismissed = true;
  ceremonyLoader.classList.add('is-fading');
  setTimeout(() => {
    ceremonyLoader.hidden = true;
  }, 420);

  // Unlock automatically only if browser user activation already exists (avoids console warnings)
  if (audio.hasUserActivation()) {
    try {
      audio.unlock({ fromGesture: true });
    } catch {
      // Wait for user gesture
    }
  }

  lastTime = performance.now() * 0.001;
  setPhase(PHASE.WELCOME, { fromGesture: audio.hasUserActivation() });
  animate();
});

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

async function setPhase(nextPhase, { fromGesture = false } = {}) {
  if (nextPhase === PHASE.WELCOME && (!woman || !kuthuVilakku || !hall)) {
    await allAssetsPromise;
  }

  currentPhase = nextPhase;
  phaseStartTime = performance.now() * 0.001;
  canvas.classList.remove('candle-drag', 'candle-grab-ready');

  if (nextPhase === PHASE.WELCOME) {
    interactionHud.hidden = true;
    btnGrabCandle.hidden = true;
    orbitControls.enabled = false;
    pickedUpCandle = false;
    welcomeVoiceHoldUntil = 0;

    const standPos = hall?.candleMountPosition || DEFAULT_STAND_POS;
    candle.root.position.copy(standPos);
    candle.root.rotation.set(0, 0, 0);
    candle.setVisible(true);

    if (woman) {
      woman.model.visible = true;
      woman.model.position.set(-0.34, 0, 0.42);
      woman.model.rotation.y = 0.22;
    }

    const welcomeLine =
      'Welcome, sir. Thank you for coming. Let us illuminate the auspicious lamp.';
    audio.playTempleBell(528, 2.4, 0.14);
    audio.speak(welcomeLine, {
      fromGesture,
      onReplayStart: () => {
        welcomeVoiceHoldUntil = performance.now() * 0.001 + 6.4;
      },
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
    candle.setVisible(true);
  } else if (nextPhase === PHASE.APPROACH) {
    walkCycle = 0;
    if (woman) {
      woman.model.visible = true;
    }
    candle.setVisible(true);
  } else if (nextPhase === PHASE.OFFER_CANDLE) {
    if (woman) {
      woman.model.visible = true;
      woman.model.position.set(-0.08, 0, 0.85);
      woman.model.rotation.y = 0.06;
    }
    candle.setVisible(true);
    canvas.classList.add('candle-grab-ready');

    interactionHud.hidden = false;
    btnGrabCandle.hidden = false;

    const offerLine = 'Here is the sacred candle for you, sir. Please take it.';
    audio.speak(offerLine, {
      onViseme: (v, strength) => animator?.setViseme(v, strength),
      onEnd: () => animator?.setViseme('viseme_sil', 0),
    });
  } else if (nextPhase === PHASE.LIGHT_LAMP) {
    audio.playCandlePickup();
    audio.stopSpeech();
    if (woman) {
      woman.model.visible = false;
    }

    canvas.classList.add('candle-drag');
    interactionHud.hidden = true;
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
    candle.setVisible(true);
    swirlNextUnlitWick();
  } else if (nextPhase === PHASE.CELEBRATION) {
    canvas.classList.remove('candle-drag', 'candle-grab-ready');
    if (woman) {
      woman.model.visible = false;
    }
    interactionHud.hidden = true;
    btnGrabCandle.hidden = true;
    celebrationZoomProgress = 0;
    celebStartPos.copy(camera.position);
    celebStartLook.copy(currentLookAt);
    perfAccum = 0;
    perfFrames = 0;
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
 * Pulls the candle noticeably further back and outward from the oil bowl rim
 * after igniting a wick so the guest can clearly approach and light each direction.
 */
function pullCandleBackFromLamp(now) {
  const lp = hall?.lampMountPosition || DEFAULT_LAMP_POS;
  const dx = userCandleTarget.x - lp.x;
  const dz = userCandleTarget.z - lp.z;
  const len = Math.hypot(dx, dz);
  let nx = len > 0.01 ? dx / len : -0.35;
  let nz = len > 0.01 ? dz / len : 0.93;
  if (nz < 0.35) {
    nz = 0.65;
    const renorm = Math.hypot(nx, nz);
    nx /= renorm;
    nz /= renorm;
  }
  userCandleTarget.set(
    THREE.MathUtils.clamp(lp.x + nx * 0.62, lp.x - 0.62, lp.x + 0.62),
    0.695,
    THREE.MathUtils.clamp(lp.z + nz * 0.62, lp.z + 0.34, lp.z + 0.64)
  );
  candlePullbackUntil = now + 0.45;
}

const _flameWorld = new THREE.Vector3();
const _wickWorld = new THREE.Vector3();

/**
 * Checks proximity of candle flame to each of the 5 Kuthu Vilakku wicks
 * and swirls the next unlit spout cleanly toward the user after each ignition.
 */
function checkDirectionalLighting(dt, now) {
  if (currentPhase !== PHASE.LIGHT_LAMP || !kuthuVilakku) return;
  candle.root.updateMatrixWorld();
  _flameWorld.copy(candle.flameTipLocal).applyMatrix4(candle.root.matrixWorld);

  let anyNew = false;
  let nearestUnlitDist = Infinity;
  let nearestUnlitX = 0;
  let nearestUnlitZ = 0;

  for (const w of kuthuVilakku.wicks) {
    if (w.lit) continue;
    w.anchor.getWorldPosition(_wickWorld);
    _wickWorld.y += 0.02;

    const d = _flameWorld.distanceTo(_wickWorld);
    if (d < nearestUnlitDist) {
      nearestUnlitDist = d;
      nearestUnlitX = _wickWorld.x;
      nearestUnlitZ = _wickWorld.z;
    }

    if (d < 0.125) {
      if (kuthuVilakku.lightWick(w.index)) {
        audio.playWickIgnite(w.index);
        anyNew = true;
      }
    }
  }

  if (pointerMoved && now >= candlePullbackUntil && nearestUnlitDist < 0.08) {
    const magnetPull = Math.min(1, dt * 2.5);
    userCandleTarget.x = THREE.MathUtils.lerp(
      userCandleTarget.x,
      nearestUnlitX,
      magnetPull * 0.08
    );
    userCandleTarget.z = THREE.MathUtils.lerp(
      userCandleTarget.z,
      nearestUnlitZ,
      magnetPull * 0.08
    );
  }

  if (anyNew) {
    if (kuthuVilakku.litCount >= 5) {
      // Immediate celebration zoom-out on the exact ignition frame (zero stall/pause!)
      setPhase(PHASE.CELEBRATION);
    } else {
      pullCandleBackFromLamp(now);
      swirlNextUnlitWick();
    }
  }
}

// Event listeners
btnAudio.addEventListener('click', () => {
  const nextMuted = !audio.muted;
  audio.setMuted(nextMuted);
  if (!nextMuted) {
    audio.unlock({ fromGesture: true });
  }
  btnAudio.setAttribute('aria-pressed', String(nextMuted));
  btnAudioLabel.textContent = nextMuted ? 'Sound Off' : 'Sound On';
});

btnReplay.addEventListener('click', () => {
  audio.unlock({ fromGesture: true });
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
  setPhase(PHASE.WELCOME, { fromGesture: true });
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
    const dx = THREE.MathUtils.clamp(hitPoint.x - cx, -0.62, 0.62);
    const dz = THREE.MathUtils.clamp(hitPoint.z - cz, -0.46, 0.66);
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
  pixelRatio = usePostBloom ? getPixelRatio() : Math.min(window.devicePixelRatio || 1, 1.0);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(w, h);
  if (usePostBloom) {
    composer.setPixelRatio(pixelRatio);
    composer.setSize(w, h);
  }
});

let lastTime = performance.now() * 0.001;
let perfAccum = 0;
let perfFrames = 0;

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now() * 0.001;
  const rawDt = now - lastTime;
  const dt = Math.min(0.05, rawDt);
  lastTime = now;

  const phaseElapsed = now - phaseStartTime;

  // Dynamic adaptive fallback: only after settling cleanly (ignore first 2s of a phase & brief transition spikes)
  if (usePostBloom && phaseElapsed > 2.0 && rawDt > 0 && rawDt < 0.25) {
    perfAccum += rawDt;
    perfFrames++;
    if (perfFrames >= 90) {
      if (perfAccum / perfFrames > 0.034) {
        usePostBloom = false;
        renderer.setPixelRatio(1.0);
      }
      perfAccum = 0;
      perfFrames = 0;
    }
  }

  const litRatio = kuthuVilakku ? kuthuVilakku.litCount / 5 : 0;
  celebrationBoost = THREE.MathUtils.lerp(
    celebrationBoost,
    currentPhase === PHASE.CELEBRATION ? 1.0 : litRatio * 0.72,
    dt * 2.5
  );

  if (usePostBloom) {
    const targetBloomStrength =
      currentPhase === PHASE.CELEBRATION
        ? 0.30 + celebrationBoost * 0.11
        : currentPhase === PHASE.LIGHT_LAMP
          ? 0.29 + litRatio * 0.09
          : 0.27;
    bloomPass.strength = THREE.MathUtils.lerp(
      bloomPass.strength,
      targetBloomStrength,
      Math.min(1, dt * 3.0)
    );
  }
  renderer.toneMappingExposure = 1.01 + celebrationBoost * 0.04;

  const portraitBonus = camera.aspect < 0.85 ? Math.min(10, (0.85 - camera.aspect) * 18) : 0;
  const targetFov = (currentPhase === PHASE.CELEBRATION ? 46 : 44) + portraitBonus;
  if (Math.abs(camera.fov - targetFov) > 0.02) {
    camera.fov = THREE.MathUtils.lerp(camera.fov, targetFov, Math.min(1, dt * 3.2));
    camera.updateProjectionMatrix();
  }

  const glowBoost = usePostBloom ? 1.0 : 1.28;
  hall?.update(now, dt, celebrationBoost, glowBoost);
  kuthuVilakku?.update(now, dt, currentPhase === PHASE.LIGHT_LAMP, glowBoost);

  if (kuthuVilakku) {
    if (currentPhase === PHASE.LIGHT_LAMP) {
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
      Math.min(1, dt * (now < candlePullbackUntil ? 9 : 14))
    );
    candle.root.rotation.set(
      -0.14 + THREE.MathUtils.clamp((userCandleTarget.z - candle.root.position.z) * 1.1, -0.18, 0.18),
      0,
      -0.16 + THREE.MathUtils.clamp((candle.root.position.x - userCandleTarget.x) * 1.1, -0.18, 0.18)
    );

    checkDirectionalLighting(dt, now);

    const lampPullZ = camera.aspect < 0.85 ? 1.88 : 1.56;
    camTargetPos.set(
      lp.x,
      1.52,
      lp.z + lampPullZ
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
      woman.model.rotation.y = THREE.MathUtils.lerp(-0.68, 0.06, ease);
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

  if (candle.isVisible) {
    const candleFade =
      currentPhase === PHASE.CELEBRATION ? Math.max(0, 1 - phaseElapsed / 0.25) : 1.0;
    candle.update(now, candleFade);
  }

  const narrowPull = Math.min(1.15, Math.max(0, 1.55 - camera.aspect) * 0.92);
  const narrowZoomPull = Math.max(0, 1.25 - camera.aspect) * 0.36;

  if (currentPhase === PHASE.PRE_START) {
    camTargetPos.set(0.12, 1.50, 3.05 + narrowPull);
    camTargetLook.set(-0.28, 1.08, 0.05);
  } else if (currentPhase === PHASE.WELCOME) {
    camTargetPos.set(0.06, 1.48, 2.72 + narrowPull * 0.85);
    camTargetLook.set(-0.26, 1.16, 0.14);
    if (phaseElapsed >= 6.8 && performance.now() * 0.001 >= welcomeVoiceHoldUntil) {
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
      THREE.MathUtils.lerp(-0.22, 0.02, t),
      THREE.MathUtils.lerp(1.46, 1.45, t),
      THREE.MathUtils.lerp(2.26 + narrowPull * 0.45, 2.40 + narrowZoomPull, t)
    );
    camTargetLook.set(
      THREE.MathUtils.lerp(-0.82, -0.05, t),
      THREE.MathUtils.lerp(1.18, 1.33, t),
      THREE.MathUtils.lerp(0.50, 0.85, t)
    );
    if (phaseElapsed >= 2.15) {
      setPhase(PHASE.OFFER_CANDLE);
    }
  } else if (currentPhase === PHASE.OFFER_CANDLE) {
    // Centered straight-facing portrait framing with natural ~90-degree bent arm candle offering
    camTargetPos.set(0.02, 1.45, 2.40 + narrowZoomPull);
    camTargetLook.set(-0.05, 1.33, 0.85);
  } else if (currentPhase === PHASE.CELEBRATION) {
    // Gracefully retract the held candle during the first 0.25s without toggling its PointLight visibility
    if (candle.isVisible) {
      if (phaseElapsed < 0.25) {
        candle.root.position.y -= dt * 0.9;
        candle.root.position.z += dt * 0.7;
      } else {
        candle.setVisible(false);
      }
    }
    celebrationZoomProgress = Math.min(1, celebrationZoomProgress + dt * 0.56);
    if (celebrationZoomProgress < 1) {
      const celebPull = Math.min(0.65, Math.max(0, 1.35 - camera.aspect) * 0.85);
      camTargetPos.set(0.0, 1.52, 4.06 + celebPull);
      camTargetLook.set(0.0, 0.96, -0.45);
      // Immediate-onset ease-out curve (high initial velocity so zoom begins smoothly on frame 1)
      const t = 1 - Math.pow(1 - celebrationZoomProgress, 2.35);
      camera.position.lerpVectors(celebStartPos, camTargetPos, t);
      currentLookAt.lerpVectors(celebStartLook, camTargetLook, t);
      camera.lookAt(currentLookAt);
      orbitControls.target.copy(currentLookAt);
    } else {
      orbitControls.enabled = true;
      orbitControls.update();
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

  if (usePostBloom) {
    composer.render(dt);
  } else {
    renderer.render(scene, camera);
  }
}

window.THREE = THREE;
window.__CEREMONY__ = {
  hallPromise,
  allAssetsPromise,
  setPhase,
  PHASE,
  get currentPhase() { return currentPhase; },
  get kuthuVilakku() { return kuthuVilakku; },
  get candle() { return candle; },
  get hall() { return hall; },
  camTargetPos,
  camTargetLook,
  currentLookAt,
  camera,
  scene,
};

