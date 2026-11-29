import * as THREE from 'three';
import { loadGLB, downgradePhysicalToStandard } from './gltfLoader.js';
import { getGlowHaloTexture } from './candleAndFlame.js';

let sharedBokehTex = null;

/**
 * Generates a crisp circular soft-bokeh particle texture with smooth radial alpha
 * falloff so PointsMaterial particles render as glowing orbs instead of squares.
 */
function getSoftBokehTexture() {
  if (sharedBokehTex) return sharedBokehTex;
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 128, 128);

  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 58);
  grad.addColorStop(0.0, 'rgba(255, 252, 234, 1.0)');
  grad.addColorStop(0.18, 'rgba(255, 240, 185, 0.94)');
  grad.addColorStop(0.42, 'rgba(255, 200, 92, 0.54)');
  grad.addColorStop(0.72, 'rgba(255, 148, 36, 0.16)');
  grad.addColorStop(0.96, 'rgba(255, 110, 10, 0.0)');
  grad.addColorStop(1.0, 'rgba(255, 110, 10, 0.0)');
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(64, 64, 60, 0, Math.PI * 2);
  ctx.fill();

  sharedBokehTex = new THREE.CanvasTexture(c);
  sharedBokehTex.colorSpace = THREE.SRGBColorSpace;
  return sharedBokehTex;
}

/**
 * Draws a rich, high-contrast traditional crimson-ochre (#b82a1e) and ivory
 * rice-flour (#fff6e2) Tamil Lotus & Sikku Kolam mandala.
 */
function createKolamTexture() {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 1024;
  const ctx = c.getContext('2d');
  const cx = 512;
  const cy = 512;

  ctx.clearRect(0, 0, 1024, 1024);

  const KAAVI_FILL = 'rgba(174, 34, 22, 0.88)';
  const KAAVI_SOFT = 'rgba(174, 34, 22, 0.74)';
  const IVORY = 'rgba(244, 224, 188, 0.90)';
  const GOLD_CREAM = 'rgba(246, 208, 134, 0.84)';

  // Subtle warm radial powder glow under the central mandala
  const baseGrad = ctx.createRadialGradient(cx, cy, 48, cx, cy, 496);
  baseGrad.addColorStop(0.0, 'rgba(255, 242, 212, 0.20)');
  baseGrad.addColorStop(0.68, 'rgba(210, 90, 50, 0.10)');
  baseGrad.addColorStop(1.0, 'rgba(255, 220, 170, 0.0)');
  ctx.fillStyle = baseGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, 496, 0, Math.PI * 2);
  ctx.fill();

  const drawLotusRing = ({
    count,
    innerR,
    outerR,
    halfWidth,
    fillStyle,
    strokeStyle,
    lineWidth,
    innerAccent = true,
    angleOffset = 0,
  }) => {
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let i = 0; i < count; i++) {
      const a = angleOffset + (i / count) * Math.PI * 2;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(a);

      ctx.beginPath();
      ctx.moveTo(0, -innerR);
      ctx.bezierCurveTo(
        halfWidth,
        -(innerR + outerR) * 0.44,
        halfWidth * 0.62,
        -outerR * 0.93,
        0,
        -outerR
      );
      ctx.bezierCurveTo(
        -halfWidth * 0.62,
        -outerR * 0.93,
        -halfWidth,
        -(innerR + outerR) * 0.44,
        0,
        -innerR
      );
      ctx.closePath();

      if (fillStyle) {
        ctx.fillStyle = fillStyle;
        ctx.fill();
      }
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();

      if (innerAccent) {
        // Fine inner ivory lotus contour + midrib flourish
        const inR2 = innerR + (outerR - innerR) * 0.14;
        const outR2 = outerR - (outerR - innerR) * 0.14;
        const hw2 = halfWidth * 0.56;
        ctx.beginPath();
        ctx.moveTo(0, -inR2);
        ctx.bezierCurveTo(hw2, -(inR2 + outR2) * 0.46, hw2 * 0.58, -outR2 * 0.93, 0, -outR2);
        ctx.bezierCurveTo(-hw2 * 0.58, -outR2 * 0.93, -hw2, -(inR2 + outR2) * 0.46, 0, -inR2);
        ctx.strokeStyle = GOLD_CREAM;
        ctx.lineWidth = Math.max(2.0, lineWidth * 0.46);
        ctx.stroke();

        ctx.fillStyle = IVORY;
        ctx.beginPath();
        ctx.arc(0, -(innerR + outerR) * 0.52, Math.max(3.6, lineWidth * 0.85), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  };

  // 1. Crimson-ochre (Kaavi) middle mandala band & braided Sikku border
  ctx.fillStyle = KAAVI_SOFT;
  ctx.beginPath();
  ctx.arc(cx, cy, 312, 0, Math.PI * 2);
  ctx.arc(cx, cy, 274, 0, Math.PI * 2, true);
  ctx.fill();

  // Outer grand 16-petal lotus ring (alternating layered petals)
  drawLotusRing({
    count: 16,
    innerR: 312,
    outerR: 454,
    halfWidth: 66,
    fillStyle: KAAVI_FILL,
    strokeStyle: IVORY,
    lineWidth: 5.5,
    innerAccent: true,
    angleOffset: Math.PI / 16,
  });

  // Inter-petal golden-ivory lotus buds
  drawLotusRing({
    count: 16,
    innerR: 314,
    outerR: 406,
    halfWidth: 34,
    fillStyle: null,
    strokeStyle: GOLD_CREAM,
    lineWidth: 3.0,
    innerAccent: false,
    angleOffset: 0,
  });

  // Inner 8-petal lotus radiating from the flower-ring base
  drawLotusRing({
    count: 8,
    innerR: 160,
    outerR: 274,
    halfWidth: 74,
    fillStyle: KAAVI_FILL,
    strokeStyle: IVORY,
    lineWidth: 6.0,
    innerAccent: true,
    angleOffset: 0,
  });

  // Center 16-ray lotus core visible inside the flower ring edges
  drawLotusRing({
    count: 16,
    innerR: 102,
    outerR: 158,
    halfWidth: 26,
    fillStyle: KAAVI_SOFT,
    strokeStyle: IVORY,
    lineWidth: 3.6,
    innerAccent: false,
    angleOffset: 0,
  });

  // Crisp concentric ivory rice-flour boundary circles
  ctx.strokeStyle = IVORY;
  for (const [r, lw] of [
    [158, 4.5],
    [274, 5.0],
    [312, 5.2],
    [458, 4.6],
  ]) {
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Braided Sikku dots inside the kaavi middle ring
  ctx.fillStyle = IVORY;
  for (let i = 0; i < 32; i++) {
    const a = (i / 32) * Math.PI * 2;
    ctx.beginPath();
    ctx.arc(cx + Math.cos(a) * 293, cy + Math.sin(a) * 293, 4.8, 0, Math.PI * 2);
    ctx.fill();
  }

  // Ornate outer scalloped Sikku arches + pulli dots
  const scallopCount = 32;
  ctx.strokeStyle = IVORY;
  ctx.lineWidth = 4.2;
  for (let i = 0; i < scallopCount; i++) {
    const a0 = (i / scallopCount) * Math.PI * 2;
    const a1 = ((i + 1) / scallopCount) * Math.PI * 2;
    const aMid = (a0 + a1) * 0.5;
    const x0 = cx + Math.cos(a0) * 458;
    const y0 = cy + Math.sin(a0) * 458;
    const x1 = cx + Math.cos(a1) * 458;
    const y1 = cy + Math.sin(a1) * 458;
    const xC = cx + Math.cos(aMid) * 494;
    const yC = cy + Math.sin(aMid) * 494;

    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo(xC, yC, x1, y1);
    ctx.fillStyle = 'rgba(184, 42, 30, 0.72)';
    ctx.fill();
    ctx.stroke();

    // Outer rice-flour pulli dot crowning each scallop
    ctx.fillStyle = IVORY;
    ctx.beginPath();
    ctx.arc(cx + Math.cos(aMid) * 490, cy + Math.sin(aMid) * 490, 5.0, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

/**
 * Builds a slightly cupped 3D teardrop petal geometry so scattered floor petals
 * catch warm directional speculars like real rose & marigold petals.
 */
function createCurvedPetalGeometry() {
  const geo = new THREE.PlaneGeometry(0.018, 0.026, 3, 4);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const u = x / 0.009; // -1..1
    const v = y / 0.013; // -1..1
    // Taper into teardrop width (wider near tip, pinched at stem)
    const widthScale = Math.max(0.18, 0.78 + 0.34 * v - 0.28 * v * v);
    const px = x * widthScale;
    const py = y;
    const cupZ = 0.0022 * (u * u) + 0.0014 * (v * v);
    pos.setXYZ(i, px, py, cupZ);
  }
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Creates a circular antique-brown & burnished-gold sacred Chakra (Prabhavali wheel)
 * with pure alpha transparency outside the rim, mounted centered behind Vinayagar's top crown
 * so it swirls smoothly in place without disturbing the stationary rear sanctum wall.
 */
function createVinayagarCrownChakra() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  const cx = 256;
  const cy = 256;

  ctx.clearRect(0, 0, 512, 512);

  // Rich temple brown-bronze disk gradient clipped cleanly inside outer radius
  const discGrad = ctx.createRadialGradient(cx, cy, 24, cx, cy, 236);
  discGrad.addColorStop(0.0, 'rgba(130, 62, 16, 0.96)');
  discGrad.addColorStop(0.45, 'rgba(92, 38, 10, 0.96)');
  discGrad.addColorStop(0.84, 'rgba(66, 24, 6, 0.95)');
  discGrad.addColorStop(0.95, 'rgba(54, 18, 4, 0.86)');
  discGrad.addColorStop(1.0, 'rgba(40, 12, 2, 0.0)');
  ctx.fillStyle = discGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, 236, 0, Math.PI * 2);
  ctx.fill();

  // Outer scalloped Sudarshana flame-petal crown rim
  const petalCount = 24;
  for (let i = 0; i < petalCount; i++) {
    const a = (i / petalCount) * Math.PI * 2;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(a);

    ctx.beginPath();
    ctx.moveTo(-12, -206);
    ctx.quadraticCurveTo(0, -248, 12, -206);
    ctx.closePath();
    ctx.fillStyle = 'rgba(116, 52, 14, 0.96)';
    ctx.fill();
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = 'rgba(255, 206, 102, 0.92)';
    ctx.stroke();

    // Inner bright gold bead at each scallop
    ctx.beginPath();
    ctx.arc(0, -214, 3.8, 0, Math.PI * 2);
    ctx.fillStyle = '#ffd978';
    ctx.fill();
    ctx.restore();
  }

  // Concentric antique-gold borders & dark bronze troughs
  for (const [r, w, stroke] of [
    [206, 7.5, '#f2b84c'],
    [194, 3.0, '#ffd983'],
    [142, 6.0, '#e39e32'],
    [92, 4.5, '#ffd470'],
  ]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.lineWidth = w;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }

  // 16 ornate radial spokes so swirling motion reads clearly & majestically
  const spokes = 16;
  for (let i = 0; i < spokes; i++) {
    const a = (i / spokes) * Math.PI * 2;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(a);

    // Tapered bronze-gold mandala petal spoke
    ctx.beginPath();
    ctx.moveTo(0, -94);
    ctx.quadraticCurveTo(15, -148, 0, -196);
    ctx.quadraticCurveTo(-15, -148, 0, -94);
    ctx.fillStyle = i % 2 === 0 ? 'rgba(224, 152, 48, 0.56)' : 'rgba(154, 78, 22, 0.65)';
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = '#ffd67a';
    ctx.stroke();
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;

  const mat = new THREE.MeshStandardMaterial({
    map: tex,
    emissiveMap: tex,
    emissive: new THREE.Color('#7a3e10'),
    emissiveIntensity: 0.24,
    roughness: 0.44,
    metalness: 0.42,
    transparent: true,
    alphaTest: 0.04,
    depthWrite: true,
    side: THREE.DoubleSide,
  });

  // Centered directly behind upper crown of Lord Vinayagar (crown top y=2.20, halo z=-5.13, rear wall z=-5.40)
  const chakra = new THREE.Mesh(new THREE.CircleGeometry(0.49, 48), mat);
  chakra.name = 'VinayagarCrownChakra';
  chakra.position.set(0.0, 2.04, -5.18);
  chakra.renderOrder = 2;
  return chakra;
}

/**
 * Creates a lightweight satin golden granite reflection disc underneath the Kolam.
 */
function createFloorSheenDisc(centerPos) {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(128, 128, 8, 128, 128, 124);
  grad.addColorStop(0.0, 'rgba(255, 226, 150, 0.58)');
  grad.addColorStop(0.32, 'rgba(248, 192, 92, 0.38)');
  grad.addColorStop(0.68, 'rgba(196, 118, 48, 0.16)');
  grad.addColorStop(1.0, 'rgba(120, 62, 24, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const disc = new THREE.Mesh(new THREE.CircleGeometry(4.2, 36), mat);
  disc.rotation.x = -Math.PI / 2;
  disc.position.set(centerPos.x, 0.004, centerPos.z);
  disc.renderOrder = 1;
  disc.matrixAutoUpdate = false;
  disc.updateMatrix();
  return disc;
}

const GODRAY_VERTEX = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  void main() {
    vUv = uv;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    vNormalView = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const GODRAY_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  uniform float uOpacity;
  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  void main() {
    vec3 n = normalize(vNormalView);
    vec3 v = normalize(vViewPos);
    float fresnel = pow(abs(dot(n, v)), 1.25);
    float verticalFade = smoothstep(0.0, 0.36, vUv.y) * smoothstep(1.0, 0.72, vUv.y);
    float streaks = 0.64
      + 0.22 * sin(vUv.x * 25.1327 + uTime * 0.42 + uSeed)
      + 0.14 * sin(vUv.x * 43.9823 - uTime * 0.28 + uSeed * 1.7);
    vec3 col = mix(vec3(1.0, 0.68, 0.24), vec3(1.0, 0.94, 0.72), vUv.y);
    float alpha = clamp(fresnel * verticalFade * streaks * uOpacity, 0.0, 1.0);
    gl_FragColor = vec4(col, alpha);
  }
`;

/**
 * Creates translucent additive volumetric golden god-ray cones pouring down
 * from the upper sanctum arch behind the central Peacock Kuthu Vilakku.
 */
function createSanctumGodRays() {
  const group = new THREE.Group();
  group.name = 'SanctumGodRays';

  const specs = [
    { pos: [0.0, 2.22, -2.05], rot: [0.22, 0.0, 0.0], topR: 0.34, botR: 1.32, h: 2.9, baseOpacity: 0.092 },
    { pos: [-0.46, 2.18, -1.92], rot: [0.18, 0.0, -0.22], topR: 0.17, botR: 0.76, h: 2.7, baseOpacity: 0.075 },
    { pos: [0.46, 2.18, -1.92], rot: [0.18, 0.0, 0.22], topR: 0.17, botR: 0.76, h: 2.7, baseOpacity: 0.075 },
    { pos: [0.0, 2.08, -2.55], rot: [0.14, 0.0, 0.0], topR: 0.28, botR: 1.06, h: 2.8, baseOpacity: 0.084 },
    { pos: [0.0, 2.26, -1.48], rot: [0.26, 0.0, 0.0], topR: 0.14, botR: 0.62, h: 2.4, baseOpacity: 0.068 },
  ];

  const beams = specs.map((s, idx) => {
    const uniforms = {
      uTime: { value: 0 },
      uSeed: { value: idx * 2.15 },
      uOpacity: { value: s.baseOpacity },
    };
    const mat = new THREE.ShaderMaterial({
      vertexShader: GODRAY_VERTEX,
      fragmentShader: GODRAY_FRAGMENT,
      uniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(
      new THREE.CylinderGeometry(s.topR, s.botR, s.h, 28, 1, true),
      mat
    );
    mesh.position.set(...s.pos);
    mesh.rotation.set(...s.rot);
    mesh.renderOrder = 5;
    group.add(mesh);
    return { uniforms, baseOpacity: s.baseOpacity };
  });

  return {
    group,
    update(time, celebrationBoost) {
      const mult = 0.65 + celebrationBoost * 0.85;
      for (const b of beams) {
        b.uniforms.uTime.value = time;
        b.uniforms.uOpacity.value = b.baseOpacity * mult;
      }
    },
  };
}

/**
 * Loads the 360-degree Blender-sculpted Dravidian Stone Temple Mandapam Hall
 * (`temple_hall_blender.glb`), glossy floor reflection sheen, crimson-and-ivory
 * Tamil Lotus Kolam, curved loose flower petals, glowing side lamp flames,
 * overhead chandeliers, sanctum volumetric god-rays, and circular golden bokeh.
 */
export async function createInauguralHall(onProgress, { isMobile = false } = {}) {
  const root = new THREE.Group();
  root.name = 'InauguralHall';

  const haloTex = getGlowHaloTexture();
  const bokehTex = getSoftBokehTexture();

  // 1. Load 360-degree Blender-crafted Dravidian Temple Hall
  const gltf = await loadGLB('/models/temple_hall_blender.glb', onProgress);
  const hallModel = gltf.scene;
  hallModel.name = 'TempleHallBlender';

  // Collect hanging garland meshes for gentle temple-breeze GPU vertex sway
  // Exclude floor-bound TH_BaseFlowerRing & TH_Poo_Kolam_Flowers so they stay grounded on Kolam!
  const windUniform = { value: 0 };
  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
  const windAmp = prefersReducedMotion ? 0 : 1;
  const hookedMaterials = new Set();

  function attachGarlandWindShader(material) {
    if (!material || hookedMaterials.has(material)) return material;
    const cloned = material.clone();
    cloned.onBeforeCompile = (shader) => {
      shader.uniforms.uWindTime = windUniform;
      shader.uniforms.uWindAmp = { value: windAmp };
      shader.vertexShader =
        `uniform float uWindTime;\nuniform float uWindAmp;\n` + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float wWeight = clamp((3.48 - position.y) / 1.15, 0.0, 1.0);
        // Stronger gentle breeze on low canopy swags & hanging tassels, subtle on pillars
        float phase = position.x * 1.85 + position.z * 1.45 + position.y * 0.9;
        float gust = sin(uWindTime * 1.35 + phase) * 0.65 + cos(uWindTime * 0.82 + phase * 1.3) * 0.35;
        transformed.x += gust * 0.016 * wWeight * uWindAmp;
        transformed.z += sin(uWindTime * 1.08 + phase * 0.85) * 0.012 * wWeight * uWindAmp;`
      );
    };
    cloned.customProgramCacheKey = () => 'garland-wind-v1';
    hookedMaterials.add(cloned);
    return cloned;
  }

  const swayMeshGroups = [
    'TH_Canopy_Garlands',
    'TH_Pillar_Garlands',
    'TH_Wall_Garlands',
    'TH_SideLamp_Garlands',
  ];

  const mandalaPivots = [];

  hallModel.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const shouldSway = swayMeshGroups.some((k) => obj.name?.includes(k));
      const isDeity = obj.name?.includes('Vinayagar');
      const isHalo = obj.name?.includes('Prabhavali');
      const isMandala = obj.name?.includes('Mandala');
      const tuneMat = (m) => {
        const base = downgradePhysicalToStandard(m);
        const outMat = shouldSway && !isMobile ? attachGarlandWindShader(base) : base;
        if (isDeity) {
          outMat.envMapIntensity = 0.92;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.min(outMat.emissiveIntensity, 0.22);
          }
        } else if (isMandala) {
          // Keep the Garbhagriha back-wall mandala stationary & richly lit
          outMat.envMapIntensity = 1.15;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.min(Math.max(outMat.emissiveIntensity ?? 0.65, 0.72), 0.95);
          }
        } else if (isHalo) {
          outMat.envMapIntensity = 1.2;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.min(outMat.emissiveIntensity, 0.65);
          }
        } else {
          outMat.envMapIntensity = 1.25;
        }
        return outMat;
      };
      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(tuneMat);
      } else {
        obj.material = tuneMat(obj.material);
      }

      if (isMandala) {
        // Keep the main back wall completely still (do NOT add to rotating mandalaPivots!)
        obj.rotation.set(0, 0, 0);
      }
      obj.matrixAutoUpdate = false;
      obj.updateMatrix();
    }
  });
  root.add(hallModel);

  // Dedicated circular brown-bronze & gold chakra centered behind Vinayagar's top crown
  const crownChakra = createVinayagarCrownChakra();
  root.add(crownChakra);
  mandalaPivots.push(crownChakra);

  // 2. Satin Granite Floor Reflection Sheen (zero 2x full-scene Reflector pass)
  const lampMountPosition = new THREE.Vector3(0, 0.008, -0.35);
  const floorSheen = createFloorSheenDisc(lampMountPosition);
  root.add(floorSheen);

  // 3. Sharp Crimson-Ochre & Ivory Rice-Flour Tamil Lotus Kolam (radius = 1.28m)
  const kolamTex = createKolamTexture();
  kolamTex.anisotropy = isMobile ? 2 : 4;
  const kolam = new THREE.Mesh(
    new THREE.CircleGeometry(1.28, isMobile ? 40 : 56),
    new THREE.MeshStandardMaterial({
      map: kolamTex,
      transparent: true,
      roughness: 0.56,
      metalness: 0.02,
      envMapIntensity: 0.45,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    })
  );
  kolam.rotation.x = -Math.PI / 2;
  kolam.position.set(lampMountPosition.x, 0.008, lampMountPosition.z);
  kolam.renderOrder = 2;
  kolam.matrixAutoUpdate = false;
  kolam.updateMatrix();
  root.add(kolam);

  // 4. Scattered Curved Rose & Marigold Petals around Kolam
  const petalGeo = createCurvedPetalGeometry();
  const petalMats = [
    new THREE.MeshStandardMaterial({ color: '#c00e28', roughness: 0.48, side: THREE.DoubleSide }),
    new THREE.MeshStandardMaterial({ color: '#8f0a1d', roughness: 0.52, side: THREE.DoubleSide }),
    new THREE.MeshStandardMaterial({ color: '#f5a810', roughness: 0.44, side: THREE.DoubleSide }),
    new THREE.MeshStandardMaterial({ color: '#ff6d12', roughness: 0.46, side: THREE.DoubleSide }),
  ];
  const dummy = new THREE.Object3D();
  petalMats.forEach((pmat, mIdx) => {
    const count = isMobile ? 16 : 32;
    const inst = new THREE.InstancedMesh(petalGeo, pmat, count);
    inst.renderOrder = 3;
    for (let i = 0; i < count; i++) {
      const a = Math.random() * Math.PI * 2;
      const bias = Math.random() < 0.38 ? Math.random() * 0.24 : 0.24 + Math.random() * 0.74;
      const r = 0.44 + bias;
      dummy.position.set(
        lampMountPosition.x + Math.cos(a) * r,
        0.011 + mIdx * 0.0004,
        lampMountPosition.z + Math.sin(a) * r
      );
      dummy.rotation.set(
        (Math.random() - 0.5) * 0.14,
        Math.random() * Math.PI * 2,
        (Math.random() - 0.5) * 0.14
      );
      dummy.scale.setScalar(0.85 + Math.random() * 0.55);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    inst.matrixAutoUpdate = false;
    inst.updateMatrix();
    root.add(inst);
  });

  // 5b. Ornate Sacred 24K Temple Brass Ceremonial Candle Stand (Deepastambham / Vilakku Pedestal)
  const candleMountPosition = new THREE.Vector3(-1.45, 0.72, 0.45);
  const candleStandGroup = new THREE.Group();
  candleStandGroup.name = 'CandleWallStand';
  candleStandGroup.position.set(candleMountPosition.x, 0, candleMountPosition.z);

  const templeBrassMat = new THREE.MeshStandardMaterial({
    color: 0xffd152,
    metalness: 0.94,
    roughness: 0.12,
    envMapIntensity: 1.62,
  });
  const goldMat = templeBrassMat;

  // Architectural Dravidian Temple Brass Pedestal Lathe Profile (Padma Peetha -> Stambha -> Vilakku Thattu)
  const standProfile = [
    // 1. Upana (Stepped Base Plinth)
    new THREE.Vector2(0.000, 0.000),
    new THREE.Vector2(0.165, 0.000),
    new THREE.Vector2(0.165, 0.010),
    new THREE.Vector2(0.156, 0.016),
    new THREE.Vector2(0.150, 0.016),
    new THREE.Vector2(0.150, 0.026), // Jagati tier
    new THREE.Vector2(0.142, 0.032),

    // 2. Adho-Padma (Downward-fanning lotus petal tier)
    new THREE.Vector2(0.138, 0.038),
    new THREE.Vector2(0.128, 0.048),
    new THREE.Vector2(0.114, 0.058),
    new THREE.Vector2(0.098, 0.068),
    new THREE.Vector2(0.088, 0.076), // Kantham (waist constriction)

    // 3. Kumudam (Beaded waist ring)
    new THREE.Vector2(0.096, 0.083),
    new THREE.Vector2(0.100, 0.090),
    new THREE.Vector2(0.096, 0.097),
    new THREE.Vector2(0.086, 0.104),

    // 4. Urdhva-Padma (Upward-cupping lotus petal tier)
    new THREE.Vector2(0.092, 0.112),
    new THREE.Vector2(0.102, 0.122),
    new THREE.Vector2(0.104, 0.130),
    new THREE.Vector2(0.088, 0.140),
    new THREE.Vector2(0.068, 0.148),
    new THREE.Vector2(0.052, 0.154),

    // 5. Pattika & Griva (Neck collars & fillets)
    new THREE.Vector2(0.048, 0.158),
    new THREE.Vector2(0.054, 0.164),
    new THREE.Vector2(0.054, 0.170),
    new THREE.Vector2(0.042, 0.174),
    new THREE.Vector2(0.046, 0.180),
    new THREE.Vector2(0.034, 0.185),
    new THREE.Vector2(0.030, 0.192),

    // 6. Lower column shaft
    new THREE.Vector2(0.029, 0.220),

    // 7. Lower Kalasa / Kumbha bulbous pot molding
    new THREE.Vector2(0.033, 0.228),
    new THREE.Vector2(0.044, 0.242),
    new THREE.Vector2(0.053, 0.258),
    new THREE.Vector2(0.054, 0.270),
    new THREE.Vector2(0.052, 0.274), // Ornamental equatorial groove
    new THREE.Vector2(0.054, 0.278),
    new THREE.Vector2(0.048, 0.292),
    new THREE.Vector2(0.038, 0.306),
    new THREE.Vector2(0.028, 0.318),

    // 8. Intermediate collar ring
    new THREE.Vector2(0.035, 0.324),
    new THREE.Vector2(0.038, 0.330),
    new THREE.Vector2(0.035, 0.336),
    new THREE.Vector2(0.027, 0.342),

    // 9. Central faceted diamond lozenge baluster node
    new THREE.Vector2(0.032, 0.355),
    new THREE.Vector2(0.044, 0.378),
    new THREE.Vector2(0.056, 0.400),
    new THREE.Vector2(0.058, 0.406), // Crisp equatorial ridge
    new THREE.Vector2(0.056, 0.412),
    new THREE.Vector2(0.044, 0.434),
    new THREE.Vector2(0.032, 0.457),
    new THREE.Vector2(0.026, 0.470),

    // 10. Intermediate collar
    new THREE.Vector2(0.033, 0.476),
    new THREE.Vector2(0.036, 0.482),
    new THREE.Vector2(0.033, 0.488),
    new THREE.Vector2(0.025, 0.494),

    // 11. Upper fluted shaft with turned ring fillets
    new THREE.Vector2(0.024, 0.540),
    new THREE.Vector2(0.027, 0.545),
    new THREE.Vector2(0.027, 0.550),
    new THREE.Vector2(0.023, 0.555),
    new THREE.Vector2(0.023, 0.585),
    new THREE.Vector2(0.027, 0.590),
    new THREE.Vector2(0.027, 0.595),
    new THREE.Vector2(0.023, 0.600),

    // 12. Pushpapotika Capital (flared floral bracket flare)
    new THREE.Vector2(0.026, 0.612),
    new THREE.Vector2(0.036, 0.628),
    new THREE.Vector2(0.048, 0.644),
    new THREE.Vector2(0.056, 0.654),
    new THREE.Vector2(0.048, 0.660),
    new THREE.Vector2(0.054, 0.668),

    // 13. Vilakku Thattu (Flared Petal Offering Dish)
    new THREE.Vector2(0.068, 0.680),
    new THREE.Vector2(0.092, 0.696),
    new THREE.Vector2(0.118, 0.712),
    new THREE.Vector2(0.134, 0.726),
    new THREE.Vector2(0.136, 0.734), // Outer rim crest
    new THREE.Vector2(0.130, 0.734),
    new THREE.Vector2(0.122, 0.724), // Slope into dish
    new THREE.Vector2(0.085, 0.718), // Recessed dish floor (where fresh petals rest)
    new THREE.Vector2(0.032, 0.718),

    // 14. Center candle cup (Akal)
    new THREE.Vector2(0.032, 0.722),
    new THREE.Vector2(0.030, 0.724),
    new THREE.Vector2(0.027, 0.742),
    new THREE.Vector2(0.029, 0.746), // Outer cup lip
    new THREE.Vector2(0.022, 0.746), // Inner cup lip
    new THREE.Vector2(0.021, 0.720), // Inside cup bottom floor (where candle base rests)
    new THREE.Vector2(0.000, 0.720),
  ];

  const standMesh = new THREE.Mesh(
    new THREE.LatheGeometry(standProfile, 48),
    templeBrassMat
  );
  candleStandGroup.add(standMesh);

  // Beaded Torus Rings (Kumudam cord, middle bulb, central ridge, dish rim)
  const torusSpecs = [
    { rMaj: 0.098, rMin: 0.0040, y: 0.090, segR: 8, segT: 36 },
    { rMaj: 0.037, rMin: 0.0028, y: 0.330, segR: 8, segT: 24 },
    { rMaj: 0.057, rMin: 0.0025, y: 0.406, segR: 8, segT: 32 },
    { rMaj: 0.134, rMin: 0.0036, y: 0.734, segR: 10, segT: 48 },
  ];
  for (const t of torusSpecs) {
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(t.rMaj, t.rMin, t.segR, t.segT),
      templeBrassMat
    );
    ring.rotation.x = Math.PI / 2;
    ring.position.y = t.y;
    candleStandGroup.add(ring);
  }

  // Helper: Stylized 3D temple lotus petal geometry with raised central ridge
  function createCarvedLotusPetalGeometry(length = 0.026, width = 0.015, thickness = 0.003, curl = 0.004) {
    const geo = new THREE.BufferGeometry();
    const hw = width * 0.5;
    const positions = new Float32Array([
      // Top facets
      0, 0, 0,  -hw, length * 0.45, thickness * 0.5,  0, length * 0.48, thickness * 1.2 + curl * 0.5,
      0, 0, 0,   0, length * 0.48, thickness * 1.2 + curl * 0.5,  hw, length * 0.45, thickness * 0.5,
      -hw, length * 0.45, thickness * 0.5,  0, length, curl,  0, length * 0.48, thickness * 1.2 + curl * 0.5,
      0, length * 0.48, thickness * 1.2 + curl * 0.5,  0, length, curl,  hw, length * 0.45, thickness * 0.5,
      // Under facets
      0, 0, 0,  0, length * 0.45, -thickness * 0.3,  -hw, length * 0.45, thickness * 0.5,
      0, 0, 0,  hw, length * 0.45, thickness * 0.5,  0, length * 0.45, -thickness * 0.3,
      -hw, length * 0.45, thickness * 0.5,  0, length * 0.45, -thickness * 0.3,  0, length, curl,
      0, length * 0.45, -thickness * 0.3,  hw, length * 0.45, thickness * 0.5,  0, length, curl,
    ]);
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    return geo;
  }

  // Carved 3D Lotus Petals on base tiers and top offering dish rim
  const petalDummy = new THREE.Object3D();

  // 1. Base Adho-Padma: 16 downward-fanning lotus petals
  const adhoPetalGeo = createCarvedLotusPetalGeometry(0.028, 0.016, 0.003, -0.005);
  const instAdhoPetals = new THREE.InstancedMesh(adhoPetalGeo, templeBrassMat, 16);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    petalDummy.position.set(Math.cos(a) * 0.126, 0.052, Math.sin(a) * 0.126);
    petalDummy.rotation.set(0, -a + Math.PI / 2, 0);
    petalDummy.rotateX(Math.PI * 0.64);
    petalDummy.updateMatrix();
    instAdhoPetals.setMatrixAt(i, petalDummy.matrix);
  }
  instAdhoPetals.instanceMatrix.needsUpdate = true;
  candleStandGroup.add(instAdhoPetals);

  // 2. Base Urdhva-Padma: 16 upward-cupping lotus petals
  const urdhvaPetalGeo = createCarvedLotusPetalGeometry(0.026, 0.015, 0.003, 0.006);
  const instUrdhvaPetals = new THREE.InstancedMesh(urdhvaPetalGeo, templeBrassMat, 16);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2 + (Math.PI / 16);
    petalDummy.position.set(Math.cos(a) * 0.096, 0.108, Math.sin(a) * 0.096);
    petalDummy.rotation.set(0, -a + Math.PI / 2, 0);
    petalDummy.rotateX(Math.PI * 0.32);
    petalDummy.updateMatrix();
    instUrdhvaPetals.setMatrixAt(i, petalDummy.matrix);
  }
  instUrdhvaPetals.instanceMatrix.needsUpdate = true;
  candleStandGroup.add(instUrdhvaPetals);

  // 3. Vilakku Thattu Rim: 24 scalloped lotus petal tips radiating around the offering dish
  const rimPetalGeo = createCarvedLotusPetalGeometry(0.016, 0.012, 0.002, 0.003);
  const instRimPetals = new THREE.InstancedMesh(rimPetalGeo, templeBrassMat, 24);
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    petalDummy.position.set(Math.cos(a) * 0.133, 0.730, Math.sin(a) * 0.133);
    petalDummy.rotation.set(0, -a + Math.PI / 2, 0);
    petalDummy.rotateX(Math.PI * 0.46);
    petalDummy.updateMatrix();
    instRimPetals.setMatrixAt(i, petalDummy.matrix);
  }
  instRimPetals.instanceMatrix.needsUpdate = true;
  candleStandGroup.add(instRimPetals);

  // ---------------------------------------------------------------------------
  // Floral Decor: Lush Spiral Garland of Saffron Marigolds & White Jasmine Buds
  // ---------------------------------------------------------------------------
  function createMarigoldGeometry(radius = 0.0165) {
    const geo = new THREE.SphereGeometry(radius, 12, 8);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const ruff = 1.0 + 0.28 * Math.sin(x * 190 + y * 150) * Math.cos(z * 170);
      pos.setXYZ(i, x * ruff, y * ruff * 0.74, z * ruff);
    }
    geo.computeVertexNormals();
    return geo;
  }

  function createJasmineClusterGeometry(radius = 0.0125) {
    const budGeos = [];
    for (let k = 0; k < 3; k++) {
      const ang = (k / 3) * Math.PI * 2;
      const cone = new THREE.ConeGeometry(radius * 0.35, radius * 1.15, 6);
      cone.rotateZ(0.24 * Math.sin(ang));
      cone.rotateX(0.24 * Math.cos(ang));
      cone.translate(Math.cos(ang) * radius * 0.38, radius * 0.40, Math.sin(ang) * radius * 0.38);
      budGeos.push(cone);
    }
    const posCount = budGeos.reduce((acc, g) => acc + g.attributes.position.count, 0);
    const mergedPos = new Float32Array(posCount * 3);
    let offset = 0;
    for (const g of budGeos) {
      mergedPos.set(g.attributes.position.array, offset);
      offset += g.attributes.position.array.length;
    }
    const mergedGeo = new THREE.BufferGeometry();
    mergedGeo.setAttribute('position', new THREE.BufferAttribute(mergedPos, 3));
    mergedGeo.computeVertexNormals();
    return mergedGeo;
  }

  const marigoldOrangeMat = new THREE.MeshStandardMaterial({
    color: 0xff5500,
    roughness: 0.42,
    metalness: 0.02,
    emissive: 0xcc3300,
    emissiveIntensity: 0.20,
  });
  const marigoldGoldMat = new THREE.MeshStandardMaterial({
    color: 0xffa000,
    roughness: 0.40,
    metalness: 0.02,
    emissive: 0xcc7700,
    emissiveIntensity: 0.18,
  });
  const jasmineWhiteMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.30,
    metalness: 0.02,
    emissive: 0xfff8ee,
    emissiveIntensity: 0.16,
  });

  const marigoldGeo = createMarigoldGeometry(0.0165);
  const jasmineGeo = createJasmineClusterGeometry(0.0125);

  function getStandStemRadius(y) {
    if (y < 0.22) return 0.030;
    if (y <= 0.31) {
      const t = (y - 0.22) / 0.09;
      return 0.030 + Math.sin(t * Math.PI) * 0.024;
    }
    if (y <= 0.35) return 0.032;
    if (y <= 0.46) {
      const t = (y - 0.35) / 0.11;
      return 0.030 + Math.sin(t * Math.PI) * 0.027;
    }
    if (y <= 0.60) return 0.025;
    const t = Math.min(1, (y - 0.60) / 0.07);
    return 0.025 + t * 0.028;
  }

  // 96 flower blossoms arranged along a tight 3.25-turn upward helix
  const nGarland = 96;
  const countMarigoldOrg = 24;
  const countMarigoldGold = 24;
  const countJasmine = 48;

  const instGarlandMarigoldOrg = new THREE.InstancedMesh(marigoldGeo, marigoldOrangeMat, countMarigoldOrg);
  const instGarlandMarigoldGold = new THREE.InstancedMesh(marigoldGeo, marigoldGoldMat, countMarigoldGold);
  const instGarlandJasmine = new THREE.InstancedMesh(jasmineGeo, jasmineWhiteMat, countJasmine);

  let idxOrg = 0;
  let idxGold = 0;
  let idxJas = 0;

  for (let i = 0; i < nGarland; i++) {
    const t = i / (nGarland - 1);
    const y = 0.168 + t * (0.655 - 0.168);
    const theta = t * Math.PI * 2 * 3.25 + 0.38;
    const stemR = getStandStemRadius(y);
    const flowerR = stemR + 0.014;
    const fx = Math.cos(theta) * flowerR;
    const fz = Math.sin(theta) * flowerR;

    petalDummy.position.set(fx, y, fz);
    petalDummy.rotation.set(
      Math.sin(theta * 2) * 0.18,
      -theta + Math.PI / 2,
      Math.cos(theta * 2) * 0.18
    );
    const sc = 0.95 + ((i * 7) % 5) * 0.06;
    petalDummy.scale.set(sc, sc, sc);
    petalDummy.updateMatrix();

    // 2 marigolds, then 2 jasmines
    const pattern = Math.floor(i / 2) % 2;
    if (pattern === 0) {
      if (i % 4 === 0 && idxGold < countMarigoldGold) {
        instGarlandMarigoldGold.setMatrixAt(idxGold++, petalDummy.matrix);
      } else if (idxOrg < countMarigoldOrg) {
        instGarlandMarigoldOrg.setMatrixAt(idxOrg++, petalDummy.matrix);
      }
    } else if (idxJas < countJasmine) {
      instGarlandJasmine.setMatrixAt(idxJas++, petalDummy.matrix);
    }
  }

  instGarlandMarigoldOrg.instanceMatrix.needsUpdate = true;
  instGarlandMarigoldGold.instanceMatrix.needsUpdate = true;
  instGarlandJasmine.instanceMatrix.needsUpdate = true;

  candleStandGroup.add(instGarlandMarigoldOrg);
  candleStandGroup.add(instGarlandMarigoldGold);
  candleStandGroup.add(instGarlandJasmine);

  // ---------------------------------------------------------------------------
  // Fresh Flower Petals: Inside Top Dish (Vilakku Thattu) around the Candle
  // ---------------------------------------------------------------------------
  const curvedPetalGeo = createCurvedPetalGeometry();
  const standPetalMats = [
    new THREE.MeshStandardMaterial({
      color: '#d60a28',
      roughness: 0.44,
      side: THREE.DoubleSide,
      emissive: '#660210',
      emissiveIntensity: 0.16,
    }),
    new THREE.MeshStandardMaterial({
      color: '#9e051c',
      roughness: 0.48,
      side: THREE.DoubleSide,
      emissive: '#44010a',
      emissiveIntensity: 0.14,
    }),
    new THREE.MeshStandardMaterial({
      color: '#ff6200',
      roughness: 0.42,
      side: THREE.DoubleSide,
      emissive: '#993300',
      emissiveIntensity: 0.18,
    }),
    new THREE.MeshStandardMaterial({
      color: '#ffaa00',
      roughness: 0.40,
      side: THREE.DoubleSide,
      emissive: '#995500',
      emissiveIntensity: 0.18,
    }),
  ];

  // 48 petals resting inside the recessed offering dish tray
  standPetalMats.forEach((pmat, mIdx) => {
    const countDishPetals = 12;
    const instDish = new THREE.InstancedMesh(curvedPetalGeo, pmat, countDishPetals);
    for (let i = 0; i < countDishPetals; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = 0.038 + Math.sqrt(Math.random()) * 0.074; // dish bed 0.038m to 0.112m
      petalDummy.position.set(
        Math.cos(a) * r,
        0.720 + 0.001 * (mIdx + 1) + Math.random() * 0.003,
        Math.sin(a) * r
      );
      petalDummy.rotation.set(
        (Math.random() - 0.5) * 0.22,
        Math.random() * Math.PI * 2,
        (Math.random() - 0.5) * 0.22
      );
      petalDummy.scale.setScalar(0.72 + Math.random() * 0.32);
      petalDummy.updateMatrix();
      instDish.setMatrixAt(i, petalDummy.matrix);
    }
    instDish.instanceMatrix.needsUpdate = true;
    candleStandGroup.add(instDish);
  });

  // ---------------------------------------------------------------------------
  // Fresh Flower Petals: Scattered on the Floor around the Padma Peetha Base
  // ---------------------------------------------------------------------------
  standPetalMats.forEach((pmat, mIdx) => {
    const countBasePetals = 20;
    const instBase = new THREE.InstancedMesh(curvedPetalGeo, pmat, countBasePetals);
    for (let i = 0; i < countBasePetals; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = 0.168 + Math.pow(Math.random(), 1.6) * 0.19; // 0.168m to 0.358m
      petalDummy.position.set(
        Math.cos(a) * r,
        0.008 + 0.0006 * mIdx + Math.random() * 0.002,
        Math.sin(a) * r
      );
      petalDummy.rotation.set(
        (Math.random() - 0.5) * 0.16,
        Math.random() * Math.PI * 2,
        (Math.random() - 0.5) * 0.16
      );
      petalDummy.scale.setScalar(0.85 + Math.random() * 0.45);
      petalDummy.updateMatrix();
      instBase.setMatrixAt(i, petalDummy.matrix);
    }
    instBase.instanceMatrix.needsUpdate = true;
    candleStandGroup.add(instBase);
  });

  // Warm hall + sanctum illumination lights (2 lights cleanly balanced for glow + 60fps shader speed)
  const hallMainLight = new THREE.PointLight(0xffd082, 2.0, 12.5, 1.25);
  hallMainLight.position.set(-0.55, 2.15, 0.35);
  root.add(hallMainLight);

  const sanctumLight = new THREE.PointLight(0xffbe66, 0.85, 8.5, 1.45);
  sanctumLight.position.set(0.0, 2.25, -4.35);
  root.add(sanctumLight);

  candleStandGroup.matrixAutoUpdate = false;
  candleStandGroup.updateMatrix();
  root.add(candleStandGroup);

  // HDR emissive luminance (>1.0) so all 28 diya flames catch soft UnrealBloomPass halation
  const diyaFlameMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.42, 1.16, 0.42) });
  const sharedDiyaHaloMat = new THREE.SpriteMaterial({
    map: haloTex,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.86,
  });
  const sharedLanternHaloMat = new THREE.SpriteMaterial({
    map: haloTex,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.88,
  });
  const diyaHalos = [];

  const flameCoords = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + 0.38;
    const dx = lampMountPosition.x + Math.cos(a) * 1.22;
    const dz = lampMountPosition.z + Math.sin(a) * 1.22;
    const bowl = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.02, 0.022, 10), goldMat);
    bowl.position.set(dx, 0.013, dz);
    bowl.matrixAutoUpdate = false;
    bowl.updateMatrix();
    root.add(bowl);
    flameCoords.push(new THREE.Vector3(dx, 0.038, dz));
  }

  for (const [lx, ly, lz, wr] of [
    [-1.76, 1.189, 0.30, 0.189],
    [1.76, 1.189, 0.30, 0.189],
    [-1.28, 1.389, -3.16, 0.175],
    [1.28, 1.389, -3.16, 0.175],
  ]) {
    for (let s = 0; s < 5; s++) {
      const sa = (s / 5) * Math.PI * 2;
      flameCoords.push(
        new THREE.Vector3(lx + Math.cos(sa) * wr, ly + 0.016, lz - Math.sin(sa) * wr)
      );
    }
  }

  // Batch all 28 small diya flame cones into 1 InstancedMesh (saves 27 draw calls!)
  const diyaFlamesInstanced = new THREE.InstancedMesh(
    new THREE.ConeGeometry(0.013, 0.042, 6),
    diyaFlameMat,
    flameCoords.length
  );
  const flameDummy = new THREE.Object3D();
  flameCoords.forEach((fc, idx) => {
    flameDummy.position.copy(fc);
    flameDummy.scale.set(1, 1, 1);
    flameDummy.updateMatrix();
    diyaFlamesInstanced.setMatrixAt(idx, flameDummy.matrix);

    const dSp = new THREE.Sprite(sharedDiyaHaloMat);
    dSp.position.set(fc.x, fc.y + 0.014, fc.z);
    dSp.scale.set(0.26, 0.26, 1);
    root.add(dSp);
    diyaHalos.push(dSp);
  });
  diyaFlamesInstanced.instanceMatrix.needsUpdate = true;
  root.add(diyaFlamesInstanced);

  // 6. Warm Overhead Temple Lantern Chandeliers
  const lanternPositions = [
    new THREE.Vector3(-1.6, 2.85, -0.45),
    new THREE.Vector3(0.0, 2.92, -0.35),
    new THREE.Vector3(1.6, 2.85, -0.45),
    new THREE.Vector3(0.0, 2.75, -2.1),
    new THREE.Vector3(0.0, 2.72, 2.1),
  ];
  const lanternHalos = [];
  const orbMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.38, 1.24, 0.82) });
  const chainGeo = new THREE.CylinderGeometry(0.008, 0.008, 0.85, 6);
  const capGeo = new THREE.ConeGeometry(0.095, 0.07, 10);
  const orbGeo = new THREE.SphereGeometry(0.058, 10, 8);
  for (const lp of lanternPositions) {
    const chain = new THREE.Mesh(chainGeo, goldMat);
    chain.position.set(lp.x, lp.y + 0.42, lp.z);
    chain.matrixAutoUpdate = false;
    chain.updateMatrix();
    root.add(chain);

    const cap = new THREE.Mesh(capGeo, goldMat);
    cap.position.set(lp.x, lp.y + 0.05, lp.z);
    cap.matrixAutoUpdate = false;
    cap.updateMatrix();
    root.add(cap);

    const orb = new THREE.Mesh(orbGeo, orbMat);
    orb.position.copy(lp);
    orb.matrixAutoUpdate = false;
    orb.updateMatrix();
    root.add(orb);

    const sp = new THREE.Sprite(sharedLanternHaloMat);
    sp.position.copy(lp);
    sp.scale.set(0.72, 0.72, 1);
    root.add(sp);
    lanternHalos.push(sp);
  }

  // 7. Volumetric Sanctum Golden God-Ray Shafts behind the Peacock Kuthu Vilakku
  const godRays = createSanctumGodRays();
  root.add(godRays.group);

  // 8. Circular Golden Bokeh Sparkles & Soft Sanctum Orbs (zero square points!)
  const bokehPalette = [
    new THREE.Color('#ffe694'),
    new THREE.Color('#ffbf58'),
    new THREE.Color('#fff4d0'),
  ];

  function createBokehSystem({ count, size, opacityBase, xSpan, yMin, yMax, zMin, zSpan }) {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const phase = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * xSpan;
      pos[i * 3 + 1] = yMin + Math.random() * (yMax - yMin);
      pos[i * 3 + 2] = zMin + Math.random() * zSpan;
      phase[i] = Math.random() * Math.PI * 2;
      const c = bokehPalette[i % bokehPalette.length];
      col[i * 3] = c.r;
      col[i * 3 + 1] = c.g;
      col[i * 3 + 2] = c.b;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.setAttribute('aPhase', new THREE.BufferAttribute(phase, 1));

    const riseRate = size < 0.1 ? 0.11 : 0.045;
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uMap: { value: bokehTex },
        uTime: { value: 0 },
        uOpacity: { value: opacityBase },
        uSize: { value: size * 390 },
        uYMin: { value: yMin },
        uYSpan: { value: Math.max(0.1, yMax - yMin) },
        uRiseRate: { value: riseRate },
      },
      vertexShader: /* glsl */ `
        attribute float aPhase;
        attribute vec3 color;
        uniform float uTime;
        uniform float uSize;
        uniform float uYMin;
        uniform float uYSpan;
        uniform float uRiseRate;
        varying vec3 vColor;
        void main() {
          vColor = color;
          vec3 p = position;
          p.y = uYMin + mod((p.y - uYMin) + uTime * uRiseRate, uYSpan);
          p.x += sin(uTime * 0.85 + aPhase) * 0.045;
          vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mvPos;
          gl_PointSize = clamp(uSize / max(0.35, -mvPos.z), 2.0, 48.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uMap;
        uniform float uOpacity;
        varying vec3 vColor;
        void main() {
          vec4 tex = texture2D(uMap, gl_PointCoord);
          if (tex.a < 0.01) discard;
          gl_FragColor = vec4(vColor * tex.rgb * 1.22, tex.a * uOpacity);
        }
      `,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const pts = new THREE.Points(geo, mat);
    pts.renderOrder = 6;
    pts.frustumCulled = false;
    root.add(pts);
    return { mat, opacityBase };
  }

  const fineSparkles = createBokehSystem({
    count: isMobile ? 75 : 150,
    size: 0.072,
    opacityBase: 0.62,
    xSpan: 4.4,
    yMin: 0.16,
    yMax: 3.0,
    zMin: -2.4,
    zSpan: 4.1,
  });

  const sanctumOrbs = createBokehSystem({
    count: isMobile ? 20 : 38,
    size: 0.165,
    opacityBase: 0.42,
    xSpan: 3.4,
    yMin: 0.45,
    yMax: 2.75,
    zMin: -2.7,
    zSpan: 2.3,
  });

  let mandalaAngle = 0;

  return {
    root,
    lampMountPosition,
    candleMountPosition,
    update(time, dt, celebrationBoost = 0, glowBoost = 1.0) {
      floorSheen.material.opacity = Math.min(1.0, (0.78 + celebrationBoost * 0.24) * glowBoost);
      windUniform.value = time;

      mandalaAngle += dt * (0.42 + celebrationBoost * 0.22);
      for (let i = 0; i < mandalaPivots.length; i++) {
        mandalaPivots[i].rotation.z = mandalaAngle;
      }

      for (let i = 0; i < flameCoords.length; i++) {
        const fl = 0.9 + 0.16 * Math.sin(time * 7.8 + i * 1.3);
        flameDummy.position.copy(flameCoords[i]);
        flameDummy.scale.set(1, fl * (1 + celebrationBoost * 0.28), 1);
        flameDummy.updateMatrix();
        diyaFlamesInstanced.setMatrixAt(i, flameDummy.matrix);
      }
      diyaFlamesInstanced.instanceMatrix.needsUpdate = true;

      sharedLanternHaloMat.opacity = Math.min(1.0, (0.82 + celebrationBoost * 0.24) * glowBoost);
      lanternHalos.forEach((sp, i) => {
        const sc = 0.74 + celebrationBoost * 0.42 + 0.04 * Math.sin(time * 3.0 + i);
        sp.scale.set(sc, sc, 1);
      });
      sharedDiyaHaloMat.opacity = Math.min(1.0, (0.74 + celebrationBoost * 0.34) * glowBoost);
      diyaHalos.forEach((sp, i) => {
        const sc = 0.27 + celebrationBoost * 0.18 + 0.03 * Math.sin(time * 5.2 + i * 1.1);
        sp.scale.set(sc, sc, 1);
      });
      hallMainLight.intensity = 1.75 + celebrationBoost * 0.85 + 0.08 * Math.sin(time * 2.5);
      sanctumLight.intensity = 0.80 + celebrationBoost * 0.45;

      godRays.update(time, celebrationBoost);

      for (const sys of [fineSparkles, sanctumOrbs]) {
        sys.mat.uniforms.uTime.value = time;
        sys.mat.uniforms.uOpacity.value = Math.min(1.0, (sys.opacityBase + celebrationBoost * 0.42) * glowBoost);
      }
    },
  };
}
