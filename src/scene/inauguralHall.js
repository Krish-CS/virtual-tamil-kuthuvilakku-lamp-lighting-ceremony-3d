import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { Reflector } from 'three/examples/jsm/objects/Reflector.js';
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
 * Creates a soft glossy planar floor reflection sheen so lights, pillars, urns,
 * and the central Kuthu Vilakku reflect across the granite floor underneath the Kolam.
 */
function createFloorReflector(centerPos) {
  const floorReflectorShader = {
    name: 'GraniteFloorReflectorShader',
    uniforms: {
      color: { value: null },
      tDiffuse: { value: null },
      textureMatrix: { value: null },
      uStrength: { value: 0.88 },
    },
    vertexShader: /* glsl */ `
      uniform mat4 textureMatrix;
      varying vec4 vUv;
      varying vec2 vLocalPos;
      void main() {
        vLocalPos = position.xy;
        vUv = textureMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 color;
      uniform sampler2D tDiffuse;
      uniform float uStrength;
      varying vec4 vUv;
      varying vec2 vLocalPos;

      vec3 sampleSatinBlur(vec2 uv) {
        float o = 0.0032;
        vec3 acc = texture2D(tDiffuse, uv).rgb * 0.36;
        acc += texture2D(tDiffuse, clamp(uv + vec2( o,  o), 0.002, 0.998)).rgb * 0.16;
        acc += texture2D(tDiffuse, clamp(uv + vec2(-o,  o), 0.002, 0.998)).rgb * 0.16;
        acc += texture2D(tDiffuse, clamp(uv + vec2( o, -o), 0.002, 0.998)).rgb * 0.16;
        acc += texture2D(tDiffuse, clamp(uv + vec2(-o, -o), 0.002, 0.998)).rgb * 0.16;
        return acc;
      }

      void main() {
        vec2 projUv = clamp(vUv.xy / max(0.0001, vUv.w), 0.002, 0.998);
        vec3 refl = sampleSatinBlur(projUv);
        float lum = dot(refl, vec3(0.2126, 0.7152, 0.0722));
        float rFade = 1.0 - smoothstep(1.9, 4.15, length(vLocalPos));
        float alpha = clamp(lum * 0.36 + 0.06, 0.06, 0.28) * uStrength * rFade;
        gl_FragColor = vec4(refl * color, alpha);
      }
    `,
  };

  const reflector = new Reflector(new THREE.CircleGeometry(4.2, 48), {
    color: new THREE.Color(1.04, 0.92, 0.75),
    textureWidth: 384,
    textureHeight: 384,
    multisample: 0,
    clipBias: 0.003,
    shader: floorReflectorShader,
  });
  reflector.material.transparent = true;
  reflector.material.depthWrite = false;
  reflector.material.blending = THREE.NormalBlending;
  reflector.rotation.x = -Math.PI / 2;
  reflector.position.set(centerPos.x, 0.004, centerPos.z);
  reflector.renderOrder = 1;
  return reflector;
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
    float fresnel = pow(abs(dot(n, v)), 1.75);
    float verticalFade = smoothstep(0.0, 0.36, vUv.y) * smoothstep(1.0, 0.72, vUv.y);
    float streaks = 0.64
      + 0.22 * sin(vUv.x * 25.1327 + uTime * 0.42 + uSeed)
      + 0.14 * sin(vUv.x * 43.9823 - uTime * 0.28 + uSeed * 1.7);
    vec3 col = mix(vec3(1.0, 0.66, 0.22), vec3(1.0, 0.93, 0.68), vUv.y);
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
    { pos: [0.0, 2.22, -2.05], rot: [0.22, 0.0, 0.0], topR: 0.34, botR: 1.32, h: 2.9, baseOpacity: 0.068 },
    { pos: [-0.46, 2.18, -1.92], rot: [0.18, 0.0, -0.22], topR: 0.17, botR: 0.76, h: 2.7, baseOpacity: 0.056 },
    { pos: [0.46, 2.18, -1.92], rot: [0.18, 0.0, 0.22], topR: 0.17, botR: 0.76, h: 2.7, baseOpacity: 0.056 },
    { pos: [0.0, 2.08, -2.55], rot: [0.14, 0.0, 0.0], topR: 0.28, botR: 1.06, h: 2.8, baseOpacity: 0.062 },
    { pos: [0.0, 2.26, -1.48], rot: [0.26, 0.0, 0.0], topR: 0.14, botR: 0.62, h: 2.4, baseOpacity: 0.052 },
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
      const mult = 0.55 + celebrationBoost * 1.15;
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
export async function createInauguralHall() {
  const root = new THREE.Group();
  root.name = 'InauguralHall';

  const haloTex = getGlowHaloTexture();
  const bokehTex = getSoftBokehTexture();

  // 1. Load 360-degree Blender-crafted Dravidian Temple Hall
  const loader = new GLTFLoader();
  const draco = new DRACOLoader();
  draco.setDecoderPath('/draco/');
  loader.setDRACOLoader(draco);
  const gltf = await new Promise((resolve, reject) => {
    loader.load('/models/temple_hall_blender.glb', resolve, undefined, reject);
  });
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
        const outMat = shouldSway ? attachGarlandWindShader(m) : m;
        if (isDeity) {
          outMat.envMapIntensity = 0.92;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.min(outMat.emissiveIntensity, 0.22);
          }
        } else if (isMandala) {
          outMat.envMapIntensity = 1.25;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.max(outMat.emissiveIntensity ?? 0.6, 0.82);
          }
        } else if (isHalo) {
          outMat.envMapIntensity = 1.05;
          if (outMat.emissiveIntensity !== undefined) {
            outMat.emissiveIntensity = Math.min(outMat.emissiveIntensity, 0.55);
          }
        } else {
          outMat.envMapIntensity = 1.15;
        }
        return outMat;
      };
      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(tuneMat);
      } else {
        obj.material = tuneMat(obj.material);
      }

      if (isMandala && obj.geometry) {
        obj.geometry.computeBoundingBox();
        const box = obj.geometry.boundingBox;
        if (box) {
          const cx = (box.min.x + box.max.x) * 0.5;
          const cy = (box.min.y + box.max.y) * 0.5;
          const cz = (box.min.z + box.max.z) * 0.5;
          obj.geometry.translate(-cx, -cy, -cz);
          obj.position.set(cx, cy, cz);
          mandalaPivots.push(obj);
        }
      }
    }
  });
  root.add(hallModel);

  // 2. Glossy Granite Floor Planar Reflection Sheen (under Kolam)
  const lampMountPosition = new THREE.Vector3(0, 0.008, -0.35);
  const floorReflector = createFloorReflector(lampMountPosition);
  root.add(floorReflector);

  // 3. Sharp Crimson-Ochre & Ivory Rice-Flour Tamil Lotus Kolam (radius = 1.28m)
  const kolam = new THREE.Mesh(
    new THREE.CircleGeometry(1.28, 72),
    new THREE.MeshStandardMaterial({
      map: createKolamTexture(),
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
    const count = 48;
    const inst = new THREE.InstancedMesh(petalGeo, pmat, count);
    inst.renderOrder = 3;
    for (let i = 0; i < count; i++) {
      const a = Math.random() * Math.PI * 2;
      // Concentrate gently near base ring while keeping outer Kolam scallops crisp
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
    root.add(inst);
  });

  // Note: Photorealistic 3D multi-petal Poo Kolam clusters (TH_Poo_Kolam_Flowers)
  // sit directly in the Kolam negative spaces via temple_hall_blender.glb!

  // 5b. Ornate Sacred 24K Temple Brass Ceremonial Candle Stand (Deepastambham / Vilakku Pedestal)
  // Mirror-polished high-specular 24K temple brass (MeshPhysicalMaterial with clearcoat lacquer sheen)
  const candleMountPosition = new THREE.Vector3(-1.45, 0.72, 0.45);
  const candleStandGroup = new THREE.Group();
  candleStandGroup.name = 'CandleWallStand';
  candleStandGroup.position.set(candleMountPosition.x, 0, candleMountPosition.z);

  const templeBrassMat = new THREE.MeshPhysicalMaterial({
    color: 0xffd152,
    metalness: 0.96,
    roughness: 0.12,
    clearcoat: 0.55,
    clearcoatRoughness: 0.08,
    reflectivity: 0.95,
    envMapIntensity: 1.5,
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

  // Dedicated warm golden accent light illuminating the ornate 24K brass stand & floral garland
  const standSpotLight = new THREE.PointLight(0xffdf88, 1.85, 3.8, 1.4);
  standSpotLight.position.set(candleMountPosition.x + 0.42, 1.25, candleMountPosition.z + 0.58);
  root.add(standSpotLight);

  const standFillLight = new THREE.PointLight(0xffa840, 1.1, 2.8, 1.6);
  standFillLight.position.set(candleMountPosition.x - 0.38, 0.65, candleMountPosition.z + 0.48);
  root.add(standFillLight);

  root.add(candleStandGroup);

  const diyaFlameMat = new THREE.MeshBasicMaterial({ color: '#ffea94' });
  const diyaFlames = [];
  const diyaHalos = [];

  const flameCoords = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + 0.38;
    const dx = lampMountPosition.x + Math.cos(a) * 1.22;
    const dz = lampMountPosition.z + Math.sin(a) * 1.22;
    const bowl = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.02, 0.022, 14), goldMat);
    bowl.position.set(dx, 0.013, dz);
    root.add(bowl);
    flameCoords.push(new THREE.Vector3(dx, 0.038, dz));
  }

  // Tops of 4 Blender-placed side standing lamps (exact raycasted Blender Z & wick ring radius):
  // Foreground lamps: Three.js (±1.76, 1.189, +0.30, r=0.189) | Sanctuary landing lamps: (±1.28, 1.389, -3.16, r=0.175)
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

  for (const fc of flameCoords) {
    const fCone = new THREE.Mesh(new THREE.ConeGeometry(0.013, 0.042, 8), diyaFlameMat);
    fCone.position.copy(fc);
    root.add(fCone);
    diyaFlames.push(fCone);

    const dSp = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: haloTex,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        opacity: 0.76,
      })
    );
    dSp.position.set(fc.x, fc.y + 0.014, fc.z);
    dSp.scale.set(0.26, 0.26, 1);
    root.add(dSp);
    diyaHalos.push(dSp);
  }

  // 6. Warm Overhead Temple Lantern Chandeliers + 4-Quadrant Hall Lights
  const lanternPositions = [
    new THREE.Vector3(-1.6, 2.85, -0.45),
    new THREE.Vector3(0.0, 2.92, -0.35),
    new THREE.Vector3(1.6, 2.85, -0.45),
    new THREE.Vector3(0.0, 2.75, -2.1),
    new THREE.Vector3(0.0, 2.72, 2.1),
  ];
  const hallLights = [];
  const lanternHalos = [];
  for (const lp of lanternPositions) {
    const chain = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.85, 6), goldMat);
    chain.position.set(lp.x, lp.y + 0.42, lp.z);
    root.add(chain);

    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.07, 12), goldMat);
    cap.position.set(lp.x, lp.y + 0.05, lp.z);
    root.add(cap);

    const orb = new THREE.Mesh(
      new THREE.SphereGeometry(0.058, 12, 10),
      new THREE.MeshBasicMaterial({ color: '#fff6da' })
    );
    orb.position.copy(lp);
    root.add(orb);

    const sp = new THREE.Sprite(
      new THREE.SpriteMaterial({
        map: haloTex,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        opacity: 0.82,
      })
    );
    sp.position.copy(lp);
    sp.scale.set(0.72, 0.72, 1);
    root.add(sp);
    lanternHalos.push(sp);

    const pt = new THREE.PointLight(0xffcb7c, 1.35, 11.5, 1.35);
    pt.position.set(lp.x, lp.y - 0.18, lp.z);
    root.add(pt);
    hallLights.push(pt);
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
    const mat = new THREE.PointsMaterial({
      size,
      map: bokehTex,
      alphaTest: 0.005,
      transparent: true,
      opacity: opacityBase,
      vertexColors: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    const pts = new THREE.Points(geo, mat);
    pts.renderOrder = 6;
    root.add(pts);
    return { geo, mat, phase, count, yMin, yMax, opacityBase };
  }

  const fineSparkles = createBokehSystem({
    count: 185,
    size: 0.068,
    opacityBase: 0.56,
    xSpan: 4.4,
    yMin: 0.16,
    yMax: 3.0,
    zMin: -2.4,
    zSpan: 4.1,
  });

  const sanctumOrbs = createBokehSystem({
    count: 48,
    size: 0.155,
    opacityBase: 0.34,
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
    update(time, dt, celebrationBoost = 0) {
      floorReflector.material.uniforms.uStrength.value = 0.85 + celebrationBoost * 0.3;
      windUniform.value = time;

      mandalaAngle += dt * (0.28 + celebrationBoost * 0.16);
      for (let i = 0; i < mandalaPivots.length; i++) {
        mandalaPivots[i].rotation.z = mandalaAngle;
      }

      for (let i = 0; i < diyaFlames.length; i++) {
        const fl = 0.9 + 0.15 * Math.sin(time * 7.8 + i * 1.3);
        diyaFlames[i].scale.set(1, fl * (1 + celebrationBoost * 0.25), 1);
      }
      lanternHalos.forEach((sp, i) => {
        const sc = 0.66 + celebrationBoost * 0.38 + 0.04 * Math.sin(time * 3.0 + i);
        sp.scale.set(sc, sc, 1);
      });
      diyaHalos.forEach((sp, i) => {
        const sc = 0.24 + celebrationBoost * 0.16 + 0.03 * Math.sin(time * 5.2 + i * 1.1);
        sp.scale.set(sc, sc, 1);
        sp.material.opacity = 0.64 + celebrationBoost * 0.34;
      });
      hallLights.forEach((l, i) => {
        l.intensity = 1.25 + celebrationBoost * 0.85 + 0.08 * Math.sin(time * 2.5 + i);
      });

      godRays.update(time, celebrationBoost);

      for (const sys of [fineSparkles, sanctumOrbs]) {
        sys.mat.opacity = Math.min(1, sys.opacityBase + celebrationBoost * 0.42);
        const arr = sys.geo.attributes.position.array;
        const riseRate = sys === fineSparkles ? 0.055 + celebrationBoost * 0.13 : 0.025 + celebrationBoost * 0.06;
        for (let i = 0; i < sys.count; i++) {
          arr[i * 3 + 1] += dt * riseRate;
          arr[i * 3] += Math.sin(time * 0.85 + sys.phase[i]) * dt * 0.028;
          if (arr[i * 3 + 1] > sys.yMax) arr[i * 3 + 1] = sys.yMin;
        }
        sys.geo.attributes.position.needsUpdate = true;
      }
    },
  };
}
