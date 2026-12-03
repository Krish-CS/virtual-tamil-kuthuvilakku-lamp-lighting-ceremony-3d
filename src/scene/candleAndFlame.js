import * as THREE from 'three';

let sharedHaloTex = null;

export function getGlowHaloTexture() {
  if (sharedHaloTex) return sharedHaloTex;
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
  grad.addColorStop(0, 'rgba(255, 248, 214, 0.95)');
  grad.addColorStop(0.24, 'rgba(255, 190, 72, 0.58)');
  grad.addColorStop(0.58, 'rgba(255, 118, 18, 0.16)');
  grad.addColorStop(1, 'rgba(255, 90, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  sharedHaloTex = new THREE.CanvasTexture(c);
  sharedHaloTex.colorSpace = THREE.SRGBColorSpace;
  return sharedHaloTex;
}

const FLAME_VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec3 pos = position;
    float sway = sin(uTime * 7.5 + uSeed + uv.y * 4.5) * 0.0055 * uv.y * uv.y;
    pos.x += sway;
    pos.z += cos(uTime * 5.8 + uSeed + uv.y * 3.5) * 0.004 * uv.y * uv.y;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const FLAME_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform float uSeed;
  uniform float uIntensity;
  varying vec2 vUv;
  void main() {
    float h = vUv.y;
    float radial = abs(vUv.x - 0.5) * 2.0;
    float flicker = 0.9 + 0.1 * sin(uTime * 15.0 + uSeed + h * 7.0);
    vec3 blueBase = vec3(0.25, 0.55, 1.0);
    vec3 whiteCore = vec3(1.0, 0.95, 0.78);
    vec3 goldMid = vec3(1.0, 0.62, 0.12);
    vec3 orangeTip = vec3(0.95, 0.28, 0.03);

    vec3 col = mix(goldMid, orangeTip, smoothstep(0.45, 1.0, h));
    col = mix(col, whiteCore, smoothstep(0.58, 0.06, h) * smoothstep(0.48, 0.0, radial));
    col = mix(col, blueBase, smoothstep(0.16, 0.0, h) * 0.45);
    float alpha = (1.0 - smoothstep(0.75, 1.0, h)) * smoothstep(0.0, 0.1, h) * flicker * uIntensity;
    gl_FragColor = vec4(col * flicker * uIntensity * 1.72, clamp(alpha, 0.0, 1.0));
  }
`;

/**
 * Lightweight 60fps 3D flame with soft additive glow halo sprite and optional light.
 */
export function createRealisticFlame({
  height = 0.062,
  radius = 0.0155,
  seed = 0,
  lightIntensity = 0,
  lightDistance = 2.6,
} = {}) {
  const group = new THREE.Group();

  const pts = [];
  for (let i = 0; i <= 14; i++) {
    const t = i / 14;
    const r = radius * Math.sin(Math.pow(t, 0.58) * Math.PI) * (1 - t * 0.38);
    pts.push(new THREE.Vector2(Math.max(0.0004, r), t * height));
  }
  const geo = new THREE.LatheGeometry(pts, 14);
  const uniforms = {
    uTime: { value: 0 },
    uSeed: { value: seed },
    uIntensity: { value: 1.0 },
  };
  const mat = new THREE.ShaderMaterial({
    vertexShader: FLAME_VERTEX,
    fragmentShader: FLAME_FRAGMENT,
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  group.add(new THREE.Mesh(geo, mat));

  const haloMat = new THREE.SpriteMaterial({
    map: getGlowHaloTexture(),
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.78,
  });
  const halo = new THREE.Sprite(haloMat);
  halo.position.y = height * 0.46;
  halo.scale.set(height * 3.35, height * 3.65, 1);
  group.add(halo);

  let light = null;
  if (lightIntensity > 0) {
    light = new THREE.PointLight(0xffad42, lightIntensity, lightDistance, 1.8);
    light.position.y = height * 0.55;
    group.add(light);
  }

  return {
    group,
    light,
    update(time, intensity = 1.0) {
      uniforms.uTime.value = time;
      uniforms.uIntensity.value = intensity;
      const flicker = 0.9 + 0.1 * Math.sin(time * 13.0 + seed);
      haloMat.opacity = Math.min(1.0, 0.86 * flicker * intensity);
      if (light) {
        light.intensity = lightIntensity * flicker * intensity;
      }
    },
  };
}

/**
 * Lightweight 60fps 3D beeswax candle for the interactive lamp-lighting step.
 */
export function createCeremonialCandle() {
  const root = new THREE.Group();
  root.name = 'CeremonialCandle';

  // Separate visual group so hiding the candle never toggles PointLight.visible
  // (toggling a light's world visibility forces Three.js to recompile all scene shaders).
  const visuals = new THREE.Group();
  visuals.name = 'CeremonialCandleVisuals';
  root.add(visuals);

  const height = 0.19;
  const r = 0.0155;
  const profile = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(r * 0.92, 0.0),
    new THREE.Vector2(r, 0.012),
    new THREE.Vector2(r * 0.98, height * 0.55),
    new THREE.Vector2(r * 1.03, height - 0.012),
    new THREE.Vector2(r * 0.94, height),
    new THREE.Vector2(r * 0.62, height - 0.005),
    new THREE.Vector2(0.001, height - 0.006),
  ];

  const waxMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#fff2d6'),
    roughness: 0.45,
    metalness: 0.0,
    emissive: new THREE.Color('#ff8e2b'),
    emissiveIntensity: 0.16,
  });
  visuals.add(new THREE.Mesh(new THREE.LatheGeometry(profile, 22), waxMat));

  // Brass grip cuff
  const cuff = new THREE.Mesh(
    new THREE.CylinderGeometry(r * 1.08, r * 1.12, 0.036, 22),
    new THREE.MeshStandardMaterial({ color: '#dba63e', metalness: 0.88, roughness: 0.24 })
  );
  cuff.position.y = 0.03;
  visuals.add(cuff);

  // Wick
  const wick = new THREE.Mesh(
    new THREE.CylinderGeometry(0.0012, 0.0016, 0.016, 6),
    new THREE.MeshStandardMaterial({ color: '#24150e', emissive: '#ff6600', emissiveIntensity: 0.55 })
  );
  wick.position.y = height + 0.002;
  visuals.add(wick);

  const flame = createRealisticFlame({
    height: 0.058,
    radius: 0.015,
    seed: 1.2,
    lightIntensity: 1.1,
    lightDistance: 2.4,
  });
  flame.group.position.y = height + 0.008;
  visuals.add(flame.group);

  // Keep the PointLight attached directly to root (always visible=true; intensity=0 when hidden)
  if (flame.light) {
    flame.light.position.y += flame.group.position.y;
    root.add(flame.light);
  }

  let visualVisible = true;

  return {
    root,
    flame,
    flameTipLocal: new THREE.Vector3(0, height + 0.035, 0),
    get isVisible() {
      return visualVisible;
    },
    setVisible(visible) {
      visualVisible = Boolean(visible);
      visuals.visible = visualVisible;
      if (!visualVisible && flame.light) {
        flame.light.intensity = 0;
      }
    },
    update(time, fade = 1.0) {
      if (!visualVisible) {
        if (flame.light) flame.light.intensity = 0;
        return;
      }
      flame.update(time, fade);
      waxMat.emissiveIntensity = (0.15 + 0.04 * Math.sin(time * 9.0)) * fade;
    },
  };
}
