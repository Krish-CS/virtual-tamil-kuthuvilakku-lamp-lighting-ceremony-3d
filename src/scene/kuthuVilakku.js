import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { createRealisticFlame, getGlowHaloTexture } from './candleAndFlame.js';

/**
 * Loads the Blender-sculpted Brass Peacock Kuthu Vilakku (`kuthu_vilakku_blender.glb`)
 * and attaches 5 interactive directional flames, ignition spark bursts, and warm glow aura.
 */
export async function createKuthuVilakku() {
  const root = new THREE.Group();
  root.name = 'KuthuVilakku';

  const haloTex = getGlowHaloTexture();

  const loader = new GLTFLoader();
  const draco = new DRACOLoader();
  draco.setDecoderPath('/draco/');
  loader.setDRACOLoader(draco);
  const gltf = await new Promise((resolve, reject) => {
    loader.load('/models/kuthu_vilakku_blender.glb', resolve, undefined, reject);
  });

  const lampModel = gltf.scene;
  lampModel.name = 'KuthuVilakkuSculpted';
  lampModel.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mname = obj.material.name || '';
      if (mname === 'KV_Lamp_Oil' || obj.name === 'KV_OilPool') {
        obj.material.roughness = 0.11;
        obj.material.envMapIntensity = 1.15;
      } else if (mname === 'KV_Cotton_Wick' || obj.name === 'KV_Wicks') {
        obj.material.roughness = 0.92;
        obj.material.envMapIntensity = 0.42;
      } else {
        obj.material.envMapIntensity = 1.45;
      }
    }
  });
  root.add(lampModel);

  // 5 Directional Wicks matching the 5 fluted spouts (Blender Z-up (x,y,z) -> Three.js (x,z,-y))
  const wicks = [];
  const wickSpoutRadius = 0.236;
  const wickFlameY = 0.858;
  const ringMat = new THREE.MeshBasicMaterial({
    color: '#ffce54',
    transparent: true,
    opacity: 0.45,
    side: THREE.DoubleSide,
  });

  for (let i = 0; i < 5; i++) {
    const theta = (i / 5) * Math.PI * 2;
    const wx = Math.cos(theta) * wickSpoutRadius;
    const wz = -Math.sin(theta) * wickSpoutRadius;

    const anchor = new THREE.Group();
    anchor.position.set(wx, wickFlameY, wz);
    root.add(anchor);

    const flame = createRealisticFlame({
      height: 0.068,
      radius: 0.016,
      seed: i * 1.9,
      lightIntensity: 0,
    });
    flame.group.visible = false;
    anchor.add(flame.group);

    const ring = new THREE.Mesh(new THREE.RingGeometry(0.022, 0.03, 20), ringMat.clone());
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(0, 0.006, 0);
    anchor.add(ring);

    wicks.push({
      index: i,
      theta,
      anchor,
      flame,
      ring,
      lit: false,
      igniteProgress: 0,
    });
  }

  // Single balanced center point light that strengthens cleanly as wicks ignite
  const centerGlowLight = new THREE.PointLight(0xffb44c, 0, 5.2, 1.4);
  centerGlowLight.position.set(0, 1.02, 0);
  root.add(centerGlowLight);

  // Subtle brass glow aura sprite
  const lampAura = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: haloTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      opacity: 0,
    })
  );
  lampAura.position.set(0, 0.94, 0);
  lampAura.scale.set(1.05, 1.05, 1);
  root.add(lampAura);

  // Spark burst particle system on ignition
  const sparks = [];
  const sparkMat = new THREE.MeshBasicMaterial({
    color: '#ffe89a',
    transparent: true,
    opacity: 0.9,
  });
  const sparkGeo = new THREE.SphereGeometry(0.0055, 5, 5);

  function spawnIgnitionSparks(localOrigin) {
    for (let s = 0; s < 14; s++) {
      const m = new THREE.Mesh(sparkGeo, sparkMat.clone());
      m.position.copy(localOrigin);
      const a = Math.random() * Math.PI * 2;
      const spd = 0.22 + Math.random() * 0.42;
      m.userData.vel = new THREE.Vector3(
        Math.cos(a) * spd,
        0.38 + Math.random() * 0.48,
        Math.sin(a) * spd
      );
      m.userData.life = 0;
      m.userData.maxLife = 0.45 + Math.random() * 0.35;
      root.add(m);
      sparks.push(m);
    }
  }

  return {
    root,
    wicks,
    get litCount() {
      return wicks.filter((w) => w.lit).length;
    },
    lightWick(idx) {
      const w = wicks[idx];
      if (!w || w.lit) return false;
      w.lit = true;
      w.flame.group.visible = true;
      w.ring.visible = false;
      spawnIgnitionSparks(w.anchor.position);
      return true;
    },
    resetWicks() {
      for (const w of wicks) {
        w.lit = false;
        w.igniteProgress = 0;
        w.flame.group.visible = false;
        w.flame.update(0, 0);
        w.ring.visible = true;
      }
      centerGlowLight.intensity = 0;
      lampAura.material.opacity = 0;
    },
    update(time, dt, showGuidance = false) {
      let litTotal = 0;
      for (const w of wicks) {
        if (w.lit) {
          litTotal++;
          w.igniteProgress = Math.min(1, w.igniteProgress + dt * 3.5);
          const ease = 1 - Math.pow(1 - w.igniteProgress, 3);
          w.flame.group.scale.setScalar(0.55 + ease * 0.55);
          w.flame.update(time + w.index * 1.17, ease);
        } else {
          w.ring.visible = showGuidance;
          if (showGuidance) {
            const p = 0.85 + 0.25 * Math.sin(time * 4.5 + w.index);
            w.ring.scale.setScalar(p);
            w.ring.material.opacity = 0.35 + 0.25 * Math.sin(time * 4.5 + w.index);
          }
        }
      }

      const ratio = litTotal / 5;
      centerGlowLight.position.y = 1.04;
      centerGlowLight.intensity = ratio * (1.85 + Math.sin(time * 6.5) * 0.15);
      lampAura.material.opacity = ratio * 0.46;

      for (let i = sparks.length - 1; i >= 0; i--) {
        const sp = sparks[i];
        sp.userData.life += dt;
        const p = sp.userData.life / sp.userData.maxLife;
        if (p >= 1) {
          root.remove(sp);
          sp.material.dispose();
          sparks.splice(i, 1);
        } else {
          sp.position.addScaledVector(sp.userData.vel, dt);
          sp.userData.vel.y -= 1.0 * dt;
          sp.material.opacity = (1 - p) * 0.9;
          sp.scale.setScalar(1 - p * 0.6);
        }
      }
    },
  };
}
