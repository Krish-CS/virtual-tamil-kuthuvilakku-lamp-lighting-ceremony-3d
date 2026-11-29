import * as THREE from 'three';
import { loadGLB, downgradePhysicalToStandard } from './gltfLoader.js';
import { createRealisticFlame, getGlowHaloTexture } from './candleAndFlame.js';

/**
 * Loads the Blender-sculpted Brass Peacock Kuthu Vilakku (`kuthu_vilakku_blender.glb`)
 * and attaches 5 interactive directional flames, pooled InstancedMesh sparks, and warm glow aura.
 */
export async function createKuthuVilakku(onProgress) {
  const root = new THREE.Group();
  root.name = 'KuthuVilakku';

  const haloTex = getGlowHaloTexture();

  const gltf = await loadGLB('/models/kuthu_vilakku_blender.glb', onProgress);

  const lampModel = gltf.scene;
  lampModel.name = 'KuthuVilakkuSculpted';
  lampModel.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const tune = (mat) => {
        const std = downgradePhysicalToStandard(mat);
        const mname = std.name || '';
        if (mname === 'KV_Lamp_Oil' || obj.name === 'KV_OilPool') {
          std.roughness = 0.09;
          std.envMapIntensity = 1.35;
        } else if (mname === 'KV_Cotton_Wick' || obj.name === 'KV_Wicks') {
          std.roughness = 0.90;
          std.envMapIntensity = 0.45;
        } else {
          std.roughness = Math.min(std.roughness ?? 0.3, 0.24);
          std.envMapIntensity = 1.55;
        }
        return std;
      };
      obj.material = Array.isArray(obj.material)
        ? obj.material.map(tune)
        : tune(obj.material);
      obj.matrixAutoUpdate = false;
      obj.updateMatrix();
    }
  });
  root.add(lampModel);

  // 5 Directional Wicks matching the 5 fluted spouts (Blender Z-up (x,y,z) -> Three.js (x,z,-y))
  const wicks = [];
  const wickSpoutRadius = 0.236;
  const wickFlameY = 0.858;
  const ringMat = new THREE.MeshBasicMaterial({
    color: '#ffd86b',
    transparent: true,
    opacity: 0.52,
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
      height: 0.074,
      radius: 0.017,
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

  // Warm oil-bowl point light positioned at the 5-flame level (y=0.92m) so brass spouts & oil shimmer warmly
  const centerGlowLight = new THREE.PointLight(0xffbc58, 0, 6.4, 1.35);
  centerGlowLight.position.set(0, 0.92, 0);
  root.add(centerGlowLight);

  // Rich warm golden lamp aura sprite
  const lampAura = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: haloTex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      opacity: 0,
    })
  );
  lampAura.position.set(0, 0.93, 0);
  lampAura.scale.set(1.42, 1.42, 1);
  root.add(lampAura);

  // Zero-allocation pooled InstancedMesh ignition sparks (eliminates shared material dispose() thrash!)
  const MAX_SPARKS = 40;
  const sparkMat = new THREE.MeshBasicMaterial({
    color: '#ffefad',
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const sparkGeo = new THREE.SphereGeometry(0.006, 5, 5);
  const sparkInstanced = new THREE.InstancedMesh(sparkGeo, sparkMat, MAX_SPARKS);
  sparkInstanced.frustumCulled = false;
  sparkInstanced.renderOrder = 7;
  const sparkPool = [];
  const _sparkDummy = new THREE.Object3D();
  for (let i = 0; i < MAX_SPARKS; i++) {
    sparkPool.push({
      active: false,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      age: 0,
      life: 0.5,
    });
    _sparkDummy.scale.setScalar(0);
    _sparkDummy.updateMatrix();
    sparkInstanced.setMatrixAt(i, _sparkDummy.matrix);
  }
  sparkInstanced.instanceMatrix.needsUpdate = true;
  root.add(sparkInstanced);

  let sparkCursor = 0;
  let _litCount = 0;

  function spawnIgnitionSparks(localOrigin) {
    for (let s = 0; s < 12; s++) {
      const slot = sparkPool[sparkCursor];
      sparkCursor = (sparkCursor + 1) % MAX_SPARKS;
      const a = Math.random() * Math.PI * 2;
      const spd = 0.22 + Math.random() * 0.40;
      slot.active = true;
      slot.pos.copy(localOrigin);
      slot.vel.set(Math.cos(a) * spd, 0.42 + Math.random() * 0.55, Math.sin(a) * spd);
      slot.age = 0;
      slot.life = 0.42 + Math.random() * 0.25;
    }
  }

  function lightWick(index) {
    const w = wicks[index];
    if (!w || w.lit) return false;
    w.lit = true;
    w.igniteProgress = 0;
    w.flame.group.visible = true;
    w.ring.visible = false;
    _litCount += 1;
    spawnIgnitionSparks(w.anchor.position);
    return true;
  }

  function resetWicks() {
    _litCount = 0;
    for (const w of wicks) {
      w.lit = false;
      w.igniteProgress = 0;
      w.flame.group.visible = false;
      w.ring.visible = true;
    }
    for (let i = 0; i < MAX_SPARKS; i++) {
      sparkPool[i].active = false;
      _sparkDummy.scale.setScalar(0);
      _sparkDummy.updateMatrix();
      sparkInstanced.setMatrixAt(i, _sparkDummy.matrix);
    }
    sparkInstanced.instanceMatrix.needsUpdate = true;
    centerGlowLight.intensity = 0;
    lampAura.material.opacity = 0;
  }

  /**
   * Temporarily shows flames at micro-scale for load-time shader precompilation so
   * igniting or zooming into CELEBRATION incurs zero first-frame compile stutter.
   */
  function setPrewarmVisible(active) {
    for (const w of wicks) {
      if (!w.lit) {
        w.flame.group.visible = active;
        w.flame.group.scale.setScalar(active ? 0.001 : 1);
      }
    }
  }

  return {
    root,
    wicks,
    lightWick,
    resetWicks,
    setPrewarmVisible,
    get litCount() {
      return _litCount;
    },
    update(time, dt, showIndicators = false, glowBoost = 1.0) {
      for (const w of wicks) {
        if (w.lit) {
          w.igniteProgress = Math.min(1, w.igniteProgress + dt * 3.8);
          const ease = 1 - Math.pow(1 - w.igniteProgress, 3);
          w.flame.update(time, (0.38 + 0.72 * ease) * glowBoost);
          w.flame.group.scale.setScalar(0.55 + 0.50 * ease);
        } else {
          w.ring.visible = showIndicators;
          if (showIndicators) {
            const p = 0.85 + 0.25 * Math.sin(time * 4.5 + w.index);
            w.ring.scale.setScalar(p);
          }
        }
      }

      const ratio = _litCount / 5;
      centerGlowLight.intensity = (ratio > 0 ? 0.45 + ratio * 2.45 : 0) * glowBoost;
      lampAura.material.opacity = ratio * 0.66 * glowBoost;
      const auraS = 1.18 + ratio * 0.34;
      lampAura.scale.set(auraS, auraS, 1);

      let anySpark = false;
      for (let i = 0; i < MAX_SPARKS; i++) {
        const sp = sparkPool[i];
        if (!sp.active) continue;
        anySpark = true;
        sp.age += dt;
        if (sp.age >= sp.life) {
          sp.active = false;
          _sparkDummy.scale.setScalar(0);
          _sparkDummy.updateMatrix();
          sparkInstanced.setMatrixAt(i, _sparkDummy.matrix);
          continue;
        }
        sp.vel.y -= 1.3 * dt;
        sp.pos.addScaledVector(sp.vel, dt);
        const s = Math.max(0.05, 1.0 - sp.age / sp.life);
        _sparkDummy.position.copy(sp.pos);
        _sparkDummy.scale.setScalar(s);
        _sparkDummy.updateMatrix();
        sparkInstanced.setMatrixAt(i, _sparkDummy.matrix);
      }
      if (anySpark) {
        sparkInstanced.instanceMatrix.needsUpdate = true;
      }
    },
  };
}
