import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';

/**
 * Loads the Blender-crafted Saree Host character (`saree_host_blender.glb`) complete with
 * seamless Kanjeevaram magenta-crimson & gold silk saree, blouse, collarbone skin,
 * double-strand temple necklace, jhumkas, bindi, cascading white jasmine garlands, bangles,
 * and 72 lip-sync morph targets.
 */
export async function loadSareeWoman(onProgress) {
  const loader = new GLTFLoader();
  const draco = new DRACOLoader();
  draco.setDecoderPath('/draco/');
  loader.setDRACOLoader(draco);
  const gltf = await new Promise((resolve, reject) => {
    loader.load(
      '/models/saree_host_blender.glb',
      resolve,
      (xhr) => {
        if (xhr.total && onProgress) {
          onProgress(Math.round((xhr.loaded / xhr.total) * 100));
        }
      },
      reject
    );
  });

  const model = gltf.scene;
  model.name = 'SareeHostWoman';

  const bones = {};
  const morphMeshes = [];

  model.traverse((obj) => {
    if (obj.isBone) {
      bones[obj.name] = obj;
    }

    if (obj.isMesh) {
      obj.frustumCulled = false;
      if (obj.name.startsWith('Tongue_Mesh')) {
        obj.visible = false;
        return;
      }
      if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
        morphMeshes.push(obj);
      }
      const mats = Array.isArray(obj.material)
        ? obj.material
        : obj.material
          ? [obj.material]
          : [];
      for (const mat of mats) {
        if (!mat) continue;
        // Disable KHR_materials_anisotropy when vertex tangents are missing so
        // Three.js dFdx(vUv) cannot emit NaNs that UnrealBloomPass smears black.
        if (mat.anisotropy && !obj.geometry?.attributes?.tangent) {
          mat.anisotropy = 0;
          mat.needsUpdate = true;
        }
        const matName = mat.name || '';
        const hasTextureMap = Boolean(mat.map);
        if (obj.name.startsWith('Head_Mesh') || obj.name.startsWith('Body_')) {
          mat.roughness = hasTextureMap ? Math.max(mat.roughness ?? 0.5, 0.48) : 0.54;
          mat.envMapIntensity = 0.52;
        }
        if (obj.name.startsWith('Teeth_Mesh')) {
          mat.emissive = new THREE.Color('#2a1d1a');
          mat.emissiveIntensity = 0.25;
        }
        if (matName === 'Arm_Skin_Matched_Mat') {
          if (!hasTextureMap) {
            mat.color.set('#b47f66');
          }
          mat.roughness = 0.6;
          mat.envMapIntensity = 0.34;
        }
        if (obj.name.startsWith('avaturn_hair') || matName.toLowerCase().includes('hair')) {
          mat.roughness = 0.45;
          mat.envMapIntensity = 0.38;
        }
      }
    }
  });

  return {
    model,
    bones,
    morphMeshes,
  };
}
