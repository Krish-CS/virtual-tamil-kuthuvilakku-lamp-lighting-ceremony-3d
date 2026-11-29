import * as THREE from 'three';
import { loadGLB, downgradePhysicalToStandard } from './gltfLoader.js';

/**
 * Loads the Blender-crafted Saree Host character (`saree_host_blender.glb`) complete with
 * seamless Kanjeevaram magenta-crimson & gold silk saree, blouse, collarbone skin,
 * double-strand temple necklace, jhumkas, bindi, cascading white jasmine garlands, bangles,
 * and 72 lip-sync morph targets.
 */
export async function loadSareeWoman(onProgress) {
  const gltf = await loadGLB('/models/saree_host_blender.glb', onProgress);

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
      const convertMat = (mat) => {
        if (!mat) return mat;
        const std = downgradePhysicalToStandard(mat);
        const matName = std.name || '';
        const hasTextureMap = Boolean(std.map);
        if (obj.name.startsWith('Head_Mesh') || obj.name.startsWith('Body_')) {
          std.roughness = hasTextureMap ? Math.max(std.roughness ?? 0.5, 0.48) : 0.54;
          std.envMapIntensity = 0.52;
        }
        if (obj.name.startsWith('Teeth_Mesh')) {
          std.emissive = new THREE.Color('#2a1d1a');
          std.emissiveIntensity = 0.25;
        }
        if (matName === 'Arm_Skin_Matched_Mat') {
          if (!hasTextureMap) {
            std.color.set('#b47f66');
          }
          std.roughness = 0.6;
          std.envMapIntensity = 0.34;
        }
        if (obj.name.startsWith('avaturn_hair') || matName.toLowerCase().includes('hair')) {
          std.roughness = 0.45;
          std.envMapIntensity = 0.38;
        }
        return std;
      };
      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(convertMat);
      } else if (obj.material) {
        obj.material = convertMat(obj.material);
      }
    }
  });

  return {
    model,
    bones,
    morphMeshes,
  };
}
