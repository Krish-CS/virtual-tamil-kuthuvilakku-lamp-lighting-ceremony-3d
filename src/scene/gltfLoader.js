import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';

const sharedDracoLoader = new DRACOLoader();
sharedDracoLoader.setDecoderPath('/draco/');
sharedDracoLoader.preload();

const sharedGltfLoader = new GLTFLoader();
sharedGltfLoader.setDRACOLoader(sharedDracoLoader);

/**
 * Loads a Draco-compressed GLB via a single shared DRACOLoader worker pool
 * to prevent redundant WASM compilation and speed up parallel initial boot.
 */
export function loadGLB(url, onProgress) {
  return new Promise((resolve, reject) => {
    sharedGltfLoader.load(
      url,
      resolve,
      (xhr) => {
        if (onProgress && xhr.lengthComputable && xhr.total > 0) {
          onProgress(Math.min(1, xhr.loaded / xhr.total), xhr.loaded, xhr.total);
        }
      },
      reject
    );
  });
}

/**
 * Converts heavy glTF MeshPhysicalMaterial instances (emitted for IOR/specular extensions)
 * to lightweight MeshStandardMaterial while preserving PBR maps, tone, and alpha properties.
 * Dramatically cuts mobile GPU fragment ALU pressure and shader compile stalls.
 */
export function downgradePhysicalToStandard(mat) {
  if (!mat || !mat.isMeshPhysicalMaterial) return mat;
  if (mat.transmission > 0.05) return mat;

  // Compensate stripped clearcoat slightly with crisper roughness & envMap reflection so brass/gold stays luminous
  const hadClearcoat = (mat.clearcoat || 0) > 0.05;
  const baseRough = mat.roughness ?? 0.5;
  const tunedRough = hadClearcoat ? Math.max(0.10, baseRough * 0.84) : baseRough;
  const baseEnv = mat.envMapIntensity ?? 1.0;

  const std = new THREE.MeshStandardMaterial({
    name: mat.name,
    color: mat.color ? mat.color.clone() : new THREE.Color(0xffffff),
    map: mat.map || null,
    normalMap: mat.normalMap || null,
    normalScale: mat.normalScale ? mat.normalScale.clone() : new THREE.Vector2(1, 1),
    roughnessMap: mat.roughnessMap || null,
    metalnessMap: mat.metalnessMap || null,
    aoMap: mat.aoMap || null,
    aoMapIntensity: mat.aoMapIntensity ?? 1,
    emissive: mat.emissive ? mat.emissive.clone() : new THREE.Color(0x000000),
    emissiveMap: mat.emissiveMap || null,
    emissiveIntensity: mat.emissiveIntensity ?? 1,
    roughness: tunedRough,
    metalness: mat.metalness ?? 0.0,
    alphaMap: mat.alphaMap || null,
    alphaTest: mat.alphaTest ?? 0,
    transparent: Boolean(mat.transparent),
    opacity: mat.opacity ?? 1,
    side: mat.side ?? THREE.FrontSide,
    vertexColors: Boolean(mat.vertexColors),
    envMapIntensity: hadClearcoat ? Math.max(baseEnv, 1.38) : baseEnv,
    depthWrite: mat.depthWrite ?? true,
  });
  mat.dispose();
  return std;
}
