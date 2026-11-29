import * as THREE from 'three';

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _v3 = new THREE.Vector3();
const _xAxis = new THREE.Vector3();
const _yAxis = new THREE.Vector3();
const _zAxis = new THREE.Vector3();
const _mat = new THREE.Matrix4();
const _qWorld = new THREE.Quaternion();
const _qParent = new THREE.Quaternion();
const _q1 = new THREE.Quaternion();
const _q2 = new THREE.Quaternion();
const _axis = new THREE.Vector3();

/**
 * Skeletal + Analytical 2-Bone IK + Morph-Target animator for the saree host.
 */
export class CharacterAnimator {
  constructor(woman) {
    this.model = woman.model;
    this.bones = woman.bones;
    this.morphMeshes = woman.morphMeshes;

    this.restLocal = {};
    this.restWorldParent = {};
    this.model.updateMatrixWorld(true);

    for (const [name, bone] of Object.entries(this.bones)) {
      this.restLocal[name] = bone.quaternion.clone();
      const wp = new THREE.Quaternion();
      if (bone.parent) bone.parent.getWorldQuaternion(wp);
      this.restWorldParent[name] = wp;
    }

    this.poseState = {};
    this.ikTargets = {};
    this.morphWeights = {};
    this.activeViseme = 'viseme_sil';
    this.visemeStrength = 0;
    this.nextBlinkAt = 2.0;
    this.blinkValue = 0;
  }

  setViseme(visemeName, strength) {
    this.activeViseme = visemeName;
    this.visemeStrength = strength;
  }

  _setMorph(name, val) {
    const prev = this.morphWeights[name] ?? 0;
    const next = THREE.MathUtils.lerp(prev, val, 0.35);
    this.morphWeights[name] = next;
    for (const mesh of this.morphMeshes) {
      const idx = mesh.morphTargetDictionary[name];
      if (idx !== undefined) {
        mesh.morphTargetInfluences[idx] = next;
      }
    }
  }

  /**
   * Smoothly rotates spine/head/leg bones relative to their bind pose in character space.
   */
  _poseBone(name, rx = 0, ry = 0, rz = 0, lerpAlpha = 0.14) {
    const bone = this.bones[name];
    if (!bone) return;

    const s = this.poseState[name] || (this.poseState[name] = new THREE.Vector3());
    s.x = THREE.MathUtils.lerp(s.x, rx, lerpAlpha);
    s.y = THREE.MathUtils.lerp(s.y, ry, lerpAlpha);
    s.z = THREE.MathUtils.lerp(s.z, rz, lerpAlpha);

    _q1.identity();
    if (Math.abs(s.y) > 1e-4) {
      _axis.set(0, 1, 0);
      _q2.setFromAxisAngle(_axis, s.y);
      _q1.premultiply(_q2);
    }
    if (Math.abs(s.x) > 1e-4) {
      _axis.set(1, 0, 0);
      _q2.setFromAxisAngle(_axis, s.x);
      _q1.premultiply(_q2);
    }
    if (Math.abs(s.z) > 1e-4) {
      _axis.set(0, 0, 1);
      _q2.setFromAxisAngle(_axis, s.z);
      _q1.premultiply(_q2);
    }

    const wp = this.restWorldParent[name];
    const wpInv = _qParent.copy(wp).invert();
    bone.quaternion
      .copy(wpInv)
      .multiply(_q1)
      .multiply(wp)
      .multiply(this.restLocal[name]);
  }

  /**
   * Aims a bone's local +Y axis along `yDirWorld` with `zHintWorld` guiding local +Z.
   */
  _aimBoneWorld(bone, yDirWorld, zHintWorld) {
    _yAxis.copy(yDirWorld).normalize();
    _xAxis.crossVectors(_yAxis, zHintWorld);
    if (_xAxis.lengthSq() < 1e-6) {
      _xAxis.set(1, 0, 0);
    }
    _xAxis.normalize();
    _zAxis.crossVectors(_xAxis, _yAxis).normalize();

    _mat.makeBasis(_xAxis, _yAxis, _zAxis);
    _qWorld.setFromRotationMatrix(_mat);

    if (bone.parent) {
      bone.parent.getWorldQuaternion(_qParent);
      _qParent.invert();
      bone.quaternion.copy(_qParent).multiply(_qWorld);
    } else {
      bone.quaternion.copy(_qWorld);
    }
    bone.updateMatrixWorld(true);
  }

  /**
   * Sets a bone's exact world orientation from desired local +X (thumb), +Y (fingers), +Z (palm).
   */
  _orientHandWorld(bone, xChar, yChar, zChar) {
    const modelMat = this.model.matrixWorld;
    _xAxis.copy(xChar).transformDirection(modelMat).normalize();
    _yAxis.copy(yChar).transformDirection(modelMat).normalize();
    _zAxis.crossVectors(_xAxis, _yAxis).normalize();
    _xAxis.crossVectors(_yAxis, _zAxis).normalize();

    // Ensure palm (+Z) points in same hemisphere as zChar
    _v1.copy(zChar).transformDirection(modelMat);
    if (_zAxis.dot(_v1) < 0) {
      _zAxis.negate();
      _xAxis.negate();
    }

    _mat.makeBasis(_xAxis, _yAxis, _zAxis);
    _qWorld.setFromRotationMatrix(_mat);
    if (bone.parent) {
      bone.parent.getWorldQuaternion(_qParent);
      _qParent.invert();
      bone.quaternion.copy(_qParent).multiply(_qWorld);
    } else {
      bone.quaternion.copy(_qWorld);
    }
    bone.updateMatrixWorld(true);
  }

  /**
   * Analytical 2-Bone IK solver for Left or Right arm in character space.
   */
  _solveArmIK(side, targetChar, poleChar, handXChar, handYChar, handZChar, lerpAlpha = 0.16) {
    const armBone = this.bones[`${side}Arm`];
    const foreBone = this.bones[`${side}ForeArm`];
    const handBone = this.bones[`${side}Hand`];
    if (!armBone || !foreBone || !handBone) return;

    const key = `ik_${side}`;
    const smoothed =
      this.ikTargets[key] || (this.ikTargets[key] = targetChar.clone());
    smoothed.lerp(targetChar, lerpAlpha);

    // Transform target & pole into world space
    this.model.updateMatrixWorld(true);
    const modelMat = this.model.matrixWorld;
    const S = new THREE.Vector3();
    const E_cur = new THREE.Vector3();
    const W_cur = new THREE.Vector3();
    armBone.getWorldPosition(S);
    foreBone.getWorldPosition(E_cur);
    handBone.getWorldPosition(W_cur);

    const L1 = S.distanceTo(E_cur);
    const L2 = E_cur.distanceTo(W_cur);

    const T = smoothed.clone().applyMatrix4(modelMat);
    const P = poleChar.clone().applyMatrix4(modelMat);

    const toT = _v1.subVectors(T, S);
    const d = THREE.MathUtils.clamp(toT.length(), 0.09, L1 + L2 - 0.004);
    const dirT = toT.clone().normalize();

    const cosA = THREE.MathUtils.clamp(
      (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d),
      -1,
      1
    );
    const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

    // Bend direction toward pole projected orthogonal to dirT
    const toPole = _v2.subVectors(P, S);
    toPole.addScaledVector(dirT, -toPole.dot(dirT));
    if (toPole.lengthSq() < 1e-6) {
      toPole.set(0, -1, 0);
    }
    toPole.normalize();

    const elbowWorld = S.clone()
      .addScaledVector(dirT, L1 * cosA)
      .addScaledVector(toPole, L1 * sinA);

    const upperDir = _v3.subVectors(elbowWorld, S).normalize();
    this._aimBoneWorld(armBone, upperDir, toPole);

    // Distribute forearm twist (supination/pronation) from elbow toward palm direction so wrist never pinches
    const foreDir = _v3.subVectors(T, elbowWorld).normalize();
    const handZWorld = new THREE.Vector3().copy(handZChar).transformDirection(modelMat).normalize();
    const foreZHint = toPole.clone().lerp(handZWorld, 0.65).normalize();
    if (foreZHint.lengthSq() < 1e-6) foreZHint.copy(toPole);
    this._aimBoneWorld(foreBone, foreDir, foreZHint);

    this._orientHandWorld(handBone, handXChar, handYChar, handZChar);
  }

  _poseFingerLocal(name, flexX = 0, spreadZ = 0, lerpAlpha = 0.22) {
    const bone = this.bones[name];
    if (!bone) return;
    const key = `finger_${name}`;
    const s = this.poseState[key] || (this.poseState[key] = new THREE.Vector3());
    s.x = THREE.MathUtils.lerp(s.x, flexX, lerpAlpha);
    s.z = THREE.MathUtils.lerp(s.z, spreadZ, lerpAlpha);

    _q1.setFromEuler(new THREE.Euler(s.x, 0, s.z, 'XYZ'));
    bone.quaternion.copy(this.restLocal[name]).multiply(_q1);
  }

  _setGripFingers(amount, side = 'Right') {
    const fingers = ['Index', 'Middle', 'Ring', 'Pinky'];
    for (const f of fingers) {
      const bias = f === 'Pinky' ? 0.92 : f === 'Ring' ? 0.98 : 1.0;
      this._poseFingerLocal(`${side}Hand${f}1`, amount * 0.82 * bias, 0, 0.25);
      this._poseFingerLocal(`${side}Hand${f}2`, amount * 1.02 * bias, 0, 0.25);
      this._poseFingerLocal(`${side}Hand${f}3`, amount * 0.72 * bias, 0, 0.25);
    }
    const thumbSide = side === 'Left' ? 1 : -1;
    this._poseFingerLocal(`${side}HandThumb1`, amount * 0.42, thumbSide * amount * 0.35, 0.25);
    this._poseFingerLocal(`${side}HandThumb2`, amount * 0.52, thumbSide * amount * 0.2, 0.25);
    this._poseFingerLocal(`${side}HandThumb3`, amount * 0.38, 0, 0.25);
  }

  _updateFacialExpressions(time, isSpeaking) {
    if (time >= this.nextBlinkAt) {
      this.blinkValue = 1.0;
      this.nextBlinkAt = time + 2.8 + Math.random() * 2.5;
    } else {
      this.blinkValue = Math.max(0, this.blinkValue - 0.14);
    }
    const blink = Math.sin(this.blinkValue * Math.PI);
    this._setMorph('eyeBlinkLeft', blink);
    this._setMorph('eyeBlinkRight', blink);
    this._setMorph('eyesClosed', blink * 0.7);

    const smile = isSpeaking ? 0.32 : 0.45;
    this._setMorph('mouthSmile', smile);
    this._setMorph('mouthSmileLeft', smile * 0.85);
    this._setMorph('mouthSmileRight', smile * 0.85);

    const visemes = [
      'viseme_sil', 'viseme_PP', 'viseme_FF', 'viseme_DD',
      'viseme_kk', 'viseme_CH', 'viseme_SS', 'viseme_nn', 'viseme_RR',
      'viseme_aa', 'viseme_E', 'viseme_I', 'viseme_O', 'viseme_U',
    ];
    for (const v of visemes) {
      const target = isSpeaking && v === this.activeViseme ? this.visemeStrength * 0.52 : 0;
      this._setMorph(v, target);
    }
    this._setMorph('mouthOpen', isSpeaking ? this.visemeStrength * 0.14 : 0);
    this._setMorph('jawOpen', isSpeaking ? this.visemeStrength * 0.10 : 0);
  }

  update(time, dt, phase, phaseElapsed, walkCycle = 0) {
    const breath = Math.sin(time * 1.9);
    const isSpeaking =
      this.visemeStrength > 0.015 &&
      (phase === 'WELCOME' || phase === 'OFFER_CANDLE');
    this._updateFacialExpressions(time, isSpeaking);

    let lLegPitch = 0;
    let rLegPitch = 0;
    let lKnee = 0.04;
    let rKnee = 0.04;
    let hipBob = 0;
    let hipSway = 0;

    let walkAmount = 0;
    if (phase === 'FETCH_CANDLE') {
      if (phaseElapsed < 1.25) {
        walkAmount = 1;
      } else if (phaseElapsed < 1.55) {
        walkAmount = 1 - (phaseElapsed - 1.25) / 0.30;
      }
    } else if (phase === 'APPROACH') {
      if (phaseElapsed < 1.80) {
        walkAmount = 1;
      } else if (phaseElapsed < 2.12) {
        walkAmount = 1 - (phaseElapsed - 1.80) / 0.32;
      }
    }

    if (walkAmount > 0.001) {
      const stride = Math.sin(walkCycle) * walkAmount;
      lLegPitch = stride * 0.34;
      rLegPitch = -stride * 0.34;
      lKnee = Math.max(0.04, -stride * 0.42 + 0.04 * (1 - walkAmount));
      rKnee = Math.max(0.04, stride * 0.42 + 0.04 * (1 - walkAmount));
      hipBob = Math.abs(Math.cos(walkCycle)) * 0.02 * walkAmount;
      hipSway = stride * 0.04;
    }

    let bendDownHips = 0;
    let bendDownKnees = 0;
    let bendDownLegs = 0;
    if (phase === 'FETCH_CANDLE') {
      const bIn = THREE.MathUtils.smoothstep(phaseElapsed, 1.35, 1.95);
      const rUp = THREE.MathUtils.smoothstep(phaseElapsed, 2.25, 2.95);
      const bAmt = bIn * (1.0 - rUp);
      bendDownHips = -0.11 * bAmt;  // Hips lower naturally by 11cm
      bendDownKnees = 0.36 * bAmt;  // Knees flex ~21 degrees
      bendDownLegs = -0.18 * bAmt;  // Thighs tilt forward
    }

    if (this.bones['Hips']) {
      this.bones['Hips'].position.y = 1.0099 + hipBob + bendDownHips;
    }
    this._poseBone('Hips', 0, hipSway, 0, 0.16);
    this._poseBone('LeftUpLeg', lLegPitch + bendDownLegs, 0, -0.02, 0.22);
    this._poseBone('RightUpLeg', rLegPitch + bendDownLegs, 0, 0.02, 0.22);
    this._poseBone('LeftLeg', lKnee + bendDownKnees, 0, 0, 0.22);
    this._poseBone('RightLeg', rKnee + bendDownKnees, 0, 0, 0.22);

    const ikAlpha = 1 - Math.exp(-9.5 * Math.max(0.016, dt));

    if (phase === 'WELCOME') {
      const bow = Math.sin(Math.min(1, phaseElapsed / 1.5) * Math.PI) * 0.08;
      this._poseBone('Spine', 0.03 + bow * 0.35, 0, 0, 0.14);
      this._poseBone('Spine1', 0.02 + breath * 0.015, 0, 0, 0.14);
      this._poseBone('Spine2', 0.02, 0, 0, 0.14);
      this._poseBone('Neck', 0.03 + bow * 0.35, 0, 0, 0.14);
      this._poseBone(
        'Head',
        0.04 + bow * 0.4 + Math.sin(time * 2.3) * 0.025,
        Math.sin(time * 1.1) * 0.04,
        0,
        0.14
      );

      // Graceful welcoming open-hand hospitality gesture
      const gentleWave = Math.sin(time * 2.4) * 0.012;
      this._solveArmIK(
        'Left',
        new THREE.Vector3(0.23, 0.96, 0.04),
        new THREE.Vector3(0.28, 1.24, -0.08),
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(0.1, -0.95, 0.2),
        new THREE.Vector3(-1, 0, 0),
        ikAlpha
      );
      this._solveArmIK(
        'Right',
        new THREE.Vector3(-0.18, 1.15 + gentleWave, 0.31),
        new THREE.Vector3(-0.34, 1.10, -0.06),
        new THREE.Vector3(-0.95, 0.2, 0.1),  // thumb outward-up
        new THREE.Vector3(0.08, 0.12, 0.98), // fingers extended politely forward
        new THREE.Vector3(0.1, 0.98, -0.15), // palm open upward in welcome
        ikAlpha
      );
      this._setGripFingers(0.12, 'Right');
      this._setGripFingers(0.12, 'Left');
    } else if (phase === 'FETCH_CANDLE') {
      // 0..1.35s walk to stand
      // 1.35..2.10s deep graceful bend down (hips dip, knees flex, spine tilts forward, reaching down to stand at 0.72m)
      // 2.10..2.30s clasp candle on pedestal
      // 2.30..3.10s lift candle & straighten upright into poised carry posture
      const walkStop = THREE.MathUtils.smoothstep(phaseElapsed, 1.15, 1.45);
      const bendIn = THREE.MathUtils.smoothstep(phaseElapsed, 1.35, 1.95);
      const riseUp = THREE.MathUtils.smoothstep(phaseElapsed, 2.25, 2.95);
      const bendAmount = bendIn * (1.0 - riseUp); // 0 -> 1 -> 0
      const armSwing = Math.sin(walkCycle) * 0.07 * (1.0 - walkStop);

      // Spine & Head flexion during bend-down
      this._poseBone('Spine', 0.02 + bendAmount * 0.44, -hipSway * 0.35, 0, 0.16);
      this._poseBone('Spine1', 0.01 + breath * 0.012 + bendAmount * 0.28, 0, 0, 0.16);
      this._poseBone('Spine2', 0.01 + bendAmount * 0.15, 0, 0, 0.16);
      this._poseBone('Neck', 0.02 + bendAmount * 0.22, 0, 0, 0.16);
      this._poseBone('Head', 0.04 + bendAmount * 0.26, 0, 0, 0.16);

      // Left arm rests gracefully back/side to balance torso during bending
      const leftRestPos = new THREE.Vector3(0.24, 0.96, 0.04 + armSwing);
      const leftBendPos = new THREE.Vector3(0.26, 0.78, -0.06);
      this._solveArmIK(
        'Left',
        leftRestPos.clone().lerp(leftBendPos, bendAmount),
        new THREE.Vector3(0.31, 1.15, -0.10),
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(0.1, -0.95, 0.22),
        new THREE.Vector3(-1, 0, 0),
        ikAlpha
      );

      // Right arm reaches down to 0.74m on stand dish, clasps, then lifts up to carry
      const idleWalkPos = new THREE.Vector3(-0.22, 0.98, 0.08 - armSwing);
      const reachStandPos = new THREE.Vector3(-0.04, 0.74, 0.42); // down to brass stand offering dish
      const carryPos = new THREE.Vector3(-0.10, 1.25, 0.34);      // held upright in front of chest

      const rightTarget = idleWalkPos
        .clone()
        .lerp(reachStandPos, bendIn)
        .lerp(carryPos, riseUp);

      this._solveArmIK(
        'Right',
        rightTarget,
        new THREE.Vector3(-0.26, 1.05, 0.04).lerp(new THREE.Vector3(-0.28, 1.16, 0.02), riseUp),
        new THREE.Vector3(0, 1, 0),        // thumb UP -> candle stays upright
        new THREE.Vector3(0.45, 0.1, 0.88),
        new THREE.Vector3(0.88, 0, -0.45),
        ikAlpha
      );

      const grip = THREE.MathUtils.smoothstep(phaseElapsed, 1.85, 2.10) * 0.82 + 0.12 * (1 - bendIn);
      this._setGripFingers(grip, 'Right');
      this._setGripFingers(0.10, 'Left');
      this._setGripFingers(0.12, 'Left');
    } else if (phase === 'APPROACH') {
      const armSwing = Math.sin(walkCycle) * 0.08 * walkAmount;
      this._poseBone('Spine', 0.02, -hipSway * 0.4, 0, 0.14);
      this._poseBone('Spine1', 0.01 + breath * 0.012, 0, 0, 0.14);
      this._poseBone('Spine2', 0.01, 0, 0, 0.14);
      this._poseBone('Neck', 0, 0, 0, 0.14);
      this._poseBone('Head', 0.02, 0, 0, 0.14);

      this._solveArmIK(
        'Left',
        new THREE.Vector3(0.24, 0.96, 0.05 + armSwing),
        new THREE.Vector3(0.3, 1.24, -0.08),
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(0.1, -0.95, 0.25),
        new THREE.Vector3(-1, 0, 0),
        ikAlpha
      );
      // Right hand carries lit candle gracefully close to chest with natural bent elbow
      this._solveArmIK(
        'Right',
        new THREE.Vector3(-0.12, 1.235, 0.285),
        new THREE.Vector3(-0.21, 1.13, -0.03),
        new THREE.Vector3(0, 1, 0),       // thumb UP -> candle vertical
        new THREE.Vector3(0.45, 0.1, 0.88),
        new THREE.Vector3(0.88, 0, -0.45),
        ikAlpha
      );
      this._setGripFingers(0.78, 'Right');
      this._setGripFingers(0.12, 'Left');
    } else if (phase === 'OFFER_CANDLE') {
      const microFloat = Math.sin(time * 1.8) * 0.008;

      this._poseBone('Spine', 0.02, 0.0, 0, 0.14);
      this._poseBone('Spine1', 0.01 + breath * 0.01, 0, 0, 0.14);
      this._poseBone('Spine2', 0.01, 0.0, 0, 0.14);
      this._poseBone('Neck', 0.01, 0.0, 0, 0.14);
      this._poseBone('Head', 0.02, 0.0, 0, 0.14);

      this._solveArmIK(
        'Left',
        new THREE.Vector3(0.23, 0.96, 0.03),
        new THREE.Vector3(0.28, 1.24, -0.08),
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(0.1, -0.95, 0.2),
        new THREE.Vector3(-1, 0, 0),
        ikAlpha
      );
      // Facing straight forward: upper arm hangs straight down beside chest from shoulder,
      // elbow bends ~90 degrees inward & forward so forearm + hand visibly offer the upright candle
      this._solveArmIK(
        'Right',
        new THREE.Vector3(-0.065, 1.24 + microFloat, 0.275),
        new THREE.Vector3(-0.24, 1.13, -0.02),
        new THREE.Vector3(0, 1, 0),          // thumb straight UP -> candle upright
        new THREE.Vector3(0.54, 0.10, 0.83), // fingers extend naturally forward from bent forearm
        new THREE.Vector3(0.83, -0.04, -0.54), // palm cradling candle cleanly
        ikAlpha
      );
      this._setGripFingers(0.90, 'Right');
      this._setGripFingers(0.12, 'Left');
    } else {
      // Relaxed standing pose beside Kuthu Vilakku
      this._poseBone('Spine', 0.01, 0, 0, 0.14);
      this._poseBone('Spine1', breath * 0.012, 0, 0, 0.14);
      this._poseBone('Spine2', 0.01, 0, 0, 0.14);
      this._poseBone('Neck', 0.01, 0, 0, 0.14);
      this._poseBone('Head', 0.02, Math.sin(time * 0.8) * 0.04, 0, 0.14);

      this._solveArmIK(
        'Left',
        new THREE.Vector3(0.23, 0.96, 0.04),
        new THREE.Vector3(0.28, 1.24, -0.08),
        new THREE.Vector3(0, 0, -1),
        new THREE.Vector3(0.1, -0.95, 0.2),
        new THREE.Vector3(-1, 0, 0),
        ikAlpha
      );
      this._solveArmIK(
        'Right',
        new THREE.Vector3(-0.23, 0.96, 0.04),
        new THREE.Vector3(-0.28, 1.24, -0.08),
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(-0.1, -0.95, 0.2),
        new THREE.Vector3(1, 0, 0),
        ikAlpha
      );
      this._setGripFingers(0.15, 'Right');
      this._setGripFingers(0.15, 'Left');
    }

    this.model.updateMatrixWorld(true);
  }
}
