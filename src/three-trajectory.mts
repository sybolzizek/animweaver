import {Curve, Matrix4, Quaternion, Vector3} from 'three';
import type {ScalarCurve3D} from './three-curves.mjs';

export type ThreeTrajectorySample3D = {
  position: Vector3;
  velocity: Vector3;
  /** Increasing-path direction; independent of the sign of speed. Local +Z. */
  tangent: Vector3;
  up: Vector3;
  right: Vector3;
  quaternion: Quaternion;
  distance: number;
  /** Signed distance per second. */
  speed: number;
};
export function createThreeTrajectorySample3D(): ThreeTrajectorySample3D {
  return {position:new Vector3(), velocity:new Vector3(), tangent:new Vector3(), up:new Vector3(),
    right:new Vector3(), quaternion:new Quaternion(), distance:0, speed:0};
}

/** Snapshot of a native curve, sampled by world-unit distance. No Object3D or previous-frame state. */
export function createThreeTrajectory3D(options: {
  curve: Curve<Vector3>;
  distance: ScalarCurve3D;
  up?: readonly [number, number, number];
  closed?: boolean;
  /** Accuracy of the native arc-length approximation and transported-frame table. */
  divisions?: number;
}) {
  const divisions = options.divisions ?? 1024;
  if (!Number.isInteger(divisions) || divisions < 8 || divisions > 65536) throw new Error('Trajectory divisions must be 8..65536');
  if (!(options.curve instanceof Curve) || typeof options.distance?.valueAt !== 'function' || typeof options.distance?.derivativeAt !== 'function')
    throw new Error('Trajectory needs a native curve and distance sampler');
  const upData = options.up ?? [0, 1, 0];
  if (upData.length !== 3 || upData.some(v => !Number.isFinite(v)) || Math.hypot(...upData) < 1e-12)
    throw new Error('Trajectory up must be a finite nonzero vector');
  const path = options.curve.clone();
  const clock = options.distance;
  path.arcLengthDivisions = divisions; path.updateArcLengths();
  const length = path.getLength();
  if (!Number.isFinite(length) || length <= 1e-9) throw new Error('Trajectory curve needs finite nonzero length');
  const closed = options.closed ?? false;
  if (closed && path.getPoint(0).distanceTo(path.getPoint(1)) > Math.max(1e-7, length * 1e-6))
    throw new Error('Closed trajectory endpoints must meet');
  const tangents: Vector3[] = [], ups: Vector3[] = [], frames: Quaternion[] = [];
  const turn = new Quaternion(), matrix = new Matrix4(), right = new Vector3();
  const tangentAt = (u: number, out: Vector3) => {
    path.getTangentAt(u, out);
    if (![out.x, out.y, out.z].every(Number.isFinite) || out.lengthSq() < 1e-16)
      throw new Error('Trajectory has an undefined tangent');
    return out.normalize();
  };
  for (let i = 0; i <= divisions; i++) {
    const tangent = tangentAt(i / divisions, new Vector3());
    const up = i ? ups[i - 1].clone().applyQuaternion(turn.setFromUnitVectors(tangents[i - 1], tangent)) : new Vector3(...upData).normalize();
    up.addScaledVector(tangent, -up.dot(tangent));
    if (up.lengthSq() < 1e-12) {
      // A vertical start has no unique roll: choose a stable perpendicular once, then transport it.
      const axes = [new Vector3(1,0,0),new Vector3(0,1,0),new Vector3(0,0,1)];
      axes.sort((a,b) => Math.abs(a.dot(tangent)) - Math.abs(b.dot(tangent)));
      up.copy(axes[0]).addScaledVector(tangent, -axes[0].dot(tangent));
    }
    tangents.push(tangent); ups.push(up.normalize());
  }
  if (closed) {
    if (tangents[0].dot(tangents[divisions]) < .9999) throw new Error('Closed trajectory needs a continuous seam tangent');
    const angle = Math.atan2(tangents[0].dot(new Vector3().crossVectors(ups[divisions], ups[0])), ups[divisions].dot(ups[0]));
    for (let i = 1; i <= divisions; i++) ups[i].applyAxisAngle(tangents[i], angle * i / divisions);
  }
  for (let i = 0; i <= divisions; i++) {
    right.crossVectors(ups[i], tangents[i]).normalize();
    frames.push(new Quaternion().setFromRotationMatrix(matrix.makeBasis(right, ups[i], tangents[i])));
  }
  const q = new Quaternion(), up = new Vector3();
  return {
    length,
    sample(time: number, out: ThreeTrajectorySample3D = createThreeTrajectorySample3D()) {
      if (!Number.isFinite(time)) throw new Error('Trajectory time must be finite');
      const raw = clock.valueAt(time), derivative = clock.derivativeAt(time);
      if (!Number.isFinite(raw) || !Number.isFinite(derivative)) throw new Error('Trajectory distance sample must be finite');
      const distance = closed ? ((raw % length) + length) % length : Math.max(0, Math.min(length, raw));
      const speed = !closed && (raw < 0 || raw > length) ? 0 : derivative;
      const u = distance / length, index = Math.min(divisions - 1, Math.floor(u * divisions)), fraction = u * divisions - index;
      path.getPointAt(u, out.position); tangentAt(u, out.tangent);
      q.slerpQuaternions(frames[index], frames[index + 1], fraction);
      up.set(0,1,0).applyQuaternion(q).addScaledVector(out.tangent, -up.dot(out.tangent));
      out.up.copy(up).normalize(); out.right.crossVectors(out.up, out.tangent).normalize();
      out.up.crossVectors(out.tangent, out.right).normalize();
      out.quaternion.setFromRotationMatrix(matrix.makeBasis(out.right, out.up, out.tangent));
      out.velocity.copy(out.tangent).multiplyScalar(speed);
      out.distance = distance; out.speed = speed;
      return out;
    },
  };
}
