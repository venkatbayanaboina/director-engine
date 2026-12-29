/**
 * Translate/rotate/scale gizmo (FR-EDT-02). The gizmo drives a proxy object initialised from the
 * selected object's canonical world matrix; while dragging, the object's matrix is previewed directly;
 * on release exactly ONE update patch is committed (position / rotation_deg / dimensions). Gizmo scale is
 * folded into `dimensions` — the object's `scale` field is left unchanged.
 */
import { TransformControls } from "@react-three/drei";
import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { objectWorldMatrix } from "../camera/camera";
import { r4, r4v } from "../scene/patch";
import type { Scene, SceneObject, Vec3 } from "../scene/types";
import { commit, useStore } from "../state/store";
import { applyMatrix, decomposeTrs, toThree } from "./convert";
import { objectNodes } from "./registry";

export const lastGizmoDrag = { endedAt: 0 };

function sameVec(a: readonly number[], b: readonly number[]): boolean {
  return a.every((v, i) => Math.abs(v - (b[i] ?? 0)) < 5e-5);
}

function clampDim(x: number): number {
  return Math.min(200, Math.max(0.01, x));
}

export function Gizmo({ scene, obj }: { scene: Scene; obj: SceneObject }) {
  const mode = useStore((s) => s.gizmoMode);
  const proxy = useMemo(() => new THREE.Object3D(), []);
  const dragging = useRef(false);
  const startScale = useRef(new THREE.Vector3(1, 1, 1));

  useLayoutEffect(() => {
    if (dragging.current) return;
    const m = toThree(objectWorldMatrix(scene, obj));
    m.decompose(proxy.position, proxy.quaternion, proxy.scale);
    proxy.updateMatrix();
    proxy.updateMatrixWorld(true);
    startScale.current.copy(proxy.scale);
  }, [scene, obj, proxy]);

  const preview = () => {
    const node = objectNodes.get(obj.id);
    if (!node) return;
    proxy.updateMatrix();
    node.matrix.copy(proxy.matrix);
    node.matrixWorldNeedsUpdate = true;
  };

  const finish = () => {
    dragging.current = false;
    lastGizmoDrag.endedAt = performance.now();
    proxy.updateMatrix();
    let local = proxy.matrix.clone();
    if (obj.parent_id) {
      const parent = scene.objects.find((o) => o.id === obj.parent_id);
      if (parent) local = toThree(objectWorldMatrix(scene, parent)).invert().multiply(local);
    }
    const d = decomposeTrs(local);
    const set: Record<string, unknown> = {};
    const pos = r4v(d.position);
    const rot = r4v(d.rotation_deg);
    if (!sameVec(pos, obj.position)) set.position = pos;
    if (mode === "rotate" && !sameVec(rot, obj.rotation_deg)) set.rotation_deg = rot;
    if (mode === "scale") {
      const ratio = [
        proxy.scale.x / startScale.current.x,
        proxy.scale.y / startScale.current.y,
        proxy.scale.z / startScale.current.z,
      ];
      const dims = obj.dimensions.map((v, i) => r4(clampDim(Math.abs(v * (ratio[i] ?? 1))))) as Vec3;
      if (!sameVec(dims, obj.dimensions)) set.dimensions = dims;
    }
    const restore = () => {
      const node = objectNodes.get(obj.id);
      const world = objectWorldMatrix(scene, obj);
      if (node) applyMatrix(node, world);
      toThree(world).decompose(proxy.position, proxy.quaternion, proxy.scale);
      proxy.updateMatrix();
    };
    if (Object.keys(set).length === 0) {
      restore();
      return;
    }
    const label = mode === "translate" ? `Move ${obj.name}` : mode === "rotate" ? `Rotate ${obj.name}` : `Resize ${obj.name}`;
    void commit([{ op: "update", target: "object", id: obj.id, set }], label).then((ok) => {
      if (!ok) restore();
    });
  };

  return (
    <>
      <primitive object={proxy} />
      <TransformControls
        object={proxy}
        mode={mode}
        size={0.9}
        onMouseDown={() => {
          dragging.current = true;
        }}
        onObjectChange={preview}
        onMouseUp={finish}
      />
    </>
  );
}
