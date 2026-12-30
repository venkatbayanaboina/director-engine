/** Scene objects: primitives or .glb assets at their canonical world matrix (moving ones at the playhead), plus labels and AABBs. */
import { Edges, Html, useGLTF } from "@react-three/drei";
import type { ThreeEvent } from "@react-three/fiber";
import { Component, type ReactNode, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "../api/client";
import { objectWorldAabb, objectWorldMatrix } from "../camera/camera";
import * as mu from "../camera/math";
import { backdropTransforms } from "../scene/backdrop";
import { defaultColor } from "../scene/categories";
import { movingIds, worldAabbAt, worldMatrixAt } from "../scene/motion";
import { instanceMatrices } from "../scene/scatter";
import type { Scene, SceneObject, Shot } from "../scene/types";
import { select, useStore } from "../state/store";
import { applyMatrix, toThree } from "./convert";
import { primitiveGeometry } from "./primitives";
import { objectNodes } from "./registry";

const SELECT_COLOR = "#ffb020";

function useObjectMaterial(color: string, selected: boolean, glow = 0): THREE.MeshStandardMaterial {
  const mat = useMemo(() => new THREE.MeshStandardMaterial({ roughness: 0.75, metalness: 0.05 }), []);
  useEffect(() => () => {
    mat.dispose();
  }, [mat]);
  mat.color.set(color);
  // selection highlight wins; otherwise emissive objects glow in their own colour
  mat.emissive.set(selected ? SELECT_COLOR : glow > 0 ? color : "#000000");
  mat.emissiveIntensity = selected ? 0.25 : Math.min(glow, 3);
  return mat;
}

function PrimitiveMesh({ obj, material, selected }: { obj: SceneObject; material: THREE.Material; selected: boolean }) {
  const shape = obj.asset.kind === "primitive" ? obj.asset.shape : "box";
  const paramsKey = JSON.stringify(obj.shape_params ?? null);
  const geometry = useMemo(
    () => primitiveGeometry(shape, obj.dimensions, obj.shape_params),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- params compared by value
    [shape, obj.dimensions[0], obj.dimensions[1], obj.dimensions[2], paramsKey],
  );
  useEffect(() => () => {
    geometry.dispose();
  }, [geometry]);
  if (obj.scatter) return <ScatterMesh obj={obj} geometry={geometry} material={material} selected={selected} />;
  return (
    <mesh geometry={geometry} material={material} castShadow receiveShadow>
      {selected && <Edges threshold={20} color={SELECT_COLOR} />}
    </mesh>
  );
}

/** A scatter group: one InstancedMesh, instances from the same seeded placement as the passes. */
function ScatterMesh({ obj, geometry, material, selected }: { obj: SceneObject; geometry: THREE.BufferGeometry; material: THREE.Material; selected: boolean }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const key = JSON.stringify([obj.scatter, obj.dimensions, obj.support]);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- compared by value
  const mats = useMemo(() => instanceMatrices(obj), [key]);
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const m = new THREE.Matrix4();
    mats.forEach((mat, i) => mesh.setMatrixAt(i, toThree(mat, m)));
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [mats]);
  return (
    <instancedMesh key={mats.length} ref={ref} args={[geometry, material, mats.length]} castShadow receiveShadow>
      {selected && <Edges threshold={20} color={SELECT_COLOR} />}
    </instancedMesh>
  );
}

// ---------------------------------------------------------------- library / generated assets
const assetUrlCache = new Map<string, Promise<string>>();

function assetUrl(assetId: string): Promise<string> {
  let p = assetUrlCache.get(assetId);
  if (!p) {
    p = api.getAsset(assetId).then((a) => a.glb_url);
    p.catch(() => assetUrlCache.delete(assetId));
    assetUrlCache.set(assetId, p);
  }
  return p;
}

class AssetBoundary extends Component<{ fallback: ReactNode; children: ReactNode; resetKey: string }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }
  componentDidUpdate(prev: { resetKey: string }): void {
    if (prev.resetKey !== this.props.resetKey && this.state.failed) this.setState({ failed: false });
  }
  render(): ReactNode {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

/** Loads a .glb and scales it per axis so its bounding box equals `dimensions` (FR-VWR-06). */
function GltfFit({ url, dims, material, selected }: { url: string; dims: [number, number, number]; material: THREE.MeshStandardMaterial; selected: boolean }) {
  const gltf = useGLTF(url, false);
  const fitted = useMemo(() => {
    const root = gltf.scene.clone(true);
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const sx = size.x > 1e-9 ? dims[0] / size.x : 1;
    const sy = size.y > 1e-9 ? dims[1] / size.y : 1;
    const sz = size.z > 1e-9 ? dims[2] / size.z : 1;
    const wrapper = new THREE.Group();
    root.position.sub(center);
    wrapper.add(root);
    wrapper.scale.set(sx, sy, sz);
    root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
    return wrapper;
  }, [gltf, dims]);
  useEffect(() => {
    fitted.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          const std = m as THREE.MeshStandardMaterial;
          if (std.emissive) {
            std.emissive.set(selected ? SELECT_COLOR : "#000000");
            std.emissiveIntensity = selected ? 0.25 : 0;
          }
        }
      }
    });
  }, [fitted, selected, material]);
  return <primitive object={fitted} />;
}

function AssetMesh({ obj, material, selected }: { obj: SceneObject; material: THREE.MeshStandardMaterial; selected: boolean }) {
  const assetId = obj.asset.kind !== "primitive" ? obj.asset.asset_id : "";
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const online = useStore((s) => s.apiStatus === "online");
  useEffect(() => {
    let alive = true;
    setFailed(false);
    if (!assetId || !online) {
      setFailed(true);
      return;
    }
    assetUrl(assetId)
      .then((u) => alive && setUrl(u))
      .catch(() => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, [assetId, online]);
  const fallback = <PrimitiveMesh obj={{ ...obj, asset: { kind: "primitive", shape: "box" } }} material={material} selected={selected} />;
  if (failed || !url || obj.scatter) return fallback; // groups of .glb assets are drawn as instanced boxes
  return (
    <AssetBoundary fallback={fallback} resetKey={url}>
      <Suspense fallback={fallback}>
        <GltfFit url={url} dims={obj.dimensions} material={material} selected={selected} />
      </Suspense>
    </AssetBoundary>
  );
}

// ---------------------------------------------------------------- one object
/** What the drawing of one object depends on: backdrop moves and, for a moving object, the shot. */
interface Placement {
  moved: Map<string, mu.Mat4>;
  /** the active shot when this object moves in it (Shot.object_motion), else null */
  motion: Shot | null;
}

/** Shot time of the playhead for a moving object; 0 (and no re-render on playback) otherwise. */
function useMotionTime(scene: Scene, motion: Shot | null): number {
  const frame = useStore((s) => (motion ? s.frame : 0));
  return motion ? Math.min(frame / scene.render.fps, motion.duration_s) : 0;
}

/** World matrix as drawn: backdrops are moved behind the scene, moving objects follow the playhead. */
function displayMatrix(scene: Scene, obj: SceneObject, pl: Placement, t: number): mu.Mat4 {
  const m = pl.motion ? worldMatrixAt(scene, pl.motion, obj, t) : objectWorldMatrix(scene, obj);
  const h = pl.moved.get(obj.id);
  return h ? mu.matmul(h, m) : m;
}

/** World AABB as drawn, for boxes and labels. */
function displayAabb(scene: Scene, obj: SceneObject, pl: Placement, t: number): [mu.V3, mu.V3] {
  const [lo, hi] = pl.motion ? worldAabbAt(scene, pl.motion, obj, t) : objectWorldAabb(scene, obj);
  const h = pl.moved.get(obj.id);
  return h ? [mu.transformPoint(h, lo), mu.transformPoint(h, hi)] : [lo, hi];
}

function ObjectNode({ scene, obj, selected, pl }: { scene: Scene; obj: SceneObject; selected: boolean; pl: Placement }) {
  const ref = useRef<THREE.Group>(null);
  const material = useObjectMaterial(obj.color ?? defaultColor(obj.category), selected, obj.emissive ? obj.emission_strength : 0);
  const t = useMotionTime(scene, pl.motion);
  const matrix = useMemo(() => displayMatrix(scene, obj, pl, t), [scene, obj, pl, t]);
  useLayoutEffect(() => {
    const g = ref.current;
    if (!g) return;
    applyMatrix(g, matrix);
    objectNodes.set(obj.id, g);
    return () => {
      if (objectNodes.get(obj.id) === g) objectNodes.delete(obj.id);
    };
  }, [matrix, obj.id]);
  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (e.delta > 4) return; // a drag, not a click
    select({ kind: "object", id: obj.id });
  };
  return (
    <group ref={ref} matrixAutoUpdate={false} onClick={onClick} name={obj.id} userData={{ objectId: obj.id }}>
      {obj.asset.kind === "primitive" ? (
        <PrimitiveMesh obj={obj} material={material} selected={selected} />
      ) : (
        <AssetMesh obj={obj} material={material} selected={selected} />
      )}
    </group>
  );
}

function AabbBox({ scene, obj, selected, pl }: { scene: Scene; obj: SceneObject; selected: boolean; pl: Placement }) {
  const t = useMotionTime(scene, pl.motion);
  const geo = useMemo(() => {
    const [lo, hi] = displayAabb(scene, obj, pl, t);
    const box = new THREE.BoxGeometry(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    box.translate((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
    const edges = new THREE.EdgesGeometry(box);
    box.dispose();
    return edges;
  }, [scene, obj, pl, t]);
  useEffect(() => () => {
    geo.dispose();
  }, [geo]);
  return (
    <lineSegments geometry={geo} raycast={() => null}>
      <lineBasicMaterial color={selected ? SELECT_COLOR : "#5ec8ff"} transparent opacity={0.8} depthTest={false} />
    </lineSegments>
  );
}

/** Ground-like containers span the whole set: their centre label lands on top of the real subjects. */
const GROUND_CATEGORIES: ReadonlySet<string> = new Set(["nature.water", "nature.terrain", "structure.floor", "structure.room", "structure.ceiling"]);

function Label({ scene, obj, selected, pl }: { scene: Scene; obj: SceneObject; selected: boolean; pl: Placement }) {
  const t = useMotionTime(scene, pl.motion);
  const pos = useMemo(() => {
    const [lo, hi] = displayAabb(scene, obj, pl, t);
    return [(lo[0] + hi[0]) / 2, hi[1] + 0.25, (lo[2] + hi[2]) / 2] as [number, number, number];
  }, [scene, obj, pl, t]);
  return (
    <Html position={pos} center zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
      <div className={`label3d${selected ? " selected" : ""}${obj.locked ? " locked" : ""}`}>
        {obj.locked ? "🔒 " : ""}
        {obj.name}
        {obj.scatter ? ` ×${obj.scatter.count}` : ""}
      </div>
    </Html>
  );
}

export function SceneObjects({ scene, shot }: { scene: Scene; shot?: Shot | null }) {
  const selection = useStore((s) => s.selection);
  const toggles = useStore((s) => s.toggles);
  const viewMode = useStore((s) => s.viewMode);
  const visible = scene.objects.filter((o) => o.visible);
  const selectedId = selection?.kind === "object" ? selection.id : null;
  const placements = useMemo(() => {
    const moved = backdropTransforms(scene, shot);
    const moving = movingIds(scene, shot);
    const still: Placement = { moved, motion: null };
    const going: Placement = { moved, motion: shot ?? null };
    return (id: string): Placement => (moving.has(id) ? going : still);
  }, [scene, shot]);
  return (
    <>
      {visible.map((o) => (
        <ObjectNode key={o.id} scene={scene} obj={o} selected={o.id === selectedId} pl={placements(o.id)} />
      ))}
      {toggles.bboxes && !toggles.depth && visible.map((o) => <AabbBox key={`bb_${o.id}`} scene={scene} obj={o} selected={o.id === selectedId} pl={placements(o.id)} />)}
      {toggles.labels && viewMode === "orbit" && !toggles.depth &&
        visible
          .filter((o) => o.id === selectedId || !GROUND_CATEGORIES.has(o.category))
          .map((o) => <Label key={`lb_${o.id}`} scene={scene} obj={o} selected={o.id === selectedId} pl={placements(o.id)} />)}
    </>
  );
}
