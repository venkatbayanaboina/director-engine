/**
 * Cameras: free orbit view vs. the shot camera (FR-VWR-02/03), the camera path with keyframe markers
 * and a frustum gizmo, "frame selection" (F), and the depth-preview override (FR-VWR-07).
 *
 * The shot camera's matrix is set directly from the canonical look_at matrix of the pre-sampled frame
 * (sample_shot), and its vertical FOV is vfov_deg(focal, render aspect). The viewport letterboxes the
 * canvas to the render aspect in shot view, so framing matches Blender exactly.
 */
import { Line, OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { cameraMatrix, type FrameSample, objectWorldAabb } from "../camera/camera";
import { hfovDeg, vfovDeg } from "../camera/math";
import type { Scene, Shot } from "../scene/types";
import { selectKeyframe, setOrbitView, useStore } from "../state/store";
import { applyMatrix } from "./convert";

/** Camera far plane: covers the ±10 km scene layer and the backdrops fitted behind it. */
export const VIEW_FAR = 50000;

export function sceneExtent(scene: Scene): { center: THREE.Vector3; radius: number } {
  const box = new THREE.Box3();
  for (const o of scene.objects) {
    if (!o.visible || o.layer === "backdrop") continue; // far scenery would swamp the framing
    const [lo, hi] = objectWorldAabb(scene, o);
    box.expandByPoint(new THREE.Vector3(...lo));
    box.expandByPoint(new THREE.Vector3(...hi));
  }
  if (box.isEmpty()) return { center: new THREE.Vector3(), radius: 5 };
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  return { center: sphere.center, radius: Math.max(sphere.radius, 0.5) };
}

function currentSample(samples: FrameSample[]): FrameSample | undefined {
  const f = useStore.getState().frame;
  return samples[Math.min(Math.max(0, f), samples.length - 1)];
}

/** Drives a dedicated PerspectiveCamera from the sampled shot; becomes the default camera in shot view. */
export function ShotCamera({ samples, renderAspect }: { samples: FrameSample[]; renderAspect: number }) {
  const viewMode = useStore((s) => s.viewMode);
  const set = useThree((s) => s.set);
  const get = useThree((s) => s.get);
  const cam = useMemo(() => {
    const c = new THREE.PerspectiveCamera(50, renderAspect, 0.05, VIEW_FAR);
    c.matrixAutoUpdate = false;
    return c;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useLayoutEffect(() => {
    if (viewMode !== "shot") return;
    const prev = get().camera;
    set({ camera: cam as THREE.PerspectiveCamera & { manual?: boolean } });
    return () => set({ camera: prev });
  }, [viewMode, cam, set, get]);

  useFrame(({ size }) => {
    const s = currentSample(samples);
    if (!s) return;
    applyMatrix(cam, cameraMatrix(s));
    cam.updateMatrixWorld(true);
    cam.fov = vfovDeg(s.focal_length_mm, renderAspect);
    cam.aspect = size.width / Math.max(1, size.height);
    cam.updateProjectionMatrix();
  }, -1);
  return null;
}

/** Wireframe frustum for the current shot frame, shown in orbit view. */
function Frustum({ samples, renderAspect }: { samples: FrameSample[]; renderAspect: number }) {
  const group = useRef<THREE.Group>(null);
  const geo = useMemo(() => new THREE.BufferGeometry(), []);
  useEffect(() => () => {
    geo.dispose();
  }, [geo]);
  const lastFocal = useRef(-1);
  useFrame(() => {
    const s = currentSample(samples);
    const g = group.current;
    if (!s || !g) return;
    applyMatrix(g, cameraMatrix(s));
    if (s.focal_length_mm !== lastFocal.current) {
      lastFocal.current = s.focal_length_mm;
      const depth = 1.2;
      const hw = Math.tan(THREE.MathUtils.degToRad(hfovDeg(s.focal_length_mm)) / 2) * depth;
      const hh = hw / renderAspect;
      const c = [
        [-hw, -hh, -depth],
        [hw, -hh, -depth],
        [hw, hh, -depth],
        [-hw, hh, -depth],
      ] as const;
      const pts: number[] = [];
      const seg = (a: readonly number[], b: readonly number[]) => pts.push(a[0]!, a[1]!, a[2]!, b[0]!, b[1]!, b[2]!);
      for (let i = 0; i < 4; i++) {
        seg([0, 0, 0], c[i]!);
        seg(c[i]!, c[(i + 1) % 4]!);
      }
      // "up" triangle above the top edge
      seg([-hw * 0.4, hh * 1.1, -depth], [0, hh * 1.5, -depth]);
      seg([0, hh * 1.5, -depth], [hw * 0.4, hh * 1.1, -depth]);
      geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      geo.computeBoundingSphere();
    }
  });
  return (
    <group ref={group} matrixAutoUpdate={false}>
      <lineSegments geometry={geo} raycast={() => null}>
        <lineBasicMaterial color="#ffd34d" />
      </lineSegments>
    </group>
  );
}

export function CameraPath({ shot, samples, renderAspect }: { shot: Shot; samples: FrameSample[]; renderAspect: number }) {
  const selectedKeyframe = useStore((s) => s.selectedKeyframe);
  const points = useMemo(() => samples.map((s) => new THREE.Vector3(s.position[0], s.position[1], s.position[2])), [samples]);
  return (
    <group>
      {points.length > 1 && <Line points={points} color="#ffd34d" lineWidth={2} dashed={false} raycast={() => null} />}
      {shot.keyframes.map((k, i) => {
        const sel = selectedKeyframe === i;
        return (
          <group key={i}>
            <mesh
              position={k.position}
              onClick={(e) => {
                e.stopPropagation();
                selectKeyframe(i);
              }}
            >
              <sphereGeometry args={[sel ? 0.18 : 0.12, 16, 8]} />
              <meshBasicMaterial color={sel ? "#ffb020" : "#ffd34d"} />
            </mesh>
            {sel && (
              <>
                <Line points={[k.position, k.look_at]} color="#ffb020" lineWidth={1} dashed dashSize={0.2} gapSize={0.15} raycast={() => null} />
                <mesh position={k.look_at} raycast={() => null}>
                  <sphereGeometry args={[0.08, 12, 6]} />
                  <meshBasicMaterial color="#ffb020" />
                </mesh>
              </>
            )}
          </group>
        );
      })}
      <Frustum samples={samples} renderAspect={renderAspect} />
    </group>
  );
}

/** Orbit controls bound to the orbit camera; reports the view for "set keyframe from view" (FR-CAM-02). */
export function OrbitRig({ scene }: { scene: Scene }) {
  const viewMode = useStore((s) => s.viewMode);
  const frameRequest = useStore((s) => s.frameRequest);
  const controls = useRef<OrbitControlsImpl>(null);
  const defaultCamera = useThree((s) => s.camera);
  // capture the orbit camera once (the shot camera may become the default later)
  const orbitCam = useMemo(() => defaultCamera as THREE.PerspectiveCamera, []); // eslint-disable-line react-hooks/exhaustive-deps
  const size = useThree((s) => s.size);

  const report = () => {
    const c = controls.current;
    if (!c) return;
    const aspect = size.width / Math.max(1, size.height);
    const hfov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(orbitCam.fov) / 2) * aspect));
    setOrbitView({
      position: [orbitCam.position.x, orbitCam.position.y, orbitCam.position.z],
      target: [c.target.x, c.target.y, c.target.z],
      hfovDeg: hfov,
    });
  };

  // initial framing when a scene is opened
  const sceneId = scene.scene_id;
  useEffect(() => {
    const { center, radius } = sceneExtent(scene);
    const c = controls.current;
    orbitCam.position.set(center.x + radius * 1.1, center.y + radius * 0.9, center.z + radius * 1.6);
    if (c) {
      c.target.copy(center);
      c.update();
    }
    report();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneId]);

  // F: frame the selection (or everything)
  useEffect(() => {
    if (frameRequest === 0) return;
    const st = useStore.getState();
    let center: THREE.Vector3;
    let radius: number;
    const sel = st.selection;
    const obj = sel?.kind === "object" ? scene.objects.find((o) => o.id === sel.id) : undefined;
    const light = sel?.kind === "light" ? scene.lights.find((l) => l.id === sel.id) : undefined;
    if (obj) {
      const [lo, hi] = objectWorldAabb(scene, obj);
      const box = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi));
      const sph = box.getBoundingSphere(new THREE.Sphere());
      center = sph.center;
      radius = Math.max(sph.radius, 0.3);
    } else if (light?.position) {
      center = new THREE.Vector3(...light.position);
      radius = 1.5;
    } else {
      ({ center, radius } = sceneExtent(scene));
    }
    const c = controls.current;
    if (!c) return;
    const dir = orbitCam.position.clone().sub(c.target);
    if (dir.lengthSq() < 1e-9) dir.set(1, 0.6, 1);
    dir.normalize();
    const dist = radius / Math.sin(THREE.MathUtils.degToRad(orbitCam.fov) / 2) * 1.15;
    c.target.copy(center);
    orbitCam.position.copy(center.clone().add(dir.multiplyScalar(dist)));
    c.update();
    report();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frameRequest]);

  return (
    <OrbitControls
      ref={controls}
      camera={orbitCam}
      makeDefault
      enabled={viewMode === "orbit"}
      enableDamping={false}
      onEnd={report}
    />
  );
}

/** Linear view-depth visualization (near → black, far/sky → white), like the Blender depth pass. */
export function DepthOverride({ enabled, far }: { enabled: boolean; far: number }) {
  const scene = useThree((s) => s.scene);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { uNear: { value: 0.1 }, uFar: { value: 50 } },
        vertexShader: /* glsl */ `
          varying float vViewZ;
          void main() {
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            vViewZ = -mv.z;
            gl_Position = projectionMatrix * mv;
          }`,
        fragmentShader: /* glsl */ `
          uniform float uNear;
          uniform float uFar;
          varying float vViewZ;
          void main() {
            float d = clamp((vViewZ - uNear) / (uFar - uNear), 0.0, 1.0);
            gl_FragColor = vec4(vec3(d), 1.0);
          }`,
      }),
    [],
  );
  useEffect(() => () => {
    mat.dispose();
  }, [mat]);
  useEffect(() => {
    (mat.uniforms.uFar as { value: number }).value = far;
    scene.overrideMaterial = enabled ? mat : null;
    return () => {
      scene.overrideMaterial = null;
    };
  }, [enabled, far, mat, scene]);
  return null;
}
