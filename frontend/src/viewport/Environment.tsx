/** Environment preview: sky gradient, fog, ground plane, floor grid, ambient + scene lights (FR-VWR-05). */
import { useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { RectAreaLightUniformsLib } from "three/examples/jsm/lights/RectAreaLightUniformsLib.js";
import { lightAt, movingIds } from "../scene/motion";
import type { Environment, Light, Scene, Shot, Vec3 } from "../scene/types";
import { select, useStore } from "../state/store";

/**
 * Light units (OI-07, resolved): the scene's neutral `intensity` IS three.js r155+ physical units
 * (decay 2) and is used unchanged — Blender's compiler converts from the same values.
 */
export const AMBIENT_INTENSITY = 0.5;
/** Added when a scene has no lights (Blender does the same). */
export const DEFAULT_SUN = { intensity: 2.5, direction: [-0.4, -1, -0.3] as [number, number, number] };

let rectLibReady = false;

function skyTexture(top: string, bottom: string): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = 2;
  c.height = 256;
  const ctx = c.getContext("2d");
  if (ctx) {
    const g = ctx.createLinearGradient(0, 0, 0, 256);
    g.addColorStop(0, top);
    g.addColorStop(1, bottom);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 2, 256);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function SkyAndFog({ env, depth, far }: { env: Environment; depth: boolean; far: number }) {
  const scene = useThree((s) => s.scene);
  const { kind, top, bottom } = env.sky;
  const tex = useMemo(() => (kind === "gradient" ? skyTexture(top, bottom) : null), [kind, top, bottom]);
  useEffect(() => {
    if (depth) scene.background = new THREE.Color("#ffffff");
    else scene.background = tex ?? new THREE.Color(top);
    scene.fog = !depth && env.weather === "fog" ? new THREE.Fog(new THREE.Color(bottom), 4, Math.max(30, far * 0.6)) : null;
    return () => {
      scene.background = null;
      scene.fog = null;
    };
  }, [scene, tex, top, bottom, depth, env.weather, far]);
  useEffect(() => () => {
    tex?.dispose();
  }, [tex]);
  return null;
}

export function Ground({ env, grid }: { env: Environment; grid: boolean }) {
  const [w, d] = env.ground.size;
  const gridSize = Math.max(10, Math.ceil(Math.max(w, d)));
  return (
    <>
      {env.ground.kind === "plane" && (
        <mesh rotation-x={-Math.PI / 2} position={[0, env.floor_y, 0]} receiveShadow onClick={(e) => e.delta < 4 && select(null)}>
          <planeGeometry args={[w, d]} />
          <meshStandardMaterial color={env.ground.color} roughness={0.9} />
        </mesh>
      )}
      {grid && (
        <gridHelper args={[gridSize, gridSize, "#5b6170", "#3a3f4a"]} position={[0, env.floor_y + 0.002, 0]} raycast={() => null} />
      )}
    </>
  );
}

function LightMarker({ light, selected }: { light: Light; selected: boolean }) {
  const pos = light.position ?? (light.direction ? ([-light.direction[0] * 8, -light.direction[1] * 8, -light.direction[2] * 8] as const) : null);
  if (!pos) return null;
  return (
    <mesh
      position={[pos[0], pos[1], pos[2]]}
      onClick={(e) => {
        e.stopPropagation();
        select({ kind: "light", id: light.id });
      }}
    >
      <octahedronGeometry args={[selected ? 0.22 : 0.15]} />
      <meshBasicMaterial color={selected ? "#ffb020" : light.color} wireframe={!selected} />
    </mesh>
  );
}

function SceneLight({ light, shadow }: { light: Light; shadow: boolean }) {
  const color = light.color;
  const target = useMemo(() => new THREE.Object3D(), []);
  const area = useMemo(() => (light.type === "area" ? new THREE.RectAreaLight() : null), [light.type]);
  useEffect(() => {
    if (!area) return;
    const p = light.position ?? [0, 2, 0];
    area.position.set(p[0], p[1], p[2]);
    // area lights have no direction field: face −Y (downward), matching the Blender compiler
    area.lookAt(p[0], p[1] - 1, p[2]);
    area.width = light.size?.[0] ?? 1;
    area.height = light.size?.[1] ?? 1;
    area.color.set(color);
    area.intensity = light.intensity;
  }, [area, light, color]);
  useEffect(() => () => {
    area?.dispose();
  }, [area]);

  if (light.type === "sun") {
    const d = light.direction ?? [0.3, -1, 0.2];
    const n = Math.hypot(d[0], d[1], d[2]) || 1;
    return (
      <directionalLight
        color={color}
        intensity={light.intensity}
        position={[(-d[0] / n) * 40, (-d[1] / n) * 40, (-d[2] / n) * 40]}
        castShadow={shadow}
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-30}
        shadow-camera-right={30}
        shadow-camera-top={30}
        shadow-camera-bottom={-30}
        shadow-camera-near={0.5}
        shadow-camera-far={120}
        shadow-bias={-0.0005}
      />
    );
  }
  const p = light.position ?? [0, 2, 0];
  if (light.type === "point") {
    return (
      <pointLight
        color={color}
        intensity={light.intensity}
        position={p}
        distance={0}
        decay={2}
        castShadow={shadow}
        shadow-mapSize={[512, 512]}
        shadow-bias={-0.002}
      />
    );
  }
  if (light.type === "spot") {
    const d = light.direction ?? [0, -1, 0];
    target.position.set(p[0] + d[0], p[1] + d[1], p[2] + d[2]);
    return (
      <>
        <primitive object={target} />
        <spotLight
          color={color}
          intensity={light.intensity}
          position={p}
          angle={THREE.MathUtils.degToRad((light.spot_angle_deg ?? 45) / 2)}
          penumbra={0.3}
          decay={2}
          distance={0}
          target={target}
          castShadow={shadow}
          shadow-mapSize={[1024, 1024]}
          shadow-bias={-0.0005}
        />
      </>
    );
  }
  // area: RectAreaLight (no shadows in three.js) + a visible emitter quad
  if (!area) return null;
  return (
    <>
      <primitive object={area} />
      <mesh position={p} quaternion={area.quaternion} raycast={() => null}>
        <planeGeometry args={[light.size?.[0] ?? 1, light.size?.[1] ?? 1]} />
        <meshBasicMaterial color={color} side={THREE.DoubleSide} />
      </mesh>
    </>
  );
}

/** A light attached to a moving object follows it at the playhead (Shot.object_motion). */
function useMovedLight(scene: Scene, shot: Shot | null | undefined, light: Light, moving: Set<string>): Light {
  const follows = !!shot && !!light.attached_to && moving.has(light.attached_to);
  const frame = useStore((s) => (follows ? s.frame : 0));
  return useMemo(() => {
    if (!follows || !shot) return light;
    const [pos, dir] = lightAt(scene, shot, light, Math.min(frame / scene.render.fps, shot.duration_s), moving);
    return { ...light, position: pos as Vec3 | null, direction: dir as Vec3 | null };
  }, [follows, shot, light, frame, scene, moving]);
}

function LightNode({ scene, shot, light, moving, shadow, marker, selected }: {
  scene: Scene;
  shot: Shot | null | undefined;
  light: Light;
  moving: Set<string>;
  shadow: boolean;
  marker: boolean;
  selected: boolean;
}) {
  const l = useMovedLight(scene, shot, light, moving);
  return (
    <>
      <SceneLight light={l} shadow={shadow} />
      {marker && <LightMarker light={l} selected={selected} />}
    </>
  );
}

export function SceneLights({ scene, shot, showMarkers }: { scene: Scene; shot?: Shot | null; showMarkers: boolean }) {
  const selection = useStore((s) => s.selection);
  if (!rectLibReady) {
    RectAreaLightUniformsLib.init();
    rectLibReady = true;
  }
  const sceneLights: Light[] = scene.lights.length
    ? scene.lights
    : [
        {
          id: "default_sun",
          type: "sun",
          color: "#ffffff",
          intensity: DEFAULT_SUN.intensity,
          position: null,
          direction: DEFAULT_SUN.direction,
          size: null,
          spot_angle_deg: null,
          cast_shadows: true,
          attached_to: null,
        },
      ];
  // shadows: sun + spot only. Point-light cube shadow maps (6 passes each, extra shader variants)
  // made the first frame take seconds on light-heavy scenes; points still light the scene.
  const lights = sceneLights.map((l) => ({ l, shadow: l.cast_shadows && (l.type === "sun" || l.type === "spot") }));
  const moving = useMemo(() => movingIds(scene, shot), [scene, shot]);
  return (
    <>
      <ambientLight intensity={AMBIENT_INTENSITY} />
      {lights.map(({ l, shadow }) => (
        <LightNode
          key={l.id}
          scene={scene}
          shot={shot}
          light={l}
          moving={moving}
          shadow={shadow}
          marker={showMarkers && scene.lights.includes(l)}
          selected={selection?.kind === "light" && selection.id === l.id}
        />
      ))}
    </>
  );
}
