/** Center viewport: letterboxed canvas, overlays (rule of thirds, HUD) and the R3F scene. */
import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { movingIds } from "../scene/motion";
import type { Scene } from "../scene/types";
import { activeShot, samplesFor } from "../state/derived";
import { select, useStore } from "../state/store";
import { CameraPath, DepthOverride, OrbitRig, ShotCamera, VIEW_FAR, sceneExtent } from "./CameraRig";
import { Ground, SceneLights, SkyAndFog } from "./Environment";
import { Gizmo, lastGizmoDrag } from "./Gizmo";
import { SceneObjects } from "./SceneObjects";

/** Marks the first rendered frame (`data-first-frame-ms` on <html>) — useful for E2E checks and load timing. */
function FirstFrameMarker() {
  const done = useRef(false);
  useFrame(() => {
    if (done.current) return;
    done.current = true;
    requestAnimationFrame(() => document.documentElement.setAttribute("data-first-frame-ms", String(Math.round(performance.now()))));
  });
  return null;
}

function SceneContent({ scene }: { scene: Scene }) {
  const toggles = useStore((s) => s.toggles);
  const viewMode = useStore((s) => s.viewMode);
  const selection = useStore((s) => s.selection);
  const activeShotId = useStore((s) => s.activeShotId);
  const shot = activeShot(scene, activeShotId);
  const samples = useMemo(() => (shot ? samplesFor(shot, scene.render.fps) : []), [shot, scene.render.fps]);
  const [rw, rh] = scene.render.resolution;
  const renderAspect = rw / rh;
  const extent = useMemo(() => sceneExtent(scene), [scene]);
  const far = Math.min(200, Math.max(10, extent.center.length() + extent.radius * 2.5));
  const selectedObj = selection?.kind === "object" ? scene.objects.find((o) => o.id === selection.id) : undefined;
  const orbit = viewMode === "orbit";
  // an object that moves in this shot is edited through its motion keys (Properties), not the gizmo
  const movingNow = useMemo(() => movingIds(scene, shot), [scene, shot]);

  return (
    <>
      <FirstFrameMarker />
      <SkyAndFog env={scene.environment} depth={toggles.depth} far={far} />
      <DepthOverride enabled={toggles.depth} far={far} />
      <Ground env={scene.environment} grid={toggles.grid && !toggles.depth && orbit} />
      <SceneLights scene={scene} shot={shot} showMarkers={orbit && !toggles.depth} />
      <SceneObjects scene={scene} shot={shot} />
      {shot && orbit && toggles.path && !toggles.depth && <CameraPath shot={shot} samples={samples} renderAspect={renderAspect} />}
      <ShotCamera samples={samples} renderAspect={renderAspect} />
      <OrbitRig scene={scene} />
      {selectedObj && !selectedObj.locked && selectedObj.visible && !toggles.depth && !movingNow.has(selectedObj.id) && (
        <Gizmo scene={scene} obj={selectedObj} />
      )}
    </>
  );
}

/** Largest rect with the given aspect that fits the container (letterbox / pillarbox). */
function fit(w: number, h: number, aspect: number): { width: number; height: number } {
  if (w / Math.max(1, h) > aspect) return { width: Math.round(h * aspect), height: h };
  return { width: w, height: Math.round(w / aspect) };
}

function Hud({ scene }: { scene: Scene }) {
  const frame = useStore((s) => s.frame);
  const activeShotId = useStore((s) => s.activeShotId);
  const shot = activeShot(scene, activeShotId);
  if (!shot) return null;
  const samples = samplesFor(shot, scene.render.fps);
  const s = samples[Math.min(frame, samples.length - 1)];
  if (!s) return null;
  return (
    <div className="hud">
      {shot.name || shot.id} · {Math.round(s.focal_length_mm)} mm
    </div>
  );
}

export function Viewport() {
  const scene = useStore((s) => s.scene);
  const viewMode = useStore((s) => s.viewMode);
  const thirds = useStore((s) => s.toggles.thirds);
  const depth = useStore((s) => s.toggles.depth);
  const apiStatus = useStore((s) => s.apiStatus);
  const busy = useStore((s) => s.busy);
  const wrap = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ width: 800, height: 450 });

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      if (!entry) return;
      setBox({ width: Math.floor(entry.contentRect.width), height: Math.floor(entry.contentRect.height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const aspect = scene ? scene.render.resolution[0] / scene.render.resolution[1] : 16 / 9;
  const rect = viewMode === "shot" ? fit(box.width, box.height, aspect) : box;

  return (
    <div className="viewport-wrap" ref={wrap}>
      {!scene && (
        <div className="viewport-empty">
          {apiStatus === "unknown" ? (
            <p>Connecting…</p>
          ) : (
            <>
              <h2>No scene yet</h2>
              <p>Describe a shot in the prompt box on the right (or pick an example) and press Generate.</p>
            </>
          )}
        </div>
      )}
      {scene && (
        <div
          className={`canvas-frame ${viewMode}`}
          style={{
            width: rect.width,
            height: rect.height,
            // sky shown immediately while WebGL compiles its first frame
            background: `linear-gradient(${scene.environment.sky.top}, ${scene.environment.sky.bottom})`,
          }}
        >
          <Canvas
            shadows
            dpr={[1, 2]}
            camera={{ fov: 50, near: 0.05, far: VIEW_FAR, position: [12, 8, 16] }}
            gl={{ antialias: true, toneMapping: THREE.NoToneMapping, outputColorSpace: THREE.SRGBColorSpace }}
            flat
            onPointerMissed={() => {
              if (performance.now() - lastGizmoDrag.endedAt > 250) select(null);
            }}
          >
            <SceneContent scene={scene} />
          </Canvas>
          {thirds && (
            <div className="thirds" aria-hidden>
              <i style={{ left: "33.333%" }} className="v" />
              <i style={{ left: "66.666%" }} className="v" />
              <i style={{ top: "33.333%" }} className="h" />
              <i style={{ top: "66.666%" }} className="h" />
            </div>
          )}
          {viewMode === "shot" && <Hud scene={scene} />}
          {depth && <div className="badge depth-badge">Depth preview (linear, near → far)</div>}
        </div>
      )}
      {busy && (busy.kind === "generate" || busy.kind === "chat") && (
        <div className="viewport-busy">
          <span className="spinner" /> {busy.label}
        </div>
      )}
    </div>
  );
}
