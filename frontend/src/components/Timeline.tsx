/**
 * Shot timeline (UI-01e, FR-CAM-02): play/pause/scrub, keyframe markers (select, drag to retime, delete),
 * set keyframe from view; one row per moving object (Shot.object_motion) with its keys. "Sequence" mode (FR-CAM-05) adds a scrubber over all shots in timeline order;
 * playback then runs back-to-back and the shot camera cuts at shot boundaries.
 */
import { type PointerEvent as RPointerEvent, useRef, useState } from "react";
import { frameCount } from "../camera/camera";
import { focalFromHfovDeg } from "../camera/math";
import { r4, r4v } from "../scene/patch";
import type { CameraKeyframe, ObjectTrack, Preset, Scene, Shot } from "../scene/types";
import { useActiveShot } from "../state/derived";
import { sequenceLayout } from "../scene/shots";
import {
  commit,
  select,
  selectKeyframe,
  setFrame,
  setPlaying,
  setSequenceFrame,
  setSequenceMode,
  togglePlay,
  useStore,
} from "../state/store";
import { PRESETS } from "./Properties";

function commitKeyframes(shot: Shot, keyframes: CameraKeyframe[], label: string): Promise<boolean> {
  return commit([{ op: "update", target: "shot", id: shot.id, set: { keyframes, preset: "custom" } }], label);
}

export function setKeyframeFromView(shot: Shot): void {
  const st = useStore.getState();
  const view = st.orbitView;
  const fps = st.scene?.render.fps ?? 24;
  if (!view) return;
  if (Math.hypot(view.position[0] - view.target[0], view.position[1] - view.target[1], view.position[2] - view.target[2]) < 1e-3) return;
  const t = Math.min(shot.duration_s, st.frame / fps);
  const focal = r4(Math.min(300, Math.max(10, focalFromHfovDeg(view.hfovDeg))));
  const near = shot.keyframes.findIndex((k) => Math.abs(k.t - t) < 0.5 / fps);
  const kf: CameraKeyframe = {
    t: near >= 0 ? (shot.keyframes[near] as CameraKeyframe).t : r4(t),
    position: r4v([...view.position]),
    look_at: r4v([...view.target]),
    focal_length_mm: focal,
    roll_deg: 0,
    interp: near >= 0 ? (shot.keyframes[near] as CameraKeyframe).interp : "ease_in_out",
  };
  let kfs: CameraKeyframe[];
  let index: number;
  if (near >= 0) {
    kfs = shot.keyframes.map((k, i) => (i === near ? kf : k));
    index = near;
  } else {
    kfs = [...shot.keyframes, kf].sort((a, b) => a.t - b.t);
    index = kfs.indexOf(kf);
  }
  void commitKeyframes(shot, kfs, near >= 0 ? "Update keyframe from view" : "Add keyframe from view").then((ok) => ok && selectKeyframe(index));
}

export function deleteKeyframe(shot: Shot, index: number): void {
  if (index <= 0 || index >= shot.keyframes.length - 1) return; // first/last pin the shot start and end
  void commitKeyframes(shot, shot.keyframes.filter((_k, i) => i !== index), "Delete keyframe").then((ok) => ok && selectKeyframe(null));
}

function SequenceBar({ scene }: { scene: Scene }) {
  const seqFrame = useStore((s) => s.seqFrame);
  const activeShotId = useStore((s) => s.activeShotId);
  const layout = sequenceLayout(scene.shots, scene.render.fps);
  const bar = useRef<HTMLDivElement>(null);
  if (layout.totalFrames < 1) return null;
  const last = Math.max(1, layout.totalFrames - 1);
  const g = Math.min(seqFrame, last);
  const fromX = (clientX: number) => {
    const el = bar.current;
    if (!el) return 0;
    const r = el.getBoundingClientRect();
    return Math.round(Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * last);
  };
  const names = new Map(scene.shots.map((s) => [s.id, s.name || s.id]));
  return (
    <div className="seq-wrap">
      <div className="readout small">
        Sequence · {(g / layout.fps).toFixed(2)}/{layout.durationS.toFixed(2)} s · f {g}/{last} · {layout.segments.length} shots
      </div>
      <div
        className="seq-bar"
        ref={bar}
        role="slider"
        aria-label="Sequence scrubber"
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={g}
        onPointerDown={(e) => {
          setPlaying(false);
          setSequenceFrame(fromX(e.clientX));
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (e.buttons === 1) setSequenceFrame(fromX(e.clientX));
        }}
      >
        {layout.segments.map((seg, i) => (
          <div
            key={seg.shotId}
            className={`seq-seg${seg.shotId === activeShotId ? " active" : ""}`}
            style={{ left: `${(seg.start / last) * 100}%`, width: `${(seg.frames / last) * 100}%` }}
            title={`${i + 1}. ${names.get(seg.shotId)} · ${seg.startS.toFixed(2)}–${(seg.startS + seg.durationS).toFixed(2)} s`}
          >
            <span>
              {i + 1}. {names.get(seg.shotId)}
            </span>
          </div>
        ))}
        <span className="tl-head" style={{ left: `${(g / last) * 100}%` }} />
      </div>
    </div>
  );
}

/** One moving object's keys under the camera track (Shot.object_motion): click a key to select it there. */
function ObjectTrackRow({ scene, shot, track, fps }: { scene: Scene; shot: Shot; track: ObjectTrack; fps: number }) {
  const selection = useStore((s) => s.selection);
  const obj = scene.objects.find((o) => o.id === track.object_id);
  const selected = selection?.kind === "object" && selection.id === track.object_id;
  const name = obj?.name ?? track.object_id;
  return (
    <div className={`tl-objtrack${selected ? " selected" : ""}`} title={`${name} moves in this shot`}>
      <span className="tl-objtrack-name">{name}</span>
      {track.keyframes.map((k, i) => (
        <button
          key={i}
          type="button"
          className="tl-objkey"
          style={{ left: `${(k.t / shot.duration_s) * 100}%` }}
          title={`${name} · key ${i + 1} · t=${k.t.toFixed(2)} s`}
          aria-label={`${name} key ${i + 1} at ${k.t.toFixed(2)} seconds`}
          onClick={() => {
            setPlaying(false);
            select({ kind: "object", id: track.object_id });
            setFrame(Math.round(k.t * fps));
          }}
        />
      ))}
    </div>
  );
}

export function Timeline() {
  const shot = useActiveShot();
  const scene = useStore((s) => s.scene);
  const frame = useStore((s) => s.frame);
  const playing = useStore((s) => s.playing);
  const viewMode = useStore((s) => s.viewMode);
  const selectedKeyframe = useStore((s) => s.selectedKeyframe);
  const activeShotId = useStore((s) => s.activeShotId);
  const sequenceMode = useStore((s) => s.sequenceMode);
  const track = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ index: number; t: number } | null>(null);

  if (!scene || !shot) return <div className="timeline empty muted">No shot.</div>;
  const fps = scene.render.fps;
  const n = frameCount(shot.duration_s, fps);
  const f = Math.min(frame, n - 1);
  const t = Math.min(f / fps, shot.duration_s);

  const tFromEvent = (clientX: number): number => {
    const el = track.current;
    if (!el) return 0;
    const r = el.getBoundingClientRect();
    return Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * shot.duration_s;
  };

  const onMarkerDown = (e: RPointerEvent, index: number) => {
    e.stopPropagation();
    selectKeyframe(index);
    const k = shot.keyframes[index];
    if (!k) return;
    setFrame(Math.round(k.t * fps));
    if (index === 0 || index === shot.keyframes.length - 1) return; // first/last are pinned to 0 and duration
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    setDrag({ index, t: k.t });
  };
  const onMarkerMove = (e: RPointerEvent) => {
    if (!drag) return;
    const prev = shot.keyframes[drag.index - 1];
    const next = shot.keyframes[drag.index + 1];
    if (!prev || !next) return;
    const minGap = 1 / fps;
    const tt = Math.min(next.t - minGap, Math.max(prev.t + minGap, tFromEvent(e.clientX)));
    setDrag({ index: drag.index, t: tt });
  };
  const onMarkerUp = () => {
    if (!drag) return;
    const d = drag;
    setDrag(null);
    const old = shot.keyframes[d.index];
    if (!old || Math.abs(old.t - d.t) < 1e-4) return;
    const kfs = shot.keyframes.map((k, i) => (i === d.index ? { ...k, t: r4(d.t) } : k));
    void commitKeyframes(shot, kfs, "Retime keyframe");
  };

  return (
    <div className="timeline">
      <div className="tl-controls">
        <button className="btn icon-btn" onClick={() => togglePlay()} title="Play/pause (Space)">
          {playing ? "❚❚" : "▶"}
        </button>
        <button
          className="btn icon-btn"
          title="Back to start"
          onClick={() => {
            setPlaying(false);
            if (sequenceMode) setSequenceFrame(0);
            else setFrame(0);
          }}
        >
          ⏮
        </button>
        <span className="readout">
          {t.toFixed(1)} / {shot.duration_s.toFixed(1)} s
        </span>
        {scene.shots.length > 1 && (
          <select value={activeShotId ?? ""} onChange={(e) => select({ kind: "shot", id: e.target.value })}>
            {scene.shots.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name || s.id}
              </option>
            ))}
          </select>
        )}
        <button
          className={`btn small${sequenceMode ? " active" : ""}`}
          aria-pressed={sequenceMode}
          disabled={scene.shots.length < 2 && !sequenceMode}
          title={scene.shots.length < 2 ? "Add a second shot to play a sequence" : "Play all shots back-to-back in timeline order (camera cuts at shot boundaries)"}
          onClick={() => setSequenceMode(!sequenceMode)}
        >
          ⧉ Sequence
        </button>
        <span className="grow" />
        <select
          value={shot.preset}
          title="Camera preset — regenerates keyframes around the focus target"
          onChange={(e) => {
            const p = e.target.value as Preset;
            if (p === "custom") void commit([{ op: "update", target: "shot", id: shot.id, set: { preset: p } }], "Preset custom");
            else void commit([{ op: "apply_preset", shot_id: shot.id, preset: p, preset_params: shot.preset_params }], `Preset ${p}`);
          }}
        >
          {PRESETS.map((p) => (
            <option key={p} value={p}>
              {p.replace("_", " ")}
            </option>
          ))}
        </select>
        <button
          className="btn small"
          disabled={viewMode !== "orbit"}
          title={viewMode === "orbit" ? "Add (or update) a keyframe at the current time from the orbit view camera" : "Switch to orbit view to set a keyframe from it"}
          onClick={() => setKeyframeFromView(shot)}
        >
          ◆ Key from view
        </button>
        <button
          className="btn small"
          disabled={selectedKeyframe === null || selectedKeyframe <= 0 || selectedKeyframe >= shot.keyframes.length - 1}
          title="Delete the selected keyframe (first and last cannot be deleted)"
          onClick={() => selectedKeyframe !== null && deleteKeyframe(shot, selectedKeyframe)}
        >
          Delete key
        </button>
      </div>
      {sequenceMode && <SequenceBar scene={scene} />}
      <div className="tl-track-wrap">
        <div
          className="tl-track"
          ref={track}
          onPointerDown={(e) => {
            setPlaying(false);
            setFrame(Math.round(tFromEvent(e.clientX) * fps));
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (e.buttons === 1 && !drag) setFrame(Math.round(tFromEvent(e.clientX) * fps));
          }}
        >
          <div className="tl-progress" style={{ width: `${(t / shot.duration_s) * 100}%` }} />
          {Array.from({ length: Math.floor(shot.duration_s) + 1 }, (_x, s) => (
            <span key={s} className="tl-tick" style={{ left: `${(s / shot.duration_s) * 100}%` }}>
              {s}s
            </span>
          ))}
          {shot.keyframes.map((k, i) => {
            const kt = drag?.index === i ? drag.t : k.t;
            return (
              <span
                key={i}
                className={`tl-key${selectedKeyframe === i ? " selected" : ""}${i === 0 || i === shot.keyframes.length - 1 ? " pinned" : ""}`}
                style={{ left: `${(kt / shot.duration_s) * 100}%` }}
                title={`Keyframe ${i + 1} · t=${kt.toFixed(2)} s · ${k.focal_length_mm} mm${i > 0 && i < shot.keyframes.length - 1 ? " · drag to retime" : ""}`}
                onPointerDown={(e) => onMarkerDown(e, i)}
                onPointerMove={onMarkerMove}
                onPointerUp={onMarkerUp}
              />
            );
          })}
          <span className="tl-head" style={{ left: `${(t / shot.duration_s) * 100}%` }} />
        </div>
        {shot.object_motion.map((tr) => (
          <ObjectTrackRow key={tr.object_id} scene={scene} shot={shot} track={tr} fps={fps} />
        ))}
        <input
          className="tl-slider"
          type="range"
          min={0}
          max={n - 1}
          value={f}
          aria-label="Scrub frame"
          onChange={(e) => {
            setPlaying(false);
            setFrame(Number(e.target.value));
          }}
        />
      </div>
    </div>
  );
}
