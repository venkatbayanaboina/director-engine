/** Properties panel (FR-EDT-08): numeric edits for the selected object / light / shot / keyframe. */
import { CATEGORIES, defaultColor } from "../scene/categories";
import { r4, r4v } from "../scene/patch";
import { sampleTrack, trackOf } from "../scene/motion";
import type { CameraKeyframe, Light, ObjectKeyframe, ObjectTrack, PatchOp, Preset, Scatter, Scene, SceneObject, Shot, Vec3 } from "../scene/types";
import { useActiveShot } from "../state/derived";
import { commit, useStore } from "../state/store";
import { AssetSection, ReferencesSection } from "./AssetPanel";
import { ErrorBoundary } from "./ErrorBoundary";
import { ColorField, NumberField, Row, TextField, Vec3Field } from "./fields";

export const PRESETS: Preset[] = ["static", "orbit", "dolly_in", "dolly_out", "pan", "tilt", "truck", "crane", "flythrough", "custom"];

function updateObject(obj: SceneObject, set: Record<string, unknown>, label: string): void {
  void commit([{ op: "update", target: "object", id: obj.id, set }], label);
}

/** An object's name, with its id only when another object has the same name. */
function objectLabel(scene: Scene, o: SceneObject): string {
  return scene.objects.some((x) => x.id !== o.id && x.name === o.name) ? `${o.name} (${o.id})` : o.name;
}

function ObjectProps({ scene, obj }: { scene: Scene; obj: SceneObject }) {
  const locked = obj.locked;
  const others = scene.objects.filter((o) => o.id !== obj.id);
  return (
    <>
      <h3 className="panel-title">{obj.name}</h3>
      {locked && <p className="hint">Locked — unlock it to edit.</p>}
      <Row label="Name">
        <TextField value={obj.name} maxLength={120} disabled={locked} onCommit={(v) => v.trim() && updateObject(obj, { name: v.trim() }, `Rename ${obj.id}`)} />
      </Row>
      <Row label="Category">
        <select value={obj.category} disabled={locked} onChange={(e) => updateObject(obj, { category: e.target.value }, `Category of ${obj.name}`)}>
          {(CATEGORIES.includes(obj.category) ? CATEGORIES : [obj.category, ...CATEGORIES]).map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      </Row>
      <ErrorBoundary title="Asset tools" resetKey={obj.id}>
        <AssetSection obj={obj} />
      </ErrorBoundary>
      <Row label="Position">
        <Vec3Field value={obj.position} step={0.1} disabled={locked} onCommit={(v) => updateObject(obj, { position: r4v(v) }, `Move ${obj.name}`)} />
      </Row>
      <Row label="Rotation °">
        <Vec3Field value={obj.rotation_deg} step={5} disabled={locked} onCommit={(v) => updateObject(obj, { rotation_deg: r4v(v) }, `Rotate ${obj.name}`)} />
      </Row>
      <Row label="Size (m)">
        <Vec3Field
          value={obj.dimensions}
          labels={["W", "H", "D"]}
          min={0.01}
          max={obj.layer === "backdrop" ? 1e10 : 2000}
          step={0.1}
          disabled={locked}
          onCommit={(v) => updateObject(obj, { dimensions: r4v(v) }, `Resize ${obj.name}`)}
        />
      </Row>
      {(obj.scale[0] !== 1 || obj.scale[1] !== 1 || obj.scale[2] !== 1) && (
        <Row label="Scale">
          <Vec3Field value={obj.scale} min={0.001} max={100} step={0.1} disabled={locked} onCommit={(v) => updateObject(obj, { scale: r4v(v) }, `Scale ${obj.name}`)} />
        </Row>
      )}
      <Row label="Color">
        <ColorField value={obj.color ?? defaultColor(obj.category)} disabled={locked} onCommit={(c) => updateObject(obj, { color: c }, `Color of ${obj.name}`)} />
      </Row>
      <Row label="Material">
        <TextField
          value={obj.material_hint}
          maxLength={200}
          placeholder="e.g. wet asphalt, chrome"
          disabled={locked}
          onCommit={(v) => updateObject(obj, { material_hint: v }, `Material of ${obj.name}`)}
        />
      </Row>
      <Row label="Support">
        <select
          value={obj.support}
          disabled={locked}
          onChange={(e) => {
            const support = e.target.value;
            if (support === "on_object" && !obj.supported_by) {
              const first = others[0];
              if (!first) return;
              updateObject(obj, { support, supported_by: first.id }, `Support of ${obj.name}`);
            } else updateObject(obj, { support, ...(support !== "on_object" ? { supported_by: null } : {}) }, `Support of ${obj.name}`);
          }}
        >
          <option value="grounded">grounded</option>
          <option value="on_object">on object</option>
          <option value="hanging">hanging</option>
          <option value="flying">flying</option>
        </select>
      </Row>
      {obj.support === "on_object" && (
        <Row label="Rests on">
          <select value={obj.supported_by ?? ""} disabled={locked} onChange={(e) => updateObject(obj, { supported_by: e.target.value }, `Support of ${obj.name}`)}>
            {others.map((o) => (
              <option key={o.id} value={o.id}>
                {objectLabel(scene, o)}
              </option>
            ))}
          </select>
        </Row>
      )}
      <Row label="Flags">
        <label className="check">
          <input type="checkbox" checked={obj.locked} onChange={(e) => updateObject(obj, { locked: e.target.checked }, `${e.target.checked ? "Lock" : "Unlock"} ${obj.name}`)} /> locked
        </label>
        <label className="check">
          <input type="checkbox" checked={obj.solid} disabled={locked} onChange={(e) => updateObject(obj, { solid: e.target.checked }, `Solid ${obj.name}`)} /> solid
        </label>
        <label className="check">
          <input type="checkbox" checked={obj.visible} disabled={locked} onChange={(e) => updateObject(obj, { visible: e.target.checked }, `Visibility ${obj.name}`)} /> visible
        </label>
      </Row>
      <Row label="Glow">
        <label className="check">
          <input type="checkbox" checked={obj.emissive} onChange={(e) => updateObject(obj, { emissive: e.target.checked }, `Glow ${obj.name}`)} /> glows
        </label>
        {obj.emissive && (
          <NumberField value={obj.emission_strength} min={0} max={100} step={0.5} onCommit={(v) => updateObject(obj, { emission_strength: r4(v) }, `Glow strength ${obj.name}`)} />
        )}
      </Row>
      <Row label="Layer">
        <select value={obj.layer} disabled={locked} onChange={(e) => updateObject(obj, { layer: e.target.value }, `Layer of ${obj.name}`)} title="Backdrop: far scenery (planets, skylines) drawn behind the scene at its size in frame">
          <option value="scene">scene</option>
          <option value="backdrop">backdrop (far away)</option>
        </select>
      </Row>
      <ScatterProps obj={obj} locked={locked} />
      <MotionProps scene={scene} obj={obj} />
      {obj.category.startsWith("character.") && (
        <>
          <h4 className="sub-title">Identity references ({obj.references?.image_ids?.length ?? 0})</h4>
          <ErrorBoundary title="References" resetKey={obj.id}>
            <ReferencesSection obj={obj} />
          </ErrorBoundary>
        </>
      )}
    </>
  );
}

function commitTracks(shot: Shot, tracks: ObjectTrack[], label: string): void {
  void commit([{ op: "update", target: "shot", id: shot.id, set: { object_motion: tracks } }], label);
}

/** Motion of this object during the active shot (Shot.object_motion): keys in shot time. */
function MotionProps({ scene, obj }: { scene: Scene; obj: SceneObject }) {
  const shot = useActiveShot();
  const frame = useStore((s) => s.frame);
  if (!shot) return null;
  const fps = scene.render.fps;
  const track = trackOf(shot, obj.id);
  const others = shot.object_motion.filter((tr) => tr.object_id !== obj.id);
  const save = (keys: ObjectKeyframe[], label: string) => {
    const sorted = [...keys].sort((a, b) => a.t - b.t);
    commitTracks(shot, [...others, { object_id: obj.id, keyframes: sorted }], label);
  };
  const toggle = (on: boolean) => {
    if (!on) return commitTracks(shot, others, `${obj.name} stops moving`);
    const p = obj.position;
    save(
      [
        { t: 0, position: [...p] as Vec3, rotation_deg: null, scale: null, interp: "linear" },
        { t: shot.duration_s, position: r4v([p[0] + 2, p[1], p[2]]) as Vec3, rotation_deg: null, scale: null, interp: "linear" },
      ],
      `${obj.name} moves`,
    );
  };
  const t = Math.min(frame / fps, shot.duration_s);
  const keys = track?.keyframes ?? [];
  const nearKey = keys.findIndex((k) => Math.abs(k.t - t) < 0.5 / fps);
  const addAtPlayhead = () => {
    if (!track || nearKey >= 0 || keys.length >= 64) return;
    const [pos, rot] = sampleTrack(obj, track, t);
    save([...keys, { t: r4(t), position: r4v([...pos]) as Vec3, rotation_deg: r4v([...rot]) as Vec3, scale: null, interp: "linear" }], `Motion key for ${obj.name}`);
  };
  const setKey = (i: number, patch: Partial<ObjectKeyframe>, label: string) => save(keys.map((k, j) => (j === i ? { ...k, ...patch } : k)), label);
  return (
    <>
      <h4 className="sub-title">Motion in {shot.name || shot.id}</h4>
      <Row label="Moves">
        <label className="check" title="The object travels or turns during this shot; other shots use its position above">
          <input type="checkbox" checked={!!track} onChange={(e) => toggle(e.target.checked)} /> during this shot
        </label>
        {track && (
          <button className="btn small" disabled={nearKey >= 0 || keys.length >= 64} onClick={addAtPlayhead} title="Add a key at the playhead with the pose shown there">
            + Key at {t.toFixed(2)} s
          </button>
        )}
      </Row>
      {track && <p className="hint">Edit the keys here (the move gizmo is off while it moves). Children and attached lights move with it.</p>}
      {keys.map((k, i) => (
        <div key={i} className="motion-key">
          <Row label={`Key ${i + 1}`}>
            <div className="motion-key-head">
              <NumberField label="t" title="Time in the shot (s)" value={k.t} min={0} max={shot.duration_s} step={0.1} onCommit={(v) => setKey(i, { t: r4(Math.min(shot.duration_s, Math.max(0, v))) }, `Retime ${obj.name} key`)} />
              <select value={k.interp} onChange={(e) => setKey(i, { interp: e.target.value as ObjectKeyframe["interp"] }, `${obj.name} key easing`)} title="How it moves toward the next key">
                <option value="linear">steady</option>
                <option value="ease_in_out">smooth</option>
              </select>
              <button className="btn small" disabled={keys.length <= 1} title="Delete this key" aria-label={`Delete key ${i + 1}`} onClick={() => save(keys.filter((_k, j) => j !== i), `Delete ${obj.name} key`)}>
                ✕
              </button>
            </div>
          </Row>
          <Row label="Position">
            <Vec3Field value={k.position} step={0.1} onCommit={(v) => setKey(i, { position: r4v(v) }, `Move ${obj.name} key`)} />
          </Row>
          <Row label="Rotation °">
            <Vec3Field value={k.rotation_deg ?? obj.rotation_deg} step={5} onCommit={(v) => setKey(i, { rotation_deg: r4v(v) }, `Turn ${obj.name} key`)} />
          </Row>
        </div>
      ))}
    </>
  );
}

const DEFAULT_SCATTER: Scatter = {
  count: 50,
  region: "box",
  region_size: [20, 0, 20],
  inner_ratio: 0,
  seed: 1,
  scale_jitter: 0.3,
  rotation_jitter_deg: 30,
};

/** A scatter group: many copies of this object (asteroids, a crowd, a forest) as one entry. */
function ScatterProps({ obj, locked }: { obj: SceneObject; locked: boolean }) {
  const sc = obj.scatter;
  const up = (patch: Partial<Scatter>, label: string) => sc && updateObject(obj, { scatter: { ...sc, ...patch } }, label);
  return (
    <>
      <Row label="Group">
        <label className="check">
          <input
            type="checkbox"
            checked={sc !== null}
            disabled={locked}
            onChange={(e) => updateObject(obj, { scatter: e.target.checked ? DEFAULT_SCATTER : null }, `${e.target.checked ? "Group" : "Ungroup"} ${obj.name}`)}
          />{" "}
          many copies
        </label>
        {sc && <NumberField value={sc.count} min={1} max={5000} step={1} disabled={locked} onCommit={(v) => up({ count: Math.round(v) }, `Group size ${obj.name}`)} />}
      </Row>
      {sc && (
        <>
          <Row label="Spread">
            <select value={sc.region} disabled={locked} onChange={(e) => up({ region: e.target.value as Scatter["region"] }, `Group shape ${obj.name}`)}>
              <option value="box">box</option>
              <option value="ring">ring</option>
              <option value="shell">shell</option>
            </select>
          </Row>
          <Row label="Area (m)">
            <Vec3Field value={sc.region_size} labels={["W", "H", "D"]} min={0} step={1} disabled={locked} onCommit={(v) => up({ region_size: r4v(v) }, `Group area ${obj.name}`)} />
          </Row>
          {sc.region !== "box" && (
            <Row label="Hole">
              <NumberField value={sc.inner_ratio} min={0} max={0.95} step={0.05} disabled={locked} onCommit={(v) => up({ inner_ratio: r4(v) }, `Group hole ${obj.name}`)} />
            </Row>
          )}
          <Row label="Variation">
            <NumberField label="size" value={sc.scale_jitter} min={0} max={0.9} step={0.05} disabled={locked} onCommit={(v) => up({ scale_jitter: r4(v) }, `Group variation ${obj.name}`)} />
            <NumberField label="turn °" value={sc.rotation_jitter_deg} min={0} max={180} step={5} disabled={locked} onCommit={(v) => up({ rotation_jitter_deg: r4(v) }, `Group variation ${obj.name}`)} />
          </Row>
          <Row label="Seed">
            <NumberField value={sc.seed} min={0} max={2147483647} step={1} disabled={locked} onCommit={(v) => up({ seed: Math.round(v) }, `Group seed ${obj.name}`)} />
          </Row>
        </>
      )}
    </>
  );
}

function LightProps({ scene, light }: { scene: Scene; light: Light }) {
  const up = (set: Record<string, unknown>, label: string) => void commit([{ op: "update", target: "light", id: light.id, set }], label);
  const changeType = (type: Light["type"]) => {
    const set: Record<string, unknown> = { type };
    if ((type === "point" || type === "spot" || type === "area") && !light.position) set.position = [0, 3, 0];
    if ((type === "sun" || type === "spot") && !light.direction) set.direction = [0.3, -1, 0.2];
    if (type === "spot" && !light.spot_angle_deg) set.spot_angle_deg = 45;
    if (type === "area" && !light.size) set.size = [1, 1];
    if (type === "sun") set.position = null;
    up(set, `Light type ${light.id}`);
  };
  return (
    <>
      <h3 className="panel-title">{light.id.replace(/_/g, " ")}</h3>
      <Row label="Type">
        <select value={light.type} onChange={(e) => changeType(e.target.value as Light["type"])}>
          <option value="sun">sun</option>
          <option value="point">point</option>
          <option value="spot">spot</option>
          <option value="area">area</option>
        </select>
      </Row>
      <Row label="Color">
        <ColorField value={light.color} onCommit={(c) => up({ color: c }, `Light color ${light.id}`)} />
      </Row>
      <Row label="Intensity">
        <NumberField value={light.intensity} min={0} max={10000} step={0.1} onCommit={(v) => up({ intensity: r4(v) }, `Light intensity ${light.id}`)} />
      </Row>
      {light.position && (
        <Row label="Position">
          <Vec3Field value={light.position} step={0.1} onCommit={(v) => up({ position: r4v(v) }, `Move light ${light.id}`)} />
        </Row>
      )}
      {light.direction && (
        <Row label="Direction">
          <Vec3Field value={light.direction} step={0.1} onCommit={(v) => up({ direction: r4v(v) }, `Aim light ${light.id}`)} />
        </Row>
      )}
      {light.type === "spot" && (
        <Row label="Cone °">
          <NumberField value={light.spot_angle_deg ?? 45} min={1} max={179} step={1} onCommit={(v) => up({ spot_angle_deg: v }, `Spot angle ${light.id}`)} />
        </Row>
      )}
      {light.type === "area" && light.size && (
        <Row label="Size">
          <div className="vec3">
            <NumberField label="W" value={light.size[0]} min={0.01} step={0.1} onCommit={(v) => up({ size: [r4(v), light.size?.[1] ?? 1] }, `Area size ${light.id}`)} />
            <NumberField label="H" value={light.size[1]} min={0.01} step={0.1} onCommit={(v) => up({ size: [light.size?.[0] ?? 1, r4(v)] }, `Area size ${light.id}`)} />
          </div>
        </Row>
      )}
      <Row label="Shadows">
        <label className="check">
          <input type="checkbox" checked={light.cast_shadows} onChange={(e) => up({ cast_shadows: e.target.checked }, `Shadows ${light.id}`)} /> cast shadows
        </label>
      </Row>
      <Row label="Attached to">
        <select value={light.attached_to ?? ""} onChange={(e) => up({ attached_to: e.target.value || null }, `Attach light ${light.id}`)}>
          <option value="">—</option>
          {scene.objects.map((o) => (
            <option key={o.id} value={o.id}>
              {objectLabel(scene, o)}
            </option>
          ))}
        </select>
      </Row>
    </>
  );
}

/** Scale keyframe times so the last keyframe stays at the shot end when the duration changes. */
export function retimeKeyframes(kfs: CameraKeyframe[], oldDur: number, newDur: number): CameraKeyframe[] {
  const k = newDur / oldDur;
  return kfs.map((kf, i) => ({ ...kf, t: i === kfs.length - 1 ? newDur : r4(kf.t * k) }));
}

function ShotProps({ scene, shot }: { scene: Scene; shot: Shot }) {
  const selectedKeyframe = useStore((s) => s.selectedKeyframe);
  const up = (set: Record<string, unknown>, label: string) => void commit([{ op: "update", target: "shot", id: shot.id, set }], label);
  const applyPreset = (preset: Preset, params: Record<string, number> | null = shot.preset_params) => {
    if (preset === "custom") up({ preset }, `Preset custom`);
    else void commit([{ op: "apply_preset", shot_id: shot.id, preset, preset_params: params }], `Preset ${preset}`);
  };
  const kf = selectedKeyframe !== null ? shot.keyframes[selectedKeyframe] : undefined;
  const editKf = (patch: Partial<CameraKeyframe>, label: string) => {
    if (selectedKeyframe === null) return;
    const kfs = shot.keyframes.map((k, i) => (i === selectedKeyframe ? { ...k, ...patch } : k));
    up({ keyframes: kfs, preset: "custom" }, label);
  };
  const focal = shot.keyframes[0]?.focal_length_mm ?? 35;
  return (
    <>
      <h3 className="panel-title">{shot.name || shot.id.replace(/_/g, " ")}</h3>
      <Row label="Name">
        <TextField value={shot.name} maxLength={120} onCommit={(v) => up({ name: v }, `Rename shot`)} />
      </Row>
      <Row label="Duration s">
        <NumberField
          value={shot.duration_s}
          min={2}
          max={60}
          step={0.5}
          title="2–60 s. Shots longer than the video model's clip (5 s for Wan) render as chained clips."
          onCommit={(v) => {
            const d = r4(v);
            const ops: PatchOp[] = [
              { op: "update", target: "shot", id: shot.id, set: { duration_s: d, keyframes: retimeKeyframes(shot.keyframes, shot.duration_s, d) } },
            ];
            if (shot.preset !== "custom") ops.push({ op: "apply_preset", shot_id: shot.id, preset: shot.preset, preset_params: shot.preset_params });
            void commit(ops, `Shot duration ${d}s`);
          }}
        />
      </Row>
      <Row label="Preset">
        <select value={shot.preset} onChange={(e) => applyPreset(e.target.value as Preset)}>
          {PRESETS.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </Row>
      <Row label="Focus target">
        <select
          value={shot.focus_target}
          onChange={(e) => {
            const ops: PatchOp[] = [{ op: "update", target: "shot", id: shot.id, set: { focus_target: e.target.value } }];
            if (shot.preset !== "custom") ops.push({ op: "apply_preset", shot_id: shot.id, preset: shot.preset, preset_params: shot.preset_params });
            void commit(ops, `Focus on ${e.target.value}`);
          }}
        >
          {scene.objects.map((o) => (
            <option key={o.id} value={o.id}>
              {objectLabel(scene, o)}
            </option>
          ))}
        </select>
      </Row>
      <Row label="Focal mm">
        <NumberField
          value={focal}
          min={10}
          max={300}
          step={1}
          title="Sets every keyframe's focal length (36 mm sensor)"
          onCommit={(v) => {
            if (shot.preset !== "custom") applyPreset(shot.preset, { ...(shot.preset_params ?? {}), focal_length_mm: v });
            else up({ keyframes: shot.keyframes.map((k) => ({ ...k, focal_length_mm: r4(v) })) }, `Focal ${v} mm`);
          }}
        />
      </Row>
      <Row label="Interp">
        <select
          value={shot.keyframes[0]?.interp ?? "ease_in_out"}
          onChange={(e) => up({ keyframes: shot.keyframes.map((k) => ({ ...k, interp: e.target.value })), preset: "custom" }, `Interpolation ${e.target.value}`)}
        >
          <option value="ease_in_out">ease in/out</option>
          <option value="linear">linear</option>
        </select>
      </Row>
      <Row label="Shot prompt">
        <TextField value={shot.shot_prompt} maxLength={1000} placeholder="extra text for the video model" onCommit={(v) => up({ shot_prompt: v }, `Shot prompt`)} />
      </Row>
      {kf && selectedKeyframe !== null && (
        <>
          <h4 className="sub-title">
            Keyframe {selectedKeyframe + 1}/{shot.keyframes.length} · t = {kf.t.toFixed(2)} s
          </h4>
          <Row label="Position">
            <Vec3Field value={kf.position} step={0.1} onCommit={(v) => editKf({ position: r4v(v) as Vec3 }, `Keyframe position`)} />
          </Row>
          <Row label="Look at">
            <Vec3Field value={kf.look_at} step={0.1} onCommit={(v) => editKf({ look_at: r4v(v) as Vec3 }, `Keyframe look-at`)} />
          </Row>
          <Row label="Focal mm">
            <NumberField value={kf.focal_length_mm} min={10} max={300} step={1} onCommit={(v) => editKf({ focal_length_mm: r4(v) }, `Keyframe focal`)} />
          </Row>
          <Row label="Roll °">
            <NumberField value={kf.roll_deg} min={-180} max={180} step={1} onCommit={(v) => editKf({ roll_deg: r4(v) }, `Keyframe roll`)} />
          </Row>
          <Row label="To next">
            <select value={kf.interp} onChange={(e) => editKf({ interp: e.target.value as CameraKeyframe["interp"] }, `Keyframe interpolation`)}>
              <option value="ease_in_out">ease in/out</option>
              <option value="linear">linear</option>
            </select>
          </Row>
        </>
      )}
    </>
  );
}

function EnvironmentProps({ scene }: { scene: Scene }) {
  const env = scene.environment;
  const advice = useStore((s) => s.report?.advice ?? []);
  const setEnv = (set: Record<string, unknown>, label: string) => void commit([{ op: "set_environment", set }], label);
  const setStyle = (set: Record<string, unknown>, label: string) => void commit([{ op: "set_style", set }], label);
  return (
    <>
      <h3 className="panel-title">Look</h3>
      <Row label="Look">
        <TextField value={scene.style.look} maxLength={200} onCommit={(v) => setStyle({ look: v }, `Look`)} />
      </Row>
      <Row label="Palette">
        <TextField value={scene.style.palette} maxLength={200} placeholder="e.g. teal and warm orange" onCommit={(v) => setStyle({ palette: v }, `Palette`)} />
      </Row>
      {advice.length > 0 && (
        <ul className="hint-list">
          {advice.map((a) => (
            <li key={a.rule} className="muted">
              {a.message}
            </li>
          ))}
        </ul>
      )}
      <h3 className="panel-title">Environment</h3>
      <Row label="Time of day">
        <select value={env.time_of_day} onChange={(e) => setEnv({ time_of_day: e.target.value }, `Time of day`)}>
          {["dawn", "day", "golden_hour", "dusk", "night"].map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
      </Row>
      <Row label="Weather">
        <select value={env.weather} onChange={(e) => setEnv({ weather: e.target.value }, `Weather`)}>
          {["clear", "overcast", "rain", "snow", "fog"].map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
      </Row>
      <Row label="Sky">
        <ColorField value={env.sky.top} onCommit={(c) => setEnv({ sky: { ...env.sky, top: c } }, `Sky color`)} />
        <ColorField value={env.sky.bottom} onCommit={(c) => setEnv({ sky: { ...env.sky, bottom: c } }, `Sky color`)} />
      </Row>
      <Row label="Ground">
        <ColorField value={env.ground.color} onCommit={(c) => setEnv({ ground: { ...env.ground, color: c } }, `Ground color`)} />
      </Row>
      <Row label="Ground material">
        <TextField value={env.ground.material_hint} maxLength={200} onCommit={(v) => setEnv({ ground: { ...env.ground, material_hint: v } }, `Ground material`)} />
      </Row>
      <Row label="Floor height">
        <NumberField value={env.floor_y} step={0.1} onCommit={(v) => setEnv({ floor_y: r4(v) }, `Floor height`)} />
      </Row>
    </>
  );
}

export function Properties() {
  const scene = useStore((s) => s.scene);
  const selection = useStore((s) => s.selection);
  if (!scene) return <div className="panel-body muted">No scene loaded.</div>;
  let body;
  if (selection?.kind === "object") {
    const obj = scene.objects.find((o) => o.id === selection.id);
    body = obj ? <ObjectProps scene={scene} obj={obj} /> : null;
  } else if (selection?.kind === "light") {
    const light = scene.lights.find((l) => l.id === selection.id);
    body = light ? <LightProps scene={scene} light={light} /> : null;
  } else if (selection?.kind === "shot") {
    const shot = scene.shots.find((s) => s.id === selection.id);
    body = shot ? <ShotProps scene={scene} shot={shot} /> : null;
  }
  return <div className="panel-body props">{body ?? <EnvironmentProps scene={scene} />}</div>;
}
