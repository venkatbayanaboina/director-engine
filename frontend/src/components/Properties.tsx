/** Properties panel (FR-EDT-08): numeric edits for the selected object / light / shot / keyframe. */
import { CATEGORIES, defaultColor } from "../scene/categories";
import { r4, r4v } from "../scene/patch";
import type { CameraKeyframe, Light, PatchOp, Preset, Scene, SceneObject, Shot, Vec3 } from "../scene/types";
import { commit, useStore } from "../state/store";
import { AssetSection, ReferencesSection } from "./AssetPanel";
import { ErrorBoundary } from "./ErrorBoundary";
import { ColorField, NumberField, Row, TextField, Vec3Field } from "./fields";

export const PRESETS: Preset[] = ["static", "orbit", "dolly_in", "dolly_out", "pan", "tilt", "truck", "crane", "flythrough", "custom"];

function updateObject(obj: SceneObject, set: Record<string, unknown>, label: string): void {
  void commit([{ op: "update", target: "object", id: obj.id, set }], label);
}

function ObjectProps({ scene, obj }: { scene: Scene; obj: SceneObject }) {
  const locked = obj.locked;
  const others = scene.objects.filter((o) => o.id !== obj.id);
  return (
    <>
      <h3 className="panel-title">
        Object <code>{obj.id}</code>
      </h3>
      {locked && <p className="hint">Locked — unlock it to edit (FR-VAL-08).</p>}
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
      <Row label="Asset">
        <span className="muted">{obj.asset.kind === "primitive" ? `primitive · ${obj.asset.shape}` : `${obj.asset.kind} · ${obj.asset.asset_id}`}</span>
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
          max={200}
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
                {o.name} ({o.id})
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
      <h3 className="panel-title">
        Light <code>{light.id}</code>
      </h3>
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
              {o.name} ({o.id})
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
      <h3 className="panel-title">
        Shot <code>{shot.id}</code>
      </h3>
      <Row label="Name">
        <TextField value={shot.name} maxLength={120} onCommit={(v) => up({ name: v }, `Rename shot`)} />
      </Row>
      <Row label="Duration s">
        <NumberField
          value={shot.duration_s}
          min={2}
          max={10}
          step={0.5}
          title="2–10 s (FR-CAM-06)"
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
              {o.name} ({o.id})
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
  const setEnv = (set: Record<string, unknown>, label: string) => void commit([{ op: "set_environment", set }], label);
  return (
    <>
      <h3 className="panel-title">Environment</h3>
      <p className="hint">Select an object, light or shot to edit it. Click empty space to come back here.</p>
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
      <Row label="Floor Y">
        <NumberField value={env.floor_y} step={0.1} onCommit={(v) => setEnv({ floor_y: r4(v) }, `Floor height`)} />
      </Row>
      <p className="muted small">
        {scene.objects.length} objects · {scene.lights.length} lights · {scene.shots.length} shot(s) · style: {scene.style.look}
        {scene.style.mood ? `, ${scene.style.mood}` : ""}
      </p>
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
