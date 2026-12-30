/** Prompt + chat panel (UI-01b): generate a scene (with example gallery, FR-SCN-07) or edit it by chat (FR-EDT-03). */
import { useEffect, useRef, useState } from "react";
import type { PatchOp } from "../scene/types";
import { type ChatEntry, chatEdit, generateScene, useStore } from "../state/store";
import { PRESETS } from "./Properties";

export const EXAMPLE_PROMPTS: { title: string; prompt: string }[] = [
  { title: "Neon alley", prompt: "a rainy neon alley at night with a dark sedan and two streetlamps, slow dolly in on the car" },
  { title: "Desert chase", prompt: "a red pickup truck on a desert road at golden hour with rocks and cacti, truck shot alongside the truck" },
  { title: "Cozy cafe", prompt: "a small cozy cafe interior with four tables, chairs, a counter and hanging lamps, orbit around the center table" },
  { title: "Forest clearing", prompt: "a misty forest clearing at dawn with tall pine trees, a fallen log and a deer, slow crane up" },
  { title: "Rooftop", prompt: "a city rooftop at dusk with an air-conditioning unit, a water tower and a person standing at the edge, pan across the skyline" },
  { title: "Living room", prompt: "a modern living room with a sofa, coffee table, floor lamp and a TV on a low cabinet, static wide shot" },
  { title: "Harbor", prompt: "a small harbor with two fishing boats, wooden crates and a lighthouse, overcast day, dolly out from the boats" },
  { title: "Warehouse", prompt: "an empty warehouse with steel columns, stacked barrels and a forklift, light through high windows, flythrough" },
  { title: "Park bench", prompt: "a park at noon with a bench, a tree, a lamp post and a bicycle leaning on the bench, tilt up from the bicycle" },
  { title: "Spaceship hall", prompt: "a sci-fi corridor with glowing wall panels, a robot and crates, cool blue lighting, dolly in on the robot" },
  { title: "Snowy cabin", prompt: "a wooden cabin in the snow at night with a lantern by the door, a sled and pine trees, slow orbit" },
  { title: "Stairwell", prompt: "a concrete stairwell with stairs going up, a railing and a single hanging bulb, crane up the stairs" },
];

function OpsList({ ops }: { ops: PatchOp[] }) {
  return (
    <ul className="ops">
      {ops.map((op, i) => (
        <li key={i}>
          <code>{op.op}</code>{" "}
          {op.op === "update" && (
            <>
              {op.target} <b>{op.id}</b>: {Object.keys(op.set).join(", ")}
            </>
          )}
          {op.op === "add" && (
            <>
              {op.target} <b>{String(op.value.id ?? "")}</b>
            </>
          )}
          {op.op === "remove" && (
            <>
              {op.target} <b>{op.id}</b>
            </>
          )}
          {op.op === "set_environment" && <>{Object.keys(op.set).join(", ")}</>}
          {op.op === "set_style" && <>{Object.keys(op.set).join(", ")}</>}
          {op.op === "apply_preset" && (
            <>
              <b>{op.shot_id}</b> → {op.preset}
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

function ChatLog({ entries }: { entries: ChatEntry[] }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // NB: block body — Element.scrollIntoView() returns a Promise in recent Chromium, and an effect
    // that returns a non-function crashes React's commit phase in production ("m is not a function").
    end.current?.scrollIntoView({ block: "end" });
  }, [entries.length]);
  return (
    <div className="chat-log">
      {entries.map((e) => (
        <div key={e.id} className={`chat-msg ${e.role}`}>
          <div>{e.text}</div>
          {e.ops && e.ops.length > 0 && (
            <details className="ops-wrap">
              <summary>{e.ops.length} change{e.ops.length === 1 ? "" : "s"}</summary>
              <OpsList ops={e.ops} />
            </details>
          )}
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}

const EDIT_IDEAS = ["make it night with light rain", "move the camera closer", "make the camera move slower", "add fog"];

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, []);
  return <span>{Math.max(0, (now - since) / 1000).toFixed(0)} s</span>;
}

export function ChatPanel() {
  const scene = useStore((s) => s.scene);
  const busy = useStore((s) => s.busy);
  const chat = useStore((s) => s.chat);
  const online = useStore((s) => s.apiStatus === "online");
  const demo = useStore((s) => s.demo);
  const canEdit = !!scene && online && !demo;
  const [mode, setMode] = useState<"new" | "edit">(canEdit ? "edit" : "new");
  const [text, setText] = useState("");
  const [style, setStyle] = useState("");
  const [preset, setPreset] = useState("");
  const llmBusy = busy?.kind === "generate" || busy?.kind === "chat";
  const effective = canEdit ? mode : "new";

  // A newly opened scene (or the API coming back) makes "edit" the natural mode again.
  const sceneKey = scene?.scene_id ?? "";
  useEffect(() => {
    if (canEdit) setMode("edit");
  }, [sceneKey, canEdit]);

  const submit = () => {
    const value = text.trim();
    if (!value || llmBusy || !online) return;
    if (effective === "new") {
      void generateScene(value, style, preset).then((ok) => {
        if (ok) {
          setText("");
          setMode("edit");
        }
      });
    } else {
      setText("");
      void chatEdit(value);
    }
  };

  const placeholder =
    effective === "new"
      ? "Describe a shot: the place, what is in it, the mood and how the camera moves…"
      : "Tell the director what to change, e.g. “move the boat closer and make it dusk”";

  return (
    <div className="director">
      {chat.length === 0 ? (
        <div className="director-empty">
          <h2>{effective === "new" ? "What do you want to film?" : "Direct your scene"}</h2>
          {effective === "new" ? (
            <div className="examples">
              {EXAMPLE_PROMPTS.slice(0, 6).map((ex) => (
                <button key={ex.title} className="example" title={ex.prompt} onClick={() => setText(ex.prompt)}>
                  <b>{ex.title}</b>
                  <span>{ex.prompt}</span>
                </button>
              ))}
            </div>
          ) : (
            <div className="chips">
              {EDIT_IDEAS.map((idea) => (
                <button key={idea} className="chip" onClick={() => setText(idea)}>
                  {idea}
                </button>
              ))}
            </div>
          )}
        </div>
      ) : (
        <ChatLog entries={chat} />
      )}

      <div className={`composer${llmBusy ? " busy" : ""}`}>
        {canEdit && (
          <div className="mode-switch" role="radiogroup" aria-label="What the prompt does">
            <button role="radio" aria-checked={mode === "edit"} className={mode === "edit" ? "active" : ""} onClick={() => setMode("edit")}>
              Edit this scene
            </button>
            <button role="radio" aria-checked={mode === "new"} className={mode === "new" ? "active" : ""} onClick={() => setMode("new")}>
              New scene
            </button>
          </div>
        )}
        <textarea
          value={text}
          maxLength={2000}
          rows={effective === "new" ? 4 : 2}
          placeholder={online ? placeholder : "Start the backend (make dev) to generate and edit scenes."}
          aria-label={effective === "new" ? "Scene prompt" : "Edit instruction"}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey || (effective === "edit" && !e.shiftKey))) {
              e.preventDefault();
              submit();
            }
          }}
        />
        {effective === "new" && (
          <div className="row gap composer-opts">
            <input className="grow" placeholder="Look (optional): cinematic photoreal, anime…" value={style} onChange={(e) => setStyle(e.target.value)} />
            <select value={preset} onChange={(e) => setPreset(e.target.value)} title="Camera move (optional)">
              <option value="">Camera: auto</option>
              {PRESETS.filter((p) => p !== "custom").map((p) => (
                <option key={p} value={p}>
                  {p.replace("_", " ")}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="row gap composer-foot">
          <span className="grow" />
          <button className="btn primary" disabled={!text.trim() || llmBusy || !online} onClick={submit}>
            {llmBusy ? (
              <>
                <span className="spinner" /> {busy?.kind === "generate" ? "Building scene" : "Applying"}… <Elapsed since={busy.startedAt} />
              </>
            ) : effective === "new" ? (
              "✦ Generate scene"
            ) : (
              "Send"
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
