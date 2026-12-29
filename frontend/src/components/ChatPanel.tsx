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
  if (!entries.length) return <p className="muted small">Edits you type here become patches on the current scene — every one can be undone.</p>;
  return (
    <div className="chat-log">
      {entries.map((e) => (
        <div key={e.id} className={`chat-msg ${e.role}`}>
          <div>{e.text}</div>
          {e.ops && e.ops.length > 0 && <OpsList ops={e.ops} />}
          {e.summary && e.summary !== "no fixes needed" && <div className="muted small">Validator: {e.summary}</div>}
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}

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
  const [tab, setTab] = useState<"generate" | "edit">(scene && !demo ? "edit" : "generate");
  const [prompt, setPrompt] = useState("");
  const [style, setStyle] = useState("");
  const [preset, setPreset] = useState("");
  const [instruction, setInstruction] = useState("");
  const [showExamples, setShowExamples] = useState(false);
  const llmBusy = busy?.kind === "generate" || busy?.kind === "chat";

  const submitGenerate = () => {
    if (!prompt.trim() || llmBusy) return;
    void generateScene(prompt, style, preset).then(() => setTab("edit"));
  };
  const submitEdit = () => {
    if (!instruction.trim() || llmBusy) return;
    const text = instruction;
    setInstruction("");
    void chatEdit(text);
  };

  return (
    <div className="panel-body chat">
      <div className="tabs">
        <button className={tab === "generate" ? "active" : ""} onClick={() => setTab("generate")}>
          New scene
        </button>
        <button className={tab === "edit" ? "active" : ""} onClick={() => setTab("edit")} disabled={!scene}>
          Edit by chat
        </button>
      </div>

      {tab === "generate" && (
        <div className="gen">
          <textarea
            value={prompt}
            maxLength={2000}
            rows={4}
            placeholder="Describe the shot: place, objects, mood, camera move…"
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submitGenerate();
            }}
          />
          <div className="row gap small">
            <input className="grow" placeholder="Style (optional), e.g. cinematic photoreal" value={style} onChange={(e) => setStyle(e.target.value)} />
            <select value={preset} onChange={(e) => setPreset(e.target.value)} title="Camera preset (optional)">
              <option value="">camera: auto</option>
              {PRESETS.filter((p) => p !== "custom").map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </div>
          <div className="row gap">
            <button className="btn primary grow" disabled={!prompt.trim() || llmBusy || !online} onClick={submitGenerate}>
              {busy?.kind === "generate" ? (
                <>
                  <span className="spinner" /> Generating… <Elapsed since={busy.startedAt} />
                </>
              ) : (
                "Generate scene"
              )}
            </button>
            <button className="btn" onClick={() => setShowExamples((v) => !v)}>
              Examples
            </button>
          </div>
          {!online && <p className="hint">Generation needs the backend (`make dev`). Meanwhile you can edit the demo scene.</p>}
          <div className="muted small">{prompt.length}/2000 · ⌘/Ctrl+Enter to generate</div>
          {showExamples && (
            <div className="examples">
              {EXAMPLE_PROMPTS.map((ex) => (
                <button
                  key={ex.title}
                  className="example"
                  title={ex.prompt}
                  onClick={() => {
                    setPrompt(ex.prompt);
                    setShowExamples(false);
                  }}
                >
                  <b>{ex.title}</b>
                  <span>{ex.prompt}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === "edit" && (
        <div className="edit">
          <ChatLog entries={chat} />
          <div className="chat-input">
            <textarea
              value={instruction}
              rows={2}
              maxLength={2000}
              disabled={!scene}
              placeholder={online && !demo ? "e.g. move the car left and make the camera push in faster" : "Chat edits need the backend (`make dev`)."}
              onChange={(e) => setInstruction(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitEdit();
                }
              }}
            />
            <button className="btn primary" disabled={!instruction.trim() || llmBusy || !online || demo} onClick={submitEdit}>
              {busy?.kind === "chat" ? (
                <>
                  <span className="spinner" /> <Elapsed since={busy.startedAt} />
                </>
              ) : (
                "Send"
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
