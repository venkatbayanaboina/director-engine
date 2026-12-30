/** Small controlled inputs that commit on Enter/blur (one patch per edit, not per keystroke). */
import { type ReactNode, useEffect, useState } from "react";

function fmt(v: number): string {
  if (!Number.isFinite(v)) return "";
  return String(Math.round(v * 10000) / 10000);
}

export function NumberField({
  value,
  onCommit,
  min,
  max,
  step = 0.1,
  disabled,
  title,
  label,
}: {
  value: number;
  onCommit: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  title?: string;
  label?: string;
}) {
  const [text, setText] = useState(fmt(value));
  useEffect(() => {
    setText(fmt(value));
  }, [value]);
  const commitText = () => {
    const v = Number(text);
    if (text.trim() === "" || !Number.isFinite(v)) {
      setText(fmt(value));
      return;
    }
    let c = v;
    if (min !== undefined) c = Math.max(min, c);
    if (max !== undefined) c = Math.min(max, c);
    setText(fmt(c));
    if (Math.abs(c - value) > 1e-9) onCommit(c);
  };
  return (
    <label className="num" title={title}>
      {label && <span className="num-label">{label}</span>}
      <input
        type="number"
        value={text}
        step={step}
        min={min}
        max={max}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={commitText}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") {
            setText(fmt(value));
            (e.target as HTMLInputElement).blur();
          }
        }}
      />
    </label>
  );
}

export function Vec3Field({
  value,
  onCommit,
  min,
  max,
  step,
  disabled,
  labels = ["X", "Y", "Z"],
}: {
  value: readonly [number, number, number];
  onCommit: (v: [number, number, number]) => void;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  labels?: [string, string, string];
}) {
  return (
    <div className="vec3">
      {[0, 1, 2].map((i) => (
        <NumberField
          key={i}
          label={labels[i]}
          value={value[i] ?? 0}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          onCommit={(v) => {
            const next = [...value] as [number, number, number];
            next[i] = v;
            onCommit(next);
          }}
        />
      ))}
    </div>
  );
}

export function TextField({
  value,
  onCommit,
  disabled,
  placeholder,
  maxLength,
}: {
  value: string;
  onCommit: (v: string) => void;
  disabled?: boolean;
  placeholder?: string;
  maxLength?: number;
}) {
  const [text, setText] = useState(value);
  useEffect(() => {
    setText(value);
  }, [value]);
  return (
    <input
      type="text"
      value={text}
      disabled={disabled}
      placeholder={placeholder}
      maxLength={maxLength}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => text !== value && onCommit(text)}
      onKeyDown={(e) => {
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
        if (e.key === "Escape") {
          setText(value);
          (e.target as HTMLInputElement).blur();
        }
      }}
    />
  );
}

/** Native color picker; commits when the picker closes (change event), not on every drag tick. */
export function ColorField({ value, onCommit, disabled }: { value: string; onCommit: (v: string) => void; disabled?: boolean }) {
  const [c, setC] = useState(value);
  useEffect(() => {
    setC(value);
  }, [value]);
  return (
    <span className="color-field">
      <input
        type="color"
        value={c}
        title={c}
        aria-label={`Color ${c}`}
        disabled={disabled}
        onChange={(e) => setC(e.target.value)}
        onBlur={() => c.toLowerCase() !== value.toLowerCase() && onCommit(c)}
      />
    </span>
  );
}

export function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="prop-row">
      <span className="prop-label">{label}</span>
      <div className="prop-value">{children}</div>
    </div>
  );
}
