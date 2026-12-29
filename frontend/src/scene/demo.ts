/** Built-in demo scene (docs/05 §5, "Rainy neon alley") used when the API is offline. */
import type { SceneGraph } from "../schema-types/scene";
import { normalizeScene } from "./normalize";
import type { Scene } from "./types";

const DEMO: SceneGraph = {
  schema_version: "1.0",
  scene_id: "scn_demo",
  title: "Rainy neon alley",
  prompt: "a rainy neon alley with a car and two streetlamps",
  style: { look: "cinematic photoreal", mood: "moody, wet reflections", notes: "" },
  environment: {
    floor_y: 0.0,
    ground: { kind: "plane", size: [40, 40], color: "#2b2b2e", material_hint: "wet asphalt" },
    sky: { kind: "gradient", top: "#05060a", bottom: "#1a1030" },
    time_of_day: "night",
    weather: "rain",
    bounds: [100, 100, 100],
  },
  render: { fps: 24, resolution: [1280, 720] },
  objects: [
    {
      id: "wall_left", name: "brick wall left", category: "structure.wall",
      asset: { kind: "primitive", shape: "box" },
      position: [-4, 3, 0], dimensions: [0.4, 6, 30], color: "#5a3b33", material_hint: "old brick",
    },
    {
      id: "wall_right", name: "brick wall right", category: "structure.wall",
      asset: { kind: "primitive", shape: "box" },
      position: [4, 3, 0], dimensions: [0.4, 6, 30], color: "#5a3b33", material_hint: "old brick",
    },
    {
      id: "car_1", name: "dark sedan", category: "vehicle.car",
      asset: { kind: "primitive", shape: "box" },
      position: [0.8, 0.7, -2], rotation_deg: [0, 10, 0], dimensions: [1.9, 1.4, 4.6],
      color: "#1d2a3a", material_hint: "wet glossy paint",
    },
    {
      id: "lamp_1", name: "streetlamp", category: "prop.streetlamp",
      asset: { kind: "primitive", shape: "cylinder" },
      position: [-3.2, 2.25, 4], dimensions: [0.2, 4.5, 0.2], color: "#333333",
    },
    {
      id: "lamp_2", name: "streetlamp", category: "prop.streetlamp",
      asset: { kind: "primitive", shape: "cylinder" },
      position: [3.2, 2.25, -8], dimensions: [0.2, 4.5, 0.2], color: "#333333",
    },
  ],
  lights: [
    { id: "moon", type: "sun", color: "#8fa3ff", intensity: 0.2, direction: [0.3, -1, 0.2] },
    { id: "lamp_1_bulb", type: "point", color: "#ffb36b", intensity: 3.0, position: [-3.2, 4.4, 4], attached_to: "lamp_1" },
    { id: "neon_sign", type: "area", color: "#ff2fd6", intensity: 4.0, position: [-3.7, 3.2, -4], size: [1.5, 0.5] },
  ],
  shots: [
    {
      id: "shot_1", order: 1, duration_s: 5, preset: "dolly_in", focus_target: "car_1",
      shot_prompt: "rain streaks, neon reflections on puddles",
      keyframes: [
        { t: 0, position: [0, 1.6, 12], look_at: [0.8, 0.9, -2], focal_length_mm: 35 },
        { t: 5, position: [0, 1.4, 4], look_at: [0.8, 0.9, -2], focal_length_mm: 35 },
      ],
    },
  ],
};

export function demoScene(): Scene {
  return normalizeScene(structuredClone(DEMO));
}
