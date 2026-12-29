/**
 * Category vocabulary (docs/05 §7) with default blockout colors and typical dimensions,
 * mirrored from backend/app/schemas/categories.py (the server fills real defaults; these are for
 * offline mode and the "add object" menu).
 */
export const CATEGORY_TABLE: Record<string, { color: string; typical: [number, number, number] }> = {
  "structure.wall": { color: "#8a8178", typical: [6.0, 3.0, 0.2] },
  "structure.floor": { color: "#6b6b6b", typical: [10.0, 0.1, 10.0] },
  "structure.ceiling": { color: "#9a9a9a", typical: [10.0, 0.1, 10.0] },
  "structure.room": { color: "#a39e93", typical: [8.0, 3.0, 6.0] },
  "structure.building": { color: "#7d7468", typical: [12.0, 15.0, 12.0] },
  "structure.stairs": { color: "#8c8c8c", typical: [1.2, 3.0, 4.0] },
  "structure.column": { color: "#b0aaa0", typical: [0.5, 4.0, 0.5] },
  "structure.door": { color: "#6e4b2f", typical: [0.9, 2.1, 0.05] },
  "structure.window": { color: "#9fc3d9", typical: [1.2, 1.4, 0.05] },
  "structure.fence": { color: "#7a6a55", typical: [5.0, 1.2, 0.1] },
  "vehicle.car": { color: "#3a4f7a", typical: [1.8, 1.45, 4.5] },
  "vehicle.truck": { color: "#5a6b4a", typical: [2.5, 3.5, 8.0] },
  "vehicle.bus": { color: "#c9a227", typical: [2.5, 3.2, 12.0] },
  "vehicle.bike": { color: "#2f2f2f", typical: [0.6, 1.0, 1.7] },
  "vehicle.motorbike": { color: "#2a2a2a", typical: [0.8, 1.2, 2.1] },
  "vehicle.boat": { color: "#d8d8d0", typical: [2.5, 1.5, 6.0] },
  "vehicle.aircraft": { color: "#cfd4d8", typical: [20.0, 6.0, 20.0] },
  "furniture.table": { color: "#8b5a2b", typical: [1.6, 0.75, 0.9] },
  "furniture.chair": { color: "#7a4b26", typical: [0.5, 0.9, 0.5] },
  "furniture.sofa": { color: "#5b6e8c", typical: [2.2, 0.85, 0.95] },
  "furniture.bed": { color: "#d0c8b8", typical: [1.6, 0.6, 2.1] },
  "furniture.shelf": { color: "#9c7a54", typical: [1.0, 1.8, 0.4] },
  "furniture.desk": { color: "#8f6a45", typical: [1.4, 0.75, 0.7] },
  "furniture.cabinet": { color: "#a0825e", typical: [1.0, 1.2, 0.5] },
  "prop.streetlamp": { color: "#333333", typical: [0.25, 4.5, 0.25] },
  "prop.sign": { color: "#d94f3d", typical: [1.2, 0.6, 0.1] },
  "prop.bottle": { color: "#3d7a4f", typical: [0.08, 0.3, 0.08] },
  "prop.box": { color: "#b08a5a", typical: [0.6, 0.5, 0.6] },
  "prop.plant": { color: "#4a8a3c", typical: [0.5, 0.9, 0.5] },
  "prop.tree": { color: "#3f7a34", typical: [3.0, 6.0, 3.0] },
  "prop.rock": { color: "#7c7670", typical: [1.0, 0.7, 1.0] },
  "prop.barrel": { color: "#6d4c2c", typical: [0.6, 0.9, 0.6] },
  "prop.screen": { color: "#1b1b22", typical: [1.2, 0.7, 0.06] },
  "character.person": { color: "#d9a066", typical: [0.5, 1.75, 0.3] },
  "character.animal": { color: "#a9744f", typical: [0.4, 0.6, 0.9] },
  "character.creature": { color: "#7d5aa6", typical: [1.0, 2.0, 1.0] },
  "nature.tree": { color: "#3f7a34", typical: [3.0, 6.0, 3.0] },
  "nature.bush": { color: "#4f8f3f", typical: [1.2, 1.0, 1.2] },
  "nature.rock": { color: "#7c7670", typical: [1.0, 0.7, 1.0] },
  "nature.water": { color: "#2f6f9f", typical: [10.0, 0.1, 10.0] },
  "nature.terrain": { color: "#6f7f4f", typical: [40.0, 1.0, 40.0] },
  "light_fixture.lamp": { color: "#e0c98f", typical: [0.35, 0.6, 0.35] },
  "light_fixture.neon": { color: "#ff2fd6", typical: [1.5, 0.5, 0.1] },
  "light_fixture.lantern": { color: "#d9a441", typical: [0.3, 0.45, 0.3] },
  "misc.other": { color: "#9e9e9e", typical: [1.0, 1.0, 1.0] },
};

export const CATEGORIES: string[] = Object.keys(CATEGORY_TABLE).sort();

export function defaultColor(category: string): string {
  return (CATEGORY_TABLE[category] ?? CATEGORY_TABLE["misc.other"])?.color ?? "#9e9e9e";
}

export function typicalDimensions(category: string): [number, number, number] {
  const t = (CATEGORY_TABLE[category] ?? CATEGORY_TABLE["misc.other"])?.typical ?? [1, 1, 1];
  return [t[0], t[1], t[2]];
}
