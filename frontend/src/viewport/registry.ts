/** Live three.js nodes per scene-object ID, used by the gizmo for drag previews and by "frame selection". */
import type * as THREE from "three";

export const objectNodes = new Map<string, THREE.Object3D>();
