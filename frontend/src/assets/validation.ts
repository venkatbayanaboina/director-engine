/**
 * Client-side checks before an upload (FR-AST-07, FR-VID-11). The server validates again and is the
 * authority; these give an immediate, specific message instead of a round trip.
 */

export const MAX_GLB_BYTES = 50 * 1024 * 1024;
export const MAX_REFERENCE_BYTES = 10 * 1024 * 1024;

export interface LicenseOption {
  id: string;
  label: string;
  attribution: boolean;
}

/**
 * The backend's upload allow-list (`app/assets/upload.py` ALLOWED_LICENSES, docs/09). There is no
 * endpoint that serves it, so it is mirrored here; the server rejects anything else with
 * 422 `license_not_allowed`.
 */
export const UPLOAD_LICENSES: LicenseOption[] = [
  { id: "CC0-1.0", label: "CC0 (public domain)", attribution: false },
  { id: "CC-BY-4.0", label: "CC-BY 4.0", attribution: true },
  { id: "CC-BY-3.0", label: "CC-BY 3.0", attribution: true },
  { id: "MIT", label: "MIT", attribution: true },
  { id: "Apache-2.0", label: "Apache 2.0", attribution: true },
  { id: "BSD-3-Clause", label: "BSD 3-Clause", attribution: true },
  { id: "own-work", label: "Own work (I made it)", attribution: false },
];

export function needsAttribution(license: string): boolean {
  return UPLOAD_LICENSES.find((l) => l.id === license)?.attribution ?? true;
}

export interface FileLike {
  name: string;
  size: number;
  type?: string;
}

function mb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export interface GlbUploadInput {
  file: FileLike | null;
  license: string;
  author: string;
  sourceUrl: string;
}

/** All problems with a .glb upload form (empty = OK). */
export function validateGlbUpload(input: GlbUploadInput): string[] {
  const errors: string[] = [];
  const { file } = input;
  if (!file) errors.push("Choose a .glb file.");
  else {
    if (!file.name.toLowerCase().endsWith(".glb")) errors.push(`"${file.name}" is not a .glb file. Convert .gltf/.fbx/.obj to binary glTF (.glb) first.`);
    if (file.size === 0) errors.push("The file is empty.");
    if (file.size > MAX_GLB_BYTES) errors.push(`The file is ${mb(file.size)}; the limit is 50 MB. Simplify the model.`);
  }
  if (!UPLOAD_LICENSES.some((l) => l.id === input.license)) errors.push("Pick a license from the list.");
  else if (needsAttribution(input.license)) {
    if (!input.author.trim()) errors.push(`${input.license} requires attribution: enter the author.`);
    if (!input.sourceUrl.trim()) errors.push(`${input.license} requires attribution: enter the source URL.`);
  }
  const url = input.sourceUrl.trim();
  if (url && !/^https?:\/\/\S+$/i.test(url)) errors.push("The source URL must start with http:// or https://.");
  return errors;
}

const IMAGE_TYPES = ["image/png", "image/jpeg"];
const IMAGE_EXT = /\.(png|jpe?g)$/i;

/** Problem with a reference image (PNG/JPEG ≤ 10 MB), or null when it is OK. */
export function validateReferenceImage(file: FileLike): string | null {
  const typeOk = file.type ? IMAGE_TYPES.includes(file.type.toLowerCase()) : IMAGE_EXT.test(file.name);
  if (!typeOk || !IMAGE_EXT.test(file.name)) return `"${file.name}" is not a PNG or JPEG image.`;
  if (file.size === 0) return `"${file.name}" is empty.`;
  if (file.size > MAX_REFERENCE_BYTES) return `"${file.name}" is ${mb(file.size)}; reference images can be at most 10 MB.`;
  return null;
}
