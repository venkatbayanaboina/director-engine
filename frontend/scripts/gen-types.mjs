// Generate TypeScript types from the backend JSON Schemas (NFR-MNT-04).
// Usage (from frontend/): npm run gen:types
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { compile } from "json-schema-to-typescript";

const here = path.dirname(fileURLToPath(import.meta.url));
const schemaDir = path.resolve(here, "../../backend/app/schemas/generated");
const outDir = path.resolve(here, "../src/schema-types");
const names = ["scene", "patch", "chat_edit_result", "validation_report"];

const banner = (name) =>
  [
    "/* eslint-disable */",
    "/**",
    ` * GENERATED — do not edit. Source: backend/app/schemas/generated/${name}.schema.json`,
    " * Regenerate with `npm run gen:types` (from frontend/).",
    " */",
  ].join("\n");

await mkdir(outDir, { recursive: true });
for (const name of names) {
  const file = path.join(schemaDir, `${name}.schema.json`);
  const schema = JSON.parse(await readFile(file, "utf8"));
  const ts = await compile(schema, schema.title ?? name, {
    bannerComment: banner(name),
    additionalProperties: false,
    unreachableDefinitions: true,
    maxItems: 4,
    format: true,
    style: { singleQuote: false, printWidth: 110 },
  });
  const out = path.join(outDir, `${name}.ts`);
  await writeFile(out, ts);
  console.log(`wrote ${path.relative(process.cwd(), out)}`);
}
