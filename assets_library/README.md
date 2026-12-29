# assets_library/ — procedural CC0 low-poly library (FR-AST-02/03/04)

Original models authored in code by `build_library.py` (boxes, frustums/cylinders/cones, low-poly
ellipsoids; flat normals; one material per color). No downloaded content. License **CC0-1.0**, author
"Director Engine (procedural)", source `generated:assets_library/build_library.py`.

- Conventions: meters, +Y up, front faces +Z, each model centered on its bounding-box center.
  `index.json` `dimensions` = native bbox `[w, h, d]`; consumers scale the model to the object's dimensions.
- Files: `glb/{asset_id}.glb` (glTF 2.0 binary, written by `tools/glb_writer.py`), `index.json`.
- Rebuild: `make assets` (or `.venv/bin/python assets_library/build_library.py`). `--check` fails if the
  files on disk differ from a fresh build (output is deterministic; positions quantized to 1e-5 m).
- CI check: `scripts/check_assets.py` (license/author/source_url/checked_on present, allowed asset license,
  content hash, valid GLB, no unindexed .glb).
- Runtime access: `backend/app/assets/library.py` (`search`, `get`, `best_match`, `glb_path`;
  env `DE_ASSETS_LIBRARY` overrides the location).
