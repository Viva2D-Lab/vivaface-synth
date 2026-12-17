# vivaface-synth

Headless `wgpu` synthetic face dataset generator for VivaFace.

Renders multi-view 256×256 PBR/HDRI frames with hardware depth-buffer landmark visibility and writes VivaFace `TarShardDataset` `.tar` shards directly from memory.

## Supported Sources

- `ict` — USC ICT-FaceKit (`FaceXModel` directory or `.ictbin` cache via [`ict-facekit`](https://github.com/Viva2D-Lab/ict-facekit-rs)).
- `riglogic` — MetaHuman `.dna` rigs via [`openriglogic`](https://github.com/Viva2D-Lab/openriglogic-rs).
- `glb` — Pre-exported glTF/GLB characters (e.g. from Blender/MPFB2).
- `smoke` — Procedural sphere for verifying the `wgpu` + `.tar` pipeline without external assets.

## Usage

```bash
# Smoke test (no assets required)
cargo run --release -- smoke --poses 20 --out-dir ./shards

# ICT-FaceKit (.ictbin or FaceXModel directory)
cargo run --release -- ict --path /path/to/ict_facekit.ictbin --hdri-dir ./hdris --out-dir ./shards --poses 2000

# OpenRigLogic MetaHuman .dna
cargo run --release -- riglogic --dna /path/to/character.dna --hdri-dir ./hdris --out-dir ./shards --poses 1000

# MPFB2 / glTF .glb
cargo run --release -- glb --path /path/to/human.glb --hdri-dir ./hdris --out-dir ./shards --poses 200
```

Pass `--vid-file` (108-pt) and/or `--vid-file-192` (v0.6 192-pt) to export projected landmarks and hardware depth-tested visibility (`lm_xy`, `lm_z`, `lm_vis`). Pass `--textures-dir` to load skin/eye albedo textures (`has_gaze` is only emitted when textured eyeballs are rendered), `--no-occluders` to disable 3D glasses/mask/hand props, and `--neg-extreme` to render extreme-yaw negative samples (`presence = 0`).

## License

Apache-2.0. See [LICENSE](LICENSE).
