**🇬🇧 English** · [🇵🇱 Polski](README.pl.md)

# SF3D → GLB locally on an Intel Arc Pro B70 (OpenVINO)

Local image-to-3D generator: feed in a single photo/render and get a textured **GLB** mesh — no cloud, no CUDA, running entirely on an **Intel Arc Pro B70** (Battlemage, 32 GB) through OpenVINO.

This repository documents the **complete path** to getting [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) (SF3D) running on Intel, including every pitfall hit along the way — because those are the most valuable part here. The base environment is **Ubuntu 26.04 with the default Python 3.14**, on which the official OpenVINO notebook "had no business" working.

---

## Goal, and why SF3D + OpenVINO

We wanted to generate 3D from an image **locally**, on an Intel Arc card, without sending data to the cloud. The investigation showed that:

- **TRELLIS.2 / Hunyuan3D** (high quality) are **CUDA-only** — they need custom NVIDIA kernels (`nvdiffrast`, `cumesh`, a custom rasterizer, etc.) that cannot run on Arc without porting. VRAM was never the bottleneck — the CUDA ecosystem is.
- **Stable Fast 3D + OpenVINO** is the only sensible **local Intel path**: the feed-forward model runs on the XMX cores, without CUDA, and produces a textured UV mesh as GLB.

SF3D is a **fast draft tool**: a few seconds per model, free, local — but inherently less faithful than TRELLIS. For genuinely high quality you go back to the cloud (HF Spaces / RunPod) or an NVIDIA card. Two different tools for two different jobs; here we build the first one.

```
image (PNG/JPG)
   │  resize_foreground (+ optional background removal)
   ▼
SF3D (PyTorch)  ──one-time conversion──►  8 × OpenVINO IR (cached in ./models)
   │                                              │  compile_model("GPU")
   ▼                                              ▼
                                        inference on the Arc B70
   │  texture bake + (optional) remesh
   ▼
textured .glb mesh
```

---

## Hardware and system

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB VRAM, Battlemage (PCI `0xe223`), 256 XMX |
| CPU / RAM | AMD Ryzen 5 5600 (no iGPU) / 32 GB |
| OS | Ubuntu 26.04 |
| Python | 3.14 (system default) |
| Driver | Intel Compute Runtime (NEO) 26.05 — `intel-opencl-icd`, `libze-intel-gpu1` |

> **A note on drivers:** the OpenVINO GPU plugin talks to the card through **Level Zero / OpenCL (the NEO stack)** — *not* Vulkan (which e.g. llama.cpp uses). These are two different stacks. Confirm the card is visible:
> ```bash
> clinfo | grep -iE "device name|driver version"
> # expected: Intel(R) Graphics [0xe223], Driver Version 26.05.xxxxx
> apt list --installed 2>/dev/null | grep -iE "opencl|level-zero|intel-.*gpu"
> ```
> If `clinfo` doesn't see the card, install `intel-opencl-icd` and `libze-intel-gpu1` in a version that supports Battlemage.

---

## Step-by-step installation

### 1. Recover the OpenVINO SF3D notebook (it was removed from the repo)

The official `stable-fast-3d` notebook was cut from `openvino_notebooks`. We recover it from git history (commit `41d11c4c`):

```bash
git clone https://github.com/openvinotoolkit/openvino_notebooks
cd openvino_notebooks
git checkout 41d11c4c -- notebooks/stable-fast-3d/
cd notebooks/stable-fast-3d/
```

This directory contains, among others, `ov_stable_fast_3d_helper.py` — we use its `convert_*` functions and `get_compiled_model`.

### 2. Clone the SF3D source

```bash
git clone https://github.com/Stability-AI/stable-fast-3d
```

### 3. Python 3.14 virtual environment

```bash
python3.14 -m venv ~/venv-sf3d
source ~/venv-sf3d/bin/activate
pip install --upgrade pip
```

### 4. Dependencies (versions chosen for cp314)

```bash
pip install openvino==2026.1.0
pip install torch==2.9.1+cpu torchvision==0.24.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.53.3 open_clip_torch==2.24.0 timm \
    "omegaconf==2.4.0.dev3" pynanoinstantmeshes==0.0.3 \
    rembg onnxruntime requests pillow trimesh
```

Notes:
- **torch is the CPU build** — model conversion to IR runs on CPU (one-time), while inference itself runs on the GPU through the compiled OpenVINO IR. CUDA/XPU torch is not needed here.
- **`gradio` is intentionally skipped** — it forces an ancient `pydantic 2.10.6` (pyo3 0.22.6 has no wheel > py3.13) and a broken pillow. The demo UI isn't needed.
- **`gpytoolbox` is intentionally skipped** — no cp314 wheel, and it's only used by the "triangle" remesh. Quad (`pynanoinstantmeshes`) and "none" work without it.
- **`scikit-image`** is optional — only needed if you want to remove the background from ordinary photos (`rembg`). Pre-cut PNGs don't require it.

### 5. Build SF3D's native extensions (from source, no CUDA)

Requires `build-essential` and `cmake`.

```bash
sudo apt install build-essential cmake          # if missing
pip install --no-build-isolation ./stable-fast-3d/texture_baker/
pip install --no-build-isolation ./stable-fast-3d/uv_unwrapper/
```

### 6. Patch the SF3D source for cp314

These two modules hard-import packages we don't install — we make the imports soft (behaves identically to our session):

```bash
# gpytoolbox -> optional (used only by the "triangle" remesh)
sed -i 's/^import gpytoolbox$/try:\n    import gpytoolbox\nexcept ImportError:\n    gpytoolbox = None/' \
    stable-fast-3d/sf3d/models/mesh.py

# rembg -> optional (used only in remove_background; pulls in scikit-image)
sed -i 's/^import rembg$/try:\n    import rembg\nexcept ImportError:\n    rembg = None/' \
    stable-fast-3d/sf3d/utils.py
```

### 7. Hugging Face login and license acceptance (the model is gated)

```bash
hf auth login        # new CLI; the old "huggingface-cli" is deprecated
```

Then **on the website** https://huggingface.co/stabilityai/stable-fast-3d, log in with the same account and click "Agree and access repository" (the CLI login alone is not enough). Verify access is granted:

```bash
hf download stabilityai/stable-fast-3d config.yaml
```

If it returns a cache path — done. If `403 GatedRepoError` — acceptance hasn't propagated yet, refresh the model page.

### 8. The script and first run

Drop [`run_sf3d.py`](run_sf3d.py) into this directory (next to `ov_stable_fast_3d_helper.py` and the `stable-fast-3d/` folder) and run:

```bash
python run_sf3d.py stable-fast-3d/demo_files/examples/chair1.png -o chair.glb
```

On the **first** run the script converts the 8 SF3D submodels to OpenVINO IR (a few minutes on CPU, cached in `./models/` ≈ 3.6 GB). Every subsequent run skips conversion and compiles straight onto the B70.

---

## Usage

```bash
# single image, GPU (B70):
python run_sf3d.py input.png -o result.glb

# without -o: output goes to <input_name>.glb in the current directory
python run_sf3d.py input.png

# quad remesh (cleaner topology for Blender) + 2048 texture:
python run_sf3d.py input.png -o result.glb --remesh quad --bake-resolution 2048

# batch: load + compile ONCE, then N inferences:
python run_sf3d.py stable-fast-3d/demo_files/examples/*.png --outdir out/ --remesh quad

# ordinary photo with a background (forces background removal; needs scikit-image):
python run_sf3d.py photo.jpg -o photo.glb --remove-bg on

# CPU fallback (for comparison / GPU diagnosis):
python run_sf3d.py input.png -o result.glb --device CPU
```

### Flags

| Flag | Default | Description |
|---|---|---|
| `inputs` (positional) | — | one or more input images |
| `-o, --output` | — | `.glb` file (single input only) |
| `--outdir` | `.` | output directory in batch mode |
| `--device` | `GPU` | `GPU` = Arc B70, `CPU` = fallback |
| `--remesh` | `none` | `none` (raw mesh), `quad` (clean topology), `triangle` (needs gpytoolbox) |
| `--vertex-count` | `-1` | target vertex count for remeshing (`-1` = no decimation) |
| `--bake-resolution` | `1024` | baked texture resolution (up to `2048`) |
| `--remove-bg` | `auto` | `auto` (remove when no alpha), `on`, `off` |

---

## Performance (Arc Pro B70)

Batch mode amortizes the overhead — loading and compilation happen **once**:

| Stage | Time |
|---|---|
| First image (load SF3D + compile IR on GPU) | ~33 s |
| Each subsequent image (inference + quad remesh + 1024 bake) | ~3 s |

So: you pay the overhead once, then ~3 seconds per mesh.

---

## Quality — what you can push, and what you can't

- **Texture (surface appearance):** `--bake-resolution 2048` — a markedly sharper texture, SF3D's practical ceiling. The most visible jump in detail.
- **Mesh density:** `--remesh none` keeps the full marching-cubes mesh (denser than quad). Quad with a high `--vertex-count` only tessellates *the same* shape more finely.
- **What flags can't change:** the actual shape fidelity — how much detail SF3D even "sees" is baked into the resolution of its implicit field. Denser polygons on the same shape are still the same shape.

For genuinely finer geometry and a proper back side → that's the TRELLIS.2 / Hunyuan3D tier (cloud or an NVIDIA card with CUDA).

---

## Pitfalls and fixes (war journal)

This is the core of the repo — each of these can stall the setup for hours.

| Symptom | Cause | Fix |
|---|---|---|
| The `stable-fast-3d` notebook is gone from `openvino_notebooks` | Removed from the repo (commit `5f8095d8`) | `git checkout 41d11c4c -- notebooks/stable-fast-3d/` |
| `pydantic==2.10.6` / `gradio` won't install on cp314 | pyo3 0.22.6 has no wheel > py3.13 | skip `gradio` (only needed for the demo UI) |
| `gpytoolbox` won't install on cp314 | no wheel; sdist pins numpy<2 | skip it + soft import in `mesh.py` (step 6) |
| `ModuleNotFoundError: skimage` when importing `sf3d` | `utils.py` hard-imports `rembg`, which pulls in scikit-image | soft import in `utils.py` (step 6) |
| `ModuleNotFoundError: No module named 'sf3d'` | `sf3d` is source in a subfolder, not a package | `sys.path.insert(0, "stable-fast-3d")` before the import (in the script) |
| `GatedRepoError: 403` when fetching weights | the account hasn't accepted the gated license | accept it on the HF model page (step 7) |
| `TracingCheckError: Tracing failed sanity checks!` during DINOv2 conversion | torch 2.9 has a stricter `_check_trace`; DINOv2 produces a trace divergence on benign noise (SSA renumbering / mangle names) | neutralize `torch.jit._trace._check_trace` (in the script); safe — DINOv2 gets a fixed input shape |
| `AttributeError: 'str' object has no attribute 'value'` at `compile_model` | the helper expects an object with `.value` (originally an ipywidgets widget), but gets a plain string | `DEVICE = SimpleNamespace(value="GPU")` (in the script) |
| `Fatal glibc error: _int_malloc assertion failed` at load time | forcing `multiprocessing.set_start_method("fork")` → fork-after-threads corrupts the heap (which is why Py3.14 dropped fork as the default) | **don't** force fork; use an `if __name__ == "__main__":` guard instead (in the script) |
| The pipeline runs twice / a child process re-imports the module | Py3.14 defaults to forkserver, which re-imports `__main__` | `if __name__ == "__main__":` guard (in the script) |
| `FutureWarning: Importing from timm.models.layers is deprecated` | a deprecated import inside a dependency (not our code — `grep` in `sf3d/` is empty) | suppress that one warning in the script (editing `site-packages` would be clobbered by pip) |

---

## Working directory layout

```
openvino_notebooks/notebooks/stable-fast-3d/
├── ov_stable_fast_3d_helper.py     # recovered from git history
├── run_sf3d.py                     # our script (from this repo)
├── stable-fast-3d/                 # SF3D source clone (+ patched mesh.py, utils.py)
├── models/                         # OpenVINO IR cache (~3.6 GB) — do NOT commit
└── notebook_utils.py, cmd_helper.py, pip_helper.py   # downloaded automatically
```

Suggested `.gitignore` if you push the whole working directory to GitHub:

```gitignore
models/
stable-fast-3d/
notebook_utils.py
cmd_helper.py
pip_helper.py
*.glb
```

---

## License

- **SF3D** is covered by the Stability AI Community License — the model is gated, accept the terms on the model page before use.
- The `run_sf3d.py` script in this repo wraps the pipeline from the OpenVINO notebook (Apache-2.0) and the SF3D source.

---

*As of: May 2026. Environment: Ubuntu 26.04, Python 3.14, OpenVINO 2026.1.0, torch 2.9.1+cpu, Intel Arc Pro B70 (NEO 26.05).*
