[🇬🇧 English](README.md) · **🇵🇱 Polski**

# SF3D → GLB lokalnie na Intel Arc Pro B70 (OpenVINO)

Lokalny generator 3D z obrazu: wrzucasz pojedyncze zdjęcie/render, dostajesz teksturowaną siatkę **GLB** — bez chmury, bez CUDA, w całości na karcie **Intel Arc Pro B70** (Battlemage, 32 GB) przez OpenVINO.

Repozytorium dokumentuje **kompletną ścieżkę uruchomienia** modelu [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) (SF3D) na Intelu, łącznie ze wszystkimi pułapkami napotkanymi po drodze — bo to one są tu najcenniejsze. Środowisko bazowe to **Ubuntu 26.04 z domyślnym Pythonem 3.14**, na którym oficjalny notebook OpenVINO „nie miał prawa" zadziałać.

---

## Cel i dlaczego akurat SF3D + OpenVINO

Chcieliśmy generować 3D z obrazu **lokalnie**, na karcie Intel Arc, bez wysyłania danych do chmury. Po rozpoznaniu okazało się, że:

- **TRELLIS.2 / Hunyuan3D** (wysoka jakość) są **CUDA-only** — wymagają własnych kerneli NVIDIA (`nvdiffrast`, `cumesh`, custom rasterizer itp.), których nie da się uruchomić na Arc bez portowania. VRAM nigdy nie był wąskim gardłem — wąskim gardłem jest ekosystem CUDA.
- **Stable Fast 3D + OpenVINO** to jedyna sensowna **lokalna ścieżka Intel**: model feed-forward działa na rdzeniach XMX, bez CUDA, i produkuje teksturowaną siatkę UV w GLB.

SF3D to **szybki szkicownik**: kilka sekund na model, za darmo, lokalnie — ale z natury mniej wierny niż TRELLIS. Po prawdziwie wysoką jakość zostaje chmura (HF Spaces / RunPod) albo karta NVIDIA. To dwa różne narzędzia do dwóch różnych celów; tu budujemy to pierwsze.

```
obraz (PNG/JPG)
   │  resize_foreground (+ opcjonalne usuwanie tła)
   ▼
SF3D (PyTorch)  ──konwersja jednorazowa──►  8 × OpenVINO IR (cache w ./models)
   │                                              │  compile_model("GPU")
   ▼                                              ▼
                                        inferencja na Arc B70
   │  bake tekstury + (opcjonalny) remesh
   ▼
teksturowany mesh .glb
```

---

## Sprzęt i system

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB VRAM, Battlemage (PCI `0xe223`), 256 XMX |
| CPU / RAM | AMD Ryzen 5 5600 (bez iGPU) / 32 GB |
| OS | Ubuntu 26.04 |
| Python | 3.14 (domyślny w systemie) |
| Sterownik | Intel Compute Runtime (NEO) 26.05 — `intel-opencl-icd`, `libze-intel-gpu1` |

> **Uwaga o sterownikach:** plugin GPU OpenVINO rozmawia z kartą przez **Level Zero / OpenCL (stack NEO)** — *nie* przez Vulkan (którego używa np. llama.cpp). To dwa różne stosy. Sprawdź, że karta jest widoczna:
> ```bash
> clinfo | grep -iE "device name|driver version"
> # spodziewane: Intel(R) Graphics [0xe223], Driver Version 26.05.xxxxx
> apt list --installed 2>/dev/null | grep -iE "opencl|level-zero|intel-.*gpu"
> ```
> Jeśli `clinfo` nie widzi karty — doinstaluj `intel-opencl-icd` i `libze-intel-gpu1` w wersji wspierającej Battlemage.

---

## Instalacja krok po kroku

### 1. Odzyskaj notebook OpenVINO dla SF3D (został usunięty z repo)

Oficjalny notebook `stable-fast-3d` wycięto z `openvino_notebooks`. Odzyskujemy go z historii git (commit `41d11c4c`):

```bash
git clone https://github.com/openvinotoolkit/openvino_notebooks
cd openvino_notebooks
git checkout 41d11c4c -- notebooks/stable-fast-3d/
cd notebooks/stable-fast-3d/
```

W tym katalogu znajdziesz m.in. `ov_stable_fast_3d_helper.py` — używamy jego funkcji `convert_*` i `get_compiled_model`.

### 2. Sklonuj źródło SF3D

```bash
git clone https://github.com/Stability-AI/stable-fast-3d
```

### 3. Środowisko Python 3.14

```bash
python3.14 -m venv ~/venv-sf3d
source ~/venv-sf3d/bin/activate
pip install --upgrade pip
```

### 4. Zależności (wersje dobrane pod cp314)

```bash
pip install openvino==2026.1.0
pip install torch==2.9.1+cpu torchvision==0.24.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.53.3 open_clip_torch==2.24.0 timm \
    "omegaconf==2.4.0.dev3" pynanoinstantmeshes==0.0.3 \
    rembg onnxruntime requests pillow trimesh
```

Uwagi:
- **torch jest w wersji CPU** — konwersja modeli do IR odbywa się na CPU (jednorazowo), a sama inferencja leci na GPU przez skompilowane IR OpenVINO. CUDA/XPU torcha nie jest tu potrzebny.
- **`gradio` celowo pomijamy** — wymusza prastary `pydantic 2.10.6` (pyo3 0.22.6 nie ma koła > py3.13) i zepsute pillow. Demo UI nie jest nam potrzebne.
- **`gpytoolbox` celowo pomijamy** — brak koła cp314, a używa go tylko remesh „triangle". Quad (`pynanoinstantmeshes`) i „none" działają bez niego.
- **`scikit-image`** jest opcjonalne — potrzebne tylko, gdy chcesz usuwać tło ze zwykłych zdjęć (`rembg`). Wycięte PNG go nie wymagają.

### 5. Skompiluj rozszerzenia natywne SF3D (z źródeł, bez CUDA)

Wymaga `build-essential` i `cmake`.

```bash
sudo apt install build-essential cmake          # jeśli brak
pip install --no-build-isolation ./stable-fast-3d/texture_baker/
pip install --no-build-isolation ./stable-fast-3d/uv_unwrapper/
```

### 6. Załataj źródło SF3D pod cp314

Te dwa moduły importują na sztywno pakiety, których nie instalujemy — robimy importy miękkie (działa identycznie jak w naszej sesji):

```bash
# gpytoolbox -> opcjonalny (uzywany tylko przez remesh "triangle")
sed -i 's/^import gpytoolbox$/try:\n    import gpytoolbox\nexcept ImportError:\n    gpytoolbox = None/' \
    stable-fast-3d/sf3d/models/mesh.py

# rembg -> opcjonalny (uzywany tylko w remove_background; ciagnie scikit-image)
sed -i 's/^import rembg$/try:\n    import rembg\nexcept ImportError:\n    rembg = None/' \
    stable-fast-3d/sf3d/utils.py
```

### 7. Logowanie do Hugging Face i akceptacja licencji (model jest gated)

```bash
hf auth login        # nowe CLI; stare "huggingface-cli" jest przestarzale
```

Następnie **na stronie** https://huggingface.co/stabilityai/stable-fast-3d zaloguj się tym samym kontem i kliknij „Agree and access repository" (samo logowanie przez CLI nie wystarcza). Weryfikacja, że dostęp jest przyznany:

```bash
hf download stabilityai/stable-fast-3d config.yaml
```

Jeśli zwróci ścieżkę do cache — gotowe. Jeśli `403 GatedRepoError` — zgoda jeszcze nie przeszła, odśwież stronę modelu.

### 8. Skrypt i pierwsze uruchomienie

Wrzuć [`run_sf3d.py`](run_sf3d.py) do tego katalogu (obok `ov_stable_fast_3d_helper.py` i katalogu `stable-fast-3d/`) i odpal:

```bash
python run_sf3d.py stable-fast-3d/demo_files/examples/chair1.png -o chair.glb
```

Przy **pierwszym** uruchomieniu skrypt skonwertuje 8 podmodeli SF3D do OpenVINO IR (kilka minut na CPU, cache w `./models/` ≈ 3,6 GB). Każde kolejne uruchomienie pomija konwersję i od razu kompiluje na B70.

---

## Użycie

```bash
# pojedynczy obraz, GPU (B70):
python run_sf3d.py wejscie.png -o wynik.glb

# bez -o: wynik trafia do <nazwa_wejscia>.glb w biezacym katalogu
python run_sf3d.py wejscie.png

# quad-remesh (czystsza topologia do Blendera) + tekstura 2048:
python run_sf3d.py wejscie.png -o wynik.glb --remesh quad --bake-resolution 2048

# tryb wsadowy: ladowanie + kompilacja RAZ, potem N inferencji:
python run_sf3d.py stable-fast-3d/demo_files/examples/*.png --outdir out/ --remesh quad

# zwykle zdjecie z tlem (wymusza usuwanie tla; wymaga scikit-image):
python run_sf3d.py foto.jpg -o foto.glb --remove-bg on

# fallback na CPU (gdy chcesz porownac / zdiagnozowac GPU):
python run_sf3d.py wejscie.png -o wynik.glb --device CPU
```

### Flagi

| Flaga | Domyślnie | Opis |
|---|---|---|
| `inputs` (pozycyjne) | — | jeden lub więcej obrazów wejściowych |
| `-o, --output` | — | plik `.glb` (tylko dla jednego wejścia) |
| `--outdir` | `.` | katalog wyjściowy w trybie wsadowym |
| `--device` | `GPU` | `GPU` = Arc B70, `CPU` = fallback |
| `--remesh` | `none` | `none` (surowa siatka), `quad` (czysta topologia), `triangle` (wymaga gpytoolbox) |
| `--vertex-count` | `-1` | docelowa liczba wierzchołków przy remeshu (`-1` = bez decymacji) |
| `--bake-resolution` | `1024` | rozdzielczość wypalanej tekstury (do `2048`) |
| `--remove-bg` | `auto` | `auto` (usuń gdy brak alfy), `on`, `off` |

---

## Wydajność (Arc Pro B70)

Tryb wsadowy amortyzuje narzut — ładowanie i kompilacja odbywają się **raz**:

| Etap | Czas |
|---|---|
| Pierwszy obraz (load SF3D + kompilacja IR na GPU) | ~33 s |
| Każdy kolejny obraz (inferencja + quad-remesh + bake 1024) | ~3 s |

Czyli: narzut płacisz raz, potem ~3 sekundy na mesh.

---

## Jakość — co można podkręcić, a czego nie

- **Tekstura (wygląd powierzchni):** `--bake-resolution 2048` — wyraźnie ostrzejsza tekstura, praktyczny sufit SF3D. Najbardziej widoczny skok detalu.
- **Gęstość siatki:** `--remesh none` zachowuje pełną siatkę z marching cubes (gęstszą niż quad). Quad z wysokim `--vertex-count` tylko gęściej tesseluje *ten sam* kształt.
- **Czego flagi nie ruszą:** faktycznej wierności kształtu — ile detalu SF3D w ogóle „widzi" jest zaszyte w rozdzielczości jego pola implicytnego. Gęstsze polygony na tym samym kształcie to wciąż ten sam kształt.

Po prawdziwie drobniejszą geometrię i porządny tył obiektu → poziom TRELLIS.2 / Hunyuan3D (chmura albo karta NVIDIA z CUDA).

---

## Napotkane problemy i rozwiązania (dziennik wojenny)

To jest sedno tego repo — każdy z tych punktów potrafi zatrzymać setup na godziny.

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| Notebook `stable-fast-3d` zniknął z `openvino_notebooks` | Usunięty z repo (commit `5f8095d8`) | `git checkout 41d11c4c -- notebooks/stable-fast-3d/` |
| `pydantic==2.10.6` / `gradio` nie instaluje się na cp314 | pyo3 0.22.6 nie ma koła > py3.13 | pomiń `gradio` (potrzebne tylko do demo UI) |
| `gpytoolbox` nie instaluje się na cp314 | brak koła; sdist pinuje numpy<2 | pomiń + miękki import w `mesh.py` (krok 6) |
| `ModuleNotFoundError: skimage` przy imporcie `sf3d` | `utils.py` importuje `rembg` na sztywno, a ten ciągnie scikit-image | miękki import w `utils.py` (krok 6) |
| `ModuleNotFoundError: No module named 'sf3d'` | `sf3d` to źródła w podkatalogu, nie pakiet | `sys.path.insert(0, "stable-fast-3d")` przed importem (jest w skrypcie) |
| `GatedRepoError: 403` przy pobieraniu wag | konto nie zaakceptowało licencji gated | akceptacja na stronie modelu HF (krok 7) |
| `TracingCheckError: Tracing failed sanity checks!` przy konwersji DINOv2 | torch 2.9 ma surowszy `_check_trace`; DINOv2 daje rozjazd trace'u na łagodnym szumie (renumeracja SSA / nazwy mangle) | neutralizacja `torch.jit._trace._check_trace` (jest w skrypcie); bezpieczne — DINOv2 dostaje stały kształt wejścia |
| `AttributeError: 'str' object has no attribute 'value'` przy `compile_model` | helper oczekuje obiektu z `.value` (oryginalnie widget ipywidgets), a dostaje goły string | `DEVICE = SimpleNamespace(value="GPU")` (jest w skrypcie) |
| `Fatal glibc error: _int_malloc assertion failed` przy ładowaniu | wymuszony `multiprocessing.set_start_method("fork")` → fork-after-threads korumpuje stertę (dlatego Py3.14 porzucił fork jako domyślny) | **nie** wymuszaj forka; zamiast tego osłona `if __name__ == "__main__":` (jest w skrypcie) |
| Pipeline odpala się dwa razy / proces-dziecko re-importuje moduł | Py3.14 domyślnie używa forkservera, który re-importuje `__main__` | osłona `if __name__ == "__main__":` (jest w skrypcie) |
| `FutureWarning: Importing from timm.models.layers is deprecated` | przestarzały import w zależności (nie w naszym kodzie — `grep` w `sf3d/` pusty) | wyciszenie tego jednego warninga w skrypcie (edycja `site-packages` byłaby nadpisana przez pip) |

---

## Struktura katalogu roboczego

```
openvino_notebooks/notebooks/stable-fast-3d/
├── ov_stable_fast_3d_helper.py     # odzyskany z historii git
├── run_sf3d.py                     # nasz skrypt (z tego repo)
├── stable-fast-3d/                 # klon zrodla SF3D (+ zalatane mesh.py, utils.py)
├── models/                         # cache IR OpenVINO (~3.6 GB) — NIE commitowac
└── notebook_utils.py, cmd_helper.py, pip_helper.py   # pobierane automatycznie
```

Sugerowany `.gitignore`, jeśli wrzucasz cały katalog roboczy na GitHub:

```gitignore
models/
stable-fast-3d/
notebook_utils.py
cmd_helper.py
pip_helper.py
*.glb
```

---

## Licencja

- **SF3D** podlega licencji Stability AI Community License — model jest gated, zaakceptuj warunki na stronie modelu przed użyciem.
- Skrypt `run_sf3d.py` w tym repo opakowuje pipeline z notebooka OpenVINO (Apache-2.0) i źródła SF3D.

---

*Stan: maj 2026. Środowisko: Ubuntu 26.04, Python 3.14, OpenVINO 2026.1.0, torch 2.9.1+cpu, Intel Arc Pro B70 (NEO 26.05).*
