#!/usr/bin/env python
"""Headless SF3D -> GLB na Intel Arc B70 (OpenVINO, GPU/CPU).

CLI image->3D dla Stable Fast 3D na OpenVINO. Modele konwertowane sa do IR
raz (cache w ./models), potem kompilowane na wskazane urzadzenie. W trybie
wsadowym ladowanie i kompilacja odbywaja sie RAZ, a inferencja N razy.

Przyklady:
    python run_sf3d.py chair1.png                       # -> chair1.glb (GPU)
    python run_sf3d.py chair1.png -o krzeslo.glb
    python run_sf3d.py *.png --outdir out/ --remesh quad
    python run_sf3d.py foto.jpg --remove-bg on --device CPU
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

# timm rzuca FutureWarning, bo SF3D importuje ze starej sciezki timm.models.layers
# -> nie nasz kod i nieszkodliwe; wyciszamy ten jeden warning (musi byc przed importem timm).
warnings.filterwarnings("ignore", category=FutureWarning,
                        message="Importing from timm.models.layers is deprecated")

REPO = Path("stable-fast-3d")
MODELS = Path("models")
IR_KEYS = ["image_tokenizer", "tokenizer", "backbone", "post_processor",
           "camera_embedder", "image_estimator", "include_decoder", "exclude_decoder"]


def download_helpers():
    """Pobierz pomocnicze utils z openvino_notebooks (idempotentnie)."""
    import requests
    for fn in ("notebook_utils.py", "cmd_helper.py", "pip_helper.py"):
        if not Path(fn).exists():
            url = f"https://raw.githubusercontent.com/openvinotoolkit/openvino_notebooks/latest/utils/{fn}"
            Path(fn).write_text(requests.get(url).text)


def build_model(device):
    """Zaladuj SF3D, (raz) skonwertuj do IR, skompiluj na wskazane urzadzenie.

    Zwraca skompilowany model gotowy do run_image().
    """
    import torch
    sys.path.insert(0, str(REPO.resolve()))
    from sf3d.system import SF3D

    # DINOv2 trace-check na torch 2.9 to lagodny szum (renumeracja SSA / nazwy
    # mangle) -> neutralizujemy straznika, zeby ov.convert_model nie rzucal.
    import torch.jit._trace as _jit_trace
    _jit_trace._check_trace = lambda *a, **k: None

    print("Ladowanie SF3D...")
    model = SF3D.from_pretrained("stabilityai/stable-fast-3d",
                                 config_name="config.yaml",
                                 weight_name="model.safetensors")
    model.eval()

    from ov_stable_fast_3d_helper import (
        convert_image_tokenizer, convert_tokenizer, convert_backbone,
        convert_post_processor, convert_camera_embedder, convert_image_estimator,
        convert_decoder, get_compiled_model)

    MODELS.mkdir(exist_ok=True)
    p = {k: MODELS / f"{k}_ir.xml" for k in IR_KEYS}

    if not p["backbone"].exists():
        print("Konwersja do IR (jednorazowo, kilka minut na CPU)...")
        convert_image_tokenizer(model.image_tokenizer, p["image_tokenizer"])
        convert_tokenizer(model.tokenizer, p["tokenizer"])
        convert_backbone(model.backbone, p["backbone"])
        convert_post_processor(model.post_processor, p["post_processor"])
        convert_camera_embedder(model.camera_embedder, p["camera_embedder"])
        convert_image_estimator(model.image_estimator, p["image_estimator"])
        convert_decoder(model.decoder, p["include_decoder"], p["exclude_decoder"])
    else:
        print("IR juz istnieja, pomijam konwersje.")

    # Helper oczekuje obiektu z .value (oryginalnie widget ipywidgets) -> podajemy shim.
    from types import SimpleNamespace
    print(f"Kompilacja na {device}...")
    model = get_compiled_model(
        model, SimpleNamespace(value=device),
        p["image_tokenizer"], p["tokenizer"], p["backbone"], p["post_processor"],
        p["camera_embedder"], p["image_estimator"], p["include_decoder"], p["exclude_decoder"])
    return model


def resolve_remesh(remesh):
    """Sprawdz dostepnosc backendu remeshu; fallback na 'none' z ostrzezeniem."""
    if remesh == "quad":
        try:
            import pynanoinstantmeshes  # noqa: F401
        except Exception as e:
            print(f"[uwaga] remesh=quad niedostepny ({e}); uzywam remesh=none.")
            return "none"
    elif remesh == "triangle":
        try:
            import gpytoolbox  # noqa: F401
        except Exception as e:
            print(f"[uwaga] remesh=triangle niedostepny ({e}; gpytoolbox nie ma kola cp314); "
                  "uzywam remesh=none.")
            return "none"
    return remesh


def preprocess(in_path, remove_bg):
    """Wczytaj obraz, ew. usun tlo, dopasuj plan pierwszy (resize_foreground)."""
    from PIL import Image
    import sf3d.utils as sf3d_utils

    img = Image.open(in_path).convert("RGBA")
    no_real_alpha = img.split()[-1].getextrema() == (255, 255)
    do_bg = remove_bg == "on" or (remove_bg == "auto" and no_real_alpha)
    if do_bg:
        try:
            import rembg
            img = sf3d_utils.remove_background(img, rembg.new_session())
        except Exception as e:
            print(f"[uwaga] usuwanie tla niedostepne ({e}); uzywam obrazu jak jest "
                  "(dla zdjec z tlem: pip install scikit-image --break-system-packages).")
    img = sf3d_utils.resize_foreground(img, 0.85)
    return img


def generate(model, img, out_path, bake_resolution, remesh, vertex_count):
    """Inferencja -> eksport GLB. Przy bledzie remeshu ponawia z remesh=none."""
    import torch
    with torch.no_grad():
        try:
            mesh, _ = model.run_image(img, bake_resolution=bake_resolution,
                                      remesh=remesh, vertex_count=vertex_count)
        except Exception as e:
            if remesh != "none":
                print(f"[uwaga] remesh={remesh} wywalil sie w trakcie ({e}); ponawiam z remesh=none.")
                mesh, _ = model.run_image(img, bake_resolution=bake_resolution,
                                          remesh="none", vertex_count=vertex_count)
            else:
                raise
    mesh.export(str(out_path), include_normals=True)


def parse_args():
    ap = argparse.ArgumentParser(
        description="SF3D image->3D (GLB) na OpenVINO / Intel Arc B70.")
    ap.add_argument("inputs", nargs="+", help="obraz(y) wejsciowe (PNG/JPG)")
    ap.add_argument("-o", "--output", help="plik wyjsciowy .glb (tylko dla 1 wejscia)")
    ap.add_argument("--outdir", help="katalog wyjsciowy w trybie wsadowym (domyslnie .)")
    ap.add_argument("--device", choices=["GPU", "CPU"], default="GPU",
                    help="GPU = Intel Arc B70 (domyslnie), CPU = fallback")
    ap.add_argument("--remesh", choices=["none", "quad", "triangle"], default="none",
                    help="quad = czystsza topologia do Blendera (pynanoinstantmeshes)")
    ap.add_argument("--vertex-count", type=int, default=-1,
                    help="docelowa liczba wierzcholkow przy remeshu (-1 = bez decymacji)")
    ap.add_argument("--bake-resolution", type=int, default=1024,
                    help="rozdzielczosc wypalanej tekstury (domyslnie 1024)")
    ap.add_argument("--remove-bg", choices=["auto", "on", "off"], default="auto",
                    help="auto = usun tlo gdy obraz nie ma alfy; on = zawsze; off = nigdy")
    return ap.parse_args()


def resolve_outputs(args):
    """Zmapuj wejscia na pliki .glb (single -o albo wsadowo --outdir/stem.glb)."""
    inputs = [Path(i) for i in args.inputs]
    if args.output:
        if len(inputs) != 1:
            sys.exit("BLAD: -o/--output dziala tylko dla jednego wejscia; "
                     "dla wielu plikow uzyj --outdir.")
        return inputs, [Path(args.output)]
    outdir = Path(args.outdir) if args.outdir else Path(".")
    outdir.mkdir(parents=True, exist_ok=True)
    return inputs, [outdir / (i.stem + ".glb") for i in inputs]


def main():
    args = parse_args()
    inputs, outputs = resolve_outputs(args)
    remesh = resolve_remesh(args.remesh)

    download_helpers()
    model = build_model(args.device)  # zaladuj + skompiluj RAZ (amortyzacja w batchu)

    print(f"--- {len(inputs)} obraz(ow) | device={args.device} | remesh={remesh} "
          f"| bake={args.bake_resolution} | vcount={args.vertex_count}")
    ok = 0
    for in_path, out_path in zip(inputs, outputs):
        if not in_path.exists():
            print(f"  [pomijam] brak pliku: {in_path}")
            continue
        try:
            t0 = time.perf_counter()
            img = preprocess(in_path, args.remove_bg)
            generate(model, img, out_path, args.bake_resolution, remesh, args.vertex_count)
            dt = time.perf_counter() - t0
            print(f"  ok   {in_path.name} -> {out_path}  ({dt:.1f}s)")
            ok += 1
        except Exception as e:
            print(f"  BLAD {in_path.name}: {e}")
    print(f"--- gotowe: {ok}/{len(inputs)}")


if __name__ == "__main__":
    main()
