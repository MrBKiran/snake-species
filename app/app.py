"""The snake identifier in the browser.

  .\\.venv\\Scripts\\python app\\app.py        then open http://127.0.0.1:7860

It runs BioCLIP 2 on this computer (no photo leaves it) and, if models/linear_head.npz exists, the trained head.
The first start computes the text embeddings of all species, which takes several minutes on a laptop CPU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage reports to the Gradio team

import gradio as gr
from PIL import Image

import snakeid
from snakeid.paths import MODELS_DIR, PROCESSED_DIR
from snakeid.predictor import Predictor, load_predictor
from snakeid.render import loading_html, message_html, result_html

COUNTRIES = Path(snakeid.__file__).with_name("countries.json")
LOOK = {  # passed to launch(), here and in space/space.py
    "theme": gr.themes.Base(font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "system-ui", "sans-serif"]),
    "css_paths": Path(__file__).with_name("style.css"),
    "head": '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&display=swap">',
    "footer_links": [],
}
MASTHEAD = (
    '<header class="masthead"><h1>Which snake is this?</h1>'
    "<p>Add photos of one snake, taken from a safe distance. Never pick it up for a better shot.</p></header>"
)


def country_choices(codes) -> list[tuple[str, str]]:
    """(name, code) for the countries with observation data, after "Unknown" (which applies no country filter)."""
    names = json.loads(COUNTRIES.read_text(encoding="utf-8"))
    return [("Unknown", "")] + sorted((names.get(code, code), code) for code in codes)


def identify(predictor: Predictor, files: list[str] | None, snapshot: str | None, country: str) -> str:
    paths = [*(files or []), *([snapshot] if snapshot else [])]
    if not paths:
        return message_html("Add at least one photo of the snake.")
    images = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.load()
                images.append(image.copy())
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            return message_html(f"Could not read {Path(path).name} as a photo. Use a JPEG or PNG.")
    return result_html(predictor.predict(images, country or None), predictor.table)


def build_ui(predictor: Predictor) -> gr.Blocks:
    with gr.Blocks(title="Snake species identifier") as demo:
        gr.HTML(MASTHEAD)
        with gr.Row():
            with gr.Column():
                files = gr.File(label="Photos", file_count="multiple", file_types=["image"], type="filepath")
                snapshot = gr.Image(label="Or take one with the webcam", sources=["webcam"], type="filepath")
                country = gr.Dropdown(country_choices(predictor.log_priors), value="", label="Country")
                button = gr.Button("Identify", variant="primary", elem_id="identify")
            with gr.Column():
                result = gr.HTML(message_html("The result appears here."))
        button.click(loading_html, None, result, show_progress="hidden").then(
            lambda f, s, c: identify(predictor, f, s, c), [files, snapshot, country], result, show_progress="hidden"
        )
    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading the model on {device} ...", flush=True)
    predictor = load_predictor(PROCESSED_DIR, MODELS_DIR / "bioclip-2", device, MODELS_DIR / "linear_head.npz")
    build_ui(predictor).launch(server_name="127.0.0.1", server_port=args.port, max_file_size="20mb", **LOOK)


if __name__ == "__main__":
    main()
