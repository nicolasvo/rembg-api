"""
Side-by-side comparison of rembg models.

Run:
  uv run --with "rembg[cpu]==2.0.75" --with gradio --with pillow \
    /Users/nico/zzz/rembg-api/dev/compare.py

First launch downloads each model into ~/.u2net (birefnet is ~880 MB).
"""
import io
import time

import gradio as gr
from PIL import Image
from rembg import new_session, remove

MODELS = [
    "u2net",
    "isnet-general-use",
    "birefnet-general",
    "bria-rmbg",
]

_sessions: dict[str, object] = {}


def session_for(name: str):
    if name not in _sessions:
        _sessions[name] = new_session(name)
    return _sessions[name]


def run_one(name: str, img: Image.Image, alpha_matting: bool, fg_threshold: int, erode_size: int):
    session = session_for(name)  # creation cost excluded from timing
    kwargs = dict(
        session=session,
        alpha_matting=alpha_matting,
        alpha_matting_foreground_threshold=fg_threshold,
        alpha_matting_erode_size=erode_size,
    )
    # discarded warm-up: fills ORT/pymatting caches so the timed call measures steady-state inference
    remove(img, **kwargs)
    t0 = time.perf_counter()
    out = remove(img, **kwargs)
    elapsed = time.perf_counter() - t0
    img_out = out if isinstance(out, Image.Image) else Image.open(io.BytesIO(out))
    return img_out, elapsed


def compare(img: Image.Image, models: list[str], alpha_matting: bool, fg_threshold: int, erode_size: int):
    flat: list = []
    if img is None:
        for _ in MODELS:
            flat += [None, ""]
        return flat
    for name in MODELS:
        if name not in models:
            flat += [None, "_skipped_"]
            continue
        try:
            img_out, elapsed = run_one(name, img, alpha_matting, fg_threshold, erode_size)
            flat += [img_out, f"**{elapsed:.2f} s**"]
        except Exception as e:
            flat += [None, f"_error: {e}_"]
    return flat


with gr.Blocks(title="rembg model comparison") as demo:
    gr.Markdown("# rembg model comparison")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="input")
            picked = gr.CheckboxGroup(MODELS, value=MODELS, label="models")
            alpha_matting = gr.Checkbox(value=True, label="alpha_matting")
            fg = gr.Slider(0, 255, value=30, step=1, label="alpha_matting_foreground_threshold")
            erode = gr.Slider(0, 50, value=0, step=1, label="alpha_matting_erode_size")
            run = gr.Button("compare", variant="primary")
        with gr.Column(scale=3):
            with gr.Row():
                outs: list = []
                for m in MODELS:
                    with gr.Column():
                        img_c = gr.Image(label=m, type="pil")
                        time_c = gr.Markdown("")
                        outs += [img_c, time_c]
    run.click(compare, [inp, picked, alpha_matting, fg, erode], outs)

if __name__ == "__main__":
    demo.launch()
