.PHONY: dev

dev:
	uv run --with 'rembg[cpu]==2.0.75' --with gradio --with pillow dev/compare.py
