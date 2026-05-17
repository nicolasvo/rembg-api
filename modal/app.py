import modal
from fastapi import Request

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "rembg[cpu]==2.0.75",
        "fastapi[standard]",
        "pillow",
        "opencv-python",
        "numpy",
    )
    .run_commands(
        "python -c \"from rembg import new_session; new_session('bria-rmbg')\""
    )
    .add_local_python_source("image", copy=True)
)

app = modal.App("rembg")


@app.cls(
    image=image,
    cpu=4,
    memory=4096,
    enable_memory_snapshot=True,
    scaledown_window=60,
)
class Rembg:
    @modal.enter(snap=True)
    def load(self):
        from rembg import new_session

        self.session = new_session("bria-rmbg")

    @modal.fastapi_endpoint(method="POST")
    async def remove_bg(self, request: Request):
        import base64
        import json
        import logging
        import os
        import tempfile

        from image import segment

        log = logging.getLogger("rembg")
        raw = await request.body()
        log.info("incoming: ct=%s len=%d preview=%r",
                 request.headers.get("content-type"), len(raw), raw[:120])
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as e:
            log.error("bad json: %s", e)
            return {"error": "invalid json", "detail": str(e)}

        image_b64 = payload.get("image") if isinstance(payload, dict) else None
        if not image_b64:
            return {"error": "missing 'image' field", "keys": list(payload.keys()) if isinstance(payload, dict) else None}

        with tempfile.TemporaryDirectory(dir="/tmp/") as tmpdir:
            input_path = os.path.join(tmpdir, "input.jpeg")
            output_path = os.path.join(tmpdir, "output.png")
            with open(input_path, "wb") as f:
                f.write(base64.b64decode(image_b64))
            segment(input_path, output_path, session=self.session)
            with open(output_path, "rb") as f:
                return {"image": base64.b64encode(f.read()).decode()}
