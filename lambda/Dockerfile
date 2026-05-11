FROM public.ecr.aws/lambda/python:3.13

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN dnf install -y mesa-libGL && dnf clean all

COPY requirements.txt ${LAMBDA_TASK_ROOT}
RUN uv pip install --system --no-cache -r ${LAMBDA_TASK_ROOT}/requirements.txt

RUN mkdir -p ${LAMBDA_TASK_ROOT}/.u2net && \
    curl -fsSL -o ${LAMBDA_TASK_ROOT}/.u2net/bria-rmbg.onnx \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx
COPY lambda_function.py image.py ${LAMBDA_TASK_ROOT}

ENV NUMBA_CACHE_DIR=/tmp \
    U2NET_HOME=/var/task/.u2net \
    MODEL_CHECKSUM_DISABLED=1

CMD [ "lambda_function.lambda_handler" ]
