FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY client/requirements.txt /app/requirements.txt
RUN sed -i 's/+cpu/+cu121/g' /app/requirements.txt && \
    sed -i 's|https://download.pytorch.org/whl/cpu|https://download.pytorch.org/whl/cu121|g' /app/requirements.txt && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY model /app/model
COPY common /app/common
COPY config.yaml /app/config.yaml
COPY client/client.py /app/client.py
COPY scripts /app/scripts

CMD ["python", "client.py"]
