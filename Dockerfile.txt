FROM python:3.12-slim

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/__init__.py src/__init__.py
COPY src/constants.py src/constants.py
COPY src/api.py src/api.py
COPY checkpoints/amc_model.onnx checkpoints/amc_model.onnx

ENV MODEL_PATH=checkpoints/amc_model.onnx

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]