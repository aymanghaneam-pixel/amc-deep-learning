# Automatic Modulation Classification with a CNN–BiLSTM–Attention Network

Deep learning model that identifies the modulation type of a radio signal from raw I/Q samples, packaged as a containerized REST API.

- **Task:** classify 24 modulation types from 1024-sample I/Q frames (RadioML 2018.01A, SNR from −20 dB to +30 dB)
- **Model:** 3 × Conv1D → BiLSTM → multi-head self-attention → global average pooling → SNR fusion → MLP (~1.1M parameters)
- **Pipeline:** PyTorch → ONNX → ONNX Runtime → FastAPI → Docker (image ≈ 430 MB, no PyTorch needed at inference time)

This repository is the engineering companion of my Master's thesis (Istinye University). The original training notebook is kept in `notebooks/`; the rest of the code is a modular, tested re-implementation that reproduces the thesis results exactly.

## Results

Evaluated on a held-out test split of 255,591 frames (80/10/10 random split, seed 42).

**Overall test accuracy: 63.51%**

| SNR | Accuracy |
|---:|---:|
| −20 dB | 4.0% |
| −10 dB | 15.4% |
| 0 dB | 57.7% |
| +10 dB | 97.1% |
| +18 dB | 98.6% |
| +30 dB | 98.4% |

Accuracy is dominated by SNR: the model is near-perfect above ~10 dB and degrades quickly below 0 dB, where many modulations are nearly indistinguishable from noise. Full per-SNR results are printed by `python -m src.evaluate` (see below). The ablation study and comparison with published work are in the thesis.

## Quick start (Docker)

```bash
docker build -t amc-api .
docker run --rm -p 8000:8000 amc-api
```

Interactive API documentation is then available at <http://127.0.0.1:8000/docs>.

Classify the example signal included in the repository (on Windows use `curl.exe`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```

Response:

```json
{
  "modulation": "QPSK",
  "class_index": 4,
  "confidence": 1.0,
  "top3": [
    {"modulation": "QPSK", "probability": 1.0},
    {"modulation": "OQPSK", "probability": 0.0},
    {"modulation": "FM", "probability": 0.0}
  ]
}
```

### API

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check; reports whether the model is loaded |
| `POST /predict` | Classify one frame |

`POST /predict` body:

```json
{
  "iq": [[/* 1024 I values */], [/* 1024 Q values */]],
  "snr_db": 30.0
}
```

- `iq` must have shape `(2, 1024)`; values are passed to the model **without normalization**, exactly as in training.
- `snr_db` must be between −20 and 30. Malformed requests are rejected with HTTP 422.

## Run locally

Requires Python 3.10+. Install PyTorch first, following the selector at <https://pytorch.org/get-started/locally/> (choose the build matching your hardware), then:

```bash
pip install -r requirements.txt
```

Download the RadioML 2018.01A dataset (`GOLD_XYZ_OSC.0001_1024.hdf5`) from [DeepSig](https://www.deepsig.ai/datasets) (check the dataset terms there), then:

```bash
# Reproduce the thesis test accuracy with the saved checkpoint
python -m src.evaluate --data path/to/GOLD_XYZ_OSC.0001_1024.hdf5

# Export the checkpoint to ONNX and verify it against PyTorch
python -m src.export_onnx --data path/to/GOLD_XYZ_OSC.0001_1024.hdf5

# Serve the API without Docker
uvicorn src.api:app --reload
```

The ONNX export is validated numerically: maximum logit difference vs. PyTorch below 3e-4, and 100% prediction agreement on 1,024 real test frames.

## Repository layout

```
src/
  model.py        CNN–BiLSTM–Attention architecture
  data.py         HDF5 dataset and reproducible train/val/test split
  evaluate.py     Test-set evaluation with per-SNR accuracy
  export_onnx.py  PyTorch → ONNX export and verification
  api.py          FastAPI service (ONNX Runtime)
  constants.py    Values shared by training and serving
checkpoints/      Trained weights (.pth) and exported model (.onnx)
examples/         Sample API request
notebooks/        Original thesis training notebook
Dockerfile        Slim inference image
```

## Limitations

- **The model needs the signal's SNR as an input.** It was trained with SNR fusion, so the API requires `snr_db`. In a real receiver the SNR must come from an estimator.
- **Single benchmark.** Trained and evaluated only on RadioML 2018.01A (synthetic channel effects). No claim is made about over-the-air generalization.
- **`confidence` is not calibrated.** It is the softmax output and can be high even at SNRs where the model is usually wrong.
- **Low-SNR accuracy is limited** (see the table above).
- **Training code is still the original notebook.** A modular training script is planned.

## Thesis and references

Master's thesis on automatic modulation classification, Istinye University. Manuscript in preparation.

Dataset: T. O'Shea, T. Roy, T. C. Clancy, "Over-the-Air Deep Learning Based Radio Signal Classification," *IEEE Journal of Selected Topics in Signal Processing*, 2018.

## Author

Ayman Ghaneam · [LinkedIn](https://www.linkedin.com/in/ayman-ghaneam-153b1a441) · aymanghaneam@gmail.com
