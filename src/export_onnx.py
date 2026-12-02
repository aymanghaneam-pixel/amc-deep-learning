"""Export the trained checkpoint to ONNX and verify it against PyTorch."""

import argparse

import numpy as np
import onnxruntime as ort
import torch

from src.data import make_loaders
from src.model import CNN_BiLSTM_Attention_NoBN_NoDrop

INPUT_NAMES = ["iq", "snr"]
OUTPUT_NAMES = ["logits"]


def load_model(checkpoint):
    model = CNN_BiLSTM_Attention_NoBN_NoDrop()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def export_onnx(model, output_path):
    # Dummy batch of 2 (not 1) so the exporter keeps the batch size dynamic.
    dummy_iq = torch.randn(2, 2, 1024)
    dummy_snr = torch.randn(2, 1)
    try:
        batch = torch.export.Dim("batch")
        torch.onnx.export(
            model,
            (dummy_iq, dummy_snr),
            output_path,
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_shapes=({0: batch}, {0: batch}),
            external_data=False,
            dynamo=True,
        )
        print("Exported with the dynamo exporter.")
    except Exception as err:
        print(f"Dynamo exporter failed ({type(err).__name__}); using the legacy exporter.")
        torch.onnx.export(
            model,
            (dummy_iq, dummy_snr),
            output_path,
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes={
                "iq": {0: "batch"},
                "snr": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        print("Exported with the legacy exporter.")


def verify(model, onnx_path):
    """Compare ONNX Runtime and PyTorch outputs on random inputs."""
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for batch_size in (1, 16):
        iq = torch.randn(batch_size, 2, 1024)
        snr = torch.randn(batch_size, 1)
        with torch.no_grad():
            expected = model(iq, snr).numpy()
        got = session.run(None, {"iq": iq.numpy(), "snr": snr.numpy()})[0]
        diff = np.abs(expected - got).max()
        print(f"batch={batch_size}: max abs diff = {diff:.2e}")
        assert diff < 1e-3, "ONNX output differs from PyTorch"


def verify_on_data(model, onnx_path, data_path, n_batches=8):
    """Check that both models predict the same class on real test samples."""
    _, _, test_loader = make_loaders(data_path, batch_size=128)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    agree = total = 0
    for i, (iq, _, snr_norm, _) in enumerate(test_loader):
        if i == n_batches:
            break
        snr = snr_norm.float().view(-1, 1)
        with torch.no_grad():
            torch_pred = model(iq, snr).argmax(dim=1).numpy()
        onnx_pred = session.run(None, {"iq": iq.numpy(), "snr": snr.numpy()})[0].argmax(axis=1)
        agree += int((torch_pred == onnx_pred).sum())
        total += len(torch_pred)
    print(f"Prediction agreement on {total} real test samples: {agree / total:.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="checkpoints/CNN_BiLSTM_Attention_NoBN_NoDrop.pth"
    )
    parser.add_argument("--output", default="checkpoints/amc_model.onnx")
    parser.add_argument("--data", help="optional .hdf5 path for a real-data check")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    export_onnx(model, args.output)
    verify(model, args.output)
    if args.data:
        verify_on_data(model, args.output, args.data)


if __name__ == "__main__":
    main()