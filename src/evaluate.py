"""Evaluate a trained checkpoint on the held-out test split."""

import argparse

import numpy as np
import torch
from tqdm import tqdm

from src.data import make_loaders
from src.model import CNN_BiLSTM_Attention_NoBN_NoDrop


def evaluate(model, loader, device):
    """Return (predictions, labels, snr_db) for every sample in the loader."""
    model.eval()
    all_preds, all_labels, all_snrs = [], [], []
    with torch.no_grad():
        for inputs, labels, snr_norm, snr_db in tqdm(loader, desc="Evaluating"):
            inputs = inputs.to(device, dtype=torch.float32)
            snr_norm = snr_norm.to(device, dtype=torch.float32)
            preds = model(inputs, snr_norm).argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())
            all_snrs.append(snr_db.numpy())
    return (
        np.concatenate(all_preds),
        np.concatenate(all_labels),
        np.concatenate(all_snrs),
    )


def report(preds, labels, snrs):
    overall = np.mean(preds == labels)
    print("=" * 50)
    print(f"GLOBAL TEST ACCURACY = {overall:.4f} ({overall * 100:.2f}%)")
    print("=" * 50)
    print("Accuracy per SNR (dB):")
    for snr in sorted(np.unique(snrs)):
        mask = snrs == snr
        acc = np.mean(preds[mask] == labels[mask])
        print(f"  SNR = {snr:5.1f} dB | Acc = {acc:.4f} ({acc * 100:.1f}%)")
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="path to the RadioML .hdf5 file")
    parser.add_argument(
        "--checkpoint", default="checkpoints/CNN_BiLSTM_Attention_NoBN_NoDrop.pth"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN_BiLSTM_Attention_NoBN_NoDrop().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)

    _, _, test_loader = make_loaders(args.data, batch_size=args.batch_size)
    preds, labels, snrs = evaluate(model, test_loader, device)
    report(preds, labels, snrs)


if __name__ == "__main__":
    main()