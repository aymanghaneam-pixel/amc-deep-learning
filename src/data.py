"""Dataset utilities for RadioML 2018.01A (HDF5 file)."""

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

# SNR in RadioML 2018.01A takes 26 evenly spaced values from -20 to +30 dB.
# Their mean is 5 and std is 15; used for z-score normalization of the SNR.
SNR_MEAN = 5.0
SNR_STD = 15.0


class HDF5Dataset(Dataset):
    """Reads I/Q frames, labels and SNR values from the RadioML HDF5 file.

    Each item is a tuple: (x, label, snr_normalized, snr_db)
        x              : (2, 1024) float32 tensor, raw I/Q (no normalization)
        label          : int64 class index in [0, 23]
        snr_normalized : (snr_db - SNR_MEAN) / SNR_STD
        snr_db         : original SNR in dB
    """

    def __init__(self, file_path, snr_mean=SNR_MEAN, snr_std=SNR_STD):
        self.file_path = file_path
        self.snr_mean = snr_mean
        self.snr_std = snr_std
        self._file = None  # opened lazily, once per process
        with h5py.File(self.file_path, "r") as f:
            self.length = f["X"].shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self._file is None:
            self._file = h5py.File(self.file_path, "r")
        x = self._file["X"][idx]  # (1024, 2)
        y = self._file["Y"][idx]  # (24,) one-hot
        z = self._file["Z"][idx]  # SNR in dB

        x = torch.tensor(x, dtype=torch.float32).permute(1, 0)  # (2, 1024)
        label = torch.tensor(np.argmax(y), dtype=torch.long)
        snr_db = float(np.squeeze(z))
        snr_norm = (snr_db - self.snr_mean) / self.snr_std
        return x, label, snr_norm, snr_db


def make_splits(dataset, train_frac=0.8, val_frac=0.1, seed=42):
    """Split into train/val/test exactly as in the thesis notebook.

    The notebook called torch.manual_seed(42) and then random_split with the
    default global generator. We repeat that on purpose, so the saved
    checkpoint is evaluated on frames it never saw during training.
    """
    total = len(dataset)
    train_len = int(train_frac * total)
    val_len = int(val_frac * total)
    test_len = total - train_len - val_len
    torch.manual_seed(seed)
    return random_split(dataset, [train_len, val_len, test_len])


def make_loaders(file_path, batch_size=32, num_workers=0):
    dataset = HDF5Dataset(file_path)
    train_ds, val_ds, test_ds = make_splits(dataset)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader