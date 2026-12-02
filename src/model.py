"""CNN-BiLSTM-Attention model for automatic modulation classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSequenceAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        return attn_output


class CNN_BiLSTM_Attention_NoBN_NoDrop(nn.Module):
    """
    Inputs:
        x   : (batch, 2, 1024)  I/Q signal, raw (no normalization)
        snr : (batch, 1)        SNR in dB, normalized as (snr - 5) / 15
    Output:
        logits: (batch, 24)
    """

    def __init__(self, input_channels=2, num_classes=24, snr_dim=1):
        super().__init__()

        # CNN: extracts local patterns from the raw signal
        self.conv1 = nn.Conv1d(input_channels, 256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)

        # BiLSTM: models the sequence in both directions
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            batch_first=True,
            bidirectional=True,
        )

        # Attention: lets each time step look at all the others
        self.attention = MultiHeadSequenceAttention(embed_dim=256, num_heads=8)

        # Classifier head
        self.fc1 = nn.Linear(256 + snr_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x, snr):
        # (B, 2, 1024) -> (B, 256, 128)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)

        # (B, 256, 128) -> (B, 128, 256) -> BiLSTM -> (B, 128, 256)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)

        # Attention keeps the shape (B, 128, 256)
        x = self.attention(x)

        # Global average pooling over time: (B, 256)
        x = torch.mean(x, dim=1)

        # SNR fusion: (B, 256) + (B, 1) -> (B, 257)
        snr_input = snr.view(x.size(0), -1).float()
        x = torch.cat([x, snr_input], dim=1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)