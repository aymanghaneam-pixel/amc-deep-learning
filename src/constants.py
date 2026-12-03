"""Constants shared by training, evaluation and serving (no heavy imports)."""

SIGNAL_LENGTH = 1024  # samples per I/Q frame

# SNR in RadioML 2018.01A takes 26 evenly spaced values from -20 to +30 dB.
# Their mean is 5 and std is 15; used for z-score normalization of the SNR.
SNR_MEAN = 5.0
SNR_STD = 15.0
SNR_MIN_DB = -20.0
SNR_MAX_DB = 30.0

# Official class order of RadioML 2018.01A (classes-fixed.json)
CLASS_NAMES = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK",
    "16QAM", "32QAM", "64QAM", "128QAM", "256QAM",
    "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK",
]