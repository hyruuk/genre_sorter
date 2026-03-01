"""Feature extraction configuration and constants."""

FEATURE_VERSION = 2  # bumped: added PANNs embedding support
EXPECTED_SR = 44100

# Number of MFCC coefficients
N_MFCC = 20
# Number of mel bands
N_MELS = 128
# Number of chroma bins
N_CHROMA = 12
# Number of spectral contrast bands
N_CONTRAST = 7
# Number of tonnetz dimensions
N_TONNETZ = 6

# Summary statistics applied to each feature time series
SUMMARY_STATS = ("mean", "std", "min", "max")
N_STATS = len(SUMMARY_STATS)

# Feature dimensions breakdown:
# MFCCs: 20 * 3 (orig + delta + delta2) * 4 stats = 240
# Mel spectrogram: 128 bands * 2 stats (mean, std only — too many for 4) → actually 128 * 4 would be 512
#   → We use mean+std for mel to keep dimensions reasonable: 128 * 2 = 256
# Chroma: 12 * 2 (mean, std) = 24  (but plan says 24 with 4 stats? 12*4=48 is too many, plan says 24)
#   → Plan: chroma (24) → 12 * 2 = 24 (mean, std)
# Spectral contrast: 7 * 2 = 14  (plan says 14 → 7 * 2)
# Tonnetz: 6 * 2 = 12  (plan says 12 → 6 * 2)
# Spectral centroid: 4 stats = 4  (plan says spectral (8) → centroid(4) + rolloff(4))
# Spectral rolloff: 4 stats = 4
# ZCR: 2 stats (mean, std) = 2
# Tempo: 1
# RMS: 2 stats (mean, std) = 2

# Total = 240 + 256 + 24 + 14 + 12 + 4 + 4 + 2 + 1 + 2 = 559
FEATURE_DIM_LIBROSA = 559

# PANNs Cnn14 embedding dimension
PANNS_DIM = 2048

# Combined: librosa + PANNs
FEATURE_DIM_COMBINED = FEATURE_DIM_LIBROSA + PANNS_DIM  # 2607

# Default (set dynamically based on whether PANNs is enabled)
FEATURE_DIM = FEATURE_DIM_LIBROSA


def build_feature_names():
    """Build ordered list of feature names matching the extraction order."""
    names = []

    # MFCCs + deltas + delta-deltas (mean, std, min, max)
    for order, label in enumerate(["mfcc", "mfcc_delta", "mfcc_delta2"]):
        for i in range(N_MFCC):
            for stat in SUMMARY_STATS:
                names.append(f"{label}_{i}_{stat}")

    # Mel spectrogram (mean, std only)
    for i in range(N_MELS):
        for stat in ("mean", "std"):
            names.append(f"mel_{i}_{stat}")

    # Chroma (mean, std)
    for i in range(N_CHROMA):
        for stat in ("mean", "std"):
            names.append(f"chroma_{i}_{stat}")

    # Spectral contrast (mean, std)
    for i in range(N_CONTRAST):
        for stat in ("mean", "std"):
            names.append(f"contrast_{i}_{stat}")

    # Tonnetz (mean, std)
    for i in range(N_TONNETZ):
        for stat in ("mean", "std"):
            names.append(f"tonnetz_{i}_{stat}")

    # Spectral centroid (mean, std, min, max)
    for stat in SUMMARY_STATS:
        names.append(f"centroid_{stat}")

    # Spectral rolloff (mean, std, min, max)
    for stat in SUMMARY_STATS:
        names.append(f"rolloff_{stat}")

    # ZCR (mean, std)
    for stat in ("mean", "std"):
        names.append(f"zcr_{stat}")

    # Tempo
    names.append("tempo")

    # RMS (mean, std)
    for stat in ("mean", "std"):
        names.append(f"rms_{stat}")

    return names


FEATURE_NAMES = build_feature_names()
assert len(FEATURE_NAMES) == FEATURE_DIM_LIBROSA, (
    f"Feature name count {len(FEATURE_NAMES)} != expected {FEATURE_DIM_LIBROSA}"
)


def build_combined_feature_names():
    """Feature names for librosa + PANNs combined vector."""
    names = build_feature_names()
    for i in range(PANNS_DIM):
        names.append(f"panns_{i}")
    return names
