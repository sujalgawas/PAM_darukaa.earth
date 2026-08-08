HF_DATASET_ID = "Emreargin/BioDCASE2026_Bird_Counting"

TARGET_SPECIES = [
    "Greater Flamingo",
    "Red-billed Quelea",
    "Hadada Ibis",
]

# Normalized (lowercase, hyphens→spaces) versions used for matching ARIA output
TARGET_SPECIES_NORMALIZED = {
    "greater flamingo",
    "red billed quelea",
    "hadada ibis",
}

# scientific names, useful for filtering detector output against
# metadata/eval_species_list.csv or ground_truth.csv common_name/scientific_name columns
SCIENTIFIC_NAMES = {
    "Greater Flamingo": "Phoenicopterus roseus",
    "Red-billed Quelea": "Quelea quelea",
    "Hadada Ibis": "Bostrychia hagedash",
    "Pied Avocet": "Recurvirostra avosetta",  # optional 4th target, not scored on main leaderboard
}

# Which dev aviaries are relevant to which target species (from the dataset card).
# All 6 dev aviaries are needed -- every aviary has >=1 of our 3 targets.
DEV_AVIARY_TARGETS = {
    "dev_aviary_1": ["Red-billed Quelea"],
    "dev_aviary_2": ["Greater Flamingo", "Hadada Ibis"],
    "dev_aviary_3": ["Red-billed Quelea"],
    "dev_aviary_4": ["Greater Flamingo", "Hadada Ibis"],
    "dev_aviary_5": ["Greater Flamingo"],
    "dev_aviary_6": ["Greater Flamingo"],
}

# Eval aviaries -- these are processed at final inference time only, incrementally,
# to avoid ever holding the full ~250GB eval set on disk at once.
EVAL_AVIARIES = [f"eval_aviary_{i}" for i in range(1, 11)]

#sanity check
DEV_AVIARY_POPULATIONS = {
    ("dev_aviary_1", "Red-billed Quelea"): 153,
    ("dev_aviary_2", "Greater Flamingo"): 107,
    ("dev_aviary_2", "Hadada Ibis"): 6,
    ("dev_aviary_3", "Red-billed Quelea"): 61,
    ("dev_aviary_4", "Greater Flamingo"): 161,
    ("dev_aviary_4", "Hadada Ibis"): 4,
    ("dev_aviary_5", "Greater Flamingo"): 52,
    ("dev_aviary_6", "Greater Flamingo"): 52,
}

# ARIA output schema
ARIA_COLUMNS = {
    "file": "File",          # full path or relative path to the audio file
    "segment": "Segment",    # segment index within the file
    "start": "Start",        # start time in seconds (within the audio file)
    "end": "End",            # end time in seconds (within the audio file)
    "species": "Species",    # species label (may have prefix like "en_Greater Flamingo")
    "confidence": "Confidence",
    "method": "Method",      # detector method name
    "status": "Status",      # "success" or error string -- filter to "success" only
}

#BirdNet output schema
BIRDNET_COLUMNS = {
    "start": "Start (s)",
    "end": "End (s)",
    "scientific_name": "Scientific name",
    "common_name": "Common name",
    "confidence": "Confidence",
    "file": "File",
}

AUDIO_SR = 48000
CLIP_SECONDS = 3.0

DETECTION_CONF_THRESHOLD = 0.5

HIGH_CONF_THRESHOLD = 0.70

BOUT_GAP_SECONDS = 6.0

MAAD_ENABLED = True  # set False to skip MAAD (faster, fewer features)

DEFAULT_SPECIES_BANDS = {
    "greater flamingo": (300.0, 5000.0),
    "red billed quelea": (500.0, 6500.0),
    "hadada ibis":       (300.0, 3000.0),
}

NARROW_SPECIES_BANDS = {
    "greater flamingo": (300.0, 2500.0),
    "red billed quelea": (2000.0, 8000.0),
    "hadada ibis":       (300.0, 1800.0),
}

# ── Disk management ──
# With only ~50GB free disk, we must never hold all audio at once.
# These constants control the incremental downloader's batching behaviour.
MAX_DISK_GB = 45            # hard ceiling: abort download if free disk < this
BATCH_SIZE_CLIPS = 500      # number of clips to download, process, then delete in one go
WARN_DISK_GB = 10           # warn user when free disk falls below this

# ── Fast / sampled processing ──
# When --fast is used, only sample a fraction of clips per aviary and run
# batch detection (one model load per aviary, not per clip → 10-20× faster).
# Detection counts are then scaled by 1/CLIP_SAMPLE_RATIO for calibration.
CLIP_SAMPLE_RATIO = 0.12    # sample 12% of clips (~1500 per aviary of ~12600)
SAMPLED_BATCH_SIZE = 500    # download this many sampled clips at a time before batch-detecting

# Data directories 
RAW_AUDIO_ROOT = "data/raw"          # downloaded aviary audio (deleted after feature extraction in disk-safe mode)
DETECTIONS_DIR = "data/detections"   # stage 1 output: per-clip species detections
FEATURES_DIR = "data/features"       # stage 2 output: per-aviary feature table
MODELS_DIR = "models"                # fitted regression models (persisted for eval reuse)
AVIARY_CONFIG_PATH = "data/aviary_config.json"  # day-key → date mapping from HF repo
