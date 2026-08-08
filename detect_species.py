import os
import re
import csv
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import (
    TARGET_SPECIES_NORMALIZED,
    ARIA_COLUMNS,
    BIRDNET_COLUMNS,
    DETECTION_CONF_THRESHOLD,
    DETECTIONS_DIR,
)

def normalize_species_name(name: str) -> str:
    """
    Normalise a raw species label to lowercase with spaces, stripping prefixes.

    ARIA's output occasionally includes a language prefix, e.g.:
        "en_Greater Flamingo"  →  "greater flamingo"
        "Greater_Flamingo"     →  "greater flamingo"
        "Hadada-ibis"          →  "hadada ibis"

    Matches the normalization in the official baseline's feature_builder.py.
    """
    if not name:
        return ""

    if "_" in name:
        parts = name.split("_", 1)
        if len(parts[0]) <= 3 and parts[0].isalpha() and parts[0].islower():
            name = parts[1]
    return name.lower().replace("-", " ").replace("_", " ").strip()


def is_target_species(species_raw: str) -> bool:
    """Return True if the raw species label resolves to one of our 3 targets."""
    return normalize_species_name(species_raw) in TARGET_SPECIES_NORMALIZED



def parse_aria_csv(csv_path: str, day_mapping: Optional[Dict[str, str]] = None) -> Tuple[List[dict], List[dict]]:
    """
    Parse a detection CSV produced by `aria-inference`.

    Real ARIA schema: File, Segment, Start, End, Species, Confidence, Method, Status

    Returns
    -------
    segments : list of dicts — one per unique (file, segment) row where
               Status == "success", regardless of whether a species was detected.
    detections : list of dicts — one per detected species in a segment, with
                 species_normalized added for downstream filtering.

    """
    from data_loader import compute_timestamp_sec

    FILE_COL = ARIA_COLUMNS["file"]
    SEG_COL = ARIA_COLUMNS["segment"]
    START_COL = ARIA_COLUMNS["start"]
    END_COL = ARIA_COLUMNS["end"]
    SPECIES_COL = ARIA_COLUMNS["species"]
    CONF_COL = ARIA_COLUMNS["confidence"]
    METHOD_COL = ARIA_COLUMNS["method"]
    STATUS_COL = ARIA_COLUMNS["status"]

    segment_map: Dict[tuple, dict] = {}
    detections: List[dict] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get(STATUS_COL, "").strip().lower() != "success":
                continue

            file_name = row.get(FILE_COL, "").strip()
            seg_id = row.get(SEG_COL, "0").strip()
            try:
                start = float(row.get(START_COL, 0))
                end = float(row.get(END_COL, 0))
            except ValueError:
                continue

            filename_base = Path(file_name).name
            ts = compute_timestamp_sec(filename_base, day_mapping=day_mapping)
            # abs_start_sec accounts for position of segment within the file
            abs_ts = ts + start if ts is not None else None
            seg_key = (file_name, seg_id, start, end)

            if seg_key not in segment_map:
                segment_map[seg_key] = {
                    "file": file_name,
                    "filename": filename_base,
                    "segment": seg_id,
                    "start": start,
                    "end": end,
                    "duration": max(end - start, 0.0),
                    "timestamp_sec": abs_ts,
                    "key": seg_key,
                }

            species_raw = row.get(SPECIES_COL, "").strip()
            if not species_raw or species_raw == "NO_PREDICTION":
                continue

            try:
                confidence = float(row.get(CONF_COL, 0))
            except ValueError:
                continue

            detections.append({
                "file": file_name,
                "filename": filename_base,
                "segment": seg_id,
                "start": start,
                "end": end,
                "species_raw": species_raw,
                "species_common_name": normalize_species_name(species_raw),
                "confidence": confidence,
                "method": row.get(METHOD_COL, "").strip(),
                "timestamp_sec": abs_ts,
                "segment_key": seg_key,
            })

    return list(segment_map.values()), detections


def parse_birdnet_csv(csv_path: str, day_mapping: Optional[Dict[str, str]] = None) -> Tuple[List[dict], List[dict]]:
    """
    Parse a detection CSV produced by `aria-inference-birdnet`.

    BirdNET schema: Start (s), End (s), Scientific name, Common name, Confidence, File

    Returns (segments, detections) in the same format as parse_aria_csv() so the
    rest of the pipeline is detector-agnostic.
    """
    from data_loader import compute_timestamp_sec

    START_COL = BIRDNET_COLUMNS["start"]
    END_COL = BIRDNET_COLUMNS["end"]
    COMMON_COL = BIRDNET_COLUMNS["common_name"]
    CONF_COL = BIRDNET_COLUMNS["confidence"]
    FILE_COL = BIRDNET_COLUMNS["file"]

    segment_map: Dict[tuple, dict] = {}
    detections: List[dict] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = row.get(FILE_COL, "").strip()
            try:
                start = float(row.get(START_COL, 0))
                end = float(row.get(END_COL, 0))
            except ValueError:
                continue

            filename_base = Path(file_name).name
            ts = compute_timestamp_sec(filename_base, day_mapping=day_mapping)
            abs_ts = ts + start if ts is not None else None
            seg_key = (file_name, "0", start, end)

            if seg_key not in segment_map:
                segment_map[seg_key] = {
                    "file": file_name,
                    "filename": filename_base,
                    "segment": "0",
                    "start": start,
                    "end": end,
                    "duration": max(end - start, 0.0),
                    "timestamp_sec": abs_ts,
                    "key": seg_key,
                }

            common_raw = row.get(COMMON_COL, "").strip()
            if not common_raw:
                continue
            try:
                confidence = float(row.get(CONF_COL, 0))
            except ValueError:
                continue

            detections.append({
                "file": file_name,
                "filename": filename_base,
                "segment": "0",
                "start": start,
                "end": end,
                "species_raw": common_raw,
                "species_common_name": normalize_species_name(common_raw),
                "confidence": confidence,
                "method": "birdnet",
                "timestamp_sec": abs_ts,
                "segment_key": seg_key,
            })

    return list(segment_map.values()), detections


def filter_to_targets(detections_df: pd.DataFrame,
                      threshold: float = DETECTION_CONF_THRESHOLD) -> pd.DataFrame:
    """
    Keep only rows where a TARGET species was detected above threshold.
    Works on a DataFrame with species_common_name (normalized) and confidence columns.
    """
    mask = (
        detections_df["species_common_name"].isin(TARGET_SPECIES_NORMALIZED)
        & (detections_df["confidence"] >= threshold)
    )
    return detections_df.loc[mask].reset_index(drop=True)


def detections_to_dataframe(detections: List[dict]) -> pd.DataFrame:
    """Convert the list of detection dicts (from parse_aria_csv) to a DataFrame."""
    if not detections:
        return pd.DataFrame(columns=[
            "file", "filename", "segment", "start", "end",
            "species_raw", "species_common_name", "confidence",
            "method", "timestamp_sec", "segment_key",
        ])
    return pd.DataFrame(detections)


def run_aria_detector(audio_dir: str, output_csv: str, species_filter=None, model_dir: str = "models"):
    """
    Runs the ARIA ensemble detector over every clip in `audio_dir` and writes
    a detections CSV with the real ARIA schema:
        File, Segment, Start, End, Species, Confidence, Method, Status
    """
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    import aria_inference

    # Resolve inference function across package versions
    if hasattr(aria_inference, "run_full_inference"):
        fn = aria_inference.run_full_inference
    elif hasattr(aria_inference, "run_inference"):
        fn = aria_inference.run_inference
    else:
        from aria_inference.ensemble import run_full_inference as fn

    # Ensure required model assets are downloaded if model_store helper exists
    if hasattr(aria_inference, "ensure_model_assets"):
        try:
            aria_inference.ensure_model_assets(Path(model_dir), download=True)
        except Exception as e:
            print(f"[run_aria_detector] Note on model download: {e}")

    try:
        fn(input_path=Path(audio_dir), output_csv=Path(output_csv), model_dir=Path(model_dir))
    except TypeError:
        try:
            fn(Path(audio_dir), Path(output_csv), Path(model_dir))
        except TypeError:
            fn(audio_dir, output_csv)

#faster then ARIA and uses less memory
def run_birdnet_detector(audio_dir: str, output_csv: str, species_filter=None, model_dir: str = "models"):
    """
    Fallback / comparison detector using the customised BirdNET package.
    Output schema: Start (s), End (s), Scientific name, Common name, Confidence, File
    """
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    import aria_inference_birdnet
    
    if hasattr(aria_inference_birdnet, "run_detection"):
        fn = aria_inference_birdnet.run_detection
    elif hasattr(aria_inference_birdnet, "run_inference"):
        fn = aria_inference_birdnet.run_inference
    else:
        from aria_inference_birdnet.detector import run_detection as fn

    if hasattr(aria_inference_birdnet, "ensure_birdnet_assets"):
        try:
            aria_inference_birdnet.ensure_birdnet_assets(Path(model_dir), download=True)
        except Exception as e:
            print(f"[run_birdnet_detector] Note on model download: {e}")

    try:
        fn(input_path=Path(audio_dir), output_csv=Path(output_csv), model_dir=Path(model_dir))
    except TypeError:
        try:
            fn(Path(audio_dir), Path(output_csv), Path(model_dir))
        except TypeError:
            fn(audio_dir, output_csv)



def detect_single_clip(audio_path: str, filename: str,
                       detector: str = "aria",
                       day_mapping: Optional[Dict[str, str]] = None) -> List[dict]:
    """
    Run the detector on a SINGLE audio file and return raw detection rows.

    This is the building block for `download_and_process_incrementally` --
    download one clip, call this, delete the clip, accumulate results.

    Returns a list of detection dicts (same format as parse_aria_csv output).
    Empty list = no detections in this clip (could be silence, no bird, etc.).
    """
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_out:
        tmp_csv = os.path.join(tmp_out, "det.csv")
        clip_dir = os.path.dirname(audio_path)

        try:
            if detector == "aria":
                run_aria_detector(clip_dir, tmp_csv)
            else:
                run_birdnet_detector(clip_dir, tmp_csv)
        except Exception as e:
            print(f"[detect_single_clip] Warning: failed on {filename}: {e}")
            return []

        if not os.path.exists(tmp_csv):
            return []

        try:
            if detector == "aria":
                _, dets = parse_aria_csv(tmp_csv, day_mapping=day_mapping)
            else:
                _, dets = parse_birdnet_csv(tmp_csv, day_mapping=day_mapping)
        except Exception as e:
            print(f"[detect_single_clip] Warning: failed parsing {filename}: {e}")
            return []

        # Tag the filename from the actual file, not whatever the detector wrote
        for d in dets:
            d["filename"] = filename
        return dets


def detect_aviary(aviary_id: str, audio_dir: str,
                  detector: str = "aria",
                  day_mapping: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Full stage-1 entry point for one aviary (BATCH mode -- audio already on disk).

    Runs the detector over the whole audio_dir, parses the real ARIA/BirdNET
    schema, and returns a DataFrame of TARGET-species detections only.
    """
    out_csv = os.path.join(DETECTIONS_DIR, f"{aviary_id}_detections.csv")
    os.makedirs(DETECTIONS_DIR, exist_ok=True)

    if detector == "aria":
        run_aria_detector(audio_dir, out_csv)
        _, dets = parse_aria_csv(out_csv, day_mapping=day_mapping)
    else:
        run_birdnet_detector(audio_dir, out_csv)
        _, dets = parse_birdnet_csv(out_csv, day_mapping=day_mapping)

    df = detections_to_dataframe(dets)
    df["aviary_id"] = aviary_id
    return filter_to_targets(df)
