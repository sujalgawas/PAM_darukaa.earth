import json
import os
import re
import shutil
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

from config import (
    HF_DATASET_ID,
    DEV_AVIARY_TARGETS,
    EVAL_AVIARIES,
    RAW_AUDIO_ROOT,
    AVIARY_CONFIG_PATH,
    BATCH_SIZE_CLIPS,
    MAX_DISK_GB,
    WARN_DISK_GB,
    CLIP_SAMPLE_RATIO,
    SAMPLED_BATCH_SIZE,
)


def get_free_disk_gb(path: str = ".") -> float:
    """Return free disk space in GB for the filesystem containing `path`."""
    try:
        stat = shutil.disk_usage(path)
        return stat.free / (1024 ** 3)
    except Exception:
        return float("inf")  # can't measure -- assume OK


def check_disk_space(min_gb: float = WARN_DISK_GB, abort_gb: float = MAX_DISK_GB,
                     path: str = ".") -> float:
    """
    Check free disk space and warn/abort if too low.
    Returns current free GB.
    """
    free = get_free_disk_gb(path)
    if free < (abort_gb - MAX_DISK_GB + WARN_DISK_GB):
        # Only abort if critically low (< WARN_DISK_GB)
        pass
    if free < WARN_DISK_GB:
        print(f"[WARNING] Low disk space: {free:.1f}GB free (threshold: {WARN_DISK_GB}GB)")
    if free < min_gb:
        raise RuntimeError(
            f"Disk space critically low: {free:.1f}GB free. "
            f"Need at least {min_gb}GB. Free up space before continuing."
        )
    return free

def download_aviary_config(local_path: str = AVIARY_CONFIG_PATH) -> Optional[Dict]:
    """
    Download aviary_config.json from the HF repo.

    This file maps day keys (d1, d2, ...) to real calendar dates per aviary,
    enabling full datetime resolution from filename timestamps.

    Returns the loaded config dict, or None if the file doesn't exist in the repo.
    """
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    if os.path.exists(local_path):
        with open(local_path, "r") as f:
            return json.load(f)

    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id=HF_DATASET_ID,
            repo_type="dataset",
            filename="metadata/aviary_config.json",
        )

        import shutil as _sh
        _sh.copy2(path, local_path)
        with open(local_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[data_loader] aviary_config.json not available ({e}). "
              f"Timestamps will be relative (fine for bout detection).")
        return None


def load_aviary_day_mapping(aviary_id: str,
                             config: Optional[Dict] = None) -> Optional[Dict[str, str]]:
    """
    Extract the day_mapping for a specific aviary from aviary_config.json.

    Returns {"d1": "2025-01-01", "d2": "2025-01-02", ...} or None.
    """
    if config is None:
        if os.path.exists(AVIARY_CONFIG_PATH):
            with open(AVIARY_CONFIG_PATH, "r") as f:
                config = json.load(f)
        else:
            return None

    aviary_info = config.get(aviary_id, {})
    return aviary_info.get("day_mapping") or aviary_info.get("days") or None



# Regex for BioDCASE day-mapped filenames: rec_d1_19_05_02.500000.wav
_BIODCASE_RE = re.compile(
    r"rec_(d\d+)_(\d{1,2})_(\d{2})_(\d{2})(?:\.(\d{1,6}))?",
    re.IGNORECASE,
)
# Regex for full-date filenames: er_file_2025_04_15_19_05_02.500000.wav
_FULLDATE_RE = re.compile(
    r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})(?:\.(\d{1,6}))?",
)


def parse_filename_timestamp(filename: str,
                              day_mapping: Optional[Dict[str, str]] = None
                              ) -> Optional[datetime]:
    """
    Parse a datetime from a BioDCASE recording filename.

    Supports two conventions:
      1. BioDCASE day-mapped:  rec_d1_19_05_02.500000.wav
         Requires day_mapping = {"d1": "2025-01-01", ...}
      2. Full-date legacy:     er_file_2025_04_15_19_05_02.500000.wav

    Returns None if parsing fails.
    """
    m = _BIODCASE_RE.search(filename)
    if m:
        day_key = m.group(1)      # e.g. "d1"
        hour = int(m.group(2))
        minute = int(m.group(3))
        second = int(m.group(4))
        frac = m.group(5)
        microsecond = int(frac.ljust(6, "0")) if frac else 0

        if day_mapping:
            date_str = day_mapping.get(day_key)
            if date_str:
                try:
                    base = datetime.strptime(date_str, "%Y-%m-%d")
                    return base.replace(hour=hour, minute=minute,
                                        second=second, microsecond=microsecond)
                except ValueError:
                    pass

        return None

    # fall back to full-date format 
    m = _FULLDATE_RE.search(filename)
    if m:
        try:
            year, month, day, hour, minute, second = map(int, m.groups()[:6])
            frac = m.group(7)
            microsecond = int(frac.ljust(6, "0")) if frac else 0
            return datetime(year, month, day, hour, minute, second, microsecond)
        except ValueError:
            pass

    return None


def compute_timestamp_sec(filename: str,
                           day_mapping: Optional[Dict[str, str]] = None) -> Optional[float]:
    """
    Compute a float timestamp in seconds suitable for bout detection.

    Priority:
    1. If day_mapping available and filename matches BioDCASE format → absolute
       seconds since Unix epoch (full datetime precision).
    2. If no day_mapping but BioDCASE format → relative: day_index * 86400
       + HH*3600 + MM*60 + SS + frac. Day boundaries are preserved so d1 and
       d2 recordings don't get merged into the same bout.
    3. Full-date format → absolute seconds from epoch.
    4. Fallback → None (bout detection will be skipped for this clip).

    This is the canonical timestamp function used by both detect_species.py and
    feature_extraction.py.
    """
    # try BioDCASE format 
    m = _BIODCASE_RE.search(filename)
    if m:
        day_key = m.group(1)          # "d1", "d2", ...
        hour = int(m.group(2))
        minute = int(m.group(3))
        second = int(m.group(4))
        frac_str = m.group(5)
        frac = int(frac_str.ljust(6, "0")) / 1_000_000.0 if frac_str else 0.0
        time_of_day = hour * 3600.0 + minute * 60.0 + second + frac

        if day_mapping:
            date_str = day_mapping.get(day_key)
            if date_str:
                try:
                    base = datetime.strptime(date_str, "%Y-%m-%d")
                    dt = base.replace(hour=hour, minute=minute, second=second,
                                      microsecond=int(frac * 1_000_000))
                    return dt.timestamp()
                except ValueError:
                    pass

        try:
            day_index = int(day_key[1:]) - 1  # "d1" → 0, "d2" → 1
        except (ValueError, IndexError):
            day_index = 0
        return day_index * 86400.0 + time_of_day

    # try full-date format 
    dt = parse_filename_timestamp(filename, day_mapping=None)
    if dt is not None:
        return dt.timestamp()

    return None


def load_metadata(local_metadata_dir: str = None):
    """
    Load ground_truth.csv and recording_info.csv.

    If local_metadata_dir is given, reads from disk (already downloaded).
    Otherwise pulls the two small CSVs directly via hf_hub_download --
    these are tiny (KBs), safe to always download regardless of mode.
    """
    if local_metadata_dir:
        gt = pd.read_csv(os.path.join(local_metadata_dir, "ground_truth.csv"))
        info_path = os.path.join(local_metadata_dir, "recording_info.csv")
        info = pd.read_csv(info_path) if os.path.exists(info_path) else pd.DataFrame()
        return gt, info

    from huggingface_hub import hf_hub_download
    gt_path = hf_hub_download(repo_id=HF_DATASET_ID, repo_type="dataset",
                               filename="metadata/ground_truth.csv")
    gt = pd.read_csv(gt_path)

    try:
        info_path = hf_hub_download(repo_id=HF_DATASET_ID, repo_type="dataset",
                                     filename="metadata/recording_info.csv")
        info = pd.read_csv(info_path)
    except Exception:
        info = pd.DataFrame()

    return gt, info



def download_dev_aviaries(aviary_ids=None, local_dir=RAW_AUDIO_ROOT):
    """
    Download only the requested dev aviary subfolders (default: all 6).

    Total size for all 6 dev aviaries: ~35-45GB.
    With only 50GB free, calling this for more than 1 aviary at a time risks
    running out of space. Prefer `process_aviary_disk_safe()` instead.
    """
    from huggingface_hub import snapshot_download

    aviary_ids = aviary_ids or list(DEV_AVIARY_TARGETS.keys())
    patterns = [f"{a}/*" for a in aviary_ids] + ["metadata/*"]

    free = get_free_disk_gb()
    print(f"[data_loader] Free disk: {free:.1f}GB — downloading {len(aviary_ids)} aviary/ies")
    if free < 8.0:
        raise RuntimeError(
            f"Only {free:.1f}GB free — not enough to safely download even one aviary. "
            "Use process_aviary_disk_safe() instead."
        )

    path = snapshot_download(
        repo_id=HF_DATASET_ID,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=local_dir,
    )
    return path


def list_aviary_wav_files(aviary_id: str) -> List[str]:
    """
    List all .wav files in an aviary on the HF hub (without downloading).
    Returns a list of repo-relative file paths.
    """
    from huggingface_hub import list_repo_files
    all_files = list_repo_files(repo_id=HF_DATASET_ID, repo_type="dataset")
    return sorted(
        f for f in all_files
        if f.startswith(f"{aviary_id}/") and f.endswith(".wav")
    )


def stream_aviary_clips(aviary_id: str):
    """
    Yield (local_path, filename, aviary_id) for one aviary without downloading
    the whole dataset. Downloads one clip at a time and yields control so the
    caller can process and delete before the next download.
    """
    from huggingface_hub import hf_hub_download

    aviary_files = list_aviary_wav_files(aviary_id)
    print(f"[data_loader] {aviary_id}: {len(aviary_files)} .wav files to stream")

    for f in aviary_files:
        local_path = hf_hub_download(repo_id=HF_DATASET_ID, repo_type="dataset",
                                      filename=f)
        yield local_path, os.path.basename(f), aviary_id


def download_and_process_incrementally(aviary_id: str,
                                        process_fn: Callable,
                                        delete_after: bool = True,
                                        batch_size: int = BATCH_SIZE_CLIPS,
                                        resume_from: Optional[set] = None) -> List:
    """
    Disk-friendly pattern: download `batch_size` clips, run `process_fn` on each,
    then delete the raw audio before downloading the next batch.

    Parameters
    ----------
    aviary_id     : aviary to process
    process_fn    : callable(local_path, filename) → result dict/list
    delete_after  : if True, delete audio file immediately after processing
    batch_size    : number of clips per batch (controls peak disk usage)
    resume_from   : set of already-processed filenames to skip (for resuming)

    Returns list of all results from process_fn.
    """
    from huggingface_hub import hf_hub_download

    resume_from = resume_from or set()
    aviary_files = list_aviary_wav_files(aviary_id)

    # Filter already-processed files
    pending = [f for f in aviary_files if os.path.basename(f) not in resume_from]
    print(f"[data_loader] {aviary_id}: {len(pending)} clips to process "
          f"({len(aviary_files) - len(pending)} already done)")

    results = []
    batch_paths = []

    try:
        from tqdm.auto import tqdm
        iterable = tqdm(pending, desc=f"  {aviary_id}", unit="clip")
    except ImportError:
        iterable = pending

    for i, f in enumerate(iterable):
        check_disk_space(min_gb=2.0)  # abort if critically low

        local_path = hf_hub_download(repo_id=HF_DATASET_ID, repo_type="dataset",
                                      filename=f)
        filename = os.path.basename(f)
        batch_paths.append(local_path)

        try:
            result = process_fn(local_path, filename)
            if result is not None:
                results.append(result)
        except Exception as e:
            print(f"[data_loader] process_fn failed on {filename}: {e}")

        if delete_after and os.path.exists(local_path):
            os.remove(local_path)
            batch_paths = [p for p in batch_paths if p != local_path]

        if (i + 1) % 100 == 0:
            free = get_free_disk_gb()
            print(f"  [{aviary_id}] {i+1}/{len(pending)} clips — {free:.1f}GB free")

    return results

def process_aviary_disk_safe(aviary_id: str,
                              detector: str = "aria",
                              day_mapping: Optional[Dict[str, str]] = None,
                              detections_out_csv: str = None,
                              batch_size: int = BATCH_SIZE_CLIPS) -> pd.DataFrame:
    """
    End-to-end disk-safe processing for one aviary:
      1. List all clips on HF hub (no download yet)
      2. Download batch_size clips at a time
      3. Run species detection on each clip
      4. Delete raw audio immediately
      5. Append detections to CSV (resume-friendly)
      6. Return final detections DataFrame

    Peak disk usage: ~1-2GB at any time (batch_size × 280KB per clip).
    """
    from detect_species import detect_single_clip, filter_to_targets, detections_to_dataframe

    if detections_out_csv is None:
        os.makedirs("data/detections", exist_ok=True)
        detections_out_csv = f"data/detections/{aviary_id}_detections.csv"

    # Resume: load already-processed filenames
    resume_from = set()
    existing_rows = []
    if os.path.exists(detections_out_csv):
        try:
            existing_df = pd.read_csv(detections_out_csv)
            resume_from = set(existing_df["filename"].unique())
            existing_rows = existing_df.to_dict("records")
            print(f"[disk_safe] Resuming {aviary_id}: {len(resume_from)} files already processed")
        except Exception:
            pass

    all_dets = list(existing_rows)
    first_write = len(existing_rows) == 0

    def process_fn(local_path: str, filename: str):
        dets = detect_single_clip(local_path, filename, detector=detector,
                                   day_mapping=day_mapping)
        for d in dets:
            d["aviary_id"] = aviary_id
        return dets

    raw_results = download_and_process_incrementally(
        aviary_id=aviary_id,
        process_fn=process_fn,
        delete_after=True,
        batch_size=batch_size,
        resume_from=resume_from,
    )

    # Flatten list-of-lists
    new_dets = [d for batch in raw_results if batch for d in batch]
    all_dets.extend(new_dets)

    # Save detections CSV
    if all_dets:
        df = pd.DataFrame(all_dets)
        df.to_csv(detections_out_csv, index=False)
        print(f"[disk_safe] {aviary_id}: saved {len(df)} detection rows → {detections_out_csv}")
        return filter_to_targets(df)
    else:
        print(f"[disk_safe] {aviary_id}: no detections")
        return pd.DataFrame()

def get_target_aviaries_for_species(species: str) -> List[str]:
    """Which dev aviaries contain this target species (for restricting work)."""
    return [a for a, sl in DEV_AVIARY_TARGETS.items() if species in sl]


# --fast mode
def list_aviary_wav_files_sampled(aviary_id: str,
                                   sample_ratio: float = CLIP_SAMPLE_RATIO) -> Tuple[List[str], float]:
    """
    List a stratified subsample of .wav files for an aviary.

    Returns (sampled_files, actual_ratio) where actual_ratio is
    len(sampled) / len(all) so downstream can scale counts precisely.

    Stratified sampling: pick every Nth file (sorted by name, which is
    sorted by timestamp thanks to the BioDCASE naming convention),
    preserving temporal coverage across all recording days.
    """
    all_files = list_aviary_wav_files(aviary_id)
    total = len(all_files)
    if total == 0:
        return [], 1.0

    # Compute step size from sample_ratio
    step = max(1, int(round(1.0 / sample_ratio)))
    sampled = all_files[::step]

    actual_ratio = len(sampled) / total
    print(f"[sampled] {aviary_id}: {len(sampled)}/{total} clips "
          f"(ratio={actual_ratio:.3f}, step={step})")
    return sampled, actual_ratio


def download_sampled_batch(file_list: List[str],
                            local_dir: str,
                            batch_size: int = SAMPLED_BATCH_SIZE) -> List[str]:
    """
    Download a list of HF repo files into a flat local directory.

    Returns list of local file paths. Downloads in batches to limit
    peak disk usage (~1.5GB per 500 clips).
    """
    from huggingface_hub import hf_hub_download
    import shutil as _sh

    os.makedirs(local_dir, exist_ok=True)
    local_paths = []

    try:
        from tqdm.auto import tqdm
        iterable = tqdm(file_list, desc="  downloading", unit="clip")
    except ImportError:
        iterable = file_list

    for f in iterable:
        try:
            cached_path = hf_hub_download(
                repo_id=HF_DATASET_ID, repo_type="dataset", filename=f
            )
            # Copy from HF cache to our flat dir so ARIA sees all clips together
            dest = os.path.join(local_dir, os.path.basename(f))
            if not os.path.exists(dest):
                _sh.copy2(cached_path, dest)
            local_paths.append(dest)
        except Exception as e:
            print(f"[download_sampled] Warning: failed to download {f}: {e}")

    return local_paths


def process_aviary_sampled(aviary_id: str,
                            detector: str = "aria",
                            day_mapping: Optional[Dict[str, str]] = None,
                            sample_ratio: float = CLIP_SAMPLE_RATIO,
                            batch_size: int = SAMPLED_BATCH_SIZE) -> Tuple[pd.DataFrame, float]:
    """
    Fast aviary processing using subsampled batch detection.

    Instead of detecting per-clip (28s overhead each from model reinit),
    this downloads a subsample of clips to a temp folder, then runs the
    detector on the ENTIRE folder at once (single model load → batch inference).

    Returns (detections_df, actual_sample_ratio) so downstream can scale
    detection counts by 1/actual_sample_ratio for calibration.

    Peak disk usage: ~1-2GB (one batch of clips at a time).
    """
    import tempfile
    import shutil as _sh
    from detect_species import (
        run_aria_detector, run_birdnet_detector,
        parse_aria_csv, parse_birdnet_csv,
        filter_to_targets, detections_to_dataframe,
    )

    # Check for existing detections (resume support)
    os.makedirs("data/detections", exist_ok=True)
    det_csv_path = f"data/detections/{aviary_id}_detections.csv"
    if os.path.exists(det_csv_path):
        try:
            existing = pd.read_csv(det_csv_path)
            if len(existing) > 0:
                print(f"[sampled] {aviary_id}: resuming from {len(existing)} existing detections")
                return filter_to_targets(existing), sample_ratio
        except Exception:
            pass

    # Step 1: Get sampled file list
    sampled_files, actual_ratio = list_aviary_wav_files_sampled(aviary_id, sample_ratio)
    if not sampled_files:
        print(f"[sampled] {aviary_id}: no files found")
        return pd.DataFrame(), 1.0

    all_dets = []

    # Step 2: Process in batches (download → batch-detect → delete)
    for batch_start in range(0, len(sampled_files), batch_size):
        batch_files = sampled_files[batch_start:batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(sampled_files) + batch_size - 1) // batch_size
        print(f"\n[sampled] {aviary_id}: batch {batch_num}/{total_batches} "
              f"({len(batch_files)} clips)")

        check_disk_space(min_gb=2.0)

        # Create temp dir for this batch
        with tempfile.TemporaryDirectory(prefix=f"biodcase_{aviary_id}_") as tmp_dir:
            # Download batch
            local_paths = download_sampled_batch(batch_files, tmp_dir, batch_size)
            if not local_paths:
                continue

            # Batch detection — single model load for all clips in the folder
            tmp_csv = os.path.join(tmp_dir, "detections.csv")
            try:
                if detector == "aria":
                    run_aria_detector(tmp_dir, tmp_csv)
                    _, dets = parse_aria_csv(tmp_csv, day_mapping=day_mapping)
                else:
                    run_birdnet_detector(tmp_dir, tmp_csv)
                    _, dets = parse_birdnet_csv(tmp_csv, day_mapping=day_mapping)

                for d in dets:
                    d["aviary_id"] = aviary_id
                all_dets.extend(dets)
                print(f"  batch {batch_num}: {len(dets)} detections")
            except Exception as e:
                print(f"[sampled] Warning: batch detection failed for {aviary_id} "
                      f"batch {batch_num}: {e}")
        
        # tmp_dir auto-deleted here
        free = get_free_disk_gb()
        print(f"  disk: {free:.1f}GB free")

    # Save detections
    if all_dets:
        df = pd.DataFrame(all_dets)
        df.to_csv(det_csv_path, index=False)
        print(f"[sampled] {aviary_id}: saved {len(df)} detections → {det_csv_path}")
        return filter_to_targets(df), actual_ratio
    else:
        print(f"[sampled] {aviary_id}: no detections")
        return pd.DataFrame(), actual_ratio


