import argparse
import glob
import os
import json
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from config import (
    DEV_AVIARY_TARGETS, EVAL_AVIARIES,
    DETECTIONS_DIR, FEATURES_DIR, MODELS_DIR,
    TARGET_SPECIES, AVIARY_CONFIG_PATH,
    BATCH_SIZE_CLIPS, CLIP_SAMPLE_RATIO, SAMPLED_BATCH_SIZE,
)
import data_loader
import detect_species
import feature_extraction
import calibrate_and_evaluate


def print_disk_status():
    free = data_loader.get_free_disk_gb()
    print(f"[disk] Free space: {free:.1f}GB")
    return free


def load_day_mappings():
    """Load per-aviary day key → date mappings from aviary_config.json."""
    config = data_loader.download_aviary_config()
    mappings = {}
    if config:
        for aviary_id in list(DEV_AVIARY_TARGETS.keys()) + EVAL_AVIARIES:
            dm = data_loader.load_aviary_day_mapping(aviary_id, config=config)
            if dm:
                mappings[aviary_id] = dm
    return mappings


def run_metadata():
    """Download metadata CSVs (tiny, always safe)."""
    gt, info = data_loader.load_metadata()
    os.makedirs("./data", exist_ok=True)
    gt.to_csv("data/ground_truth.csv", index=False)
    print(f"Loaded metadata: {len(gt)} species-aviary rows")
    if not info.empty:
        info.to_csv("data/recording_info.csv", index=False)
        print(f"  recording_info: {len(info)} rows")
    return gt, info


def run_download(aviary_ids=None):
    """Batch download dev aviaries (requires ~40GB free per pass)."""
    print_disk_status()
    path = data_loader.download_dev_aviaries(aviary_ids=aviary_ids)
    print(f"Downloaded dev aviaries to {path}")
    print_disk_status()


def run_detect_batch(detector="aria", day_mappings=None):
    """Batch detection: audio must already be on disk."""
    day_mappings = day_mappings or {}
    all_dets = []
    os.makedirs(DETECTIONS_DIR, exist_ok=True)

    for aviary_id in DEV_AVIARY_TARGETS:
        audio_dir = os.path.join("data/raw", aviary_id)
        if not os.path.isdir(audio_dir):
            print(f"[detect] {aviary_id}: audio dir not found ({audio_dir}) -- skipping")
            continue
        dm = day_mappings.get(aviary_id)
        dets = detect_species.detect_aviary(aviary_id, audio_dir,
                                             detector=detector, day_mapping=dm)
        all_dets.append(dets)
        print(f"{aviary_id}: {len(dets)} target-species detections")

    if all_dets:
        combined = pd.concat(all_dets, ignore_index=True)
        combined.to_csv(os.path.join(DETECTIONS_DIR, "all_target_detections.csv"), index=False)
        print(f"Total: {len(combined)} detections saved")


def run_detect_disk_safe(detector="aria", batch_size=BATCH_SIZE_CLIPS, day_mappings=None):
    """
    Disk-safe detection: download → detect → delete, one aviary at a time.
    Peak disk usage: ~1-2GB per batch.
    """
    day_mappings = day_mappings or {}
    all_dets = []

    for aviary_id in DEV_AVIARY_TARGETS:
        print(f"\n[detect-safe] Processing {aviary_id}...")
        print_disk_status()
        dm = day_mappings.get(aviary_id)
        dets = data_loader.process_aviary_disk_safe(
            aviary_id=aviary_id,
            detector=detector,
            day_mapping=dm,
            batch_size=batch_size,
        )
        if not dets.empty:
            all_dets.append(dets)
            print(f"  {aviary_id}: {len(dets)} target-species detections")

    if all_dets:
        combined = pd.concat(all_dets, ignore_index=True)
        os.makedirs(DETECTIONS_DIR, exist_ok=True)
        combined.to_csv(os.path.join(DETECTIONS_DIR, "all_target_detections.csv"), index=False)
        print(f"\nTotal: {len(combined)} detections across all dev aviaries")



def run_fast_pipeline(detector="aria", sample_ratio=CLIP_SAMPLE_RATIO,
                      batch_size=SAMPLED_BATCH_SIZE, day_mappings=None):
    """
    Fast pipeline: subsample clips → batch-detect → extract features → calibrate.

    This replaces the separate detect/features/calibrate stages when --fast is used.
    ~10-20× faster than per-clip disk-safe mode because:
      1. Only processes ~12% of clips (stratified by time)
      2. Uses batch detection (one model load per aviary, not per clip)
      3. Scales detection counts by 1/sample_ratio for calibration accuracy

    Returns calibration results dict.
    """
    day_mappings = day_mappings or {}
    all_dets = []
    sample_ratios = {}

    print(f"\n{'='*60}")
    print(f"  ★ FAST MODE: sample_ratio={sample_ratio}, batch_size={batch_size}")
    print(f"  Processing {len(DEV_AVIARY_TARGETS)} dev aviaries")
    print(f"{'='*60}\n")

    # Stage 1: Sampled detection for all dev aviaries
    for aviary_id in DEV_AVIARY_TARGETS:
        print(f"\n{'─'*40}")
        print(f"  {aviary_id}")
        print(f"{'─'*40}")
        print_disk_status()
        dm = day_mappings.get(aviary_id)

        dets, actual_ratio = data_loader.process_aviary_sampled(
            aviary_id=aviary_id,
            detector=detector,
            day_mapping=dm,
            sample_ratio=sample_ratio,
            batch_size=batch_size,
        )
        sample_ratios[aviary_id] = actual_ratio

        if not dets.empty:
            all_dets.append(dets)
            print(f"  ✓ {aviary_id}: {len(dets)} target detections (sample ratio={actual_ratio:.3f})")
        else:
            print(f"  ○ {aviary_id}: no target detections")

    if not all_dets:
        print("\n[fast] No detections found across any aviary. Check detector installation.")
        return None

    # Combine all detections
    combined = pd.concat(all_dets, ignore_index=True)
    os.makedirs(DETECTIONS_DIR, exist_ok=True)
    combined.to_csv(os.path.join(DETECTIONS_DIR, "all_target_detections.csv"), index=False)
    print(f"\n[fast] Total: {len(combined)} target detections across all dev aviaries")

    # ── Stage 2: Feature extraction with sample_ratio scaling ──
    print(f"\n[fast] Extracting features (scaling counts by 1/{sample_ratio:.3f})...")

    pairs = [(a, s) for a, species_list in DEV_AVIARY_TARGETS.items()
              for s in species_list]

    # Use per-aviary sample ratio for accurate scaling
    avg_ratio = sum(sample_ratios.values()) / len(sample_ratios) if sample_ratios else 1.0
    flat_day_mapping = next(iter(day_mappings.values()), None) if day_mappings else None

    feat_table = feature_extraction.build_feature_table(
        combined, pairs,
        audio_root=None,  # audio already deleted in sampled mode
        day_mapping=flat_day_mapping,
        sample_ratio=avg_ratio,
    )
    os.makedirs(FEATURES_DIR, exist_ok=True)
    feat_path = os.path.join(FEATURES_DIR, "features.csv")
    feat_table.to_csv(feat_path, index=False)
    print(f"[fast] Feature table saved → {feat_path}")

    # Print summary
    display_cols = ["aviary_id", "species", "n_detections"]
    if "bout_count" in feat_table.columns:
        display_cols.append("bout_count")
    if "recording_hours" in feat_table.columns:
        display_cols.append("recording_hours")
    available_cols = [c for c in display_cols if c in feat_table.columns]
    print(feat_table[available_cols].to_string(index=False))

    #Stage 3: Calibrate
    print(f"\n[fast] Calibrating models...")
    results = run_calibrate()
    return results


def run_features(audio_root="data/raw", day_mappings=None, sample_ratio=1.0):
    """Extract features from saved detections CSV."""
    det_csv = os.path.join(DETECTIONS_DIR, "all_target_detections.csv")
    if not os.path.exists(det_csv):
        print(f"[features] No detections file at {det_csv}. Run --stage detect first.")
        return

    detections = pd.read_csv(det_csv)
    day_mappings = day_mappings or {}

    pairs = [(a, s) for a, species_list in DEV_AVIARY_TARGETS.items()
              for s in species_list]

    # Pass a single flat day_mapping (best-effort: use first aviary's mapping)
    flat_day_mapping = next(iter(day_mappings.values()), None) if day_mappings else None

    feat_table = feature_extraction.build_feature_table(
        detections, pairs,
        audio_root=audio_root,
        day_mapping=flat_day_mapping,
        sample_ratio=sample_ratio,
    )
    os.makedirs(FEATURES_DIR, exist_ok=True)
    feat_path = os.path.join(FEATURES_DIR, "features.csv")
    feat_table.to_csv(feat_path, index=False)
    print(f"Feature table saved → {feat_path}")
    display_cols = ["aviary_id", "species", "n_detections"]
    if "bout_count" in feat_table.columns:
        display_cols.append("bout_count")
    if "recording_hours" in feat_table.columns:
        display_cols.append("recording_hours")
    available_cols = [c for c in display_cols if c in feat_table.columns]
    print(feat_table[available_cols].to_string(index=False))
    return feat_table


def run_calibrate():
    """Fit and LOO-evaluate per-species models on dev data."""
    feat_path = os.path.join(FEATURES_DIR, "features.csv")
    if not os.path.exists(feat_path):
        print(f"[calibrate] No feature table at {feat_path}. Run --stage features first.")
        return

    feat_table = pd.read_csv(feat_path)

    gt_path = "data/ground_truth.csv"
    if not os.path.exists(gt_path):
        print("[calibrate] ground_truth.csv not found. Run --stage metadata first.")
        return

    gt = pd.read_csv(gt_path)
    gt_target = gt[gt["is_target"] == 1]

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = calibrate_and_evaluate.fit_per_species(feat_table, gt_target,
                                                      save_models=True)
    combined = results.get("combined", {})
    print(f"\nFinal combined MAE: {combined.get('mae', 'N/A')}")
    print(f"Final combined MAPE: {combined.get('mape', 'N/A')}%")
    return results


def run_eval(detector="aria", batch_size=BATCH_SIZE_CLIPS, day_mappings=None,
             fast=False, sample_ratio=CLIP_SAMPLE_RATIO):
    """
    Incrementally process all eval aviaries and generate submission CSV.

    Never holds more than ~1-2GB of audio on disk at any time.
    Requires that calibrate has already been run (models saved to disk).

    When fast=True, uses sampled batch detection for eval aviaries too.
    """
    day_mappings = day_mappings or {}
    all_predictions = []

    print(f"\n[eval] Processing {len(EVAL_AVIARIES)} eval aviaries "
          f"{'(FAST mode)' if fast else 'incrementally'}...")

    for aviary_id in EVAL_AVIARIES:
        print(f"\n  ── {aviary_id} ──")
        print_disk_status()
        dm = day_mappings.get(aviary_id)

        if fast:
            # Sampled batch detection for eval
            dets, actual_ratio = data_loader.process_aviary_sampled(
                aviary_id=aviary_id,
                detector=detector,
                day_mapping=dm,
                sample_ratio=sample_ratio,
                batch_size=batch_size,
            )
            eval_sample_ratio = actual_ratio
        else:
            # Original per-clip disk-safe detection
            dets = data_loader.process_aviary_disk_safe(
                aviary_id=aviary_id,
                detector=detector,
                day_mapping=dm,
                batch_size=batch_size,
            )
            eval_sample_ratio = 1.0

        if dets.empty:
            print(f"  {aviary_id}: no detections — predicting 0 for all species")
            for sp in TARGET_SPECIES:
                all_predictions.append({
                    "aviary_id": aviary_id,
                    "species": sp,
                    "predicted_count": 0,
                })
            continue

        # Build features for this aviary
        pairs = [(aviary_id, sp) for sp in TARGET_SPECIES]
        feat_table = feature_extraction.build_feature_table(
            dets, pairs, audio_root=None, day_mapping=dm,
            sample_ratio=eval_sample_ratio,
        )

        # Predict
        preds = calibrate_and_evaluate.predict_eval(feat_table, aviary_id)
        all_predictions.extend(preds)

        for p in preds:
            print(f"    {p['species']}: {p['predicted_count']}")

    # Write submission CSV
    submission_df = pd.DataFrame(all_predictions)
    os.makedirs("submissions", exist_ok=True)
    sub_path = "submissions/submission.csv"
    submission_df.to_csv(sub_path, index=False)
    print(f"\n[eval] Submission saved → {sub_path}")
    print(submission_df.to_string(index=False))
    return submission_df


def upload_models_to_hf(repo_id="sujalgawas/avial-count-prediction"):
    """
    Upload all .pkl model files from the models/ directory to HuggingFace.

    Creates the repo if it doesn't exist.
    """
    from huggingface_hub import HfApi

    api = HfApi()

    # Create repo if it doesn't exist
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        print(f"[hf-upload] Repository ready: {repo_id}")
    except Exception as e:
        print(f"[hf-upload] Note on repo creation: {e}")

    # Find all .pkl files in models/
    pkl_files = glob.glob(os.path.join(MODELS_DIR, "*.pkl"))
    if not pkl_files:
        print(f"[hf-upload] No .pkl files found in {MODELS_DIR}/")
        return

    print(f"[hf-upload] Uploading {len(pkl_files)} model files to {repo_id}...")

    for pkl_path in pkl_files:
        filename = os.path.basename(pkl_path)
        try:
            api.upload_file(
                path_or_fileobj=pkl_path,
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"  ✓ Uploaded: {filename}")
        except Exception as e:
            print(f"  ✗ Failed to upload {filename}: {e}")

    print(f"[hf-upload] Done! Models available at: https://huggingface.co/{repo_id}")


def main():
    
    from huggingface_hub import login, HfApi
    
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN not found. Create a .env file with: HF_TOKEN=your_token_here"
        )
    
    login(token=hf_token)
    
    api = HfApi()
    user = api.whoami()

    print("Logged in as:", user["name"])
    
    parser = argparse.ArgumentParser(
        description="BioDCASE 2026 Bird Counting Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--stage", required=True,
        choices=["metadata", "download", "detect", "features", "calibrate", "eval", "all"],
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--detector", default="aria", choices=["aria", "birdnet"],
        help="Species detector to use (default: aria)",
    )
    parser.add_argument(
        "--disk-safe", action="store_true",
        help="Process audio incrementally (download→detect→delete). "
             "Required if free disk < 45GB.",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="★ FAST MODE: subsample clips + batch detection. "
             "~10-20× faster than per-clip mode. Recommended for time-constrained runs.",
    )
    parser.add_argument(
        "--sample-ratio", type=float, default=CLIP_SAMPLE_RATIO,
        help=f"Fraction of clips to sample in --fast mode (default: {CLIP_SAMPLE_RATIO})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE_CLIPS,
        help=f"Number of clips per batch in disk-safe mode (default: {BATCH_SIZE_CLIPS})",
    )
    parser.add_argument(
        "--audio-root", default="data/raw",
        help="Root directory for audio files (default: data/raw)",
    )
    parser.add_argument(
        "--upload-hf", action="store_true",
        help="Upload .pkl model files to HuggingFace after calibration.",
    )
    args = parser.parse_args()

    # Always check disk first
    free = print_disk_status()
    if free < 10.0 and not args.disk_safe:
        print(f"[WARNING] Only {free:.1f}GB free. Strongly recommend --disk-safe.")

    # Load aviary_config.json for timestamp resolution
    day_mappings = {}
    if args.stage in ("detect", "features", "eval", "all"):
        day_mappings = load_day_mappings()
        if day_mappings:
            print(f"[config] Loaded day mappings for {len(day_mappings)} aviaries")
        else:
            print("[config] No day mappings found — using relative timestamps (fine for bout detection)")

    # ── Execute stages ──

    if args.stage in ("metadata", "all"):
        run_metadata()

    # FAST MODE: combined detect+features+calibrate in one pass
    if args.fast and args.stage in ("detect", "all"):
        run_fast_pipeline(
            detector=args.detector,
            sample_ratio=args.sample_ratio,
            batch_size=args.batch_size,
            day_mappings=day_mappings,
        )
    else:
        # Original stage-by-stage execution
        if args.stage in ("download", "all") and not args.disk_safe:
            run_download()

        if args.stage in ("detect", "all"):
            if args.disk_safe:
                run_detect_disk_safe(detector=args.detector,
                                      batch_size=args.batch_size,
                                      day_mappings=day_mappings)
            else:
                run_detect_batch(detector=args.detector, day_mappings=day_mappings)

        if args.stage in ("features", "all"):
            run_features(audio_root=args.audio_root, day_mappings=day_mappings,
                         sample_ratio=args.sample_ratio if args.fast else 1.0)

        if args.stage in ("calibrate", "all"):
            run_calibrate()

    if args.stage in ("eval", "all"):
        run_eval(detector=args.detector,
                  batch_size=args.batch_size,
                  day_mappings=day_mappings,
                  fast=args.fast,
                  sample_ratio=args.sample_ratio)

    # ── Upload models to HuggingFace ──
    # Auto-upload after calibrate or all stages, or when explicitly requested
    if args.upload_hf or args.stage in ("calibrate", "all"):
        upload_models_to_hf(repo_id="sujalgawas/avial-count-prediction")

    print("\nDone.")
    print_disk_status()


if __name__ == "__main__":
    main()

