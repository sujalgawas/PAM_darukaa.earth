import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

from config import (
    AUDIO_SR,
    CLIP_SECONDS,
    BOUT_GAP_SECONDS,
    HIGH_CONF_THRESHOLD,
    MAAD_ENABLED,
    DEFAULT_SPECIES_BANDS,
    NARROW_SPECIES_BANDS,
)
from data_loader import compute_timestamp_sec

try:
    from maad import features as maad_features
    from maad import sound as maad_sound
    MAAD_AVAILABLE = True
except Exception:
    maad_features = None
    maad_sound = None
    MAAD_AVAILABLE = False

SILENCE_RMS_THRESHOLD = 1e-6



def ensure_timestamp_col(df: pd.DataFrame,
                          day_mapping: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Add `timestamp_sec` column to a detections DataFrame if absent.

    Derives the value from the `filename` column using the BioDCASE filename
    convention (rec_d1_HH_MM_SS.ffffff.wav).  Falls back to NaN if parsing
    fails so that downstream code can check `df["timestamp_sec"].notna()`.
    """
    if "timestamp_sec" in df.columns and df["timestamp_sec"].notna().any():
        return df

    filename_col = "filename" if "filename" in df.columns else "file"
    if filename_col not in df.columns:
        df["timestamp_sec"] = np.nan
        return df

    df = df.copy()
    df["timestamp_sec"] = df[filename_col].apply(
        lambda fn: compute_timestamp_sec(str(Path(fn).name), day_mapping=day_mapping)
    )
    return df



def detect_call_bouts(timestamp_sec: pd.Series,
                       gap_threshold_sec: float = BOUT_GAP_SECONDS) -> pd.Series:
    """
    Group temporally close detections into 'bouts'.

    Returns a Series of integer bout IDs aligned with `timestamp_sec`.
    Rows with NaN timestamp are assigned bout_id = -1 (can't be grouped).

    Algorithm: sort by timestamp, compute gaps between consecutive detections,
    increment bout counter whenever the gap exceeds gap_threshold_sec.
    """
    times = timestamp_sec.copy()
    is_null = times.isna()
    bout_ids = pd.Series(-1, index=times.index, dtype=int)

    valid = times[~is_null].sort_values()
    if len(valid) == 0:
        return bout_ids

    gaps = valid.diff().fillna(0.0)
    bout_counter = (gaps > gap_threshold_sec).cumsum()
    bout_ids[valid.index] = bout_counter.values
    return bout_ids


def compute_bout_features(sub: pd.DataFrame, recording_hours: float = 1.0) -> dict:
    """
    Compute Family A bout-structure features for a (aviary, species) subset.

    Requires `timestamp_sec` to be present and non-NaN in `sub`.
    """
    feats = {}
    has_ts = "timestamp_sec" in sub.columns and sub["timestamp_sec"].notna().any()
    sub_ts = sub[sub["timestamp_sec"].notna()] if has_ts else sub.head(0)

    if not has_ts or len(sub_ts) == 0:
        return feats

    ts = sub_ts["timestamp_sec"]
    bout_id = detect_call_bouts(ts)
    sub_ts = sub_ts.copy()
    sub_ts["bout_id"] = bout_id.values

    valid_bouts = sub_ts[sub_ts["bout_id"] >= 0]
    if len(valid_bouts) == 0:
        return feats

    bout_groups = valid_bouts.groupby("bout_id")
    bout_sizes = bout_groups.size()
    bout_times = bout_groups["timestamp_sec"].agg(["min", "max"])
    bout_durations = (bout_times["max"] - bout_times["min"]).clip(lower=CLIP_SECONDS)

    n_bouts = len(bout_sizes)
    feats["bout_count"] = n_bouts
    feats["bout_rate_per_hour"] = n_bouts / max(recording_hours, 1e-6)
    feats["total_bout_duration_sec"] = float(bout_durations.sum())
    feats["mean_bout_duration_sec"] = float(bout_durations.mean())
    feats["max_bout_duration_sec"] = float(bout_durations.max())
    feats["mean_segments_per_bout"] = float(bout_sizes.mean())
    feats["max_segments_per_bout"] = int(bout_sizes.max())

    # Inter-bout gaps
    if n_bouts >= 2:
        bout_starts = bout_times["min"].sort_values()
        bout_ends = bout_times["max"].sort_values()
        gaps = bout_starts.values[1:] - bout_ends.values[:-1]
        gaps = gaps[gaps > 0]
        if len(gaps) > 0:
            feats["mean_inter_bout_gap_sec"] = float(gaps.mean())
            feats["median_inter_bout_gap_sec"] = float(np.median(gaps))
            feats["min_inter_bout_gap_sec"] = float(gaps.min())
        else:
            feats["mean_inter_bout_gap_sec"] = 0.0
            feats["median_inter_bout_gap_sec"] = 0.0
            feats["min_inter_bout_gap_sec"] = 0.0
    else:
        feats["mean_inter_bout_gap_sec"] = 0.0
        feats["median_inter_bout_gap_sec"] = 0.0
        feats["min_inter_bout_gap_sec"] = 0.0

    # Temporal spread: fraction of recording spanned by detections
    t_min, t_max = float(ts.min()), float(ts.max())
    total_span = t_max - t_min if t_max > t_min else 1.0
    feats["temporal_spread"] = total_span / max(recording_hours * 3600.0, 1.0)
    feats["positive_segment_seconds"] = len(sub_ts) * CLIP_SECONDS
    feats["positive_audio_fraction"] = len(sub_ts) * CLIP_SECONDS / max(recording_hours * 3600.0, 1.0)
    feats["bout_span_fraction"] = total_span / max(recording_hours * 3600.0, 1.0)

    # Active hours
    unique_hours = sub_ts["timestamp_sec"].apply(lambda s: int(s // 3600)).nunique()
    feats["active_hours"] = unique_hours

    # Peak hour share
    hour_counts = sub_ts["timestamp_sec"].apply(lambda s: int(s // 3600)).value_counts()
    feats["peak_hour_share_of_positive_segments"] = float(hour_counts.max() / len(sub_ts))

    return feats


def compute_maad_indices(audio_path: str,
                          sr: int = AUDIO_SR,
                          species_band: Optional[Tuple[float, float]] = None) -> dict:
    """
    Compute scikit-maad acoustic complexity indices for a single audio clip.

    Returns a dict of index values. Returns empty dict if audio is silent,
    maad is unavailable, or loading fails.

    Indices computed:
    - ACI  : Acoustic Complexity Index
    - NDSI : Normalized Difference Soundscape Index
    - BI   : Bioacoustic Index
    - Ht   : Temporal entropy
    - Hf   : Spectral entropy
    - ADI  : Acoustic Diversity Index (frequency-band-based diversity)
    - AEI  : Acoustic Evenness Index
    - nROI : Number of Regions of Interest (connected components in spectrogram)
    - aROI : Area of Regions of Interest
    Plus species-specific band power/activity features if species_band given.
    """
    if not MAAD_AVAILABLE or not MAAD_ENABLED:
        return {}

    try:
        s, fs = maad_sound.load(str(audio_path))
    except Exception:
        return {}

    # Skip silent clips
    if np.sqrt(np.mean(s ** 2)) < SILENCE_RMS_THRESHOLD:
        return {}

    try:
        # Spectrogram (amplitude)
        Sxx, tn, fn, ext = maad_sound.spectrogram(s, fs)
        # Power spectrogram for entropy
        Sxx_power, _, _, _ = maad_sound.spectrogram(s, fs, mode="amplitude")
        Sxx_power = Sxx_power ** 2

        indices = {}

        # ── Temporal entropy ──
        try:
            indices["Ht"] = float(maad_features.temporal_entropy(s))
        except Exception:
            indices["Ht"] = np.nan

        # ── Spectral entropy (from spectrogram) ──
        try:
            Hf_val, _ = maad_features.frequency_entropy(Sxx_power)
            indices["Hf"] = float(Hf_val)
        except Exception:
            try:
                indices["Hf"] = float(maad_features.frequency_entropy(Sxx_power))
            except Exception:
                indices["Hf"] = np.nan

        # ── ACI ──
        try:
            _, _, ACI = maad_features.acoustic_complexity_index(Sxx)
            indices["ACI"] = float(ACI)
        except Exception:
            indices["ACI"] = np.nan

        # ── NDSI, BI ──
        try:
            NDSI, _, BI, _ = maad_features.soundscape_indices(
                Sxx, tn, fn, flim_bioPh=(2000, 11000), flim_antroPh=(1000, 2000)
            )
            indices["NDSI"] = float(NDSI)
            indices["BI"] = float(BI)
        except Exception:
            try:
                # Older maad API
                NDSI, BI = maad_features.soundscape_indices(Sxx, tn, fn)[:2]
                indices["NDSI"] = float(NDSI)
                indices["BI"] = float(BI)
            except Exception:
                indices["NDSI"] = np.nan
                indices["BI"] = np.nan

        # ── ADI / AEI ──
        try:
            ADI = maad_features.acoustic_diversity_index(Sxx, fn)
            indices["ADI"] = float(ADI)
        except Exception:
            indices["ADI"] = np.nan

        try:
            AEI = maad_features.acoustic_eveness_index(Sxx, fn)
            indices["AEI"] = float(AEI)
        except Exception:
            indices["AEI"] = np.nan

        # ── nROI / aROI ──
        try:
            _, nROI, _, aROI = maad_features.number_of_peaks(Sxx, fn)
            indices["nROI"] = float(nROI)
            indices["aROI"] = float(aROI)
        except Exception:
            try:
                im_bin = maad_features.create_mask(Sxx, mode_bin="relative",
                                                     bin_h=0.7, bin_l=0.2)
                nROI, aROI, _, _ = maad_features.select_rois(im_bin)
                indices["nROI"] = float(nROI) if not np.isnan(nROI) else 0.0
                indices["aROI"] = float(aROI) if not np.isnan(aROI) else 0.0
            except Exception:
                indices["nROI"] = np.nan
                indices["aROI"] = np.nan

        # ── Species-specific frequency band features ──
        if species_band is not None:
            fmin, fmax = species_band
            try:
                band_mask = (fn >= fmin) & (fn <= fmax)
                if band_mask.any():
                    total_power = float(Sxx_power.sum()) + 1e-12
                    band_power = float(Sxx_power[band_mask, :].sum())
                    indices["target_band_power_frac"] = band_power / total_power

                    # Activity: fraction of time bins with band energy above mean
                    band_energy_per_time = Sxx_power[band_mask, :].mean(axis=0)
                    threshold = band_energy_per_time.mean()
                    indices["target_band_cover"] = float(
                        (band_energy_per_time > threshold).mean()
                    )
                    indices["target_band_activity_frac"] = float(
                        (Sxx_power[band_mask, :] > threshold).mean()
                    )
                else:
                    indices["target_band_power_frac"] = np.nan
                    indices["target_band_cover"] = np.nan
                    indices["target_band_activity_frac"] = np.nan
            except Exception:
                indices["target_band_power_frac"] = np.nan
                indices["target_band_cover"] = np.nan
                indices["target_band_activity_frac"] = np.nan

        return indices

    except Exception as e:
        return {}


def compute_maad_for_detections(detections_df: pd.DataFrame,
                                 audio_root: str,
                                 aviary_id: str,
                                 species_norm: str,
                                 bg_sample_n: int = 50) -> dict:
    """
    Compute per-clip MAAD indices for detected clips and a background sample,
    then aggregate into contrast features.

    Parameters
    ----------
    detections_df   : full aviary detections (all species)
    audio_root      : root directory containing aviary audio files
    aviary_id       : aviary name (for path resolution)
    species_norm    : normalized species name for band selection
    bg_sample_n     : number of non-detection clips to sample for background

    Returns a flat dict of aggregated MAAD features ready for the feature table.
    """
    if not MAAD_AVAILABLE or not MAAD_ENABLED:
        return {}

    species_band = DEFAULT_SPECIES_BANDS.get(species_norm)
    narrow_band = NARROW_SPECIES_BANDS.get(species_norm)

    # ── Positive clips: files where the target species was detected ──
    from detect_species import normalize_species_name
    target_mask = detections_df["species_common_name"] == species_norm
    pos_files = detections_df.loc[target_mask, "filename"].unique().tolist()

    # ── Background clips: a random sample of all unique clips minus positive ──
    all_files = detections_df["filename"].unique().tolist()
    bg_files = [f for f in all_files if f not in set(pos_files)]
    rng = np.random.RandomState(42)
    if len(bg_files) > bg_sample_n:
        bg_files = rng.choice(bg_files, bg_sample_n, replace=False).tolist()

    def compute_for_file_list(file_list, band):
        results = []
        for fn in file_list:
            # Try to resolve path
            path = _resolve_audio_path(fn, audio_root, aviary_id)
            if path is None:
                continue
            idxs = compute_maad_indices(path, sr=AUDIO_SR, species_band=band)
            if idxs:
                results.append(idxs)
        return results

    pos_results = compute_for_file_list(pos_files, species_band)
    bg_results = compute_for_file_list(bg_files, species_band)

    if not pos_results:
        return {}

    pos_df = pd.DataFrame(pos_results)
    bg_df = pd.DataFrame(bg_results) if bg_results else pd.DataFrame(columns=pos_df.columns)

    feats = {}
    feats["acoustic_positive_window_count"] = len(pos_df)
    feats["acoustic_background_window_count"] = len(bg_df)
    feats["acoustic_all_window_count"] = len(pos_df) + len(bg_df)

    # Per-index aggregation
    MAAD_INDEX_COLS = [c for c in pos_df.columns if not c.startswith("target_")]
    BAND_COLS = [c for c in pos_df.columns if c.startswith("target_")]

    for col in MAAD_INDEX_COLS + BAND_COLS:
        pos_vals = pos_df[col].dropna().values if col in pos_df else np.array([])
        bg_vals = bg_df[col].dropna().values if col in bg_df.columns else np.array([])
        all_vals = np.concatenate([pos_vals, bg_vals])

        prefix = f"maad_{col}"
        feats[f"{prefix}__pos_mean"] = float(np.mean(pos_vals)) if len(pos_vals) else np.nan
        feats[f"{prefix}__pos_median"] = float(np.median(pos_vals)) if len(pos_vals) else np.nan
        feats[f"{prefix}__pos_p90"] = float(np.percentile(pos_vals, 90)) if len(pos_vals) else np.nan
        feats[f"{prefix}__bg_mean"] = float(np.mean(bg_vals)) if len(bg_vals) else np.nan
        feats[f"{prefix}__bg_median"] = float(np.median(bg_vals)) if len(bg_vals) else np.nan
        feats[f"{prefix}__all_mean"] = float(np.mean(all_vals)) if len(all_vals) else np.nan
        feats[f"{prefix}__all_std"] = float(np.std(all_vals)) if len(all_vals) else np.nan

        if len(pos_vals) and len(bg_vals):
            feats[f"{prefix}__pos_minus_bg"] = feats[f"{prefix}__pos_mean"] - feats[f"{prefix}__bg_mean"]
            bg_mean = feats[f"{prefix}__bg_mean"]
            feats[f"{prefix}__pos_ratio_bg"] = (feats[f"{prefix}__pos_mean"] / abs(bg_mean)
                                                  if abs(bg_mean) > 1e-10 else np.nan)
        else:
            feats[f"{prefix}__pos_minus_bg"] = np.nan
            feats[f"{prefix}__pos_ratio_bg"] = np.nan

    # ── Composite acoustic scores (dimensionless, matching the official baseline) ──
    def _safe_log_mean(vals):
        clean = vals[~np.isnan(vals)]
        return float(np.log1p(np.mean(clean))) if len(clean) else np.nan

    all_pos = np.concatenate([
        pos_df[c].values for c in MAAD_INDEX_COLS if c in pos_df
    ], axis=0) if len(pos_df) else np.array([])

    all_bg = np.concatenate([
        bg_df[c].values for c in MAAD_INDEX_COLS if c in bg_df.columns
    ], axis=0) if len(bg_df) else np.array([])

    feats["acoustic_scene_complexity"] = _safe_log_mean(all_pos) if len(all_pos) else np.nan
    feats["acoustic_target_intensity"] = _safe_log_mean(all_pos)
    feats["acoustic_target_contrast_ratio"] = (
        feats["acoustic_target_intensity"] / max(abs(_safe_log_mean(all_bg)), 1e-6)
        if len(all_bg) else np.nan
    )

    # Band contrast
    band_contrasts = [feats.get(f"maad_{col}__pos_minus_bg", np.nan) for col in BAND_COLS]
    valid_band = [v for v in band_contrasts if not np.isnan(v)]
    feats["acoustic_target_band_contrast"] = float(np.mean(valid_band)) if valid_band else np.nan

    # Event density contrast
    nroi_pos = feats.get("maad_nROI__pos_mean", np.nan)
    nroi_bg = feats.get("maad_nROI__bg_mean", np.nan)
    if not np.isnan(nroi_pos) and not np.isnan(nroi_bg) and abs(nroi_bg) > 1e-6:
        feats["acoustic_event_density_contrast"] = float(nroi_pos / nroi_bg)
    else:
        feats["acoustic_event_density_contrast"] = np.nan

    # ── Adaptive band features (wide vs narrow band comparison) ──
    if narrow_band is not None and species_band is not None and narrow_band != species_band:
        narrow_results = compute_for_file_list(pos_files, narrow_band)
        if narrow_results:
            narrow_df = pd.DataFrame(narrow_results)
            wide_contrast = feats.get("maad_target_band_power_frac__pos_minus_bg", np.nan)
            # Re-compute for narrow band
            narrow_pos = narrow_df["target_band_power_frac"].dropna().values if "target_band_power_frac" in narrow_df else np.array([])
            narrow_contrast = float(np.mean(narrow_pos)) - feats.get("maad_target_band_power_frac__bg_mean", 0.0) if len(narrow_pos) else np.nan
            use_narrow = (not np.isnan(narrow_contrast) and not np.isnan(wide_contrast)
                          and narrow_contrast > wide_contrast)
            feats["adaptive_band_fmin_hz"] = float(narrow_band[0] if use_narrow else species_band[0])
            feats["adaptive_band_fmax_hz"] = float(narrow_band[1] if use_narrow else species_band[1])
            feats["adaptive_band_source"] = int(use_narrow)  # 1 = narrow, 0 = wide
            feats["adaptive_band_power_frac_contrast"] = float(narrow_contrast if use_narrow else wide_contrast)

    return feats


def _resolve_audio_path(filename: str, audio_root: str, aviary_id: str) -> Optional[str]:
    """Try various path layouts to find an audio file on disk."""
    candidates = [
        filename,  # absolute or relative as stored
        str(Path(audio_root) / aviary_id / filename),
        str(Path(audio_root) / aviary_id / Path(filename).name),
        str(Path(audio_root) / Path(filename).name),
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None



def extract_embedding_batch(clip_paths, embedder="birdnet"):
    """
    Extract a fixed-length embedding per clip using a PRETRAINED encoder.

    birdnetlib exposes embeddings directly:
        from birdnetlib import Recording
        from birdnetlib.analyzer import Analyzer
        analyzer = Analyzer()
        # Use the embedding layer output
    """
    
    from birdnetlib.analyzer import Analyzer
    from birdnetlib import Recording

    analyzer = Analyzer()
    embeddings = []
    for path in clip_paths:
        try:
            rec = Recording(analyzer, path, min_conf=0.0)
            rec.analyze()
            emb = getattr(rec, "embeddings", None)
            embeddings.append(emb)
        except Exception:
            embeddings.append(None)

    valid = [(i, e) for i, e in enumerate(embeddings) if e is not None]
    if not valid:
        return np.array([])

    idx, embs = zip(*valid)
    return np.array(embs)


def cluster_distinct_callers(embeddings: np.ndarray, min_cluster_size: int = 2):
    """
    HDBSCAN over call embeddings → number of distinct clusters.
    Chosen over k-means because we don't know the true number of individuals.
    """
    import hdbscan
    if len(embeddings) < min_cluster_size:
        return len(embeddings), np.arange(len(embeddings))
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    labels = clusterer.fit_predict(embeddings)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    # treat each noise point as its own singleton caller (conservative choice)
    distinct_estimate = n_clusters + n_noise
    return distinct_estimate, labels


def compute_embedding_features(embeddings: np.ndarray) -> dict:
    """Aggregate embedding-level features used in the official baseline."""
    feats = {}
    if len(embeddings) == 0:
        return feats

    feats["embedding_count"] = len(embeddings)
    norms = np.linalg.norm(embeddings, axis=1)
    feats["embedding_mean_norm"] = float(np.mean(norms))
    feats["embedding_var_mean"] = float(np.mean(np.var(embeddings, axis=0)))

    if len(embeddings) >= 2:
        # First PC ratio (variance explained by PC1)
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=min(2, len(embeddings) - 1))
            pca.fit(embeddings)
            feats["embedding_first_pc_ratio"] = float(pca.explained_variance_ratio_[0])
        except Exception:
            feats["embedding_first_pc_ratio"] = np.nan

        # Mean pairwise distance (subsample to 50 to avoid O(n^2) on large sets)
        sample = embeddings if len(embeddings) <= 50 else embeddings[
            np.random.RandomState(0).choice(len(embeddings), 50, replace=False)
        ]
        from sklearn.metrics.pairwise import euclidean_distances
        dm = euclidean_distances(sample)
        upper = dm[np.triu_indices_from(dm, k=1)]
        feats["embedding_mean_pairwise_distance"] = float(np.mean(upper))
        feats["embedding_median_nn_distance"] = float(np.median(dm.sum(axis=1) / (len(sample) - 1)))

        distinct, _ = cluster_distinct_callers(embeddings)
        feats["embedding_cluster_count_proxy"] = distinct

    return feats


def aggregate_features_for_aviary_species(detections: pd.DataFrame,
                                           aviary_id: str,
                                           species: str,
                                           audio_root: str = "data/raw",
                                           day_mapping: Optional[Dict] = None,
                                           recording_hours: float = None,
                                           sample_ratio: float = 1.0) -> dict:
    """
    Combine Family A (detection stats + bout structure + MAAD indices) and
    Family B (embedding clustering) into one feature row for (aviary, species).

    Parameters
    ----------
    sample_ratio : float
        If < 1.0, detection counts are scaled by 1/sample_ratio to estimate
        full-aviary totals (used in --fast mode with subsampled clips).
        Rates and proportions are NOT scaled (they're already relative).
    """
    from detect_species import normalize_species_name

    species_norm = normalize_species_name(species)

    # Ensure timestamp column is populated
    detections = ensure_timestamp_col(detections, day_mapping=day_mapping)

    # Subset to this aviary × species
    aviary_mask = (
        (detections.get("aviary_id", pd.Series("", index=detections.index)) == aviary_id)
        | (detections.get("aviary_id", pd.Series("", index=detections.index)) == "")
    )
    species_mask = detections["species_common_name"] == species_norm
    sub = detections[aviary_mask & species_mask].copy()

    feats = {
        "aviary_id": aviary_id,
        "species": species,
        "species_norm": species_norm,
    }

    # Scale factor for absolute counts (1.0 = full data, >1.0 = subsampled)
    count_scale = 1.0 / max(sample_ratio, 1e-6) if sample_ratio < 1.0 else 1.0

    if len(sub) == 0:
        feats["n_detections"] = 0
        return feats

    # ── Basic detection stats ──
    raw_count = len(sub)
    scaled_count = int(round(raw_count * count_scale))
    feats["n_detections"] = scaled_count
    feats["total_detections"] = scaled_count
    feats["mean_confidence"] = float(sub["confidence"].mean())
    feats["std_confidence"] = float(sub["confidence"].std()) if len(sub) > 1 else 0.0

    # Recording hours estimate (default: assume 24h if not provided)
    if recording_hours is None:
        if "timestamp_sec" in sub.columns and sub["timestamp_sec"].notna().any():
            ts_range = sub["timestamp_sec"].max() - sub["timestamp_sec"].min()
            recording_hours = max(ts_range / 3600.0, 0.1)
            # When subsampled, the temporal span is artificially compressed
            # because we only see every Nth clip. Scale up the inferred span.
            if sample_ratio < 1.0:
                recording_hours = recording_hours / max(sample_ratio, 1e-6)
        else:
            recording_hours = 24.0

    feats["recording_hours"] = recording_hours
    feats["detection_rate_per_hour"] = scaled_count / max(recording_hours, 1e-6)
    feats["confidence_weighted_rate"] = float(sub["confidence"].sum() * count_scale) / max(recording_hours, 1e-6)
    feats["active_file_fraction"] = (sub["filename"].nunique()
                                      / max(detections["filename"].nunique(), 1))
    feats["active_files"] = int(round(sub["filename"].nunique() * count_scale))

    # ── Family A: bout structure (now wired up via timestamp_sec) ──
    bout_feats = compute_bout_features(sub, recording_hours=recording_hours)
    # Scale bout count by the sample ratio
    if sample_ratio < 1.0 and "bout_count" in bout_feats:
        bout_feats["bout_count"] = int(round(bout_feats["bout_count"] * count_scale))
        bout_feats["bout_rate_per_hour"] = bout_feats["bout_count"] / max(recording_hours, 1e-6)
    feats.update(bout_feats)

    # ── Family A: scikit-maad acoustic indices ──
    if MAAD_ENABLED and MAAD_AVAILABLE and audio_root and Path(audio_root).exists():
        maad_feats = compute_maad_for_detections(
            detections_df=detections,
            audio_root=audio_root,
            aviary_id=aviary_id,
            species_norm=species_norm,
        )
        feats.update(maad_feats)

    # ── Family B: embedding clustering ──
    if "embedding" in sub.columns:
        try:
            emb_matrix = np.stack(sub["embedding"].values)
            emb_feats = compute_embedding_features(emb_matrix)
            feats.update(emb_feats)
        except Exception:
            pass

    return feats


def build_feature_table(detections: pd.DataFrame,
                         aviary_species_pairs,
                         audio_root: str = "data/raw",
                         day_mapping: Optional[Dict] = None,
                         sample_ratio: float = 1.0) -> pd.DataFrame:
    """
    Build the full feature table for all (aviary, species) pairs.

    Parameters
    ----------
    sample_ratio : float
        Passed through to aggregate_features_for_aviary_species for
        scaling detection counts when using subsampled data.
    """
    rows = [
        aggregate_features_for_aviary_species(
            detections, a, s, audio_root=audio_root,
            day_mapping=day_mapping, sample_ratio=sample_ratio,
        )
        for a, s in aviary_species_pairs
    ]
    return pd.DataFrame(rows)