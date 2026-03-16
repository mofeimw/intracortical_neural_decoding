"""
Shared utilities for Project 2 Phase 1 methods.

Data loading, masking simulation, local evaluation, submission building.
Import from method directories via:
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from data_utils import ...
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'kaggle_data')
N_CHANNELS = 96
N_MASKED_CHANNELS = 30
N_MASKED_TRIALS = 10


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metadata(data_dir: str = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, 'metadata.csv'))


def load_session(data_dir: str, session_id: str, is_test: bool = False):
    """Load a single session's arrays.

    Returns dict with keys: sbp, kinematics, start_bins, end_bins, n_trials.
    For test sessions also includes: mask, sbp_masked.
    """
    split_dir = 'test' if is_test else 'train'
    base = os.path.join(data_dir, split_dir)

    result = {}
    if is_test:
        result['sbp_masked'] = np.load(os.path.join(base, f'{session_id}_sbp_masked.npy'))
        result['mask'] = np.load(os.path.join(base, f'{session_id}_mask.npy'))
    else:
        result['sbp'] = np.load(os.path.join(base, f'{session_id}_sbp.npy'))

    result['kinematics'] = np.load(os.path.join(base, f'{session_id}_kinematics.npy'))
    tri = np.load(os.path.join(base, f'{session_id}_trial_info.npz'))
    result['start_bins'] = tri['start_bins']
    result['end_bins'] = tri['end_bins']
    result['n_trials'] = int(tri['n_trials'])
    return result


def load_all_train_sessions(data_dir: str = DATA_DIR,
                            session_ids: Optional[List[str]] = None):
    """Load multiple training sessions. Returns dict[session_id -> session_data]."""
    meta = load_metadata(data_dir)
    if session_ids is None:
        session_ids = meta[meta['split'] == 'train']['session_id'].tolist()
    sessions = {}
    for sid in session_ids:
        sessions[sid] = load_session(data_dir, sid, is_test=False)
    return sessions


# ---------------------------------------------------------------------------
# Masking simulation (reproduces test-set masking on train data)
# ---------------------------------------------------------------------------

def simulate_masking(sbp: np.ndarray,
                     start_bins: np.ndarray,
                     end_bins: np.ndarray,
                     n_trials: int,
                     n_masked_trials: int = N_MASKED_TRIALS,
                     n_masked_channels: int = N_MASKED_CHANNELS,
                     seed: Optional[int] = None) -> np.ndarray:
    """Create a boolean mask array matching test-set masking procedure.

    Randomly selects `n_masked_trials` trials, then for each time bin in those
    trials masks `n_masked_channels` out of 96 channels.

    Returns boolean mask of shape (N_bins, 96), True = masked.
    """
    rng = np.random.RandomState(seed)
    mask = np.zeros_like(sbp, dtype=bool)

    trial_indices = rng.choice(n_trials, size=n_masked_trials, replace=False)
    for ti in trial_indices:
        start, end = int(start_bins[ti]), int(end_bins[ti])
        for t in range(start, end):
            channels = rng.choice(N_CHANNELS, size=n_masked_channels, replace=False)
            mask[t, channels] = True
    return mask


# ---------------------------------------------------------------------------
# Local NMSE evaluation (mirrors kaggle_data/metric.py)
# ---------------------------------------------------------------------------

def compute_nmse(sbp_true: np.ndarray,
                 sbp_pred: np.ndarray,
                 mask: np.ndarray,
                 session_id: str = "S000") -> float:
    """Compute NMSE for a single session.

    sbp_true: (N, 96) full ground-truth SBP
    sbp_pred: (N, 96) predictions (only masked locations matter)
    mask: (N, 96) boolean, True = masked
    """
    channel_var = sbp_true.var(axis=0)
    channel_var = np.clip(channel_var, 1e-10, None)

    nmse_per_channel = []
    for c in range(N_CHANNELS):
        m = mask[:, c]
        if m.sum() == 0:
            continue
        mse = np.mean((sbp_true[m, c] - sbp_pred[m, c]) ** 2)
        nmse_per_channel.append(mse / channel_var[c])

    if len(nmse_per_channel) == 0:
        return 0.0
    return float(np.mean(nmse_per_channel))


def compute_nmse_multi(results: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> float:
    """Compute NMSE across multiple sessions.

    results: list of (sbp_true, sbp_pred, mask, session_id) tuples.
    Returns the grand mean NMSE (mean over all (session, channel) groups).
    """
    all_nmse = []
    for sbp_true, sbp_pred, mask, sid in results:
        channel_var = sbp_true.var(axis=0)
        channel_var = np.clip(channel_var, 1e-10, None)
        for c in range(N_CHANNELS):
            m = mask[:, c]
            if m.sum() == 0:
                continue
            mse = np.mean((sbp_true[m, c] - sbp_pred[m, c]) ** 2)
            all_nmse.append(mse / channel_var[c])

    if len(all_nmse) == 0:
        return 0.0
    return float(np.mean(all_nmse))


# ---------------------------------------------------------------------------
# Validation session selection
# ---------------------------------------------------------------------------

def get_validation_sessions(data_dir: str = DATA_DIR,
                            n_hard: int = 14,
                            n_easy: int = 6,
                            seed: int = 42) -> Tuple[List[str], List[str]]:
    """Split training sessions into train-subset and validation-subset.

    Mimics the test difficulty distribution:
    - n_hard sessions: the last chronological training sessions (creates temporal gap)
    - n_easy sessions: randomly sampled from remaining sessions

    Returns (train_session_ids, val_session_ids).
    """
    meta = load_metadata(data_dir)
    train_meta = meta[meta['split'] == 'train'].sort_values('day').reset_index(drop=True)
    all_train_ids = train_meta['session_id'].tolist()

    hard_val = all_train_ids[-n_hard:]
    remaining = all_train_ids[:-n_hard]

    rng = np.random.RandomState(seed)
    easy_idx = rng.choice(len(remaining), size=n_easy, replace=False)
    easy_val = [remaining[i] for i in sorted(easy_idx)]

    val_ids = set(hard_val + easy_val)
    train_ids = [s for s in all_train_ids if s not in val_ids]

    return train_ids, sorted(val_ids)


def get_val_difficulty_labels(val_session_ids: List[str],
                              train_session_ids: List[str],
                              data_dir: str = DATA_DIR) -> Dict[str, str]:
    """Assign easy/medium/hard labels to validation sessions based on temporal
    distance to nearest training session (same logic as the competition)."""
    meta = load_metadata(data_dir)
    day_map = dict(zip(meta['session_id'], meta['day']))
    train_days = np.array([day_map[s] for s in train_session_ids])

    labels = {}
    for sid in val_session_ids:
        d = day_map[sid]
        min_dist = np.min(np.abs(train_days - d))
        if min_dist <= 5:
            labels[sid] = 'easy'
        elif min_dist <= 30:
            labels[sid] = 'medium'
        else:
            labels[sid] = 'hard'
    return labels


# ---------------------------------------------------------------------------
# Submission CSV building
# ---------------------------------------------------------------------------

def build_submission(predictions: Dict[str, np.ndarray],
                     data_dir: str = DATA_DIR,
                     output_path: str = 'submission.csv') -> pd.DataFrame:
    """Build submission CSV from per-session prediction arrays.

    predictions: dict[session_id -> (N_bins, 96) predicted SBP array]
    Aligns with test_mask.csv to produce the required submission format.
    """
    test_mask_df = pd.read_csv(os.path.join(data_dir, 'test_mask.csv'))

    predicted_values = []
    for _, row in test_mask_df.iterrows():
        sid = row['session_id']
        t = int(row['time_bin'])
        c = int(row['channel'])
        predicted_values.append(float(predictions[sid][t, c]))

    submission = pd.DataFrame({
        'sample_id': test_mask_df['sample_id'],
        'predicted_sbp': predicted_values,
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path} ({len(submission)} rows)")
    return submission


# ---------------------------------------------------------------------------
# Per-session normalization helpers
# ---------------------------------------------------------------------------

def session_zscore_params(sbp: np.ndarray,
                          mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std from observed (unmasked) data.

    Returns (mean_per_channel, std_per_channel), each shape (96,).
    """
    if mask is not None:
        observed = np.where(~mask, sbp, np.nan)
        mean = np.nanmean(observed, axis=0)
        std = np.nanstd(observed, axis=0)
    else:
        mean = sbp.mean(axis=0)
        std = sbp.std(axis=0)

    std = np.clip(std, 1e-8, None)
    return mean, std


def zscore_normalize(sbp: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (sbp - mean[None, :]) / std[None, :]


def zscore_denormalize(sbp_z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return sbp_z * std[None, :] + mean[None, :]


# ---------------------------------------------------------------------------
# Signal preprocessing
# ---------------------------------------------------------------------------

def temporal_smooth(sbp: np.ndarray, alpha: float = 0.3,
                    mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Causal exponential moving average along time axis.

    out[t] = alpha * sbp[t] + (1 - alpha) * out[t-1]
    Higher alpha = less smoothing (alpha=1.0 = no smoothing).
    Masked bins (if mask provided) are skipped — they keep their value
    and don't update the EMA state.
    """
    out = sbp.copy()
    for t in range(1, sbp.shape[0]):
        if mask is not None and mask[t].any():
            continue
        out[t] = alpha * sbp[t] + (1 - alpha) * out[t - 1]
    return out


def common_average_reference(sbp: np.ndarray,
                             mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Subtract per-time-bin mean across observed channels.

    Removes shared noise (e.g. reference drift, electrical artifacts).
    Only computes mean over unmasked channels when mask is provided.
    """
    out = sbp.copy()
    if mask is not None:
        observed = np.where(~mask, sbp, np.nan)
        car = np.nanmean(observed, axis=1, keepdims=True)
        car = np.nan_to_num(car, nan=0.0)
    else:
        car = sbp.mean(axis=1, keepdims=True)
    out = out - car
    if mask is not None:
        out[mask] = sbp[mask]
    return out


def robust_zscore_params(sbp: np.ndarray,
                         mask: Optional[np.ndarray] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Median / MAD based normalization (robust to outliers).

    Returns (median_per_channel, mad_per_channel) each shape (96,).
    MAD is scaled by 1.4826 to be consistent with std for normal data.
    """
    if mask is not None:
        observed = np.where(~mask, sbp, np.nan)
        med = np.nanmedian(observed, axis=0)
        mad = np.nanmedian(np.abs(observed - med[None, :]), axis=0) * 1.4826
    else:
        med = np.median(sbp, axis=0)
        mad = np.median(np.abs(sbp - med[None, :]), axis=0) * 1.4826
    mad = np.clip(mad, 1e-8, None)
    return med, mad
