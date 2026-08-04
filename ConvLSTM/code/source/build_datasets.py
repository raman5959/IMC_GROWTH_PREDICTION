"""
Dataset construction for the ConvLSTM IMC surrogate.
"""

from __future__ import annotations
from pathlib import Path
from typing import Sequence, Optional, Dict
import numpy as np
from scipy.interpolate import LinearNDInterpolator, griddata
import tensorflow as tf

GRID_H: int = 460
GRID_W: int = 526


def _interpolate_snapshot(
    xy_norm: np.ndarray,
    values: np.ndarray,
    grid_h: int,
    grid_w: int,
    method: str = "linear",
) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, grid_w, dtype=np.float32)
    yi = np.linspace(0.0, 1.0, grid_h, dtype=np.float32)
    xi_grid, yi_grid = np.meshgrid(xi, yi)
    target_pts = np.stack([xi_grid.ravel(), yi_grid.ravel()], axis=1)

    if method == "linear":
        interp_model = LinearNDInterpolator(xy_norm, values, fill_value=0.0)
        grid_vals = interp_model(target_pts)
    else:
        grid_vals = griddata(
            xy_norm, values, target_pts, method=method, fill_value=0.0
        )

    grid_vals = np.nan_to_num(grid_vals, nan=0.0)
    return grid_vals.reshape(grid_h, grid_w, -1).astype(np.float32)


# script's channel order ever changes. This must NEVER be derived from feature_cols.
RAW_CHANNEL_ORDER = ("x", "y", "c", "grain_angle")  #this order is determined by the order in extract_moose_imc


def _normalize_tensor(raw_tensor, raw_channel_order=RAW_CHANNEL_ORDER):
    norm_tensor = np.zeros_like(raw_tensor)
    skip_indices = {
        i for i, c in enumerate(raw_channel_order) if c in {"x", "y"}
    }
    angle_indices = {
        i for i, c in enumerate(raw_channel_order) if c == "grain_angle"
    }
    c_indices = {i for i, c in enumerate(raw_channel_order) if c == "c"}

    for c in range(raw_tensor.shape[-1]):
        channel_data = raw_tensor[..., c]
        if c in skip_indices:
            norm_tensor[..., c] = channel_data
        elif c in angle_indices:
            norm_tensor[..., c] = channel_data / 90.0  #normalizes grain_angle based on max of 90
        elif c in c_indices:
            # c is physically bounded [0,1] across every simulation — clip
            norm_tensor[..., c] = np.clip(channel_data, 0.0, 1.0)
        else:
            c_min, c_max = np.min(channel_data), np.max(channel_data) #normalization for all other features
            norm_tensor[..., c] = (
                0.0
                if c_max == c_min
                else (channel_data - c_min) / (c_max - c_min)
            )
    return norm_tensor


def _load_and_interpolate_npy(
    path,
    feature_cols,
    target_cols,
    grid_h,
    grid_w,
    interp_method,
    raw_channel_order=RAW_CHANNEL_ORDER,
):
    raw = np.load(path)
    if raw.ndim == 2:
        raw = np.expand_dims(raw, axis=0)
    T, N, C = raw.shape

    if C != len(raw_channel_order):
        raise ValueError(
            f"{path}: file has {C} channels but RAW_CHANNEL_ORDER declares "
            f"{len(raw_channel_order)} {raw_channel_order}. Update RAW_CHANNEL_ORDER."
        )

    raw = _normalize_tensor(raw, raw_channel_order)
    col_to_idx = {
        name: i for i, name in enumerate(raw_channel_order)
    }  # <-- raw layout, not feature_cols

    for col in feature_cols:
        if col not in col_to_idx:
            raise ValueError(
                f"'{col}' not in raw_channel_order {raw_channel_order}"
            )
    if target_cols not in col_to_idx:
        raise ValueError(
            f"Target '{target_cols}' not in raw_channel_order {raw_channel_order}"
        )

    x_idx, y_idx, target_idx = (
        col_to_idx["x"],
        col_to_idx["y"],
        col_to_idx[target_cols],
    )
    feat_indices = [
        col_to_idx[col] for col in feature_cols
    ]  # feature_cols only controls OUTPUT order now

    X_seq, y_seq = [], []
    for t in range(T):
        raw_t = raw[t]
        xy_norm = raw_t[:, [x_idx, y_idx]]
        feat_vals = raw_t[:, feat_indices]
        target_vals = raw_t[:, [target_idx]]
        all_vals = np.concatenate([feat_vals, target_vals], axis=1)
        grid_t = _interpolate_snapshot(
            xy_norm, all_vals, grid_h, grid_w, method=interp_method
        )
        X_seq.append(grid_t[:, :, :-1])
        y_seq.append(grid_t[:, :, -1:])

    return np.array(X_seq), np.array(y_seq)


def _build_sliding_window_dataset(
    ds, sequence_length, batch_size, shuffle, seed, feature_cols
):
    # Windowing
    ds = ds.window(size=sequence_length, shift=1, drop_remainder=True)

    # Flatten
    ds = ds.flat_map(
        lambda x_w, y_w: tf.data.Dataset.zip(
            (
                x_w.batch(sequence_length, drop_remainder=True),
                y_w.batch(sequence_length, drop_remainder=True),
            )
        )
    )

    # FORCE STATIC SHAPES:
    def force_shape(x, y):
        x = tf.ensure_shape(
            x, [sequence_length, 460, 526, len(feature_cols)]
        )
        y = tf.ensure_shape(y, [sequence_length, 460, 526, 1])
        return x, y

    ds = ds.map(force_shape, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(buffer_size=100, seed=seed)

    return ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def make_datasets(
    *,
    data_root,
    feature_cols: Sequence[str],
    target_cols: str = "c",
    batch_size: int = 5,
    sequence_length: int = 10,
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
    interp_method: str = "linear",
    train_subdir: str = "",
    test_subdirs: Optional[Dict[str, str]] = None,
    shuffle_train: bool = True,
    seed: int = 42,
) -> Dict[str, tf.data.Dataset]:
    data_root = Path(data_root)

    def _load_split(folder, shuffle: bool) -> tf.data.Dataset:
        folder_path = Path(folder)
        npy_files = sorted(folder_path.glob("*.npy"))
        if not npy_files:
            raise FileNotFoundError(f"No .npy files found in {folder_path}")

        # The Generator
        CLIP_VAL: float = 0.5
        
        def generator():
            import gc
            for fp in npy_files:
                X_grid, y_grid = _load_and_interpolate_npy(fp, feature_cols,
    target_cols, grid_h, grid_w, interp_method)

                T = X_grid.shape[0]
                n_windows = T - sequence_length

                if n_windows > 0:
                    for i in range(n_windows):
                        # The absolute target we want to predict
                        y_next = y_grid[i + 1 : i + 1 + sequence_length]
        
                        # Yield the absolute concentration sequence
                        yield X_grid[i : i + sequence_length], y_next

                del X_grid
                del y_grid
                gc.collect()

        ds = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(
                    shape=(sequence_length, grid_h, grid_w, len(feature_cols)),
                    dtype=tf.float32,
                ),
                tf.TensorSpec(
                    shape=(sequence_length, grid_h, grid_w, 1),
                    dtype=tf.float32,
                ),
            ),
        )

        if shuffle:
            ds = ds.shuffle(buffer_size=100, seed=seed)

        return ds.batch(batch_size, drop_remainder=True).prefetch(1)

    datasets = {
        "train": _load_split(data_root / "trainDS", shuffle=shuffle_train),
        "val": _load_split(data_root / "valDS", shuffle=False),
    }

    if test_subdirs:
        for key, subdir in test_subdirs.items():
            datasets[key] = _load_split(data_root / subdir, shuffle=False)

    return datasets
