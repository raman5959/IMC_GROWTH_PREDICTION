# source/predict_full_simulation_metrics.py
# Rewritten for continuous IMC concentration field prediction (Cu mole fraction c ∈ [0,1])
# Replaces binary fracture mask metrics with regression metrics: MSE, MAE, RMSE, Max Error, and Pixel Accuracy

from __future__ import annotations

import os
import time
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from tqdm import tqdm



def interface_masked_rmse(gt: np.ndarray, pred: np.ndarray, grad_threshold_percentile: float = 90.0) -> float:
    """
    RMSE computed only on pixels near the interface (top N% gradient magnitude).
    Assumes gt and pred are 2D arrays of shape (H, W).
    """
    # Calculate spatial gradients in Y (axis 0) and X (axis 1)
    dy = np.diff(gt, axis=0, append=gt[-1:, :])
    dx = np.diff(gt, axis=1, append=gt[:, -1:])
    grad_mag = np.sqrt(dy**2 + dx**2)
    
    # Define the interface mask based on the top percentile of gradients
    thresh = np.percentile(grad_mag, grad_threshold_percentile)
    mask = grad_mag >= thresh
    
    if np.sum(mask) == 0:
        return 0.0

    # Calculate RMSE only on the masked pixels
    err = (pred - gt) ** 2
    return float(np.sqrt(np.mean(err[mask])))
    
import tensorflow as tf

def _flatten_time(y: tf.Tensor) -> tf.Tensor:
    """(B, T, H, W, C) -> (B*T, H, W, C). Needed because tf.image.image_gradients
    only accepts 4D (N, H, W, C) tensors, but our sequences are 5D."""
    shape = tf.shape(y)
    B, T, H, W = shape[0], shape[1], shape[2], shape[3]
    C = y.shape[-1]  # static channel count (1 for c)
    return tf.reshape(y, [B * T, H, W, C])
    
#weighted mse used for metrics, not loss
def weighted_mse_interface_metric(y_true: tf.Tensor, y_pred: tf.Tensor,
                            weight_scale: float = 10.0) -> tf.Tensor:
    if y_true.ndim == 2:
        y_true = np.expand_dims(y_true, axis=(0, 1, -1)) # (1, 1, H, W, 1)
    elif y_true.ndim == 4:
        y_true = np.expand_dims(y_true, axis=1)         # (B, 1, H, W, C)
        
    if y_pred.ndim == 2:
        y_pred = np.expand_dims(y_pred, axis=(0, 1, -1))
    elif y_pred.ndim == 4:
        y_pred = np.expand_dims(y_pred, axis=1)

    # Convert to tensors
    yt_tensor = tf.convert_to_tensor(y_true, dtype=tf.float32)
    yp_tensor = tf.convert_to_tensor(y_pred, dtype=tf.float32)

    # Use your exact mapping logic
    yt_flat = _flatten_time(yt_tensor)
    dy, dx = tf.image.image_gradients(yt_flat)
    grad_mag = tf.sqrt(tf.square(dy) + tf.square(dx) + 1e-12)

    max_grad = tf.reduce_max(grad_mag, axis=[1, 2, 3], keepdims=True) + 1e-8
    grad_norm = grad_mag / max_grad

    weight = 1.0 + weight_scale * grad_norm
    weight = tf.reshape(weight, tf.shape(yt_tensor))

    sq_err = tf.square(yp_tensor - yt_tensor)
    result = tf.reduce_mean(weight * sq_err)
    
    return float(result.numpy())
    
    
    
# -----------------------------
# Regression metrics
# -----------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, tolerance_percent: float = 5.0):
    """
    Compute per-frame regression metrics over all pixels.
    """
    diff = y_pred.ravel() - y_true.ravel()
    abs_err = np.abs(diff)
    
    mse  = float(np.mean(diff ** 2))
    mae  = float(np.mean(abs_err))
    rmse = float(np.sqrt(mse))
    max_err = float(np.max(abs_err))
    
    # Pixel Accuracy within Tolerance
    abs_tolerance = tolerance_percent / 100.0
    correct_pixels = np.sum(abs_err <= abs_tolerance)
    accuracy_pct = float((correct_pixels / y_true.size) * 100.0)
    
    int_weighted_mse = weighted_mse_interface_metric(y_true, y_pred)
    
    # Interface Masked RMSE (Top 10% gradients)
    int_rmse = interface_masked_rmse(y_true, y_pred, grad_threshold_percentile=90.0)
    
    # The return statement now perfectly matches the 7 variables expected in your loop
    return mse, mae, rmse, max_err, accuracy_pct, int_rmse, int_weighted_mse

   
# -----------------------------
# Time-series metric plot
# -----------------------------
def plot_metric_over_time(
    df: pd.DataFrame,
    save_path: str,
    *,
    y_col: str,
    y_label: str,
    frames_per_ns: float | None = None,
    linewidth: float = 2.0,
    show: bool = False,
):
    if y_col not in df.columns:
        raise ValueError(f"Column '{y_col}' not found in dataframe.")

    if "time_ns" in df.columns:
        x = pd.to_numeric(df["time_ns"], errors="coerce").to_numpy()
        x_label = "Time (ns)"
    else:
        x = pd.to_numeric(df["frame_id"], errors="coerce").to_numpy()
        if frames_per_ns is not None:
            x = x / float(frames_per_ns)
            x_label = "Time (ns)"
        else:
            x_label = "Frame Number"

    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)

    plt.figure(figsize=(19, 12))
    plt.plot(x[valid], y[valid], linewidth=linewidth)
    plt.xlabel(x_label, fontsize=35)
    plt.ylabel(y_label, fontsize=35)
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    if show:
        plt.show()
    else:
        plt.close()
    print(f"Saved plot: {save_path}")


# -----------------------------
# Side-by-side frame visualizer
# -----------------------------
def save_concentration_comparison(
    gt: np.ndarray,
    pred: np.ndarray,
    save_path: str,
    frame_id: int,
    vmin: float = 0.0,
    vmax: float = 1.0,
    max_err_limit: float = 1.0 
):
    """
    Save a side-by-side PNG: Ground Truth | Prediction | Absolute Error.
    """
    err = np.abs(pred - gt)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(np.flipud(gt),   cmap="hot", vmin=vmin, vmax=vmax, origin="upper")
    axes[0].set_title(f"Ground Truth c  (frame {frame_id})", fontsize=11)
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(np.flipud(pred), cmap="hot", vmin=vmin, vmax=vmax, origin="upper")
    axes[1].set_title("Predicted c", fontsize=11)
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # Use max_err_limit to keep the color scale constant
    im2 = axes[2].imshow(np.flipud(err),  cmap="viridis", vmin=0.0, vmax=max_err_limit, origin="upper")
    axes[2].set_title(f"Abs Error  (max={err.max():.4f})", fontsize=11)
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# -----------------------------
# Model input channel helper
# -----------------------------
def _get_model_expected_channels(model) -> int:
    input_shape = getattr(model, "input_shape", None)
    if input_shape is None:
        raise ValueError("Could not read model.input_shape.")
    shape = input_shape[0] if isinstance(input_shape, list) else input_shape
    if len(shape) < 5 or shape[-1] is None:
        raise ValueError(f"Cannot infer channel count from model.input_shape={input_shape}")
    return int(shape[-1])


# -----------------------------
# Main prediction function
# -----------------------------
def predict_full_simulation_continuous_ar_with_metrics(
    datasets_dict,
    model,
    out_dir: str,
    *,
    concentration_channel_idx: int = 2,
    max_batches: Optional[int] = None,
    max_ar_steps: Optional[int] = None,
    prefix: str = "frame",
    csv_path: Optional[str] = None,
    frames_per_ns: float | None = None,
    save_images: bool = True,
    image_every_n: int = 1,
    tolerance_percent: float = 5.0,     
    max_err_limit: float = 1,         
) -> pd.DataFrame:
    """
    Autoregressive rollout for IMC concentration field prediction.
    """
    os.makedirs(out_dir, exist_ok=True)
    if csv_path is None:
        csv_path = os.path.join(out_dir, "per_frame_metrics.csv")

    t0 = time.time()
    rows = []
    frame_counter = 0
    step_idx = 0

    model_expected_channels = _get_model_expected_channels(model)

    iterator = iter(datasets_dict.take(max_batches) if max_batches is not None else datasets_dict)

    # ── Initialize from first window ────────────────────────────────────────
    try:
        X0, y0 = next(iterator)
    except StopIteration:
        raise ValueError("datasets_dict is empty.")

    X_ar = X0.numpy().astype(np.float32)
    y_np = y0.numpy().astype(np.float32)

    if X_ar.ndim != 5:
        raise ValueError(f"Expected X shape (B,T,H,W,C), got {X_ar.shape}")

    B, T, H, W, Cin = X_ar.shape

    # Channel count sanity check
    if Cin != model_expected_channels:
        raise ValueError(
            f"Dataset Cin={Cin} does not match model expected Cin={model_expected_channels}. "
            f"Rebuild the model or re-run the data pipeline."
        )

    if concentration_channel_idx >= Cin:
        raise ValueError(
            f"concentration_channel_idx={concentration_channel_idx} out of range for Cin={Cin}"
        )

    print(f"Starting AR rollout | B={B} T={T} H={H} W={W} Cin={Cin}")
    print(f"concentration_channel_idx={concentration_channel_idx}")

# ── Initialize ──────────────────────────────────────────────────────────
    # Pull ground truth directly as absolute concentration
    current_y_gt = X_ar[:, -1, :, :, concentration_channel_idx]
    pbar = tqdm(desc="AR rollout", total=max_ar_steps)

    while True:
        # ── Predict Absolute Concentration ──────────────────────────────────
        pred_raw = model.predict(X_ar, verbose=0) # (B, T, H, W, 1)
        
        # Take the last frame prediction and ensure it stays in physical bounds [0, 1]
        pred_last = np.clip(pred_raw[:, -1, :, :, 0], 0.0, 1.0)
        
        # ── Metrics & saving ────────────────────────────────────────────────
        for i in range(B):
            gt   = current_y_gt[i]    # (H, W)
            pred = pred_last[i]       # (H, W)

            # Metrics
            mse, mae, rmse, max_err, accuracy_pct, int_rmse, int_weighted_mse = regression_metrics(gt, pred, tolerance_percent=tolerance_percent)

            row = {
                "frame_id":    frame_counter,
                "rollout_step": step_idx,
                "i_in_batch":  i,
                "H": H, "W": W,
                "mse":     mse,
                "mae":     mae,
                "rmse":    rmse,
                "max_err": max_err,
                "accuracy_pct": accuracy_pct,             
                "int_rmse": int_rmse,
                "int_weighted_mse": int_weighted_mse,
                "pred_mean": float(pred.mean()),
                "gt_mean":   float(gt.mean()),
                "pred_max":  float(pred.max()),
                "gt_max":    float(gt.max()),
            }
            rows.append(row)
            
            if save_images and (frame_counter % image_every_n == 0):
                img_path = os.path.join(out_dir, f"{prefix}_{frame_counter:06d}.png")
                save_concentration_comparison(gt, pred, img_path, frame_id=frame_counter, max_err_limit=max_err_limit)

            frame_counter += 1

        pbar.update(1)

        # ── Advance AR window ────────────────────────────────────────────────
        try:
            X_next_tensor, _ = next(iterator)
        except StopIteration:
            break

        X_next = X_next_tensor.numpy().astype(np.float32)

        X_ar_new = np.empty_like(X_ar)
        X_ar_new[:, :-1, :, :, :] = X_ar[:, 1:, :, :, :]
        X_ar_new[:, -1, :, :, :]  = X_next[:, -1, :, :, :] # Load real data for non-c channels

        # Inject your model's absolute prediction into the next window
        X_ar_new[:, -1, :, :, concentration_channel_idx] = pred_last

        X_ar = X_ar_new
        
        # Get ground truth for the next step directly from the data
        current_y_gt = X_next[:, -1, :, :, concentration_channel_idx]
        step_idx += 1

    pbar.close()

    # ── Save CSV ─────────────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {frame_counter} frames | CSV: {csv_path}")

    # ── Summary metric plots ──────────────────────────────────────────────────
    for metric, label in [
        ("mse", "MSE"), 
        ("mae", "MAE"), 
        ("rmse", "RMSE"), 
        ("max_err", "Max Abs Error"),
        ("accuracy_pct", f"% Pixels within {tolerance_percent}% of True Concentration"),
        ("int_weighted_mse", "Interface-Weighted Mean Squared Error"),
        ("int_rmse", "Interface Masked RMSE")
    ]:
        plot_metric_over_time(
            df,
            os.path.join(out_dir, f"{metric}_over_time.png"),
            y_col=metric,
            y_label=label,
            frames_per_ns=frames_per_ns,
        )
    # ── Print summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n── SUMMARY ──────────────────────────────")
    print(f"Frames:       {frame_counter}")
    print(f"Mean MSE:     {df['mse'].mean():.6f}")
    print(f"Mean MAE:     {df['mae'].mean():.6f}")
    print(f"Mean RMSE:    {df['rmse'].mean():.6f}")
    print(f"Mean IntRMSE: {df['int_rmse'].mean():.6f}") # <--- Print overall average
    print(f"Mean MaxErr:  {df['max_err'].mean():.6f}")
    print(f"{df['accuracy_pct'].mean():.2f}% of pixels were within {tolerance_percent}% of the real concentration.")
    print(f"Mean IntWeightedMSE: {df['int_weighted_mse'].mean():.6f}")
    print(f"Elapsed:      {elapsed:.1f} s")

    return df


