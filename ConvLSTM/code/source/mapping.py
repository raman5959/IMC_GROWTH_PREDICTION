# source/mapping.py
#includes loss function definition, filters for models, encoder, and deocder
"""
Mapping and model definitions for the ConvLSTM IMC surrogate.

Architecture change vs. prior version
--------------------------------------
tf.scatter_nd and all coordinate-binning logic have been removed.
build_datasets.py now delivers pre-interpolated (H × W) spatial fields,
so the mapper here only needs to:
  1. Accept (X_seq, y_seq) tensors already shaped (B, T, H, W, C_feat/1).
  2. Append normalised x/y coordinate channels to X.
  3. Return (X_img, y_img) ready for the ConvLSTM.

GridSpec still carries the physical coordinate arrays so that:
  - The coord-channel grids can be pre-built once at map-time.
  - Downstream visualisation / inverse-normalisation code that references
    grid.x_vals / grid.y_vals continues to work without modification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class MappingConfig:
    sequence_length: int = 10


@dataclass
class ModelConfig:
    sequence_length: int = 10
    dropout: float = 0.1
    lr: float = 1e-4
    clipnorm: float = 1.0
    Cin: int = 7          # set dynamically by map_existing_datasets
    seed: int = 42


@dataclass
class GridSpec:
    H: int
    W: int
    x_vals: np.ndarray          # (W,)  normalised x coords
    y_vals: np.ndarray          # (H,)  normalised y coords
    x_grid: np.ndarray          # (H, W, 1)  broadcast-ready, values in [0,1]
    y_grid: np.ndarray          # (H, W, 1)  broadcast-ready, values in [0,1]


# ---------------------------------------------------------------------------
# GridSpec construction
# ---------------------------------------------------------------------------

def build_grid_spec(grid_h: int, grid_w: int) -> GridSpec:
    """
    Build a GridSpec for a regular (grid_h × grid_w) Eulerian grid whose
    coordinates are uniformly distributed in [0, 1].

    This replaces the old _infer_grid_from_dataset_with_feature_cols, which
    inferred the grid by scanning unstructured node coordinates from the raw
    dataset.  Now that interpolation happens upstream in build_datasets.py,
    the grid is known analytically.
    """
    x_vals = np.linspace(0.0, 1.0, grid_w, dtype=np.float32)   # (W,)
    y_vals = np.linspace(0.0, 1.0, grid_h, dtype=np.float32)   # (H,)

    x_grid = np.tile(x_vals[None, :], (grid_h, 1))[:, :, None].astype(np.float32)  # (H,W,1)
    y_grid = np.tile(y_vals[:, None], (1, grid_w))[:, :, None].astype(np.float32)  # (H,W,1)

    return GridSpec(H=grid_h, W=grid_w, x_vals=x_vals, y_vals=y_vals,
                    x_grid=x_grid, y_grid=y_grid)


# ---------------------------------------------------------------------------
# Mapper builder  (pre-gridded tensors → model-ready tensors)
# ---------------------------------------------------------------------------

def build_pregridded_mapper(
    *,
    grid: GridSpec,
    mapping_cfg: MappingConfig,
    add_noise: bool = False,        
    c_idx: int = 2,               
) -> Tuple[callable, int]:
    
    H, W = grid.H, grid.W
    seq_len = int(mapping_cfg.sequence_length)

    x_grid_tf = tf.constant(grid.x_grid, dtype=tf.float32)   
    y_grid_tf = tf.constant(grid.y_grid, dtype=tf.float32)   

    @tf.function
    def mapper(Xb: tf.Tensor, yb: tf.Tensor):
        Xb = tf.cast(Xb, tf.float32)
        yb = tf.cast(yb, tf.float32)

        B = tf.shape(Xb)[0]

        # noise injection
        if add_noise:
            # Extract the concentration channel
            Xb_c = Xb[:, :, :, :, c_idx:c_idx+1]
            
            # Generate tiny Gaussian noise
            noise = tf.random.normal(shape=tf.shape(Xb_c), mean=0.0, stddev=0.02)
            
            # Add noise and strictly clip to valid physics [0, 1]
            Xb_c_noisy = tf.clip_by_value(Xb_c + noise, 0.0, 1.0)
            
            # Recombine Xb with the noisy concentration channel
            Xb = tf.concat([
                Xb[:, :, :, :, :c_idx], 
                Xb_c_noisy, 
                Xb[:, :, :, :, c_idx+1:]
            ], axis=-1)

        # Broadcast coordinate grids
        x_img = tf.broadcast_to(
            x_grid_tf[None, None, ...],
            tf.stack([B, seq_len, H, W, 1])
        )
        y_img = tf.broadcast_to(
            y_grid_tf[None, None, ...],
            tf.stack([B, seq_len, H, W, 1])
        )

        X_out = tf.concat([Xb, x_img, y_img], axis=-1)  

        # Finite-value guard
        X_out = tf.where(tf.math.is_finite(X_out), X_out, tf.zeros_like(X_out))
        yb    = tf.where(tf.math.is_finite(yb),    yb,    tf.zeros_like(yb))

        C_out = X_out.shape[-1]
        X_out.set_shape([None, seq_len, H, W, C_out])
        yb.set_shape(   [None, seq_len, H, W, 1])
        return X_out, yb

    return mapper, None

# ---------------------------------------------------------------------------
# Public mapping entrypoint
# ---------------------------------------------------------------------------

def map_existing_datasets(
    *,
    datasets_raw: Dict[str, tf.data.Dataset],
    mapping_cfg: MappingConfig,
    grid: GridSpec,
    grid_source_key: Optional[str] = None,
    concentration_channel_idx: int = 2,  # concentration index
) -> Tuple[Dict[str, tf.data.Dataset], GridSpec, int]:
    
    if not datasets_raw:
        raise ValueError("datasets_raw is empty.")

    if grid_source_key is None:
        grid_source_key = next(iter(datasets_raw.keys()))

    sample = next(iter(datasets_raw[grid_source_key].take(1)))
    Xb_sample = sample[0] if isinstance(sample, (tuple, list)) else sample
    C_feat = int(Xb_sample.shape[-1])
    C_img  = C_feat + 2   

    # Create TWO mappers: One for training (noisy), one for evaluation (clean)
    train_mapper, _ = build_pregridded_mapper(
        grid=grid, mapping_cfg=mapping_cfg, add_noise=True, c_idx=concentration_channel_idx
    )
    eval_mapper, _ = build_pregridded_mapper(
        grid=grid, mapping_cfg=mapping_cfg, add_noise=False, c_idx=concentration_channel_idx
    )

    mapped: Dict[str, tf.data.Dataset] = {}
    for name, ds in datasets_raw.items():
        # Only apply the noisy mapper to the training set
        current_mapper = train_mapper if name == "train" else eval_mapper
        
        mapped[name] = (
            ds
            .map(current_mapper, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )

    return mapped, grid, C_img
    
    
def _flatten_time(y: tf.Tensor) -> tf.Tensor:
    """(B, T, H, W, C) -> (B*T, H, W, C). Needed because tf.image.image_gradients
    only accepts 4D (N, H, W, C) tensors, but our sequences are 5D."""
    shape = tf.shape(y)
    B, T, H, W = shape[0], shape[1], shape[2], shape[3]
    C = y.shape[-1]  # static channel count (1 for c)
    return tf.reshape(y, [B * T, H, W, C])
 
 
def gradient_matching_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Penalizes mismatch in spatial gradients (dy, dx) between prediction and
    ground truth, independent of raw value error. Discourages the model from
    blurring/averaging away sharp interface texture, which plain (weighted)
    MSE alone will not penalize as long as pixel values stay close on average.
    """
    yt = _flatten_time(y_true)
    yp = _flatten_time(y_pred)
 
    dy_true, dx_true = tf.image.image_gradients(yt)
    dy_pred, dx_pred = tf.image.image_gradients(yp)
 
    return tf.reduce_mean(
        tf.square(dy_pred - dy_true) + tf.square(dx_pred - dx_true)
    )
    
  
 

    
    
@tf.keras.utils.register_keras_serializable()

 
def weighted_mse_interface(y_true: tf.Tensor, y_pred: tf.Tensor,
                            weight_scale: float = 10.0) -> tf.Tensor:
    """
    MSE weighted by local spatial-gradient magnitude of y_true, so interface
    pixels (large |grad c|) contribute up to (1 + weight_scale)x more to the
    loss than flat bulk pixels. Gradient magnitude is normalized per-sample
    (divided by its own max) so the weighting behaves consistently across
    simulations/frames with different absolute gradient scales.
 
    NOTE: because this down-weights bulk pixels relative to plain MSE, bulk
    fidelity (esp. Sn bulk, which isn't BC-anchored as tightly as Cu bulk)
    can drift if weight_scale is pushed too high. See combined loss below
    for a small explicit bulk floor.
    """
    yt_flat = _flatten_time(y_true)
    dy, dx = tf.image.image_gradients(yt_flat)
    grad_mag = tf.sqrt(tf.square(dy) + tf.square(dx) + 1e-12)
 
    max_grad = tf.reduce_max(grad_mag, axis=[1, 2, 3], keepdims=True) + 1e-8
    grad_norm = grad_mag / max_grad  # in [0, 1], per-sample normalized
 
    weight = 1.0 + weight_scale * grad_norm
    weight = tf.reshape(weight, tf.shape(y_true))  # back to (B,T,H,W,1)
 
    sq_err = tf.square(y_pred - y_true)
    return tf.reduce_mean(weight * sq_err)

    
    
    
def combined_interface_gradient_loss(grad_weight: float = 0.3,interface_weight_scale: float = 9.0, bulk_floor_weight: float = 0.05):
	def loss_fn(y_true, y_pred):
		mse_term = weighted_mse_interface(
			y_true, y_pred, weight_scale=interface_weight_scale
		)
		grad_term = gradient_matching_loss(y_true, y_pred)
		bulk_term = tf.reduce_mean(tf.square(y_pred - y_true))
		return mse_term + grad_weight * grad_term + bulk_floor_weight * bulk_term

	return loss_fn

"""
Factory returning a loss fn for model.compile(loss=...).

total_loss = weighted_mse_interface(weight_scale=interface_weight_scale)
		   + grad_weight * gradient_matching_loss
		   + bulk_floor_weight * plain_mse

- grad_weight: how strongly to penalize blurred/mismatched interface
  texture. Start at 0.3-0.5; raise if interface stays smooth, lower if
  training becomes unstable/noisy.
- interface_weight_scale: max extra weight (on top of 1x) given to the
  highest-gradient pixels. Lower this (e.g. 4.0) if bulk fidelity
  (esp. Sn bulk) is degrading.
- bulk_floor_weight: small constant-weight plain MSE term so bulk pixels
  always retain some nonzero pressure regardless of interface weighting.
"""
     


    
# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_convlstm_model(cfg: ModelConfig, grid: GridSpec) -> keras.Model:
    """
    Deep ConvLSTM2D encoder–decoder for spatiotemporal regression of the IMC
    concentration field  c ∈ [0, 1].

    Pad-pool-upsample-crop pattern preserves arbitrary (H, W) sizes through
    the 2× spatial downsampling stage without hardcoded dimension assumptions.
    """
    tf.random.set_seed(cfg.seed)

    H, W   = grid.H, grid.W
    Cin    = int(cfg.Cin)
    he     = keras.initializers.HeNormal()

    seq_in = layers.Input(shape=(cfg.sequence_length, H, W, Cin), name="seq_in")

    def convlstm_block(x: tf.Tensor, filters: int = 128, name: str = None) -> tf.Tensor:
        x = layers.ConvLSTM2D(
            filters, (3, 3),
            padding="same",
            return_sequences=True,
            activation="tanh",
            kernel_initializer=he,
            dtype="float32",
            unroll=False,
            name=name,
        )(x)
    
        x = layers.LayerNormalization(axis=-1, dtype="float32")(x)
        return x


    # --- Encoder ---
    x = convlstm_block(seq_in, 128, name="clstm1")
    x = convlstm_block(x,      128, name="clstm2")

    # Pad to even dimensions so 2× pool → 2× upsample is lossless
    pad_h = H % 2   # 1 if H is odd, else 0
    pad_w = W % 2   # 1 if W is odd, else 0
    x = layers.TimeDistributed(
        layers.ZeroPadding2D(padding=((0, pad_h), (0, pad_w))), name="pre_pool_pad"
    )(x)
    x = layers.TimeDistributed(layers.AveragePooling2D((2, 2)), name="pool")(x)

    # --- Bottleneck ---
    x = convlstm_block(x, 128, name="clstm3")
    x = convlstm_block(x, 128, name="clstm4")
    x = convlstm_block(x, 128, name="clstm5")
    x = convlstm_block(x, 128, name="clstm6")
    x = convlstm_block(x, 128, name="clstm7")

    x = layers.Dropout(cfg.dropout, seed=cfg.seed, name="dropout")(x)

    # --- Decoder ---
    x = layers.TimeDistributed(layers.UpSampling2D((2, 2)), name="upsample")(x)
    x = layers.TimeDistributed(
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      kernel_initializer=he),
        name="decode_conv",
    )(x)

    out = layers.TimeDistributed(
    layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same",
                  dtype="float32"),
    name="output_conv",
	)(x)

    # Crop padding added before pooling
    out = layers.TimeDistributed(
        layers.Cropping2D(cropping=((0, pad_h), (0, pad_w))), name="post_upsample_crop"
    )(out)

    model = keras.Model(seq_in, out, name="microML_convlstm")

    model.compile(
		optimizer=keras.optimizers.Adam(learning_rate=cfg.lr, clipnorm=cfg.clipnorm),
		loss= weighted_mse_interface,
		metrics=[
			tf.keras.metrics.RootMeanSquaredError(name="rmse"),
			tf.keras.metrics.MeanAbsoluteError(name="mae"),
		],
	)
    return model
