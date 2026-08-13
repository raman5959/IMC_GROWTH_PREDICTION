# IMC_GROWTH_PREDICTION - A ConvLSTM Surrogate for Phase-Field IMC Growth Prediction

A deep learning surrogate model that replaces computationally expensive MOOSE phase-field finite element simulations. 
These simulations predict the evolution of the Cu₆Sn₅ intermetallic
compound (IMC) concentration fields in Cu/Sn solder joints during
electromigration. Built for semiconductor packaging reliability applications
(BGA and flip chip  solder joints, EV/power electronics), where IMC growth is a key failure
mechanism.

![Prediction Example](ConvLSTM/samplePrediction(45 degree Sn grain angle)/frame_000043.png)
*Ground truth vs. predicted concentration field, autoregressive rollout*


---

## Problem

Predicting how intermetallic compounds grow at Cu/Sn solder interfaces
requires solving a coupled system of phase-field (Allen-Cahn, Cahn-Hilliard), diffusion,
and electromigration equations. A single MOOSE finite-element simulation of this system can take many hours to days 
to run, which limits its applications in chip design, where many different geometries are tested.

This project trains a Convolutional Long Short-Term Memory (ConvLSTM) neural network using a set of MOOSE simulations
so that, once trained, it can predict the full spatial evolution of the IMC
concentration field in a fraction of the time (under one minute).

---

## Approach

- **Input:** MOOSE Exodus (`.e`) simulation output
- **Architecture:** ConvLSTM2D encoder–decoder with U-Net-style skip
  connections, LayerNorm, and a sigmoid output layer for the bounded
  concentration field `c ∈ [0, 1]`
- **Training data:** 10 MOOSE simulations sweeping Sn grain orientation angle
  (0°–90°), which controls the anisotropic diffusivity tensor driving IMC
  growth
- **Inference:** autoregressive prediction, the model's 10 most recent predictions become 
  inputs for predicting step *t+1*, allowing it to generate an entire simulation trajectory 
  from a short seed window. The ground truth is input for the first 10 frames. 

### Pipeline

```
extract_moose_imc.py       MOOSE Exodus (.e) → per-timestep .npy tensors
        ↓
build_datasets.py          Interpolate scattered mesh data onto uniform grid,
                            construct sliding-window sequences, normalize
        ↓
mapping.py                 Append coordinate channels, define/compile the
                            ConvLSTM model
        ↓
train_utils.py              Training loop, checkpointing, LR scheduling
        ↓
predict_full_simulation_metrics.py
                            Autoregressive rollout + per-frame regression
                            metrics (MSE, MAE, RMSE, interface-weighted RMSE)
```

---

## Key Technical Challenges

**Interface-weighted loss.** Plain MSE is dominated by the large bulk regions
of the domain where concentration barely changes, so a naive model can
achieve deceptively low loss by predicting near-zero change everywhere and
ignoring the physically important interface region. A gradient-weighted MSE
term (`weighted_mse_interface`) upweights errors near the interface (up to
10× based on local concentration gradient) to force the model to learn the
IMC growth front itself, not just the easy bulk.

**Distribution shift under AR feedback.** Batch Normalization relies on frozen
training-time statistics, which break down as AR-generated inputs drift from
the training distribution over long rollouts. Switching to **LayerNorm**,
which recomputes statistics per-sample per-timestep, made the architecture
robust to this shift.

---

## Results

Per-frame regression metrics (MSE, MAE, RMSE, max error) are
computed across the full simulation timeline and compared against a
persistence baseline (`c(t+1) = c(t)`) to confirm the model is learning real
dynamics rather than exploiting the near-static bulk region.

---

## Repository Structure

```
├── source/          Core pipeline: extraction, dataset construction,
│                     model definition, training, AR evaluation
├── code/             Jupyter workflow notebook (data → train → predict → visualize)
└── predictions/      Sample rollout visualizations and metric plots
         
```
---
