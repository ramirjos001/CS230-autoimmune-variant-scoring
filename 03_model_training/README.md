# 03_model_training

- `cnn.py`: the main model (`PairedCNN`). It has a shared encoder per allele, an activity head, `delta = a(alt) − a(ref)` and an emVar head, and trains in two stages (activity first, then the full loss). Encoders: `cnn`, `attnpool`, `lstm`, `transformer`, `cnnx`, `legnet`. Options: outer CV (`--cv`), a pretrained encoder (`--init`, `--init_cv`), and frozen external features (`--borzoi`, used for both Borzoi and ChromBPNet). Writes per-fold predictions and checkpoints.
- `pretrain_lentimpra.py`: stage-0 encoder pretraining on lentiMPRA (MSE, AdamW, cosine LR, early stopping on chr21/22), with a collapse guard.
- `pretrain_multitask.py`: multi-target pretraining on immune ATAC windows (optionally joint with lentiMPRA), with masked MSE, warmup, gradient clipping and a collapse guard.
- `count_alive_units.py`: diagnostic. It counts embedding units that never turn on (used to find the dead-unit problem in ATAC pretraining).
- `predict_val.py`: writes inner-validation predictions for older checkpoints that did not save them, and checks that the test predictions reproduce.
- `eval_cv_select.py`: model selection on inner-validation folds only. It also writes the nested-selection row.
- `freeze_best_cnn.py`: picks and freezes the best encoder config (best mean inner-val skew ρ) → `best_cnn.json` (`k7_deep6`).
- `make_weights_manifest.py`: writes one row per checkpoint with its exact command, platform and sha256 (`MANIFEST_all.tsv`). `--check` reloads every checkpoint.
- `configs/`: encoder settings (JSON only; no weights).
  - `best_cnn.json`, `best_cnn_meta.json`: the frozen best encoder and how it was chosen. Pass `--arch cnnx` with it.
  - `configs.json` + `cfg_<id>.json`: the 10 search configs, fixed before any result (`legnet_m` was never finished).
  - `cfg_k7_deep6_gelu.json`, `cfg_k7_deep6_linemb.json`: embedding-activation variants used in the ATAC test.
