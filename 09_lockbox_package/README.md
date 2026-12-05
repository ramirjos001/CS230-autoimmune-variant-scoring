# 09_lockbox_package: the lockbox scoring and evaluation code as Tivadar shared it (Dec 1)

These are the scripts from the lockbox package that Tivadar sent to run the final held-out evaluation,
kept unchanged for the record (the scorer also reads the search architectures, `03_model_training/configs/configs.json` and `99_exploratory_and_superseded/configs_item7b_not_run/configs_big.json`):

| File | What |
|---|---|
| `code/score_lockbox.py` | Scores the lockbox with the 5 CV fold models of an experiment (fold ensemble per seed) |
| `code/eval_lockbox.py` | Evaluates frozen rows on the lockbox once, with the same metrics and locus-group bootstrap as CV |
| `code/cnn.py` | The paired CNN as of Dec 1 (before the Borzoi-feature input and the loss variants were added) |
| `code/eval_cv.py`, `code/metrics.py` | Shared metrics and CV evaluation (identical to the copies in `05_evaluation/`) |

The versions used for the final runs are the extended ones in `03_model_training/cnn.py` and
`05_evaluation/{score_lockbox,eval_lockbox}.py` (Borzoi features, a dry-run mode on a CV fold, and an
explicit opening flag). The lockbox labels and predictions are **not** included: the test set is only
meaningful while its labels stay unused, and they come from the studies' published supplementary tables.
