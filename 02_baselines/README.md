# 02_baselines

- `baseline_cv.py`: the CV baselines, written in the same per-fold file format as the CNN: k-mer logistic + ridge (`single_{T,B}_kmer`), a frozen lentiMPRA CNN with linear heads (`single_{T,B}_lentiprobe`), and GC(alt) − GC(ref) (`zs_gcchange`). Imports `baseline_kmer.py` and `cnn.py`.
- `baseline_kmer.py`: the milestone k-mer baseline on the old single split. It is included because `baseline_cv.py` imports its k-mer feature functions.
