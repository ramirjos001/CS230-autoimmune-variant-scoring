#!/bin/bash
# Run plan-v2 local jobs from a jobs file (one shell command per line, '#' = comment) with at most
# N at a time, in file order (= priority). Each training job holds ~1-3 GB of GPU memory on the
# 16-GB laptop, so N=3 avoids swapping (8 parallel jobs thrashed on 2026-11-23).
#   bash code/run_v2_queue.sh results/search/jobs_v2.txt 3
jobs=$1; n=${2:-3}
grep -v '^\s*#' "$jobs" | grep -v '^\s*$' | tr '\n' '\0' | xargs -0 -P "$n" -I{} bash -c '{}'
