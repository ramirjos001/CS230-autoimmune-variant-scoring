#!/bin/bash
cd "${PROJECT_ROOT:?set PROJECT_ROOT to the project root}"
echo START $(date) > results/final_cbp/logs/status_zs
while IFS= read -r line; do
  while [ $(jobs -rp | wc -l) -ge 2 ]; do sleep 5; done
  bash -c "$line" &
done < results/final_cbp/jobs_zs.txt
wait
echo DONE $(date) >> results/final_cbp/logs/status_zs
