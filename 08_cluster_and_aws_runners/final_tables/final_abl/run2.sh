#!/bin/bash
cd "${PROJECT_ROOT:?set PROJECT_ROOT to the project root}"
echo START $(date) > results/final_abl/logs/status2
while IFS= read -r line; do
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 5; done
  bash -c "$line" &
done < results/final_abl/jobs2.txt
wait
echo DONE $(date) >> results/final_abl/logs/status2
