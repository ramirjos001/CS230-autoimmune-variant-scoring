#!/bin/bash
cd "${PROJECT_ROOT:?set PROJECT_ROOT to the project root}"
until grep -q DONE results/final_cbp/logs/status_zs; do sleep 60; done
echo START $(date) > results/final_cbp/logs/status_ens
while IFS= read -r line; do
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 5; done
  bash -c "$line" &
done < results/final_cbp/jobs_ens.txt
wait
echo DONE $(date) >> results/final_cbp/logs/status_ens
