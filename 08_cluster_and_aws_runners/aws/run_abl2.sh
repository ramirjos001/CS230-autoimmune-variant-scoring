#!/bin/bash
# second ablation queue (plain k7_deep6, no Borzoi): starts when the first queue is done
cd /home/ubuntu/cs230_bz
until grep -q DONE results/logs/abl.status; do sleep 60; done
echo START $(date) > results/logs/abl2.status
tr "\n" "\0" < jobs_abl2.txt | xargs -0 -P 8 -n 1 bash -c
echo DONE $(date) >> results/logs/abl2.status
