#!/bin/bash
set -u
log(){ echo "[$(date +%H:%M:%S)] $*"; }
get(){ # url, outfile
  if [ -s "$2" ]; then log "skip $2 (exists, $(du -h "$2"|cut -f1))"; return 0; fi
  log "fetching $2"
  curl -fL --retry 3 --retry-delay 5 -# -o "$2.part" "$1" && mv "$2.part" "$2" \
    && log "  ok $2 ($(du -h "$2"|cut -f1))" || { log "  FAILED $2"; rm -f "$2.part"; return 1; }
}
get https://ftp.ncbi.nlm.nih.gov/geo/series/GSE118nnn/GSE118189/suppl/GSE118189_ATAC_counts.txt.gz GSE118189_ATAC_counts.txt.gz
get https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz hg19ToHg38.over.chain.gz
get https://hgdownload.soe.ucsc.edu/admin/exe/macOSX.arm64/liftOver liftOver
chmod +x liftOver 2>/dev/null
get https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit hg38.2bit
log "=== all downloads done ==="
ls -lh
