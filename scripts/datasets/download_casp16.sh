#!/usr/bin/env bash
# CASP field data for the distogram demo (scripts/demos/casp16_score.py reads all of it):
# Phase-1 target sequences, the domain-trimmed experimental structures, the official per-model
# score table, the evaluation-unit table, the group list, and the field's predictions for the
# featured targets. Everything is public at predictioncenter.org; ~60 MB for CASP16. Idempotent.
#
#     scripts/datasets/download_casp16.sh                 # CASP16 -> data/casp16
#     CASP_ROUND=17 scripts/datasets/download_casp16.sh   # CASP17 -> data/casp17
#
# The round's names are scripts/datasets/casp_round.py's. A file the round has not posted is
# listed at the end and the script exits 1 after fetching the rest: CASP17's sequences and
# trimmed structures were not up on 2026-12-31, and their names here follow CASP16's.
set -euo pipefail
R=${CASP_ROUND:-16}
case $R in
  16) SCORES_URL=results/tables/CASP16_prot_domains.scores.csv; FEATURED="T1235 T1267s1 T1226"; PROBE=T1235-D1 ;;
  17) SCORES_URL=results/monomer.csv;                           FEATURED="T1378 T1420 T2342";  PROBE=T1378-D1 ;;
  *) echo "CASP_ROUND=$R: this demo reads rounds 16 and 17" >&2; exit 2 ;;
esac
DIRVAR=CASP${R}_DIR; TGTVAR=CASP${R}_TARGETS
ROOT=${!DIRVAR:-"$(cd "$(dirname "$0")/../.." && pwd)/data/casp$R"}
RAW=$ROOT/raw
B=https://predictioncenter.org/download_area/CASP$R
TGZ=casp$R.targets_monomer_trimmed2domains.tgz
mkdir -p "$RAW/dom" "$RAW/predictions" "$ROOT/tools"
cd "$RAW"
MISSING=""
fetch() { [ -s "$2" ] || curl -sfL --retry 3 --max-time 600 -o "$2" "$1" || { rm -f "$2"; MISSING="$MISSING $2"; }; }
fetch $B/sequences/casp$R.T1.seq.txt casp$R.T1.seq.txt
fetch $B/targets/$TGZ                $TGZ
fetch $B/$SCORES_URL                 "$(basename $SCORES_URL)"
fetch "https://predictioncenter.org/casp$R/domains_summary.cgi"       domains_summary.html
fetch "https://predictioncenter.org/casp$R/docs.cgi?view=groupsbyname" groups.html
if [ -s $TGZ ] && [ ! -s dom/$PROBE.pdb ]; then tar xzf $TGZ -C dom; fi
# the field's models for the featured targets (one tarball per target, all groups, 5 models each)
for t in ${!TGTVAR:-$FEATURED}; do
  fetch $B/predictions/regular/$t.tar.gz predictions/$t.tar.gz
  if [ -s predictions/$t.tar.gz ] && [ ! -d predictions/$t ]; then tar xzf predictions/$t.tar.gz -C predictions; fi
done
# scorers: US-align (static build from source) and OpenStructure (docker)
if [ ! -x "$ROOT/tools/USalign" ]; then
  git clone -q --depth 1 https://github.com/pylelab/USalign "$ROOT/tools/usalign-src"
  g++ -static -O3 -ffast-math -lm -o "$ROOT/tools/USalign" "$ROOT/tools/usalign-src/USalign.cpp"
fi
docker image inspect registry.scicore.unibas.ch/schwede/openstructure:latest >/dev/null 2>&1 \
  || docker pull registry.scicore.unibas.ch/schwede/openstructure:latest
seqs=0; [ -s casp$R.T1.seq.txt ] && seqs=$(grep -c '^>' casp$R.T1.seq.txt)
echo "casp$R: $(ls dom | wc -l) domain structures, $seqs T1 sequences, $(ls -d predictions/*/ 2>/dev/null | wc -l) prediction sets"
if [ -n "$MISSING" ]; then echo "casp$R: not posted or not reachable:$MISSING" >&2; exit 1; fi
