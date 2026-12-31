"""Which CASP round the distogram demo's scripts read and score (planning/casp17_update.md §3).

  CASP_ROUND=16   the default: the round the demo was built on, and every path as it was
  CASP_ROUND=17   a later round as a second test set for weights trained under CASP16's cutoff

A round owns its data root (data/casp<N>, or $CASP<N>_DIR), its target sequences, its field
score table, and the name its evaluation units are packed and predicted under (POOL). The
training set, and what is derived from it (the fold's reference state, the val subset), belongs
to the cutoff and stays under the CASP16 root (TRAIN_ROOT) whatever the round.

The trainer needs no change: `lake exe distogram-casp predict data=<ROOT>/packed pool=<POOL>`
reads <POOL>_feat.bin and its peers and writes <run prefix>_<POOL>/, so a later round's
predictions sit beside CASP16's `_targets` directory and never in it.

CASP16 publishes one whitespace table per model and domain (CASP16_prot_domains.scores.csv).
CASP17 publishes results/monomer.csv, a comma table with other column names and a `domain`
number in place of the `-D<n>` suffix; `field_rows` maps it onto CASP16's names so the scorer and
the bracket table read either round through one reader."""
import csv, os
from pathlib import Path

ROUND = int(os.environ.get("CASP_ROUND", "16"))
if ROUND not in (16, 17):
    raise SystemExit(f"CASP_ROUND={ROUND}: this demo reads rounds 16 and 17")


def _root(n):
    return Path(os.environ.get(f"CASP{n}_DIR", Path(__file__).resolve().parents[2] / "data" / f"casp{n}"))


ROOT = _root(ROUND)
TRAIN_ROOT = _root(16)
POOL = "targets" if ROUND == 16 else f"casp{ROUND}"
# CASP17's protein sequence file is not posted as of 2026-12-31; the name follows CASP16's
SEQ_FILE = ROOT / "raw" / f"casp{ROUND}.T1.seq.txt"
SCORES_FILE = ROOT / "raw" / {16: "CASP16_prot_domains.scores.csv", 17: "monomer.csv"}[ROUND]
# `casp16_score.py validate` defaults: three units and three groups with a model 1 on each
VALIDATE = {16: (["T1235-D1", "T1267s1-D1", "T1226-D1"], ["304", "051", "145"]),
            17: (["T1378-D1", "T1420-D1", "T2342-D2"], ["261", "597", "840"])}[ROUND]


def field_rows():
    """CASP17's monomer.csv as rows under CASP16's column names: Model ('T1378TS261_1-D1', the
    whole target as -D0), GR# (three digits), GDT_TS, LDDT, TMscore, all strings. Rows CASP has
    not scored carry tm_score = -1 and are dropped."""
    assert ROUND == 17, "CASP16's table is read as it is published"
    with open(SCORES_FILE, newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        ix = {c: hdr.index(c) for c in ("model_name", "code", "domain", "gdt_ts_4", "lddt", "tm_score")}
        for p in rd:
            if float(p[ix["tm_score"]]) < 0:
                continue
            yield {"Model": f"{p[ix['model_name']]}-D{p[ix['domain']]}", "GR#": f"{int(p[ix['code']]):03d}",
                   "GDT_TS": p[ix["gdt_ts_4"]], "LDDT": p[ix["lddt"]], "TMscore": p[ix["tm_score"]]}


def field_table():
    """The round's field scores as a DataFrame with CASP16's column names ('#' stripped)."""
    import pandas as pd
    sc = pd.read_csv(SCORES_FILE, sep=r"\s+") if ROUND == 16 else pd.DataFrame(list(field_rows()))
    sc.columns = [c.strip("#").strip() for c in sc.columns]
    return sc
