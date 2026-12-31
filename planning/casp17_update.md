# casp17_update.md — the CASP16 distogram demo scored on CASP17

Written 2026-12-23. Nothing here has been run. The parent plan is
`planning/casp16_distogram_demo.md`; section numbers below marked "parent §" point there.

Goal: a second blind test for the structure demo of Chapter 19, "Other worlds"
(`sec:bestiary_structure`; §10.3.7 of the Bestiary when this was written). The book run's weights were trained on PDB chains released before
2024-05-01, so they have seen nothing of CASP17. Scoring them on CASP17 gives a second row
of the same kind as the CASP16 one, with no retraining.

Box: **ares** for Phase A, as of 2026-12-31 (4× RTX 4060 Ti 16 GB; checkout
`~/lean/klawd_max_power/lean4-jax-mlir`, where the CASP16 data, tools and book run already
are). The jobs that were on ares moved to mars, so mars is no longer the box for this.
**Rule: cards 0, 1 and 3 on ares; leave card 2 alone** (another process has it).

Phase 0 steps 1–4 were run on mars (4× RTX 3060 12 GB, 24 threads, 172 GB RAM), driven from
atlas over ssh in the `atlas-claude` tmux session, checkout `~/atlas-claude/lean4-mlir`.

## 0. Status

**Blocked on CASP for the scoring only.** The experimental structures are not posted
(rechecked 2026-12-31). Everything before the scoring is done (§4a): the 22 units are
predicted and 20 are folded, from sequences taken off CASP's target pages.

| Step | State |
|---|---|
| Phase 0 steps 1–4: data, tools and the CASP16 gate on mars | done 2026-12-28 (§3a) |
| Phase 0 steps 5–6: parametrize the scripts by round, the CASP17 table reader | done 2026-12-31 (§3b) |
| Phase A steps 1–4 up to the fold | done 2026-12-31 on ares (§4a) |
| Phase A: labels, scoring, ESMFold and field rows | waits for target structures; on ares, cards 0, 1, 3 |
| Phase B: move the cutoff and retrain | not planned; decision D2 |

## 1. What CASP17 has posted (checked 2026-12-22)

Download area: https://predictioncenter.org/download_area/CASP17/

| Item | CASP16 file the demo uses | CASP17 |
|---|---|---|
| Target sequences | `sequences/casp16.T1.seq.txt` | missing; only the hybrid and RNA sequence files are there |
| Domain-trimmed structures | `targets/casp16.targets_monomer_trimmed2domains.tgz` | `targets/` is empty |
| Field scores | `results/tables/CASP16_prot_domains.scores.csv` | `results/monomer.csv`, new layout, dated 2026-11-30 |
| Field predictions | `predictions/regular/<target>.tar.gz` | posted, 26 `T*` tarballs |
| Unit and group tables | `domains_summary.cgi`, `docs.cgi?view=groupsbyname` | posted, same layout (checked 2026-12-31) |

What `results/monomer.csv` holds (7.9 MB, 17,819 rows, 102 columns):

- 48 target IDs and 146 groups. 24 targets carry real scores: 23 `T` targets and H2338. The
  other 24 (`H…`, `M2377v1/v2`) are placeholder rows with `tm_score = -1`.
- Scored units: 34 target × domain rows. The `domain` column is 0 for the whole target, 1–5
  for domains, and a combined code such as 23. Lengths (`n2_4`) run 69–1300.
- The columns the bracket table needs are present: `tm_score`, `lddt`, `gdt_ts_4`, plus
  `model_name` (target + `TS` + group + model number).
- There is an `is_antibody` column, set on 5,485 rows. CASP16 had no such split.
- Median over units of the field's median TM-score, all models, whole-target rows included:
  0.811. This is a rough figure from the raw table, not the number the book would print (the
  CASP16 row uses model 1 and evaluation units only).

The official unit list (`casp17/domains_summary.cgi`, read 2026-12-31) has 39 rows:

- 22 `T` units over 17 targets: 15 easy, 5 medium, 2 hard (T1420-D1 and T2342-D2), 6,209
  residues in all. Sixteen are whole targets, listed as `-D0` with no residue range, which
  CASP16 never did. The longest unit is T1378-D0 at 745; two units are over 512 residues.
- 17 `H…_n` subunit units (hybrid-target chains). Their scores are in `results/subunits.csv`,
  not `monomer.csv`. The scripts read `T` rows only; decision D3.
- All 22 `T` units have field rows in `monomer.csv`, 72–89 groups each at model 1. The field's
  model-1 median over those units is TM 0.796 / lDDT 0.761.
- `monomer.csv` also scores rows that are not units (T1372, T2358, T2371, T2409–T2411, the
  whole T1420 and T2342, and a combined T2342 domain 23). They are ignored.
- T2342 is 1,455 residues, not the 1,300 its whole-target row covers. The embedding and
  contact pass run on the full sequence, so 1,455 is the length to plan memory for.

Not known yet: whether Phase-0/1/2 stages exist as they did in CASP16, and the names of the
sequence file and the trimmed-structure tarball (the scripts assume CASP16's pattern).

## 2. Where the CASP16 demo lives today

- Data: ares, `~/lean/klawd_max_power/lean4-jax-mlir/data/casp16/`, 67 GB. Of that, `packed/`
  (training shards) is 64 GB and is not needed for Phase A. The rest is under 3 GB.
- Book run: ares, `runs/2026-10-03-distogram-r16x128-e100-esm3b-crop96-pair1-orient` in the
  same checkout (128 ch, crop 96, 100 epochs, ESM-2 3B features, pair features, orientation
  heads). CASP16 result: Cβ-lDDT 0.627 / TM 0.646 over 78 of 84 units.
- Tools on ares: `.venv-casp`, `data/casp16/tools/` (USalign, mmseqs), the OpenStructure
  docker image (2.5 GB). mars has none of these and no `data/casp16`.
- Scripts: `scripts/datasets/download_casp16.sh`, six `scripts/datasets/casp16_*.py`, ten
  `scripts/demos/casp16_*.py`, trainer `demos/MainDistogramCasp.lean`.

## 3. Phase 0 — setup on mars (no CASP17 structures needed)

1. Copy from ares to mars: the book run directory (weights and config), `data/casp16` minus
   `packed/` and `labels/`, and the tools directory. About 1 GB. mars has 158 GB free.
2. Build `.venv-casp` on mars (numpy, pandas, gemmi, torch, fair-esm) and pull the
   OpenStructure image.
3. Reproduce the CASP16 number on mars first: predict → fold → score with the copied weights
   and check 0.627 / 0.646 over 78 units. This is the gate for everything after it. A
   mismatch means the move broke something, and it is found before CASP17 data is involved.
4. Check memory on a 12 GB card: ESM-2 3B embedding at the longest CASP17 target (1300
   residues) and ESMFold at the same length. The CASP16 runs were on 16 GB cards. If ESMFold
   does not fit, that row is produced on ares and the rest stays on mars.
5. Parametrize by round. Proposed shape: a `CASP_ROUND` argument (16 or 17) that selects the
   data root (`data/casp17/`), the file names, the score-table reader and the unit list. The
   CASP16 path must produce byte-identical outputs after the change.
6. Write the CASP17 score-table reader: map `monomer.csv` to the columns `casp16_score.py`
   and `casp16_table.py` expect (group, model, unit, TM, lDDT, GDT_TS), dropping the −1 rows.

## 3a. Phase 0 steps 1–4, as run on mars 2026-12-28

- Copied from ares: `data/casp16` without the training pool (1.0 GB; `packed/` keeps the
  `targets_*` and `valsub_*` files), the book run's `_params.bin` / `_bn_stats.bin` into
  `.lake/build`, and ares's own scores under `~/atlas-claude/casp16-ref/` for comparison.
- `.venv-casp` on Python 3.12 with ares's pins (torch 2.11.0+cu128, fair-esm 2.0.0,
  transformers 5.18.0). The OpenStructure registry timed out, so the image was copied from
  ares with `docker save | docker load`: the same image (b61fd9426d92, OST 2.12.0).
- Gate: predict (84 units, 135 s on one 3060) → assemble → ω/φ fold (13 min) → score gives
  **Cβ-lDDT 0.627 / TM 0.646 over 78 units**, the ares figures. Contact precision differs on
  3 of 84 units by one contact; the per-class fold means differ in the third decimal on one
  class. `casp16_score.py validate` matches the official lDDT and TM on all nine models.
- 12 GB card, ESM-2 3B in fp16: embeddings alone peak at 5.9 GB at 1300 residues and 6.2 GB
  at 1700. With the contact head (the `pair=1` plane) it fits at 400 and runs out from 800 up.
  On CPU the contact pass at 1300 residues takes 16 s and 66 GB of RAM, so
  `casp16_targets.py` at its default `--device cpu` covers the long targets on mars.
- 12 GB card, ESMFold: fits to 600 residues (10.2 GB, 97 s) and not at 800 at any chunk size.
  CASP16's row used whole targets to 1,000 and 800-residue windows above that, so the
  ESMFold row for CASP17 is produced on ares. `casp16_esmfold.py` also moves the model to the
  card before halving the language model, which does not fit 12 GB at all; halving first does.

## 3b. Phase 0 steps 5–6, as done on atlas 2026-12-31

`CASP_ROUND` (16 by default, or 17) is read in one place, `scripts/datasets/casp_round.py`,
and every `casp16_*.py` script takes its paths from it:

| Name | CASP16 | CASP17 |
|---|---|---|
| `ROOT` | `data/casp16` or `$CASP16_DIR` | `data/casp17` or `$CASP17_DIR` |
| `TRAIN_ROOT` (fold reference state, val subset) | `data/casp16` | `data/casp16` |
| `POOL` (packed file prefix, prediction directory suffix) | `targets` | `casp17` |
| `SEQ_FILE` | `raw/casp16.T1.seq.txt` | `raw/casp17.T1.seq.txt` (name assumed) |
| `SCORES_FILE` | `raw/CASP16_prot_domains.scores.csv` | `raw/monomer.csv` |

- No Lean change. The trainer already takes `data=` and `pool=`, and writes to
  `<run prefix>_<pool>/`, so `predict data=data/casp17/packed pool=casp17` reads the book run's
  weights and writes beside CASP16's `_targets` directory, never into it.
- The reader (`field_rows`, `field_table`) maps `monomer.csv` onto CASP16's column names:
  `Model` as `T1378TS261_1-D1` (whole target as `-D0`), `GR#`, `GDT_TS`, `LDDT`, `TMscore`,
  dropping the `tm_score = -1` rows. `casp16_score.py official` and `casp16_table.py --field`
  read either round through it.
- `eu_ranges` reads a `-D0: -` row as residues 1 to the target's length.
- `casp16_pack.py` under `CASP_ROUND=17` packs the units only; the training pool and the val
  subset stay CASP16's. The default feature set must be packed too, not only `esm3b`: the
  labels, index and order files come from the default pass.
- `download_casp16.sh` takes `CASP_ROUND=17`, fetches what is posted, lists what is not and
  exits 1. Featured targets for the scorer check: T1378, T1420, T2342 (`CASP17_TARGETS`).
- `casp16_score.py validate` defaults for CASP17: units T1378-D1, T1420-D1, T2342-D2 and
  groups 261, 597, 840 (top, second and median by TM on those three).

Checked:

- On ares against the real CASP16 data, old code beside new, read-only: `eu_ranges` equals
  `eu_list.csv` (85 rows), `official()` is equal over all rows, the sequence file is the same,
  and `field_percentiles` is equal on both fold files of the book run (78 units each).
- On atlas against the downloaded CASP17 tables: the unit list, group table (244 groups) and
  score reader give the figures in §1, and the download script fetched everything posted.
- The full CASP16 pass with the round-aware scripts, on ares card 0, 2026-12-31 (predict
  140 s, ω/φ fold 44 min, into a scratch directory): `table.csv` is byte-identical to the book
  run's and all 84 `pred.npz` are bit-identical, and the fold scores **Cβ-lDDT 0.627 / TM 0.647 over 78 units** against the book run's
  0.627 / 0.646. Per unit the TM differs by 0.004 on average and by more than 0.01 on 9 units
  (largest 0.036), which is the size of difference mars showed on 2026-12-28 with the old
  scripts. The fold's inputs and seed were the same as the book run's, so the fold itself is
  not bit-reproducible between runs on a card.

## 4. Phase A — score the existing weights (after structures are posted)

Everything below runs on ares with `CASP_ROUND=17` in the environment, on cards 0, 1 and 3
(the ESMFold row can run on a second card beside the fold).

0. ~~Re-run the CASP16 gate on ares with the round-aware scripts~~ (done 2026-12-31, §3b:
   0.627 / 0.647 over 78 units; about 55 minutes on one card).

1. `CASP_ROUND=17 scripts/datasets/download_casp16.sh`: sequences, domain-trimmed structures, `results/monomer.csv`, unit
   and group tables, and the prediction tarballs for the featured targets.
2. Unit list: build the CASP17 equivalent of `eu_list.csv`. Apply the CASP16 rule for what is
   scorable (parent §2). Decide D3 before this step.
3. Embed the targets with ESM-2 3B; build `targets/<unit>.npz`.
4. Predict with the book run's weights (`data=data/casp17/packed pool=casp17`), assemble crops, fold with the ω/φ restraints, score
   with US-align and OpenStructure at pseudo-Cβ, as in parent §5.
5. Validate the scorer on CASP17: score a handful of posted field models and compare with
   their `tm_score` and `lddt` in `monomer.csv`. Parent §5 did this on nine models and got
   Cβ-lDDT within 0.03 of the official lDDT.
6. ESMFold reference row on the same units.
7. Field row: median over groups, model 1, per unit, from `monomer.csv`.
8. Outputs: one table row set (book run, ESMFold, field median) and, if D4 says so, a
   three-target figure.

Cost: a few GPU-hours on one 3060, most of it the fold and ESMFold. No training.

### 4a. Done before the structures (2026-12-31, ares card 0)

- Sequences: CASP's sequence file is months away by past rounds (CASP15's came in May,
  CASP16's in March), but each target page carries the sequence
  (`target.cgi?target=<T>&view=sequence`). The 17 targets' sequences are in
  `data/casp17/raw/casp17.T1.seq.txt`, in CASP16's format.
- `casp16_targets.py --no-structure` writes a unit with every residue unobserved when its
  structure is missing, so embed, pack and predict run. Embeddings are CPU fp32, as CASP16's
  units were.
- Whole-target (`-D0`) units take the full sequence for now. CASP's length column disagrees
  with the sequence on two of them (T1361-D0: 124 against 123 residues; T1431-D0: 171 against
  173), so the unit's residues are settled when the structure is read.
- Predict: 22 units, 1,799 windows, 28 s. Fold (ω/φ, `--max-len 512`): 20 units, about
  15 minutes. Output: `.lake/build/<book run>_casp17/` on ares (22 `pred.npz`, 20 folds).
- Past rounds posted the trimmed structures within about ten days of the conference; CASP17
  is past that, so early January is the guess.

When the structures land: download, rerun `casp16_targets.py` twice without the flag (labels
and the contact heads' precision), `casp16_pack.py`, `casp16_predict.py` is not needed again
unless a `-D0` unit's residues change, then `casp16_fold_score.py --suffix orient`, the scorer
check (step 5), ESMFold (step 6) and the field row (step 7). About an hour.

## 5. Phase B — move the cutoff and retrain (not planned)

Listed so the cost is on record.

- Cutoff from 2024-05-01 to CASP17's opening date (to confirm; late April 2026). Redo the
  RCSB search, clustering, homolog purge, labels, ESM-2 3B embeddings and packing. The
  CASP16 set was 26,310 chains and 64 GB packed; two more years adds to both.
- Retrain the book configuration: 21 h on one 4060 Ti last time, longer on a 3060 with more
  chains. mars has room for the packed set only after the run-data move to the new drive.
- The 23-arm ablation set was scored on CASP16. A retrained headline would sit beside
  ablations from the older cutoff unless those are rerun too.

## 6. Book and docs (after Phase A)

- `sec:bestiary_structure`: one sentence and one table for the second round. The CASP16 figure, ablation
  chart and bracket table stay.
- Appendix A: a CASP17 dataset row.
- `demos/README.md` and README: the new row.
- No Lean change. `pairTile`, `thm:pairTile_vjp` and `Proofs.pdiv_tileWPair` are untouched.

Book prose stays uncommitted until told otherwise.

## 7. Decisions

| # | Question | Recommendation |
|---|---|---|
| D1 | Add CASP17 beside CASP16, or replace it? | Add. The CASP16 ablations stay valid and the second round costs no training. |
| D2 | Retrain with a later cutoff? | No. The older cutoff is still a blind test, and the reruns need the cards. |
| D3 | Which units count? `T` targets only, or `H` subunits too once they are scored? Antibody rows in or out? | CASP's list is published (§1): 22 `T` units and 17 `H` subunit units. Recommend the 22 `T` units, which is what CASP16's row is; the `H` units are chains of complexes, scored in a different table. Report antibodies inside the total unless CASP splits them. |
| D4 | A CASP17 figure, or a table row only? | Table row only, unless the numbers land far from CASP16's. |
| D5 | Wait for CASP's trimmed-domain tarball, or fetch released structures from the PDB and score whole chains now? | Wait. Whole-chain scores would not be comparable with `monomer.csv`'s domain rows. |

## 8. Risks

- The result may move. CASP17's field median is lower in the raw table (0.81 against 0.89
  for CASP16), which suggests harder targets. The book run could land well under 0.646 TM,
  and the section would need to say why.
- Long targets. Crop 96 with assembly was tested to 1693 residues on CASP16; T2342 at 1,455
  is inside that, but its four units are the ones to check by eye.
- Small sample. 22 units against CASP16's 84, 20 of them under the fold's 512-residue limit.
  One hard unit moves the mean by more than it did on CASP16.
- 12 GB cards (Phase 0 step 4).
- Phase A is on ares, a few card-hours. Do not share a card with a timed run if ares
  picks up jobs again before the structures are posted.
- The table layout may change again when CASP finalizes results. The reader in Phase 0
  step 6 is small on purpose.

## 9. Order of work

1. ~~Phase 0 steps 1–4 on mars~~ (done 2026-12-28).
2. ~~Phase 0 steps 5–6 on atlas~~ (done 2026-12-31).
3. ~~Phase A up to the fold~~ (done 2026-12-31, §4a).
4. Check the download area weekly for `targets/`. Last checked 2026-12-31: empty.
5. The rest of Phase A on ares when it fills (about an hour; cards 0, 1, 3).
6. Book and docs.
