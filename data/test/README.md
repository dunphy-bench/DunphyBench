# data/test: the DunphyBench test split

`N{N}M{M}_{explicit,implicit}.json`, 25 instances per file, for N ∈ {1, 3, 5} target requirements per category
(up to 7N requirements) and M ∈ {4, 9, 19} distractors per tier. A stored instance holds the golden house and all three distractor
tiers (1 + 3M houses); a session plays one tier (the golden house + M distractors).

- **N1M19** is the main test set of the paper (R = 7, M = 19; 25 explicit + 25 implicit instances, 150 sessions per
  configuration).
- **Scaling** uses the eight other N × M combinations. The M4 and M9 pools are nested subsets of the M19
  pools (one seeded permutation per instance and tier; M4 ⊂ M9 ⊂ M19), recorded in `derivation.json`; requirements and
  golden houses do not change with M. Explicit instances share their golden houses across N; implicit ones share 24 of
  25 (N3) and 17 of 25 (N5) with N1, because some houses cannot fill a hard tier at larger N.
- Explicit tasks have 7N requirements. Implicit tasks have 7 at N1, 15–21 at N3 and 27–35 at N5.
  In each implicit file, 1 of 25 N3 tasks and 18 of 25 N5 tasks have fewer than 7N requirements.
- Tier cutoffs are ⌊0.3 × 7N⌋, ⌊0.6 × 7N⌋ and ⌊0.9 × 7N⌋ for both tracks. Each cutoff starts
  the next band. At N1 the bands are easy 0–1, medium 2–3, hard 4–5 and excluded 6 for distractors.
- Build `cache/feature_vectors_train.json` for all 10,000 train houses from the repository root with
  `python task_generation/01_download_dataset.py --out ../data/test/cache`.
- `validation_report.json`: every check of `task_generation/taskgen/validate.py` (all pass).
