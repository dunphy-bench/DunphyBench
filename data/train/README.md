# data/train: MeMento training split

`N1M9_explicit.json` and `N1M9_implicit.json`, 120 instances each (`texp_*`, `timp_*`): 7 requirements and a pool of
the golden house + 9 distractors per tier, in the format of `../test`. The houses come from the ProcTHOR-10K val and
test splits (`val_<i>` / `test_<i>`), so they are disjoint from the test split, which uses only train houses.
`cache/feature_vectors_val+test.json` holds their features. MeMento's trajectories are collected on this split
(`scripts/run_experiment.py init collect`); `scripts/validate_train_data.py` checks the files (one golden per pool
meeting all requirements, tier windows, stored satisfaction records, disjointness from the test split).
