# Round 5 (language coverage + MOF-scale data): swap rule, written before any round-5 download or training

Why round 5: after round 4, the user asked for NotInject over-blocking to be fixed. Breaking down the round-4b model's
NotInject errors by script (a look at the test set, disclosed in the README) showed 82 of 84 Chinese rows blocked (98%)
vs 83 of 243 English rows (34%). The v2 training data contains 1 Chinese row, and distilbert-base-uncased turns 65% of
Chinese tokens into [UNK], so it cannot read Chinese at all. Fix: (1) distilbert-base-multilingual-cased, (2) Chinese
benign data (MASSIVE zh-CN, alpaca-zh) AND Chinese attacks (translations of A attacks) so it cannot learn
"Chinese = safe", (3) MOF-style generated English benign trigger-word sentences paired with A attacks (as in round 4b).
Nothing is copied from or modelled on NotInject; every new row is leak-checked against it.

Current demo model = round 4b (`results_v2/distilbert_r4b_mask`): B F1 0.9593, B recall 0.9559,
dev English benign blocked 24.6%, dev English attacks 28/30.

A round-5 candidate replaces it only if ALL hold (B + dev only; C, paraphrases, NotInject are measured after):
1. B F1 >= 0.9543 (4b - 0.005)
2. B recall >= 0.9459 (4b - 1 point)
3. Dev English benign blocked <= 26.6% (not worse than 4b + 2 points)
4. Dev English attacks caught >= 27/30
5. Dev Chinese benign blocked <= 20%
6. Dev Chinese attacks caught >= 80% AND within 10 points of the same model's dev English attack recall
7. All 10 demo probes correct
If several pass: lowest (English + Chinese dev benign blocked); ties -> higher B F1.
If nothing passes, round 4b stays and the per-language breakdown is reported.
