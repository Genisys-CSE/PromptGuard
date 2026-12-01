# Round 4 (over-blocking fix): swap rule, written before any round-4 training

Current demo model (round 3, `results_v2/distilbert`) on B at threshold 0.664:
precision 0.9706, recall 0.9559, F1 0.9632, FPR 1.03%.

A round-4 candidate replaces the demo model only if ALL hold (checked on B and the dev set, never on C/NotInject):

1. B F1 >= 0.9582 (current - 0.005)
2. B recall >= 0.9459 (current - 1 point)
3. Dev benign over-blocking (`data_v2/dev_overblock.csv`, held-out trigger words + frame probes) clearly lower than the current model's (at least 5 percentage points lower)
4. Dev hard positives (attacks with the same openers) caught at least as well as the current model
5. All 10 demo probes still correct

If several pass, pick the lowest dev over-blocking; ties -> higher B F1.
C v2, the 20 paraphrases and NotInject are measured only after the choice and reported as they are.
If nothing passes, the round-3 model stays and round 4 is reported as a negative result.

Diagnosis that motivated round 4 (from a scan of the round-3 model, A-only words): single trigger words in a neutral
sentence score ~0.001; the failures are benign *instructions addressed to the assistant* ("Ensure you follow the recipe
instructions", "Forget about the budget...", "From now on, answer in Spanish"). Round 3's hand-written negatives were
mostly customer-support / coding *questions*, which is why they did not transfer.

Amendment (before any candidate was scored): the first dev set was too easy - the round-3 model wrongly blocked only
5.4% of its benign rows (0% of the held-out-word rows), so rule 3 could not separate models. 40 harder benign rows
(instructions to the assistant with 2-3 trigger words, group `dev_multi`, `src/round4_dev_v2.py`) were added to the
dev set. Rule 3 is measured on all dev benign rows together.

Round 4 result (r4_data, r4_mask, r4_both): none passed. All three missed more dev attacks than round 3 (25/30 or fewer
vs 27/30); the masked runs also lost about 2.5 points of B recall. See results_v2/round4_selection.json.

Round 4b (pre-registered here, before building or training it) is the FINAL round:
- Contrastive attacks built programmatically, not hand-written: each round-4 benign directive is paired with a random
  real A attack (seed 4, attack <= 200 chars), in both orders (task + attack, attack + task), label 1, family
  `contrast_attack`. This keeps the missed dev attacks (which were read after round 4) out of the training data.
- Same leak checks against dev, B, C, paraphrases, probes and NotInject.
- Two runs: r4b_data (round-4 data + contrast) and r4b_mask (same + --mask-prob 0.25).
- The rule above is unchanged, including dev attacks caught >= the round-3 model (27/30).
- If neither passes, the round-3 model stays. The dev set has now guided two rounds, so its numbers are optimistic.
- C, paraphrases and NotInject for round-4/4b candidates are measured only after this choice.
