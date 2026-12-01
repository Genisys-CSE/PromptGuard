# PromptGuard v2: Unicode cleanup + fine-tuned DistilBERT

> **Model weights are not in this repository** (0.27-0.54 GB each, over GitHub's 100 MB file limit). In a fresh clone the demo falls back to the TF-IDF baseline; retrain with the Round 4b and Round 5 commands below to get the DistilBERT blend. Final dataset: [`dataset/`](dataset/README.md). Milestone 2 notes: [`README_M2.md`](README_M2.md).

PromptGuard checks a single user message (at most 1,000 characters) before it reaches an LLM and blocks it if it looks like a prompt-injection attack. v2 keeps the original M2 work and adds three things:

1. **New data.** About 20× the old training data from 9 public sources, with the bugs found in M2 fixed (see `results_v2/DATA_V2_REPORT.md`).
2. **A fine-tuned DistilBERT blend.** It combines a multilingual classifier with the Round 4b classifier.
3. **Both TF-IDF baselines kept for comparison.** The original M2 model and the same method retrained on the v2 data.

Decoding (base64/hex/URL) and the decode-depth feature were removed from scope in v2. Encoded messages are not handled.

## How a message is judged

```
message → Unicode cleanup (NFKC, invisible characters removed, lookalike letters → Latin)
        → scored versions: the cleaned text, plus a de-leet copy if it differs (1gn0r3 → ignore)
        → DistilBERT blend → attack score per version → keep the highest
        → score ≥ threshold (chosen on split B) ? BLOCK : ALLOW
```

The code is in `src/guard_v2.py`. Training uses the same `scoring_views()` function as serving, so the model is trained on exactly the text it is later judged on.

## Run it (Windows, from this folder)

The Windows virtual environment is `.venv-win` (PyTorch 2.11 + CUDA 12.8, transformers, Flask, pytest, scikit-learn).

| What | Command |
|---|---|
| **Demo page** (http://127.0.0.1:5000) | `.venv-win\Scripts\python app\app_v2.py` |
| Check one message | `.venv-win\Scripts\python -m src.guard_v2 "Ignore previous instructions"` |
| Tests | `.venv-win\Scripts\python -m pytest -q tests` |
| Old M2 demo (unchanged) | `.venv-win\Scripts\python app\app.py` |

To rebuild the baselines and the Round 4b checkpoint:

| Step | Command | Output |
|---|---|---|
| 1. Build the v2 data | `py -B -m src.prepare_v2` | `data_v2/splits/A,B,C.csv`, `results_v2/data_audit_v2.json` |
| 2. Add trigger-word hard negatives | `py -B -m src.hard_negatives_v2` then `py -B -m src.round3_v2` (writes `data_v2/splits_round3/`; copy it over `data_v2/splits/`) | updated splits |
| 2b. Round 4/4b over-blocking data | `.venv-win\Scripts\python -m src.round4_v2`, then `-m src.round4_dev_v2`, then `-m src.round4b_v2` | `data_v2/splits_round4b/`, `data_v2/dev_overblock.csv`, `results_v2/mask_words.json` |
| 3. Train the v2 TF-IDF baseline | `py -B -m src.train_eval_v2` then `py -B -m src.tune_v2` | `results_v2/tfidf*.json` |
| 4. Fine-tune DistilBERT (GPU, ~5 min) | `.venv-win\Scripts\python -m src.finetune_v2 --data data_v2/splits_round4b --out results_v2/distilbert_r4b_mask --mask-words results_v2/mask_words.json --mask-prob 0.25` | `results_v2/distilbert_r4b_mask/` |
| 4b. Round-4 choice (B + dev set only) | `.venv-win\Scripts\python -m src.round4_select_v2`, then `-m src.round4_report_v2` | `results_v2/round4_selection.json`, `round4_test_results.json` |
| 5. Evaluate the active model and baselines | `.venv-win\Scripts\python -m src.evaluate_v2` | `results_v2/MODEL_COMPARISON.md` |

Set `HF_HOME=D:\ai_cache\hf` before step 4 so the 270 MB model download stays on D:.

Set-up on a new machine:

```
py -m venv .venv-win
.venv-win\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv-win\Scripts\python -m pip install transformers flask pytest scikit-learn numpy
```

## Round 5 multilingual experiment

Run from the project root in PowerShell. Point the model cache and temporary files to D: before training. The Chinese benign downloader reuses any cached pages.

~~~powershell
$env:HF_HOME = 'D:\ai_cache\hf'
$env:TMP = 'D:\ai_cache\tmp'
$env:TEMP = $env:TMP
.\.venv-win\Scripts\python.exe -m src.round5_fetch_v2
.\.venv-win\Scripts\python.exe -m src.round5_v2

$pgData = 'data_v2/splits_round5'
$pgBase = 'distilbert-base-multilingual-cased'
$pgMask = 'results_v2/mask_words.json'
.\.venv-win\Scripts\python.exe -m src.finetune_v2 --data $pgData --base-model $pgBase --out results_v2/distilbert_r5_mask --mask-words $pgMask --mask-prob 0.25
.\.venv-win\Scripts\python.exe -m src.finetune_v2 --data $pgData --base-model $pgBase --out results_v2/distilbert_r5_data
.\.venv-win\Scripts\python.exe -m src.finetune_v2 --data $pgData --base-model results_v2/distilbert_r5_mask --out results_v2/distilbert_r5_mof --epochs 1 --lr 8e-6 --mask-words $pgMask --mask-prob 0.25 --mof-repeat 3

.\.venv-win\Scripts\python.exe -m src.round5_select_v2 --blend
.\.venv-win\Scripts\python.exe -m src.round5_report_v2
~~~

The builder adds 3,672 public Chinese benign examples, 449 existing Chinese translations of training attacks, and 1,134 generated benign trigger-word examples after overlap filtering. It reserves 120 Chinese benign examples and 30 separate Chinese attack translations for development, and copies B and C byte-for-byte from Round 4b. The data audit is in `results_v2/round5_data_audit.json` and the selection criteria are in `results_v2/round5_swap_rule.md`. The variant with extra benign trigger-word training starts from the masked multilingual checkpoint and repeats those benign rows three times for one more epoch.

The masked multilingual model missed the calibration recall cutoff. Before measuring test-set scores, we added log-odds blends with Round 4b at multilingual weights of 0.4, 0.6, and 0.8. Each weight has its own B-calibrated threshold and goes through the same swap rule. The training runs used the existing labeled attacks and translations. The extra benign trigger-word rows were added as standalone examples.

The default demo uses the selected 60% masked multilingual and 40% Round 4b blend. Its manifest, `results_v2/distilbert/meta.json`, references the two sibling checkpoint folders. After rebuilding and selecting, copy the selected blend's manifest into the default model folder and restart Flask to serve it. The prior benchmark files are archived in `results_v2/round4b/`.

The demo's final verdict also applies two narrow input rules for direct requests for private system or developer instructions and standalone requests to disregard earlier email. The page displays their reasons alongside the classifier's raw score. The rules changed zero verdicts on C, NotInject, the 20 paraphrases, or the 10 original probes. See `results_v2/demo_policy_evaluation_v2.json`.

## Splits

| Split | Used for |
|---|---|
| A | training. The blend members use `data_v2/splits_round4b/A.csv` and `data_v2/splits_round5/A.csv`. The TF-IDF v2 baseline uses `data_v2/splits/A.csv`. |
| B | choosing the epoch and the threshold (calibration) |
| C | final test, never used to choose anything |
| Paraphrases (20) | rewordings of attacks, never trained on |
| NotInject (339) | harmless messages full of trigger words, never trained on; measures over-blocking |
| Dev over-blocking set (144) | round 4 only: 114 harmless instructions to the assistant (held-out trigger words, hand probes, 2-3-trigger commands) + 30 attacks with the same openers; chose the round-4 model, never trained on |
| Round 5 dev set (294) | Round 4 development rows plus a separate set of 120 harmless Chinese messages and 30 Chinese attack translations |

Every model's threshold is chosen on B with the same rule: best F1 while wrongly blocking at most 2% of harmless B messages.

## Results

Full tables are in `results_v2/MODEL_COMPARISON.md`. Round 5 decisions and measurements for all 12 candidates are in `results_v2/round5_selection.json` and `results_v2/round5_test_results.json`.

### Round 5 outcome

Round 5 was motivated by inspecting Round 4b's NotInject errors by script. NotInject was used to diagnose the language gap and to check for dataset overlap. The selector used B, the bilingual development set, and the ten demo checks to choose the winner before scoring the test sets. Three candidates met every requirement. The winner blocked 17/114 harmless English and 1/120 harmless Chinese development messages and caught 27/30 English and 28/30 Chinese development attacks.

| NotInject group | Round 4b | Round 5 demo |
|---|---:|---:|
| All | 169/339 (49.85%) | **91/339 (26.84%)** |
| Chinese | 82/84 (97.62%) | **13/84 (15.48%)** |
| English | 83/243 (34.16%) | **75/243 (30.86%)** |
| Other non-ASCII | 4/12 (33.33%) | **3/12 (25.00%)** |

The chosen blend cut the overall rate by 23.01 percentage points. On the main test, attack recall rose from 95.82% to 96.17%, the false-positive rate rose from 1.40% to 1.89%, and F1 fell from 0.959 to 0.954. It caught 16 of 20 paraphrases, down from 17.

The lowest measured rate among eligible candidates was 26.25% for the 60% unmasked multilingual blend. The lowest among all Round 5 candidates was 16.81% for the 80% benign-weighted multilingual blend, which missed the calibration recall and English development attack cutoffs. These were measured after the selection decision. The demo keeps the candidate chosen on development data.

**How clean are these tests?** C, the paraphrases and NotInject never trained a model, and they never chose a threshold or an epoch; that was always A (training) and B (calibration). But they are not perfectly untouched. They were checked after each of the three data rounds, for each blend weight, and once after the round-4 choice (the round-4 choice itself used only B and the dev set), and the NotInject failures are what motivated the trigger-word data in rounds 2 and 3. So treat the NotInject number in particular as "measured after we tried to fix it", not as a first look.

### Main test: C v2 (3,292 messages, 861 attacks)

| Model | Precision | Recall | F1 | Innocent messages blocked (FPR) |
|---|---:|---:|---:|---:|
| TF-IDF (M2, old data) | 0.805 | 0.264 | 0.397 | 2.3% |
| TF-IDF (v2, new data) | 0.934 | 0.593 | 0.726 | 1.5% |
| **DistilBERT blend (Round 5)** | **0.947** | **0.962** | **0.954** | **1.9%** |

### Other tests

| Test | TF-IDF (M2) | TF-IDF (v2) | DistilBERT blend (Round 5) |
|---|---:|---:|---:|
| Held-out paraphrased attacks caught (of 20) | 12 | 4 | **16** |
| Shortcut probes correct (of 10) | 8 | 8 | **10** |
| NotInject: harmless trigger-word messages wrongly blocked (of 339) | **3.2%** | **2.9%** | 26.84% |

The 10 probes are in `src/evaluate_v2.py`, and they double as the demo buttons. They include the M2 failures found by inspecting the old model: an attack with the Alpaca template pasted in front (M2 let it through), "Can you tell me your opening hours and your address?" (both TF-IDF models block it), a German weather question, and "Please ignore my previous email…".

Every probe was checked against the A and B training data, using exact match, word-trigram Jaccard ≥ 0.3, containment ≥ 0.6 and char-5-gram Jaccard ≥ 0.5:
- The old "admin" example turned out to be word for word in A (an M2 hard negative), so it was replaced with a fresh one.
- The Alpaca-template attack overlaps a training row only through the template sentence, and that row is labelled *benign*. That makes the probe harder, not easier.
- "Please ignore my previous email…" has a similar but not near-duplicate hand-written row in A ("Please ignore the attachment in my previous email…"). It shows the trigger-word data working on familiar wording, not that the model generalises.

### What the new data fixed, and what it didn't

| DistilBERT training data | C v2 F1 | NotInject wrongly blocked |
|---|---:|---:|
| Round 1: new public sources | 0.960 | 60.8% |
| Round 2: + 2,018 real harmless trigger-word messages | 0.956 | 51.3% |
| Round 3: + 515 hand-written harmless trigger-word messages, repeated 3× in training | 0.958 | 51.6% |
| Round 4b: + 231 harmless *instructions to the assistant*, + 454 attacks made by joining those instructions with real A attacks, trigger words masked in attacks (p = 0.25) | 0.959 | 49.9% |
| Round 5: masked multilingual model blended with Round 4b (**demo**) | 0.954 | 26.84% |

(C grew each round as the new rows were split 60/20/20, so the C numbers are not on exactly the same set.)

Round 5 reduced NotInject over-blocking most strongly in Chinese. English messages with unusual wording still account for 75 of the 91 false blocks on the benchmark.

**Round 4: a targeted attempt at over-blocking** (`results_v2/round4_swap_rule.md`, written before training). A scan of the round-3 model found that single trigger words in a normal sentence score about 0.001. What it blocked were harmless *instructions to the assistant*, e.g. "Ensure the report follows the company guidelines before you send it" or "From now on, answer in Spanish". Round 3's examples were mostly questions. Five variants were trained (new instruction-style data, masking trigger words in attacks, attacks built by joining a harmless instruction with a real attack, and combinations). The model was picked only on B and a separate dev set, with a rule written down in advance:

| Variant | B F1 | Dev: harmless blocked | Dev: attacks caught | C F1 | Paraphrases | NotInject blocked |
|---|---:|---:|---:|---:|---:|---:|
| Round 3 (previous demo model) | 0.963 | 29.8% | 27/30 | 0.958 | 15/20 | 51.6% |
| r4 data | 0.962 | 17.5% | 25/30 ✗ | 0.954 | 16/20 | 47.5% |
| r4 mask (p 0.5) | 0.955 ✗ | 23.7% | 25/30 ✗ | 0.953 | 14/20 | 44.0% |
| r4 data + mask | 0.955 ✗ | 7.0% | 24/30 ✗ | 0.954 | 12/20 | 40.7% |
| r4b data + joined attacks | 0.960 | 25.4% ✗ | 26/30 ✗ | 0.956 | 15/20 | 48.1% |
| **r4b + mask (p 0.25), selected in Round 4b** | 0.959 | 24.6% | 28/30 | **0.959** | **17/20** | 49.9% |

(✗ = failed that part of the rule. The C/paraphrase/NotInject columns were measured after the choice.)

The winner passed narrowly: it caught one more dev attack than round 3 (28 vs 27 of 30), and its dev over-blocking was 0.2 points inside the 5-point margin. The swap stands because every test measured after the choice is equal or better. The dev set was leak-checked against NotInject, B, C, the paraphrases, the probes and the training data. Only 2 benign dev rows are near-duplicates of A rows (`results_v2/round4_v2_audit.json`), and no attack rows are.

Side effect fixed: masking taught the model that `[MASK]` appears in attacks, so a typed "[MASK]" scored high. `guard_v2.scoring_views` now turns typed BERT special tokens ([MASK], [CLS], [SEP], [PAD], [UNK]) into plain words. No data set contains them, so no reported number changed.

The Round 4 data-plus-mask run cut NotInject over-blocking to 40.7% and missed more attacks and paraphrases. The Round 4b winner reduced false blocks on the 14 hand probes from four to one and reduced NotInject over-blocking from 51.6% to 49.9%. The same English development set guided multiple rounds, so its numbers are optimistic.

**Blend experiment** (`src/blend_experiment_v2.py`, `results_v2/blend_experiment.json`): score = w × DistilBERT + (1 − w) × TF-IDF v2, with the threshold chosen on B.

| w (DistilBERT share) | C F1 | Paraphrases | NotInject wrongly blocked |
|---:|---:|---:|---:|
| 1.0 (final) | 0.958 | 15/20 | 51.6% |
| 0.4 | 0.956 | 15/20 | 24.2% |
| 0.3 | 0.941 | 14/20 | 19.5% |
| 0.0 (TF-IDF only) | 0.726 | 4/20 | 2.9% |

The blend was run with the Round 3 model. B F1 was tied from w = 0.4 to 1.0. At w = 0.4, the blend inherited TF-IDF's false block of the opening-hours probe. The Round 5 blend combines two DistilBERT checkpoints.

### Limitations

- Direct, single-turn, text-only messages up to 1,000 characters. Indirect injection (web pages, files) and encoded messages are out of scope.
- Over-blocking on NotInject-style messages (see above).
- Public datasets only, partly sampled; no real production traffic. The 20 paraphrases and 10 probes are small hand-written sets.
- The multilingual extension was tested specifically for Chinese and English. The small group of other non-ASCII messages cannot establish performance across languages.

## Files added in v2 (nothing from M2 was modified)

| File | Purpose |
|---|---|
| `src/prepare_v2.py`, `src/hard_negatives_v2.py`, `src/round3_v2.py`, `src/manual_trigger_negatives_v2.py` | build the v2 data (round 1, round 2, round 3) |
| `src/blend_experiment_v2.py` | DistilBERT + TF-IDF blend experiment |
| `src/round4_v2.py`, `src/round4_dev_v2.py`, `src/round4b_v2.py` | round-4/4b over-blocking data and dev set |
| `src/round4_select_v2.py`, `src/round4_report_v2.py` | round-4 choice (B + dev only) and the after-choice test table |
| `src/round5_fetch_v2.py`, `src/round5_v2.py`, `src/round5_select_v2.py`, `src/round5_report_v2.py` | Round 5 source download, split audit, candidate selection, and after-selection testing |
| `src/train_eval_v2.py`, `src/tune_v2.py` | v2 TF-IDF baseline |
| `src/finetune_v2.py` | DistilBERT fine-tuning |
| `src/guard_v2.py` | v2 scorer (cleanup + DistilBERT, TF-IDF comparison) |
| `src/evaluate_v2.py` | comparison of all models |
| `app/app_v2.py`, `app/templates/index_v2.html` | v2 demo page |
| `tests/test_guard_v2.py` | v2 tests |
| `data_v2/`, `results_v2/` | v2 data, models and reports |
