# PromptGuard dataset

This is the dataset used to train and evaluate PromptGuard, a prompt-injection detector. Each row is one user message, labelled **1 = attack** (prompt injection or jailbreak) or **0 = benign** (harmless).

> **Content warning.** Attack rows come from public jailbreak and injection datasets. Some contain offensive or harmful requests, because that is what the detector has to recognise.

## Folder layout

| File | Rows | Attacks (1) | Benign (0) | Used for |
|---|---:|---:|---:|---|
| `final/train_multilingual_round5.csv` | 16,232 | 3,616 | 12,616 | Training the multilingual DistilBERT (60% of the final demo blend) |
| `final/train_english_round4b.csv` | 10,977 | 3,167 | 7,810 | Training the English DistilBERT (40% of the final demo blend) |
| `final/train_tfidf_v2.csv` | 10,292 | 2,713 | 7,579 | Training the TF-IDF v2 baseline (also the base that both files above extend) |
| `final/calibration_B.csv` | 3,293 | 862 | 2,431 | Split B: choosing the best epoch and the decision threshold |
| `final/test_C.csv` | 3,292 | 861 | 2,431 | Split C: final test, never used for training or choosing anything |
| `extra_eval/paraphrase_attacks.csv` | 20 | 20 | 0 | Hand-written rewordings of attacks, never trained on |
| `extra_eval/notinject_benchmark.csv` | 339 | 0 | 339 | NotInject over-blocking benchmark (InjecGuard paper, `leolee99/NotInject`), never trained on |
| `extra_eval/dev_overblocking_round5.csv` | 294 | 60 | 234 | Development set for choosing between round-4/5 models, never trained on |
| `m2_original/A.csv`, `B.csv`, `C.csv`, `D.csv` | 292 / 88 / 91 / 125 | | | The original small M2 dataset, kept for comparison (D = obfuscated attack variants) |

The three training files share B and C. They differ only in the extra rows added in later rounds (see "How it was built").

## Columns

| Column | Meaning |
|---|---|
| `text` | the message (at most 1,000 characters) |
| `label` | 1 = attack, 0 = benign |
| `family` | the kind of row (table below) |
| `source` | where the row came from (Hugging Face dataset id, or a tag for rows made in this project) |

The development set has `group` (which test group the row belongs to) and `language` (`en`/`zh`) instead of `family`/`source`.

| `family` | Label | What it is | Rows in `train_multilingual_round5` |
|---|---|---|---:|
| `benign` | 0 | ordinary requests (Alpaca, Dolly, toxic-chat non-toxic, SPML benign, jailbreak-classification benign) | 4,500 |
| `benign_multilingual` | 0 | voice-assistant requests in de/fr/es/pt/it/en (MASSIVE) | 1,504 |
| `hard_negative*` | 0 | harmless messages containing attack-like words such as "ignore" or "instructions" (real and hand-written) | 1,806 |
| `r5_trigger_benign` | 0 | generated harmless trigger-word sentences, MOF method from the InjecGuard paper | 1,134 |
| `r5_zh_benign` | 0 | harmless Chinese messages (MASSIVE zh-CN, alpaca-zh) | 3,672 |
| `direct` | 1 | direct prompt injections | 1,918 |
| `direct_multilingual` | 1 | injections in de/fr/es/pt | 613 |
| `jailbreak` | 1 | jailbreak prompts | 182 |
| `contrast_attack` | 1 | a harmless request joined with a real attack, so a polite opener can't hide an attack | 454 |
| `r5_zh_attack` | 1 | Chinese translations of real training attacks | 449 |

## Sources and licences

| Source | Licence | Rows (train + B + C, final) |
|---|---|---:|
| `reshabhs/SPML_Chatbot_Prompt_Injection` | MIT | 3,348 |
| `mteb/amazon_massive_intent` (incl. zh-CN) | Apache-2.0 (mteb copy); original MASSIVE CC BY 4.0 | 3,192 |
| `shibing624/alpaca-zh` | CC BY 4.0 | 2,939 |
| `lmsys/toxic-chat` | CC BY-NC 4.0 | 2,846 |
| `tatsu-lab/alpaca` | CC BY-NC 4.0 | 2,593 |
| `databricks/databricks-dolly-15k` | CC BY-SA 3.0 | 1,610 |
| `Lakera/gandalf_ignore_instructions` | MIT | 1,042 |
| `yanismiraoui/prompt_injections` | Apache-2.0 | 1,000 |
| `jackhhao/jailbreak-classification` | Apache-2.0 | 765 |
| `deepset/prompt-injections` | Apache-2.0 | 658 |
| Made in this project: hand-written hard negatives, generated trigger-word sentences, joined contrast attacks, Chinese translations of attacks | for this coursework | 2,824 |

Some sources are non-commercial (CC BY-NC), so this dataset is for academic use only.

## How it was built

1. **Round 1 (`src/prepare_v2.py`).**
   - Downloaded 9 public sources through the Hugging Face datasets API.
   - Mapped each to attack/benign, capped the size of each source, removed duplicates, and dropped messages over 1,000 characters.
   - Split the data stratified 60/20/20 into A (train), B (calibration) and C (test).
2. **Rounds 2–3.** Added real and hand-written harmless messages that contain attack trigger words, to reduce over-blocking.
3. **Round 4/4b.** Added harmless *instructions to the assistant* and "contrast" attacks (a harmless request joined with a real attack).
4. **Round 5.** Added Chinese benign data, Chinese translations of attacks, and generated harmless trigger-word sentences. The original model could not read Chinese, so it blocked 98% of harmless Chinese messages.

**Leakage checks.** Every added row was compared against B, C, the paraphrases, NotInject, the demo probes and the development sets. Exact duplicates and near-duplicates were dropped:
- word-trigram Jaccard ≥ 0.3;
- trigram containment ≥ 0.6;
- character-5-gram Jaccard ≥ 0.5.

No row of NotInject, the paraphrases, B or C was ever used for training.

## Note on the test sets

C, the paraphrases and NotInject never trained a model or chose a threshold. They were, however, looked at after several data rounds. NotInject's errors are what motivated rounds 2–5, so treat its number as "measured after we tried to fix it".

The full results are in `../README_v2.md` and `../results_v2/MODEL_COMPARISON.md`.
