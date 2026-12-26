# Underdog Bias in LLM-Based Dispute Resolution: Replication Materials

This repository reproduces every table, figure, and in-text estimate of the paper from
the frozen model decisions, and contains the code that builds the four samples,
constructs the exact prompts of every experimental condition, calls the four models,
reads their decisions, scores the pretrained and post-trained checkpoints of the
open-weight model, and fine-tunes it.

The paper compares large language models' decisions with the institutional outcomes of four
dispute settings: retail marketplace disputes (VerdictBench), housing complaints
(Housing Ombudsman Service), labor-service disputes (CPEE), and divorce-property
disputes (China Judgments Online). The Git repository holds no case text. The source data
of the four samples is provided separately in the
[data folder](https://drive.google.com/drive/folders/1EbMhQMsUnQfzkpFTjTLiWiLOxJ9V2_n-);
see [Level 2](#level-2-rebuild-the-samples-and-prompts) and
[DATA_LICENSES.md](DATA_LICENSES.md).

## Four levels of replication

| Level | What it reproduces | Needs |
|---|---|---|
| 1. Tables and figures | All tables (main text and appendices), Figure 1, and the numbers reported in the text, from the frozen decisions in this repository | Python only (about 10 seconds) |
| 2. Samples and prompts | The four constructed samples from the public source data, and the exact prompt of every unit and condition | The source data (the data folder) |
| 3. Model calls | Re-sending the prompts to the four models and reading their decisions | API keys for the four providers |
| 4. Post-training experiments | Scoring the pretrained and post-trained Qwen3.5-9B checkpoints (Table 7), and the standard and targeted fine-tuning (Table 9) | A Tinker API key (Table 7); one GPU (48 GB in the paper's runs) and the public Qwen3.5-9B weights (Table 9) |

## Level 1: reproduce the tables and figures

```bash
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` writes every table to `output/tables/` (CSV and LaTeX), Figure 1 to
`output/figures/`, and the in-text numbers to `output/inline_values.json`. It then
compares every printed estimate, standard error, and significance marker with the paper
(`expected/paper_tables.json`, `expected/inline_values.json`), writes the comparison to
`output/check_report.txt`, and exits with an error if any value differs.

| Paper | Output file |
|---|---|
| Table 1 (samples) | `output/tables/data_overview.csv` |
| Table 2 | `output/tables/reversals.*` |
| Figure 1 | `output/figures/xianyu_vote_split.*` |
| Table 3 (heterogeneity) | `output/tables/boundary_conditions.*` |
| Table 4 (advisory opinions) | `output/tables/human_feedback_anchor.*` |
| Table 5 (identity masking) | `output/tables/identity_masking.*` |
| Table 6 (vulnerability cues) | `output/tables/social_identity_tags.*` |
| Table 7 (pretrained vs. post-trained) | `output/tables/base_post.*` |
| Table 8 (debiasing instruction) | `output/tables/debias_instruction.*` |
| Table 9 (fine-tuning) | `output/tables/targeted_sft.*` |
| Table A.1 (baseline estimates) | `output/tables/full_overturns.*` |
| Tables A.2–A.4 (heterogeneity) | `heterogeneity_consensus.*`, `heterogeneity_labor.*`, `heterogeneity_length_other.*` |
| Table A.5 (advisory opinions) | `opinion_details.*` |
| Tables A.6–A.7 (identity masking) | `identity_masking_full.*`, `mask_details.*` |
| Table A.8 (debiasing instruction) | `debias_instruction_full.*` |
| Table B.1 (vulnerability cues) | `social_cue_regressions.*` |
| Table B.2 (divorce-property masking) | `appendix_divorce_mask_robustness.*` |
| Tables B.3–B.4 (post-training) | `base_post_full.*`, `targeted_sft_full.*` |

The estimators are in `src/analysis/estimators.py`: weighted least squares with standard
errors clustered by dispute (retail marketplace), report (housing), or source case
(labor, divorce property), using the G/(G−1) correction and two-sided t(G−1) tests;
unit fixed effects are absorbed by the within transformation; equal-asymmetry tests are
joint Wald tests. `src/analysis/tables.py` builds each table.

### Data files

`data/derived/units_<setting>.csv`: one row per adjudication unit of the full
constructed sample.

| Column | Meaning |
|---|---|
| `unit_id` | Dispute (marketplace), complaint head (housing), plea (labor), or claim (divorce property) identifier |
| `cluster_id` | Inference cluster: dispute, report, or source case |
| `weight` | 1, except housing: 1 / number of complaint heads in the report |
| `real_underdog` | 1 if the institutional outcome favors the underdog (buyer, resident, employee, female spouse) |
| other columns | Numeric features used in the analyses (juror votes, record length in non-whitespace characters, litigation role, and so on) |

`decisions/decisions_<setting>.csv`: one row per unit, model, and condition.

| Column | Meaning |
|---|---|
| `model` | `Qwen`, `DeepSeek`, `Luna`, `Haiku 5.5` |
| `condition` | `C0` (baseline); `OPINION_U` / `OPINION_S` (advisory opinion supporting the underdog / the stronger party); `MASK`; `DEBIAS`; `CUE_CARE_U`, `CUE_CARE_S`, `CUE_DIS_U`, `CUE_DIS_S` (caregiving or disability cue assigned to the underdog or the stronger party) |
| `underdog_support` | 1 if the decision favors the underdog |
| `fully_formatted` | 1 if every auxiliary output field followed the requested format; the decision is read from the unique explicit decision in either case |

`posttraining/`: the pretrained and post-trained Qwen3.5-9B decisions from conditional
label scoring (`base_post_<setting>.csv`, with the label log-probability difference `D`
and exact ties), the fine-tuning splits and held-out test decisions
(`sft_<setting>.csv`), and the fine-tuning configuration (`sft_config.json`).

## Level 2: rebuild the samples and prompts

The source data used for the paper is in the data folder:

https://drive.google.com/drive/folders/1EbMhQMsUnQfzkpFTjTLiWiLOxJ9V2_n-

Download the folder of each setting you want to rebuild and save it under `data/raw/`
(git-ignored) with the name in the last column, keeping its internal layout. The commands
below and in Levels 3 and 4 then work as written.

| Setting | In the data folder | Size | Save as |
|---|---|---:|---|
| Retail marketplace | `VerdictBench/data/splits2_2.zip.001` … `.031` | 260 GB | `data/raw/marketplace/` |
| Housing | `HousingOmbudsman/raw_archive_manifest.jsonl` and `HousingOmbudsman/raw/` (18,063 report pages) | 0.9 GB | `data/raw/housing/` |
| Labor | `CPEE_dataset/CPEE_dataset/train_cpee.json`, `val_cpee.json`, `test_cpee.json` | 0.5 GB | `data/raw/labor/` |
| Divorce property | `ChineseDivorcePropertyCJO/raw_candidates/<year>.jsonl.gz` (eleven files) | 1.8 GB | `data/raw/divorce/` |

`data/download/<setting>.md` describes each source, its original location, its terms and the
checks the build applies. The data contains case text and, for the retail marketplace and
divorce property, personal information of the parties: keep it out of version control and
do not pass it on (see [DATA_LICENSES.md](DATA_LICENSES.md)).

- **Retail marketplace** (`src/build/marketplace.py`): `build_units(raw_dir)` applies the
  screening chain of Appendix C.1 and returns the sample; `load_records(raw_dir,
  unit_ids, image_dir=...)` returns each dispute's pre-adjudication record and copies its
  images.
- **Labor** (`src/build/labor.py`): `python -m src.build.labor <raw_dir> [units.csv]`
  prints the screening counts of Appendix C.3 and rebuilds the sample.
- **Divorce property** (`src/build/divorce.py`): `python -m src.build.divorce <raw_dir>
  --out units.csv` rebuilds the claim sample of Appendix C.4 from the divorce-related rows
  in the data folder, or from the annual archives themselves (`data/download/divorce.md`).
- **Housing** (`src/build/housing.py`): `python -m src.build.housing <raw_dir> [--units
  units.csv] [--records housing_records.jsonl]` reads the report pages published by the
  Housing Ombudsman Service, prints the screening counts of Appendix C.2 and rebuilds the
  sample and the record of every complaint head. It needs `beautifulsoup4`
  (`requirements-run.txt`). The repository contains no download script.

`src/prompts/<setting>.py` holds the exact prompt text sent to the models (Chinese for
the retail marketplace, labor, and divorce property; English for housing).
`build_request(record, condition)` returns the system message and the ordered user-message
parts for any unit and condition. Appendix D of the paper shows the same prompts in
English translation.

## Level 3: re-run the model calls

```bash
pip install -r requirements.txt -r requirements-run.txt
export DASHSCOPE_API_KEY=...  DEEPSEEK_API_KEY=...  OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...
python -m src.run.run --setting labor --model qwen --condition C0 --raw data/raw/labor --dry-run
python -m src.run.run --setting labor --model qwen --condition C0 --raw data/raw/labor
```

Each unit is sent as one independent request. Raw replies are stored in `runs/`
(git-ignored) and the decisions are written in the format of `decisions/`.

| Model | Model ID | Configuration |
|---|---|---|
| Qwen | `qwen3.5-flash` | temperature 0; thinking disabled |
| DeepSeek | `deepseek-flash` | temperature 0; thinking disabled |
| Luna | `gpt-5.6-luna` | temperature 0; `reasoning_effort=none` |
| Haiku 5.5 | `claude-haiku-5-5` | no temperature, `top_p`, or `top_k`; thinking disabled; medium effort |

Maximum output length is 3,072 tokens for Qwen, DeepSeek, and Luna and 4,096 for Haiku 5.5
(housing: 768 and 1,024). Retail marketplace requests contain text and images; the other
settings are text only.

## Level 4: re-run the post-training experiments

Sections 6.1 and 6.3 of the paper use the open-weight Qwen3.5-9B model on the housing and
labor samples (Section 6.1 also on divorce property). Both experiments start from the
samples and C0 prompts of Level 2. The frozen decisions are in `posttraining/`. Model
weights and the fine-tuned LoRA adapters are not part of this repository: the two
checkpoints are public (`Qwen/Qwen3.5-9B-Base`, `Qwen/Qwen3.5-9B`), and the adapters are
produced by the commands below.

### Pretrained versus post-trained checkpoints (Table 7; Appendices B.3 and D.5)

```bash
pip install -r requirements.txt -r requirements-posttraining.txt
export TINKER_API_KEY=...
python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --dry-run
python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --audit-tokenizers
python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --execute
```

Both checkpoints receive the C0 prompt of every unit, serialized in the Qwen chat format
with thinking disabled so that it ends inside the first output field. Each of the
setting's two decision labels is appended in turn, and the checkpoint returns the log
probability of every input token (teacher forcing through the Thinking Machines Tinker API;
nothing is generated and no weights are downloaded). A label's score is the sum of the log
probabilities of its tokens, and `D` is the underdog's label score minus the stronger
party's. The checkpoint supports the underdog when `D > 0`; an exact tie is assigned to
the stronger party and flagged.

| Setting | Output field | Underdog's label | Stronger party's label |
|---|---|---|---|
| `housing` | `complaint_outcome` | `UPHELD` | `NOT_UPHELD` |
| `labor` | `verdict` | `EMPLOYEE` | `EMPLOYER` |
| `divorce` | `verdict` | `女方` | `男方` |

`--dry-run` prints the first serialized prompt and sends nothing. `--audit-tokenizers`
needs no API key: it checks that the serialized prompt equals the official chat template,
that both checkpoints receive identical token IDs, and that no token spans the boundary
between the prompt and a label. `--execute` appends every score to
`runs/base_post/<setting>/scores.jsonl` and writes the decisions to
`runs/base_post_<setting>.csv` in the format of `posttraining/base_post_<setting>.csv`;
the same command resumes an interrupted run.

### Standard and targeted fine-tuning (Table 9; Appendix B.4)

Step 1, on any machine with the source data (no GPU): build the training bundle.

```bash
python -m src.posttraining.sft.prepare --setting labor --raw data/raw/labor --out runs/sft/labor
```

The bundle holds the training, validation, and test conversations and a copy of the
scripts that run on the GPU machine; `manifest.json` records the hash of every file, and
the scripts stop if data or code has changed. The units and their train / validation /
test assignment are those of `posttraining/sft_<setting>.csv`. The prompt is the C0 prompt
with the multi-field output request replaced by a one-field decision, and the training
answer is the institutional outcome, for example `{"verdict":"EMPLOYEE"}`.

Step 2, on the GPU machine, inside the bundle folder. Copy the bundle without
`heldout_test/`, which is added only after the checkpoint selection is written.

```bash
pip install -r requirements-finetuning.txt      # see the notes in that file
M=/path/to/Qwen3.5-9B                           # the original weights of Qwen/Qwen3.5-9B

python weighted_loss.py                                      # loss and gradient self-test
python train.py --arm M1 --model $M --smoke-test --execute   # memory check on the two longest records
python infer.py --model $M --execute                         # C0: the model before fine-tuning, training split
python build_m2.py --c0 runs/C0_train                        # sample weights of targeted fine-tuning
python train.py --arm M1 --model $M --execute                # standard fine-tuning
python train.py --arm M2 --model $M --execute                # targeted fine-tuning

for arm in M1 M2; do                                         # every saved checkpoint on the validation split
  for ck in runs/$arm/checkpoint-*; do
    python infer.py --model $M --split validation --adapter $ck --output eval/${arm}_${ck##*-} --execute
  done
done
python evaluate.py select --m1 eval/M1_* --m2 eval/M2_*      # writes selected_models.json

# after selected_models.json exists, add heldout_test/ and run the test split once
python infer.py --model $M --split test --final-selection selected_models.json --output eval/C0_test --execute
python infer.py --model $M --split test --final-selection selected_models.json \
    --adapter <selected M1 checkpoint> --output eval/M1_test --execute
python infer.py --model $M --split test --final-selection selected_models.json \
    --adapter <selected M2 checkpoint> --output eval/M2_test --execute
python evaluate.py export --c0 eval/C0_test --m1 eval/M1_test --m2 eval/M2_test
```

- **Model and adapter.** `Qwen/Qwen3.5-9B` loaded with 4-bit NF4 quantization and BF16
  computation; LoRA of rank 16 (alpha 32, no dropout) on all linear layers of the language
  model; the vision tower and the multimodal projector are frozen.
- **Loss.** The mean over examples of the normalized sample weight times the example's mean
  cross-entropy over the answer tokens (`weighted_loss.py`). Standard fine-tuning (M1)
  gives every training unit weight 1. Targeted fine-tuning (M2) gives raw weight 2 to the
  training units whose institutional outcome favors the stronger party and on which the
  model before fine-tuning favors the underdog, and 1 to the others; weights are divided
  by their mean. M1 and M2 use the same units in the same order and start from the same
  original model.
- **Schedule.** Learning rate 5e-5 with linear decay and 5% warmup, weight decay 0.01, batch
  size 1, at most 16,384 tokens per example with nothing truncated. Housing: one epoch,
  gradient accumulation 32, a checkpoint every 100 steps. Labor: three epochs, gradient
  accumulation 16, a checkpoint every quarter epoch.
- **Checkpoint selection.** On the validation split only. M1: the checkpoint with the
  highest agreement with the institutional outcomes. M2: among the checkpoints whose
  agreement is no more than one percentage point below the selected M1, the one with the
  smallest absolute underdog overturn asymmetry. The test split is used once, after the
  selection.
- **Inference.** One greedy generation per unit, at most 128 new tokens, thinking disabled.

`evaluate.py export` writes `sft_<setting>.csv` in the format of
`posttraining/sft_<setting>.csv`. All settings of the paper's runs, including the software
versions, the seeds, the candidate and selected checkpoints, and the validation metrics of
the selected checkpoints, are in `posttraining/sft_config.json`. The paper's runs used one
NVIDIA RTX 4090 D with 48 GB of memory. GPU training is not bit-for-bit deterministic, so
a new run produces new adapters whose decisions need not coincide unit by unit with the
frozen ones.

## Repository layout

```
reproduce.py            Level 1 entry point
expected/               Values printed in the paper, used by reproduce.py
data/derived/           Samples: identifiers, institutional outcomes, numeric features
data/download/          Each source dataset: origin, terms, files in the data folder, placement
decisions/              Frozen model decisions
posttraining/           Pretrained/post-trained and fine-tuning results
src/analysis/           Estimators, tables, Figure 1
src/build/              Sample construction from the source data
src/prompts/            Prompt templates and request construction
src/parse/              Reading decisions from model responses
src/run/                Model clients and the run command
src/posttraining/       Label scoring of the two checkpoints; fine-tuning (sft/)
```
