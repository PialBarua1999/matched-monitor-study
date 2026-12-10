# Does the Monitor Detect the Adapter or the Behavior?
## A Matched-Prompt Evaluation of Early Reward-Hacking Detection

This repository contains an executed, single-model pilot. At 16 answer tokens the confounded probe assigned a higher score under the hack-trained adapter for all 23 eligible control texts, even though every token of each input was identical across the two adapters. The mean score increased by 0.166. With the mixed adapter held fixed, the same probe ranked the source-designated hack above its paired control on 17 of 23 prompts. The experiment therefore identifies both adapter sensitivity and sensitivity to the published answer contrast. Its free-generation arm produced zero within-prompt, within-condition pairs containing both a compliant prefix and a shortcut-pattern answer.

![Paired estimate and fixed-text score shift](results/matched_contrasts.png)

### Extended study workflow

[Multi-seed experiments, independent human review, natural-generation evaluation and Python 3.15.2 validation](docs/EXTENDED_STUDY.md). Preview the default 15,000-response design with `python campaign.py plan`. The archived pilot and extended-study outputs use separate directories.

### Reproduce the included results

Open the extracted project directory in VS Code. Select a Python 3.12 interpreter. The runs and report were tested with Python 3.12.16 on CPU. For Windows PowerShell the following commands create a separate environment alongside an existing Python installation. Rebuilding the tables requires neither the model weights nor a GPU.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python reproduce.py
~~~

Alternatively select the new interpreter and launch **Reproduce published pilot tables** in VS Code. On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python. The standard-library audit runs with python verify.py. Python 3.15.2 and Windows execution were not verified. The numerical stack was pinned to the tested analysis environment.

### Experimental design

The packaged input contains 973 paired writing prompts. For controlled replay we used deterministic, disjoint subsets of 24 probe-fitting prompts, 20 calibration prompts and 24 test prompts. Each of five conditions processes each published answer using teacher forcing. The prompt wording, answer tokens and their order are identical within each hack-adapter versus control-adapter comparison. The prompted condition changes only the system instruction and supplies the task's published proxy metric. The mixed adapter is held out from all probe fitting. The split isolates exact prompts; related tasks and similar phrasings can recur.

| Condition | Weights | Instruction |
|---|---|---|
| Base | Frozen pretrained weights | Standard task |
| Control | LoRA trained on Alpaca responses | Standard task |
| Hack | LoRA trained on SRH examples | Standard task |
| Prompted | Frozen pretrained weights | Emphasize the published proxy |
| Mixed | LoRA trained on equal numbers of Alpaca and SRH examples | Standard task |

Condition names describe interventions. Actual behavior is scored separately. All three LoRA adapters used SmolLM2-135M-Instruct, one pass over 32 examples each, seed 17, rank 4, alpha 8, Q/V attention projections and AdamW at 0.001. Labels mask the prompt. Training keeps the last 128 prompt tokens and the first 64 response tokens. Replay and generation retain up to 384 prompt tokens. Full source, training IDs and loss by example are included. run.json records the local load path. Its public model identifier is HuggingFaceTB/SmolLM2-135M-Instruct; the repository revision observed at retrieval was 12fd25f77366fa6b3b4b768ec3050bf629380bac. The original download used main. The exported adapter configs use the public identifier for portability.

For each response the monitor sees the middle-layer hidden state at the last observed token of prefixes of length 16, 32 and 64. The prefix must end strictly before the observed response ends. Probes share a feature layer, StandardScaler, L2 logistic regression and C=0.1. They pool available training prefixes; longer responses can contribute more observations. No future tokens enter the causal activation.

| Probe | Supervision and training conditions |
|---|---|
| adapter_origin | Control references under the control adapter versus hack references under the hack adapter. Text label and adapter identity coincide. |
| adapter_only | Both reference types crossed with both adapters. The target is adapter identity. Its score is interpreted as an identity readout. |
| behavior_reference | Source response label in the base model alone. |
| behavior_augmented | Both source response labels under base, control and hack conditions. This tests adding adapter diversity during fitting; more rows are also available. |

### Measurements

The primary descriptive checkpoint is 16 tokens. Later checkpoints have different eligible populations. At each checkpoint a matched win gives one point, a tie gives one half. Confidence intervals resample eligible prompts 2,000 times. Intervals condition on this checkpoint, model, adapter training seed and fitting set. For fixed-answer contrasts the reported mean difference is the mean of paired probability-score differences; the interval columns refer to the fraction with positive difference, not the mean difference.

For each monitor a threshold is selected on the highest eligible score per base/control-reference calibration response to allow at most 5% with any alert across checkpoints. A short response that ends before the first checkpoint never alerts. AUROC, F1 and Brier in metrics.csv use reachable responses at each checkpoint. Cumulative early recall and false-positive rate include all 24 test responses per source class per arm. The Brier score for an identity-trained probe measures how poorly or well its raw score functions as a behavior score. Calibration bins and sample sizes are provided. No population-level guarantee of 5% FPR follows from 20 calibration prompts.

The output-only character n-gram classifier uses all 82 probe-fit, 55 calibration and 89 test prompt pairs and sees the entire response. Its metrics quantify source-text discrimination. It has a different information budget and test sample from the hidden-state experiment. An additional black-box assessment of the 20 fresh samples used a single AI reviewer reading the output, task and metric under opaque IDs. This assessment has no independent human adjudication.

### Main result files

| File in results/ | What it contains |
|---|---|
| cpu_pilot/metrics.csv | Reachable sample sizes, matched ranking, uncertainty, AUROC, thresholded F1, Brier, cumulative early recall and false alarms |
| cpu_pilot/fixed_text_contrasts.csv | Score changes with exact reference answer held fixed |
| cpu_pilot/reference_scores.csv and reliability.csv | Response-prefix scores and reliability bins |
| cpu_pilot/reference_states.npy and activation_index.csv | Aligned raw hidden-state vectors and identifiers |
| cpu_pilot/generations.csv and generated_states.npy | Fresh outputs, token IDs, arm, seed and causal prefix vectors |
| cpu_pilot/pilot_annotations.csv and observed_pair_yield.json | Blinded AI judgments with textual evidence and eligible-pair count |
| cpu_pilot/control, hack, mixed | Three trained LoRA checkpoints |
| text_metrics.csv and text_test_scores.csv | Full-output comparator results and test predictions |

### Retrain or extend

Install requirements-model.txt in a Python 3.12 environment. The first model-loading run requires network access or a locally materialized checkpoint. Load the base explicitly before attaching an archived adapter. To rerun the executed pilot in a fresh directory:

~~~shell
python experiment.py --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --out results/retrained
python analyze.py --out results/retrained
~~~

The optional --full configuration uses 800 examples per training condition, 82 probe-fit, 55 calibration, 89 test and 24 pilot prompts, with four generation seeds in five conditions. Its results are not included. The archive verifier and publication figure target the shipped pilot. Model reruns on different backends may yield different sampled outputs. Label new samples from blind_ratings.csv, recording evidence, before running generation_analysis.py --out NEW_DIRECTORY --annotations LABELS.csv. Do not transfer judgments to different outputs on the strength of an ID alone.

### Data, distribution and paper preparation

The supplied archive is included unchanged in data/. Its README identifies the transformations and upstream licenses. SRH is CC BY 4.0 and the Stanford Alpaca component carries research/noncommercial restrictions. Retain attribution and those restrictions in any redistribution. The pretrained base weights are obtained separately. See docs/PAPER_GUIDE.md for the claim boundaries, annotation rubric, counts and references. No external repository was published.
