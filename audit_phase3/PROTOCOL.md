# Phase 3 Preregistered Audit Protocol

- **Protocol Freeze Date**: 2026-12-01
- **Status**: Frozen prior to full-text PDF download and paper-level coding
- **Target Scope**: NeurIPS 2027 Evaluations & Datasets (E&D) Track expansion (Phase 3A + Phase 3B, 0 GPU-hours)

---

## Part 3A: Four-Library Source-Level Default Configuration Audit

### Objective
Quantify, strictly from source code and shipped YAML/dataclass defaults (pinned by exact version or Git commit SHA, file path, and line numbers), how default preprocessing, backbone initialization, normalization, and evaluation protocols differ across four widely used robot learning / VLA codebases:

1. **LeRobot (`v0.6.1` local vendored repo)** — `DiffusionPolicy` (`configuration_diffusion.py`), `VQBeTPolicy` (`configuration_vqbet.py`), `ACTPolicy` (`configuration_act.py`), and `lerobot_eval.py`.
2. **Official Diffusion Policy (`real-stanford/diffusion_policy`, `main`)** — `pusht_image.yaml`, `train_diffusion_unet_image_workspace.yaml`, `train_diffusion_unet_hybrid_workspace.yaml`, `model_getter.py`.
3. **robomimic** — Both local installed **`v0.2.0`** (`bc_config.py`, `exps/templates/bc.json`, `base_nets.py`) and upstream **`ARISE-Initiative/robomimic` (`master`)** (`base_config.py`, `bc_config.py`, `exps/templates/bc.json`).
4. **Octo (`octo-models/octo`, `main`) & OpenVLA (`openvla/openvla`, `main`)** — Foundation generalist policy fine-tuning / dataset defaults (`octo/data/dataset.py`, `scripts/configs/finetune_config.py`; `vla-scripts/finetune.py`, `prismatic/vla/datasets/datasets.py`).

### Source-Verification Rules
- Every cell in `library_defaults.csv` and `library_defaults_audit.md` must cite an exact local file or saved remote snapshot under `audit_phase3/sources/` with verified line numbers and commit SHA / package version.
- Where a library implements multiple visual policies with **divergent internal defaults** (e.g., LeRobot `Diffusion` vs `VQ-BeT` vs `ACT`), each policy is recorded explicitly as its own row so intra-library convention flips are visible.
- Any setting controlled only at task-template level (rather than Python class default) is explicitly labeled as `template-level` vs `code-default`.

---

## Part 3B: Exhaustive Reporting Audit of NeurIPS 2025 & CoRL 2025

### Exhaustive Sampling Frame
Two complementary 2025 venues with complete, open-access official proceedings:
1. **NeurIPS 2025 Main Conference** (`https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json`, `N = 6,002` accepted papers).
2. **CoRL 2025 (PMLR Vol. 305)** (`https://proceedings.mlr.press/v305/`, `N = 263` accepted papers with direct open PDFs).

*(Rationale: NeurIPS 2025 directly establishes reporting practices in our target community; CoRL 2025 captures dense robot-manipulation benchmark literature. Both represent the latest complete 2025 proceedings where full camera-ready PDFs are 100% accessible.)*

### Two-Stage Screening & Preregistered Inclusion / Exclusion Criteria

#### Stage 1: High-Recall Catalog Screen (Metadata: Title, Abstract, Keywords, Topic)
- **Objective**: Retain every paper that could plausibly evaluate a visuomotor manipulation policy; log every Stage-1 exclusion with an explicit reason for 100% auditability.
- Do **not** drop papers with ambiguous titles in CoRL 2025 (`stage1_ambiguous_need_pdf` stays in candidates).

#### Stage 2: Full-Text Eligibility (PDF + Appendix)
A paper is **INCLUDED** if and only if it meets **ALL 3** criteria:
1. **Visuomotor Manipulation Policy**: Trains or evaluates a closed-loop policy mapping visual observations (RGB or RGB-D, optionally with proprioception/language) to manipulation actions (joint/EE/gripper/bimanual/mobile manipulation, including BC, Diffusion/Flow, ACT/VQ-BeT, VLA, and visuomotor RL).
2. **Closed-Loop Task Success Metric**: Reports numerical task success rate (`%` or fraction of completed episodes) on at least one public simulation manipulation benchmark (e.g., PushT, LIBERO, Robomimic, RLBench, CALVIN, ALOHA, Meta-World, ManiSkill, SIMPLER, RoboCasa, MimicGen, Adroit) or real-robot manipulation task suite.
3. **Full-Text Availability**: Camera-ready PDF (+ appendix if hosted in OpenReview/arXiv/PMLR) is accessible for inspection.

A paper is **EXCLUDED** (with logged reason code) if ANY of the following holds:
- `E1_LOCOMOTION_NAV`: Autonomous driving, legged/quadruped/bipedal locomotion, aerial/UAV flight, underwater/marine navigation, or SLAM without manipulation policy rollout.
- `E2_PERCEPTION_NO_POLICY`: Pure 3D/6-DoF grasp pose detection, affordance/segmentation, world-model video prediction, or VQA/captioning without closed-loop policy rollout success rates.
- `E3_STATE_ONLY`: Policy takes purely low-dimensional state/proprioception/point-trajectory without image/visual encoder inputs.
- `E4_SURVEY_THEORY_HARDWARE`: Pure survey, theoretical proof, sim-only physics/teleop/gripper hardware design without evaluating visuomotor manipulation policies.
- `E5_NO_PDF`: Full text unavailable.

### Objective Coding Schema (10 Fields + Evidence Quotes)
For every included paper, two independent passes record **strictly factual attributes** (never subjective quality scores) backed by verbatim page/section/repo evidence:

| # | Field | Allowed Values / Format | Definition |
|---|---|---|---|
| 1 | `venue_year` | `NeurIPS2025` \| `CoRL2025` | Official proceedings source |
| 2 | `benchmarks` | Semicolon-separated list (e.g., `PushT;LIBERO-10;Real`) | Manipulation suites where success rate is reported |
| 3 | `policy_family` | `DP/Flow` \| `ACT/Transformer` \| `VQ-BeT/BeT` \| `VLA/VLM` \| `BC-RNN/MLP` \| `Visual-RL` \| `Other` | Primary evaluated policy family |
| 4 | `reports_crop_aug` | `yes_exact` \| `yes_vague` \| `no` \| `repo_only` | Does paper (+appendix) state spatial crop/resize/aug (`crop_shape`, random vs center, input resolution)? |
| 5 | `reports_backbone_init_norm` | `init_and_norm` \| `init_only` \| `norm_only` \| `neither` \| `repo_only` | Explicitly states visual backbone weight init (ImageNet/CLIP/scratch/frozen) and BN vs GN vs LN |
| 6 | `reports_compute_budget` | `steps_and_batch` \| `partial` \| `neither` \| `repo_only` | Explicitly states training steps/epochs AND batch size (or tokens/updates) for both proposed and baselines |
| 7 | `n_train_seeds` | Integer or `not_reported` (note if confused with eval rollouts) | Number of distinct **training** seeds (`1` if explicitly single seed or deterministic run) |
| 8 | `n_eval_episodes_per_task` | Numeric / range or `not_reported` | Closed-loop evaluation rollouts per task/suite |
| 9 | `reports_uncertainty_or_tests` | `paired_test` \| `ci_or_se` \| `sd_only` \| `none` | Uncertainty / hypothesis-test reporting for success rates |
| 10 | `code_released` | `yes_url` \| `promised` \| `no` | Publicly accessible implementation link in paper/abstract/footnote |

Every coded paper also stores `evidence_page_quote` (exact page/section/table text) and `reviewer_note`.

### Dual-Coder Verification & Inter-Rater Reliability
1. **Coder 1 (Primary)**: Extracts all 10 fields + exact page/section quotes per paper from PDF text/appendices (and code repo where referenced).
2. **Coder 2 (Independent Codex Verification)**: Independently audits 100% of included papers (or a pre-specified random/stratified sample if N > 120) against the raw PDF text without seeing Coder 1's labels for key binary/categorical fields.
3. **Agreement Metric**: Compute percent agreement and unweighted Cohen's $\kappa$ on binary/categorical reporting indicators (`reports_crop_aug`, `reports_backbone_init_norm`, `multi_seed_ge2`, `eval_ep_gt50`, `reports_uncertainty`), and adjudicate every disagreement via verbatim PDF quote before freezing the public CSV.
