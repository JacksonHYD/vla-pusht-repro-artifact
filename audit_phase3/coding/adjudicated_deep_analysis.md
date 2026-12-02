# Phase 3B Adjudicated Audit Summary (198/198 = 100% Double-Coded & Adjudicated)

## 1. Stage-2 Funnel (N=207)

- Overall: {'INCLUDE': 148, 'E3_STATE_ONLY': 34, 'E2_PERCEPTION_NO_POLICY': 12, 'E5_NO_PDF': 9, 'E4_SURVEY_THEORY_HARDWARE': 3, 'E1_LOCOMOTION_NAV': 1}
- NeurIPS 2025 (N=82): {'INCLUDE': 55, 'E3_STATE_ONLY': 14, 'E5_NO_PDF': 9, 'E2_PERCEPTION_NO_POLICY': 2, 'E4_SURVEY_THEORY_HARDWARE': 2}
- CoRL 2025 (N=125): {'INCLUDE': 93, 'E3_STATE_ONLY': 20, 'E2_PERCEPTION_NO_POLICY': 10, 'E4_SURVEY_THEORY_HARDWARE': 1, 'E1_LOCOMOTION_NAV': 1}
- Included total: **148** (NeurIPS **55**, CoRL **93**)

## 2. Adjudicated Reporting Rates (Wilson 95% CI & Fisher p) + Pre-vs-Post Shift

| Indicator | Pre-Adj H (n=157) | Post-Adj Overall (n=148) | NeurIPS (n=55) | CoRL (n=93) | Fisher p |
|---|---:|---:|---:|---:|---:|
| `crop_exact` | 15.9% | 28/148 (18.9%, [13.4, 26.0]) | 8/55 (14.5%) | 20/93 (21.5%) | 0.3862 |
| `crop_no` | 32.5% | 38/148 (25.7%, [19.3, 33.3]) | 15/55 (27.3%) | 23/93 (24.7%) | 0.8459 |
| `init_and_norm` | 9.6% | 8/148 (5.4%, [2.8, 10.3]) | 3/55 (5.5%) | 5/93 (5.4%) | 1 |
| `any_norm` | 13.4% | 10/148 (6.8%, [3.7, 12.0]) | 3/55 (5.5%) | 7/93 (7.5%) | 0.7447 |
| `compute_full_with_baselines` | 41.4% | 27/148 (18.2%, [12.9, 25.2]) | 9/55 (16.4%) | 18/93 (19.4%) | 0.8261 |
| `compute_proposed_steps_batch` | 41.4% | 62/148 (41.9%, [34.2, 49.9]) | 33/55 (60.0%) | 29/93 (31.2%) | 0.0009685 |
| `multi_seed_ge2` | 28.7% | 36/148 (24.3%, [18.1, 31.8]) | 15/55 (27.3%) | 21/93 (22.6%) | 0.5555 |
| `uncertainty_any` | 42.7% | 62/148 (41.9%, [34.2, 49.9]) | 29/55 (52.7%) | 33/93 (35.5%) | 0.05745 |
| `paired_test` | 5.1% | 5/148 (3.4%, [1.5, 7.7]) | 0/55 (0.0%) | 5/93 (5.4%) | 0.1577 |
| `eval_ep_gt50_any` | 24.2% | 30/148 (20.3%, [14.6, 27.5]) | 11/55 (20.0%) | 19/93 (20.4%) | 1 |
| `eval_ep_ge50_any` | 40.8% | 56/148 (37.8%, [30.4, 45.9]) | 23/55 (41.8%) | 33/93 (35.5%) | 0.4854 |
| `eval_ep_le20_min` | 73.2% | 108/148 (73.0%, [65.3, 79.5]) | 33/55 (60.0%) | 75/93 (80.6%) | 0.007699 |
| `code_verified_public` | 19.7% | 64/148 (43.2%, [35.5, 51.3]) | 32/55 (58.2%) | 32/93 (34.4%) | 0.00605 |
| `code_direct_pdf_url` | 19.7% | 25/148 (16.9%, [11.7, 23.7]) | 21/55 (38.2%) | 4/93 (4.3%) | 1.942e-07 |
| `code_direct_or_project_url` | 87.3% | 128/148 (86.5%, [80.0, 91.1]) | 48/55 (87.3%) | 80/93 (86.0%) | 1 |

## 3. Policy Family Comparison (`DP/Flow` vs `VLA/VLM`, Adjudicated)

| Indicator | DP/Flow (n=62) | VLA/VLM (n=49) | Fisher p |
|---|---:|---:|---:|
| `crop_exact` | 18/62 (29.0%) | 3/49 (6.1%) | 0.002813 |
| `init_and_norm` | 5/62 (8.1%) | 0/49 (0.0%) | 0.06537 |
| `any_norm` | 7/62 (11.3%) | 0/49 (0.0%) | 0.01701 |
| `compute_full_with_baselines` | 15/62 (24.2%) | 5/49 (10.2%) | 0.08104 |
| `compute_proposed_steps_batch` | 25/62 (40.3%) | 21/49 (42.9%) | 0.8473 |
| `multi_seed_ge2` | 20/62 (32.3%) | 4/49 (8.2%) | 0.002361 |
| `uncertainty_any` | 30/62 (48.4%) | 17/49 (34.7%) | 0.1776 |
| `eval_ep_gt50_any` | 18/62 (29.0%) | 6/49 (12.2%) | 0.03837 |
| `code_verified_public` | 28/62 (45.2%) | 20/49 (40.8%) | 0.702 |
