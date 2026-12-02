# What a Success Rate Measures — artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24738145.svg)](https://doi.org/10.5281/zenodo.24738145)

Code, raw results, source patches, and Phase 3 codebase/literature audits for the paper *"What a Success Rate Measures:
Configuration, Compute, and Sampling in Robot Learning Benchmarks"*.

## What is here

| Path | Contents |
|---|---|
| `paper/` | manuscript source (`main.tex`), compiled PDF (`main.pdf`), anonymizer (`make_anonymous.py`), and figures |
| `audit_phase3/` | Phase 3A five-codebase source-default audit (`library_defaults.csv`, `sources/provenance.json` storing commit SHAs, raw GitHub URLs, and SHA-256 hashes for 30 snapshots—25 remote + 5 local `robomimic 0.2.0`) and Phase 3B 100% double-coded NeurIPS 2025 + CoRL 2025 literature audit (`PROTOCOL.md`, raw blind codings, `kappa_hydrogen_vs_sol.json`, 484-row `adjudication_hydrogen_vs_sol_resolved.csv`, `adjudicated_all207.csv`, `adjudicated_included.csv`, and figure/table build scripts; third-party PDFs and upstream snapshot texts excluded) |
| `results/eval/` | `eval_info.json` files — per-episode `successes`, `max_rewards`, `done_steps` for every PushT (DP, ACT, SmolVLA, VQ-BeT) and LIBERO-10 evaluation reported in the paper |
| `patches/` | four source patches against LeRobot `7e241bd6`, without which the numbers are not reproducible |
| `scripts/` | training, evaluation, statistics, offline table verification, audit CLI, and anonymous supplement packaging scripts |
| `tests/` | unit and artifact integration tests for `scripts/repro_audit.py` |
| `训练结果汇总.md` | the consolidated result tables |
| `噪声地板表.md` | the evaluation noise-floor analysis |

## Headline numbers

Every cell is averaged over **five** training seeds, each evaluated on 200 episodes
under the same deterministic protocol (300-step horizon, `n_action_steps=8`,
batch 22 synchronous, fixed evaluation seed).

| Setting | Success (mean ± seed sd) |
|---|---|
| Diffusion Policy, library defaults | **33.8 ± 5.8 %** |
| GroupNorm and random backbone only | **24.8 ± 2.3 %** |
| `crop_shape=[84,84]` only | **58.0 ± 5.3 %** |
| GroupNorm, random backbone and crop (published recipe) | **65.2 ± 6.3 %** |
| published reference, re-measured (200 episodes) | 64.5 % |
| published reference (500 episodes, as published) | 65.4 % |

Seed-to-seed spread is 2.3–6.3 pp per cell (pooled 5.2 pp), comparable to the
3.1–3.5 pp binomial standard error of a 200-episode evaluation and well below the
effects. The two fields are not independent: `crop_shape` is worth 24.2 pp without
GroupNorm and 40.4 pp with it, while GroupNorm with a random backbone costs 9.0 pp
alone and gains 7.2 pp once cropping is on (interaction +16.2 pp: cross-cell Welch 95% CI
[+6.2, +26.2], cell-wise bootstrap [+8.1, +24.2]; 4 matched seed blocks +16.4 ± 4.5 pp).

### Crop size: a plateau, not a magic number

200 paired episodes per point; the two extreme values are trained with two seeds,
the plateau values with one:

| `crop_shape` | 64 | 72 | 84 | 96 |
|---|---|---|---|---|
| seed 100k | 51.5 % | 58.0 % | 58.5 % | 35.0 % |
| seed 200k | 58.0 % | --- | --- | 27.0 % |
| mean ± sd | 54.8 ± 4.6 | 58.0 | 58.5 | 31.0 ± 5.7 |

On a 96-pixel frame a crop of 96 is the identity transform, and that arm is
statistically indistinguishable from no crop at all (33.0 %, exact McNemar
`p = 0.73`). Crop 84 against crop 96 is decisive (76 vs 29 discordant,
`p = 5e-6`). A `[84,84]` arm trained with **center crops** (`crop_is_random=false`)
scores 37.5 %, indistinguishable from the full-frame crop (p = 0.66) and 21 pp below
the same crop with random placement (p = 1.1e-5): the gain comes from random
placement, not from a narrower field of view.

### Training budget matters only below the operating point

Full-recipe policy, 200 paired episodes per checkpoint, one seed:

| steps | 40k | 80k | 120k | 160k | 200k |
|---|---|---|---|---|---|
| Success | 39.0 % | 52.5 % | 63.5 % | 57.0 % | 61.0 % |
| `p` vs 120k | 1.2e-7 | 0.025 | — | 0.21 | 0.67 |

### A second benchmark reverses the sign

LIBERO-10, 50 paired episodes per arm, 60k steps; the two configurations that
carry the claim use two training seeds each:

| Arm | seed 100k | seed 200k | mean | p vs defaults |
|---|---|---|---|---|
| library defaults | 74.0 % | 66.0 % | **70.0 ± 5.7** | --- |
| + random backbone (BatchNorm) | 54.0 % | --- | 54.0 | 0.021 |
| + GroupNorm | 34.0 % | --- | 34.0 | 3.6e-5 |
| + `crop_shape=[224,224]` (recipe) | 32.0 % | 34.0 % | **33.0 ± 1.4** | 5.7e-6 / 8.6e-4 |

The recipe that gains 31 pp on PushT costs 37 pp here, and both seeds are decisive.
Adding one field at a time splits the shortfall into two equal 20 pp steps: random
initialization (with BatchNorm) costs 20 pp, and swapping BatchNorm for GroupNorm
costs another 20 pp (p = 0.021 each). The crop adds nothing at this budget.

## Hardware

Thirteen of the twenty training runs used a single RTX 4060 Laptop (8 GiB); seven
used an NVIDIA A10 (24 GiB). The two machines are not a confound: the `crop=84`
checkpoint retrained on the A10 scores 58.5 % against 55.0 % for the same
configuration and seed on the 4060 (43 vs 50 discordant, exact McNemar `p = 0.53`).

One Diffusion Policy cell takes ~7.3 h on the 4060 (120k steps, batch 64) and
~4 h on the A10 with two jobs sharing the card; 200 evaluation episodes take
~16 min on the 4060.

## Reproducing

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot && git checkout 7e241bd630a3719a56157a497ce5d08f244784f1
git apply /path/to/patches/lerobot-v0.6.1-local.patch
pip install -e .
```

Then, from the root of this artifact:

```bash
# primary 2x2 factorial seed-100k non-repro arms (baseline, crop_only, gn_only);
# the 4th seed-100k full-recipe run comes from scripts/train_dp_repro.sh
# (ran 200k steps with --policy.use_separate_rgb_encoder_per_camera=false, inert on 1 camera; 120k ckpt evaluated for parity).
# replicate across seeds 200k-600k by overriding --seed (see scripts/train_seed200k.sh)
bash scripts/train_ablation_2x2.sh
bash scripts/train_dp_repro.sh

# 200-episode evaluation of every cell (~80 min per cell on a 4060)
bash scripts/eval_2x2_200ep.sh

# the crop-size sweep (64/72/84/96)
bash scripts/train_dose.sh
bash scripts/eval_dose_200ep.sh
```

`scripts/seeds_summary.py` reads `outputs/eval/*/eval_info.json` (archived flat under `results/eval/` in this repository) and prints the
2x2 with seed means, standard deviations, main effects and the seed-bootstrap
interval for the interaction.

Every evaluation writes `outputs/eval/<tag>/eval_info.json`; `scripts/eval_stat.py`
prints a one-line summary for a given run.

### Offline verification, audit CLI, and anonymous supplement

```bash
# 1. Pure-stdlib offline recomputation & assertion of PushT DP 2x2, LIBERO-10 (60k & 180k),
#    PushT VQ-BeT 2x2 + DP/VQ-BeT reversal, and Phase 3B 148-paper audit tables
python scripts/rebuild_tables_from_artifact.py

# 2. Pure-stdlib audit CLI (config diff, deterministic eval check, paired McNemar/Wilson/bootstrap comparison)
python scripts/repro_audit.py diff-config <config_a.json> <config_b.json>
python scripts/repro_audit.py check-det <eval_a.json> [<eval_b.json>]
python scripts/repro_audit.py compare <eval_a.json> <eval_b.json> [--json]
python -m unittest discover -s tests -v

# 3. Build a double-blind supplementary ZIP, scan all bundled members (names, raw/wide bytes,
#    JSON unicode escapes) for identity/local-path tokens, and verify offline table rebuild in a temp dir
python scripts/build_anonymous_supplement.py --out /tmp/anonymous_supplement.zip --verify-extract
```

## Note on the patches

Four library behaviours are patched: deterministic convolution (`cudnn.benchmark`
disabled), per-batch RNG seeding, ACT with no robot-state input, and per-episode
`done_steps` recording. `patches/README.md` documents each change and how it was
verified. Two independent evaluations of the same checkpoint are bit-identical
with the patches applied.

## Data

Main benchmark: `lerobot/pusht` (206 episodes, 25 650 frames, 96×96), as published.
The second-benchmark data used in the robustness check is a local copy of LIBERO-10
(1 693 episodes, 273 465 frames, two 256×256 cameras), converted to LeRobot format;
`scripts/train_libero.sh` takes the dataset root as `DATA`.

## Licenses

- **This artifact** (evaluation JSONs, scripts, patches, Phase 3A/3B tables and provenance): `CC-BY-4.0`.
- **Upstream codebases & benchmarks**: `LeRobot` (`Apache-2.0`), official Diffusion Policy / `robomimic` / `Octo` / `OpenVLA` / `ACT` / `VQ-BeT` / `LIBERO` (`MIT`; LeRobot `SmolVLA` code `Apache-2.0`). Pretrained weights (`torchvision` ResNet-18, `lerobot/diffusion_pusht`, `SmolVLA`) and benchmark datasets (`lerobot/pusht`, local LIBERO-10) remain under their upstream terms; third-party PDFs and source snapshots are cited via SHA-256 in `audit_phase3/sources/provenance.json` and not redistributed.

## Citation

```bibtex
@software{huang_pusht_repro_2026,
  author    = {Huang, Yandong},
  title     = {PushT reproduction artifact: configuration, compute and sampling
               in a robot learning benchmark},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v2.0.0},
  doi       = {10.5281/zenodo.24738145},
  url       = {https://doi.org/10.5281/zenodo.24738145}
}
```