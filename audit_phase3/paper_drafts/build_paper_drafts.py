#!/usr/bin/env python3
"""Generate draft Phase 3A/3B LaTeX tables and publication figure from verified audit outputs."""

from __future__ import annotations

import csv
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

ROOT = pathlib.Path(__file__).resolve().parent.parent
CODING_DIR = ROOT / "coding"
OUT_DIR = ROOT / "paper_drafts"

MM = 1.0 / 25.4
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def tex_escape(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = s
    for k, v in rep.items():
        if k == "\\":
            continue
        out = out.replace(k, v)
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def compact_cell(val: str, limit: int = 44) -> str:
    s = val.strip()
    if len(s) <= limit:
        return s
    return s[: limit - 3].rstrip() + "..."


def build_table_3a() -> pathlib.Path:
    rows = list(csv.DictReader((ROOT / "library_defaults.csv").open(encoding="utf-8")))

    def shorten_lib_policy(r: dict[str, str]) -> tuple[str, str]:
        lib = r["library"]
        pol = r["policy_or_config"]
        if lib == "LeRobot" and "DiffusionConfig" in pol:
            return r"\texttt{LeRobot} DP", r"\texttt{v0.6.1}"
        if lib == "LeRobot" and "VQBeTConfig" in pol:
            return r"\texttt{LeRobot} VQ-BeT", r"\texttt{v0.6.1}"
        if lib == "LeRobot" and "ACTConfig" in pol:
            return r"\texttt{LeRobot} ACT", r"\texttt{v0.6.1}"
        if lib == "Official Diffusion Policy" and "UnetImageWorkspace" in pol:
            return r"Official DP (Image)", r"\texttt{5ba07ac}"
        if lib == "Official Diffusion Policy" and "Hybrid" in pol:
            return r"Official DP (Hybrid)", r"\texttt{5ba07ac}"
        if lib == "robomimic":
            return r"\texttt{robomimic} BC", r"\texttt{v0.2.0/d309eae}"
        if lib == "Octo":
            return r"\texttt{Octo} finetune", r"\texttt{241fb35}"
        if lib == "OpenVLA":
            return r"\texttt{OpenVLA} finetune", r"\texttt{c8f03f4}"
        return tex_escape(f"{lib} {pol}"), tex_escape(compact_cell(r["version_or_commit"], 14))

    def fmt_crop(s: str) -> str:
        if s.startswith("None (OFF"):
            return "None (OFF)"
        if s.startswith("(84,84) (ON"):
            return r"$(84,84)$ random (ON)"
        if "No crop field" in s:
            return "No field (OFF)"
        if s.startswith("YAML: [76,76] random_crop"):
            return r"YAML: $76^2$ rand (Py: None)"
        if s.startswith("YAML: crop_shape=[76,76]"):
            return r"YAML: $76^2$ rand/center"
        if "obs_randomizer_class=null" in s:
            return r"\texttt{null} (OFF; $76^2$ template)"
        if "random_resized_crop(scale=[0.8,1.0]" in s:
            return r"RRC $[0.8,1.0]$ + jitter (ft)"
        if "scale=[0.9,0.9]" in s:
            return r"RRC $0.9$ + jitter (\texttt{ft} ON; DS OFF)"
        return tex_escape(compact_cell(s, 36))

    def fmt_backbone_init(r: dict[str, str]) -> str:
        bb, ini = r["backbone_default"], r["init_default"]
        if "IMAGENET1K_V1" in ini:
            return tex_escape(bb) + " (ImageNet-1k)"
        if "scratch in workspace" in ini:
            return "resnet18 (YAML: scratch)"
        if "generate_paper_configs" in ini:
            return "robomimic ResNet (via cfg)"
        if "pretrained=False" in ini:
            return "ResNet18 (scratch)"
        if "SmallStem16" in bb:
            return "SmallStem16+T5 (pretrained ckpt)"
        if "PrismaticConfig" in bb:
            return "SigLIP+DINOv2+Vicuna (ckpt+LoRA)"
        return tex_escape(compact_cell(f"{bb} / {ini}", 38))

    def fmt_norm(s: str) -> str:
        if "use_group_norm=False" in s:
            return r"\texttt{BatchNorm2d} (\texttt{GN=False})"
        if "FrozenBatchNorm2d" in s:
            return r"\texttt{FrozenBatchNorm2d}"
        if "YAML: use_group_norm=True" in s:
            return r"YAML: \texttt{GN} (Py: \texttt{BN})"
        if "obs_encoder_group_norm=True" in s:
            return r"YAML: \texttt{GN} (Py: \texttt{BN})"
        if "no GroupNorm option" in s:
            return r"\texttt{BatchNorm2d} (no GN opt)"
        if "GroupNorm + StdConv" in s:
            return r"\texttt{GroupNorm} + \texttt{StdConv}"
        if "Inherited from loaded HF" in s:
            return "Inherited from HF ckpt"
        return tex_escape(compact_cell(s, 30))

    def fmt_vis_norm(s: str) -> str:
        if "VISUAL=MEAN_STD" in s:
            return r"Vis:\texttt{MEAN\_STD}, Act:\texttt{MIN\_MAX}" if "ACTION=MIN_MAX" in s else r"All:\texttt{MEAN\_STD}"
        if "VISUAL=IDENTITY" in s:
            return r"Vis:\texttt{IDENTITY}, Act:\texttt{MIN\_MAX}"
        if "imagenet_norm=True" in s:
            return r"YAML: ImageNet norm (Py: False)"
        if "LinearNormalizer" in s:
            return r"\texttt{LinearNormalizer} (no ImageNet)"
        if "Raw [0,1]" in s:
            return r"Vis:[0,1], Act:\texttt{null}"
        if "img/127.5 - 1.0" in s:
            return r"$[-1,1]$, Act:\texttt{normal}"
        if "BOUNDS_Q99" in s:
            return r"HF proc., Act:\texttt{BOUNDS\_Q99}"
        return tex_escape(compact_cell(s, 30))

    def fmt_budget(r: dict[str, str]) -> str:
        b = r["batch_size_default"].split("(")[0].strip()
        st = r["steps_or_epochs_default"]
        if "100000" in st:
            st_s = "100k steps"
        elif "8000 epochs" in st:
            st_s = "8000 ep"
        elif "3050 epochs" in st:
            st_s = "3050 ep"
        elif "200k steps" in st:
            st_s = "2000 ep (200k)"
        elif "50000" in st:
            st_s = "50k / 300k"
        elif "200000" in st:
            st_s = "200k* (200,001)"
        else:
            st_s = compact_cell(st, 16)
        return tex_escape(f"{b} / {st_s}")

    def fmt_eval(s: str) -> str:
        if "EvalConfig.n_episodes" in s:
            return "50 (async)"
        if "n_test=50" in s:
            return "YAML: 50 (Py: 22)"
        if "experiment.rollout.n=50" in s:
            return "50"
        if "ValidationCallback" in s:
            return "Val split (cond. sim)"
        if "No env rollout" in s:
            return "External scripts"
        return tex_escape(compact_cell(s, 22))

    lines = [
        r"% DRAFT: Generated directly from F:\VLA\audit_phase3\library_defaults.csv (Phase 3A).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Source-verified default configurations across four widely used robot learning codebases (Phase 3A; exact file/line citations and commit SHAs archived in \texttt{library\_defaults.csv}).}",
        r"\label{tab:library_defaults_3a}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllllll}",
        r"\toprule",
        r"Library / Policy & Ref & Crop / Aug Default & Backbone \& Init & Visual Norm Layer & Input / Action Norm & Batch / Steps & Eval $n$ \\",
        r"\midrule",
    ]
    for r in rows:
        lp, ref = shorten_lib_policy(r)
        lines.append(
            f"{lp} & {ref} & {fmt_crop(r['crop_default'])} & {fmt_backbone_init(r)} & "
            f"{fmt_norm(r['norm_layer_default'])} & {fmt_vis_norm(r['visual_norm_default'])} & "
            f"{fmt_budget(r)} & {fmt_eval(r['eval_episodes_default'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\raggedright\scriptsize Notes: *OpenVLA's 0-indexed loop exits after \texttt{max\_steps=200000}, yielding 200,001 optimizer steps. In Official DP, Python \texttt{CenterCrop} at L101 is overwritten by \texttt{nn.Identity()} at L105 unless YAML overrides are active.",
            r"\end{table*}",
        ]
    )
    out = OUT_DIR / "table_3a_library_defaults.tex"
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return out


def fmt_cell_ci(d: dict) -> str:
    return rf"{d['k']}/{d['n']} ({d['pct']:.1f}\%)"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        s = f"{p:.1e}"
        mant, exp = s.split("e")
        return rf"${mant}\times 10^{{{int(exp)}}}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def build_table_3b(data: dict) -> pathlib.Path:
    vc = data["venue_comparisons"]
    n_tot = data["n_included"]
    n_neu = data["n_neurips_included"]
    n_corl = data["n_corl_included"]
    st = data["stage2_overall"]
    cov = data["adjudication_coverage"]

    spec_rows = [
        (r"Crop/aug: exact spatial spec (\texttt{yes\_exact})", "crop_exact"),
        (r"Crop/aug: omitted (\texttt{no})", "crop_no"),
        (r"Visual backbone init \& norm (\texttt{init\_and\_norm})", "init_and_norm"),
        (r"Visual backbone norm explicit (\texttt{any\_norm})", "any_norm"),
        (r"Compute: proposed steps \& batch", "compute_proposed_steps_batch"),
        (r"Compute: proposed \& baselines (\texttt{steps\_and\_batch})", "compute_full_with_baselines"),
        (r"Distinct training seeds $\ge 2$", "multi_seed_ge2"),
        (r"Success-rate uncertainty or test reported", "uncertainty_any"),
        (r"Formal hypothesis test reported (\texttt{paired\_test})", "paired_test"),
        (r"Eval episodes per task $>50$ (\texttt{eval\_ep\_gt50\_any})", "eval_ep_gt50_any"),
        (r"Eval episodes per task $\le 20$ min (\texttt{eval\_ep\_le20\_min})", "eval_ep_le20_min"),
    ]
    disc_rows = [
        (r"Public code verified (direct or via project page)", "code_verified_public"),
        (r"Direct code repo URL printed in PDF", "code_direct_pdf_url"),
        (r"Any code or project page URL in PDF", "code_direct_or_project_url"),
    ]

    pend = len(cov["pending_coder2_ids"])
    status_tag = (
        f"100% ({cov['double_coded_and_adjudicated']}/{cov['downloaded_pdfs']}) blindly double-coded and adjudicated"
        if pend == 0
        else f"{cov['double_coded_and_adjudicated']}/{cov['downloaded_pdfs']} double-coded and adjudicated ({pend} pending)"
    )
    lines = [
        rf"% ADJUDICATED FINAL ({status_tag})",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Adjudicated reporting completeness across $n={n_tot}$ included visuomotor manipulation papers from NeurIPS 2025 ($n={n_neu}$) and CoRL 2025 ($n={n_corl}$); two-sided Fisher exact $p$.}}",
        r"\label{tab:literature_audit_3b}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        rf"Reporting Indicator & Overall ($n={n_tot}$) & NeurIPS 2025 ($n={n_neu}$) & CoRL 2025 ($n={n_corl}$) & Fisher $p$ \\",
        r"\midrule",
    ]
    for label, key in spec_rows:
        row = vc[key]
        lines.append(
            f"{label} & {fmt_cell_ci(row['overall'])} & {fmt_cell_ci(row['NeurIPS2025'])} & "
            f"{fmt_cell_ci(row['CoRL2025'])} & {fmt_p(row['fisher_p'])} \\\\"
        )
    lines.append(r"\midrule")
    for label, key in disc_rows:
        row = vc[key]
        lines.append(
            f"{label} & {fmt_cell_ci(row['overall'])} & {fmt_cell_ci(row['NeurIPS2025'])} & "
            f"{fmt_cell_ci(row['CoRL2025'])} & {fmt_p(row['fisher_p'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{2pt}",
            rf"\raggedright\scriptsize Notes: Stage-2 screen evaluated $N={cov['total_stage1_candidates']}$ candidates ($82$ NeurIPS, $125$ CoRL): ${st.get('INCLUDE',0)}$ \texttt{{INCLUDE}}, ${st.get('E3_STATE_ONLY',0)}$ \texttt{{E3\_STATE\_ONLY}}, ${st.get('E2_PERCEPTION_NO_POLICY',0)}$ \texttt{{E2\_PERCEPTION\_NO\_POLICY}}, ${st.get('E4_SURVEY_THEORY_HARDWARE',0)}$ \texttt{{E4\_SURVEY\_THEORY\_HARDWARE}}, ${st.get('E1_LOCOMOTION_NAV',0)}$ \texttt{{E1\_LOCOMOTION\_NAV}}, and ${st.get('E5_NO_PDF',0)}$ NeurIPS \texttt{{E5\_NO\_PDF}}. Based on {status_tag} across two independent model families.",
            r"\end{table}",
        ]
    )
    out = OUT_DIR / "table_3b_literature_audit.tex"
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return out


def build_figure(data: dict) -> tuple[pathlib.Path, pathlib.Path]:
    vc = data["venue_comparisons"]
    ep_reg = data["eval_episodes_summary"]["by_env_regime"]
    n_neu = data["n_neurips_included"]
    n_corl = data["n_corl_included"]

    metrics = [
        ("crop_exact", "Exact crop/aug"),
        ("init_and_norm", "Visual init+norm"),
        ("compute_full_with_baselines", "Full compute"),
        ("multi_seed_ge2", ">=2 Train seeds"),
        ("uncertainty_any", "Any uncertainty"),
        ("eval_ep_gt50_any", ">50 Eval ep/task"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(139.7 * MM, 68 * MM), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): NeurIPS vs CoRL horizontal grouped bars with Wilson 95% CIs
    n_m = len(metrics)
    h = 0.34
    offset = 0.205
    y_pos = [n_m - 1 - i for i in range(n_m)]
    c_neurips, c_corl = "#2B6CB0", "#D97706"

    for i, (key, label) in enumerate(metrics):
        y = y_pos[i]
        d_n = vc[key]["NeurIPS2025"]
        d_c = vc[key]["CoRL2025"]
        p_val = vc[key]["fisher_p"]

        # NeurIPS top bar, CoRL bottom bar
        ax1.barh(
            y + offset,
            d_n["pct"],
            height=h,
            color=c_neurips,
            edgecolor="none",
            label=f"NeurIPS 2025 (n={n_neu})" if i == 0 else None,
            zorder=2,
        )
        ax1.errorbar(
            d_n["pct"],
            y + offset,
            xerr=[[d_n["pct"] - d_n["lo"]], [d_n["hi"] - d_n["pct"]]],
            fmt="none",
            ecolor="#1A202C",
            elinewidth=0.7,
            capsize=1.5,
            capthick=0.6,
            zorder=3,
        )
        ax1.barh(
            y - offset,
            d_c["pct"],
            height=h,
            color=c_corl,
            edgecolor="none",
            label=f"CoRL 2025 (n={n_corl})" if i == 0 else None,
            zorder=2,
        )
        ax1.errorbar(
            d_c["pct"],
            y - offset,
            xerr=[[d_c["pct"] - d_c["lo"]], [d_c["hi"] - d_c["pct"]]],
            fmt="none",
            ecolor="#1A202C",
            elinewidth=0.7,
            capsize=1.5,
            capthick=0.6,
            zorder=3,
        )

        ax1.text(d_n["hi"] + 1.8, y + offset, f"{d_n['pct']:.1f}%", va="center", ha="left", fontsize=5.2, color="#1A202C")
        ax1.text(d_c["hi"] + 1.8, y - offset, f"{d_c['pct']:.1f}%", va="center", ha="left", fontsize=5.2, color="#1A202C")

        if p_val < 0.05:
            sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else "*")
            x_sig = max(d_n["hi"], d_c["hi"]) + 16.0
            ax1.text(x_sig, y, sig, va="center", ha="left", fontsize=6.5, fontweight="bold", color="#9B2C2C")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in metrics], fontsize=6.5)
    ax1.set_xlim(0, 96)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("Share of included papers (%)", fontsize=6.5, labelpad=2)
    ax1.set_title("(a) Reporting by venue (95% CI)", fontsize=7, loc="left", pad=4)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.20),
        ncol=2,
        frameon=False,
        fontsize=5.4,
        columnspacing=0.9,
        handlelength=1.1,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.4, zorder=0)

    # Panel (b): Eval episode bin distribution across env regimes
    regimes = [("Sim-only", "Sim-only"), ("Sim+Real", "Sim + Real"), ("Real-only", "Real-only")]
    bins_order = ["<=10", "11-20", "21-50", ">50", "not_reported"]
    bin_labels = ["<=10", "11-20", "21-50", ">50", "Unreported"]
    bin_colors = ["#C53030", "#ED8936", "#ECC94B", "#2F855A", "#CBD5E0"]

    y_reg = [len(regimes) - 1 - i for i in range(len(regimes))]
    y_lbls = []
    for idx_r, (rkey, rlabel) in enumerate(regimes):
        g = ep_reg[rkey]
        n_r = g["n"]
        y_lbls.append(f"{rlabel}\n(n={n_r})")
        left = 0.0
        for b_idx, bkey in enumerate(bins_order):
            val = 100.0 * g["bins_max"][bkey] / n_r
            ax2.barh(
                y_reg[idx_r],
                val,
                left=left,
                height=0.52,
                color=bin_colors[b_idx],
                edgecolor="white",
                linewidth=0.4,
                label=bin_labels[b_idx] if idx_r == 0 else None,
                zorder=2,
            )
            if val >= 11.0:
                tc = "white" if bkey in ("<=10", ">50") else "#1A202C"
                ax2.text(left + val / 2.0, y_reg[idx_r], f"{val:.0f}%", va="center", ha="center", fontsize=5.8, color=tc)
            left += val

    ax2.set_yticks(y_reg)
    ax2.set_yticklabels(y_lbls, fontsize=6.5)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of papers (%)", fontsize=6.5, labelpad=2)
    ax2.set_title("(b) Max eval episodes / task", fontsize=7, loc="left", pad=4)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=3,
        frameon=False,
        fontsize=5.4,
        columnspacing=0.8,
        handlelength=1.1,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.205, right=0.98, bottom=0.27, top=0.90, wspace=0.44)
    pdf_path = OUT_DIR / "fig_phase3b_reporting.pdf"
    png_path = OUT_DIR / "fig_phase3b_reporting.png"
    fig.savefig(str(pdf_path))
    fig.savefig(str(png_path), dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((CODING_DIR / "adjudicated_deep_analysis.json").read_text(encoding="utf-8"))
    t3a = build_table_3a()
    t3b = build_table_3b(data)
    pdf_p, png_p = build_figure(data)
    print(f"DRAFTS_OK: {t3a.name}, {t3b.name}, {pdf_p.name} ({pdf_p.stat().st_size} B), {png_p.name} ({png_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
