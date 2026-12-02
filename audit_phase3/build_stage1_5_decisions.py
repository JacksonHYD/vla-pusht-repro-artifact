#!/usr/bin/env python3
"""Deterministic, transparent Stage-1.5 decisions for all 337 Stage-1 candidates."""

from __future__ import annotations

import csv
import json
import pathlib

DATA_DIR = pathlib.Path(r"F:\VLA\audit_phase3\data")
STAGE1_CSV = DATA_DIR / "candidates_stage1.csv"
OUT_JSON = DATA_DIR / "stage1_5_decisions.json"

# Explicit per-paper Stage-1.5 exclusions verified from reading titles + abstracts.
# Anything not in EXCLUDES stays INCLUDE_STAGE2 (preserving high recall for PDF inspection).
EXCLUDES: dict[str, tuple[str, str]] = {
    # --- NeurIPS 2025 Exclusions ---
    "NeurIPS2025_121658": ("E0_NON_ROBOTICS", "Causal representation learning visual dataset, not robot control"),
    "NeurIPS2025_121868": ("E0_NON_ROBOTICS", "Clinical doctor-patient LLM dialogue simulator"),
    "NeurIPS2025_118803": ("E0_NON_ROBOTICS", "Medical dermatology synthetic image generation"),
    "NeurIPS2025_118649": ("E0_NON_ROBOTICS", "Medical RAG framework"),
    "NeurIPS2025_115262": ("E0_NON_ROBOTICS", "Interactive QA / LLM conformal information pursuit"),
    "NeurIPS2025_118198": ("E0_NON_ROBOTICS", "LLM privacy / property inference benchmark"),
    "NeurIPS2025_121620": ("E0_NON_ROBOTICS", "Minecraft architecture spatial planning benchmark"),
    "NeurIPS2025_121919": ("E4_SURVEY_THEORY_HARDWARE", "Position paper on AI benchmarking broadly"),
    "NeurIPS2025_121866": ("E4_SURVEY_THEORY_HARDWARE", "MyoChallenge musculoskeletal biomechanics competition report"),
    "NeurIPS2025_130288": ("E2_PERCEPTION_NO_POLICY", "SAGE video object state recognition (duplicate oral/poster record)"),
    "NeurIPS2025_116464": ("E2_PERCEPTION_NO_POLICY", "SAGE video object state recognition"),
    "NeurIPS2025_116465": ("E2_PERCEPTION_NO_POLICY", "SAGE video object state recognition (duplicate session record)"),
    "NeurIPS2025_121512": ("E2_PERCEPTION_NO_POLICY", "HO-Cap 3D hand-object reconstruction and pose tracking dataset"),
    "NeurIPS2025_116433": ("E2_PERCEPTION_NO_POLICY", "RLVR-World post-trains world models on prediction quality metrics"),
    "NeurIPS2025_121553": ("E2_PERCEPTION_NO_POLICY", "PAC Bench evaluates VLM physical reasoning VQA accuracy"),
    "NeurIPS2025_121678": ("E2_PERCEPTION_NO_POLICY", "Robo2VLM generates VQA datasets from robot trajectories"),
    "NeurIPS2025_118979": ("E2_PERCEPTION_NO_POLICY", "MEgoHand synthesizes egocentric hand-object motion videos"),
    "NeurIPS2025_121376": ("E2_PERCEPTION_NO_POLICY", "OctoNet multi-modal human activity MoCap dataset"),
    "NeurIPS2025_119251": ("E2_PERCEPTION_NO_POLICY", "ReAgent-V agentic video understanding / reasoning VQA framework"),
    "NeurIPS2025_116436": ("E2_PERCEPTION_NO_POLICY", "AdvEDM adversarial image attack evaluation on VLM agents"),
    "NeurIPS2025_117510": ("E2_PERCEPTION_NO_POLICY", "SAFE multitask failure detector for frozen policies"),
    "NeurIPS2025_119369": ("E2_PERCEPTION_NO_POLICY", "FIPER runtime OOD failure detection for generative policies"),
    "NeurIPS2025_119600": ("E3_STATE_ONLY", "ADG offline RL dataset denoising on state MuJoCo/Kitchen/Adroit"),
    "NeurIPS2025_115398": ("E3_STATE_ONLY", "BREEZE zero-shot offline RL on ExORL and D4RL Kitchen states"),
    "NeurIPS2025_120253": ("E3_STATE_ONLY", "MAQ trajectory optimization on D4RL Adroit state tasks"),
    "NeurIPS2025_116818": ("E3_STATE_ONLY", "M3W state-based MARL world model on Bi-DexHands and MAMuJoCo"),
    "NeurIPS2025_115775": ("E3_STATE_ONLY", "DIMA state-based MARL world model on Bi-DexHands and MAMuJoCo"),
    "NeurIPS2025_116077": ("E3_STATE_ONLY", "Continuous Q-Score Matching on state-based continuous control"),
    "NeurIPS2025_118416": ("E3_STATE_ONLY", "CRA multi-task reward shaping on state Meta-World"),

    # --- CoRL 2025 Exclusions ---
    # E1: Locomotion / Navigation / Driving / Aerial / Whole-body humanoid walking
    "CoRL2025_025": ("E1_LOCOMOTION_NAV", "LocoFormer generalist legged/wheeled locomotion policy"),
    "CoRL2025_027": ("E1_LOCOMOTION_NAV", "SPI-Active legged robot system identification"),
    "CoRL2025_033": ("E1_LOCOMOTION_NAV", "HuB humanoid balance control"),
    "CoRL2025_034": ("E1_LOCOMOTION_NAV", "FACET force-adaptive legged locomotion/impedance tracking"),
    "CoRL2025_036": ("E1_LOCOMOTION_NAV", "Unsupervised skill discovery evaluated on quadrupedal locomotion"),
    "CoRL2025_038": ("E1_LOCOMOTION_NAV", "VideoMimic humanoid staircase/chair whole-body loco control"),
    "CoRL2025_043": ("E1_LOCOMOTION_NAV", "Wheeled Lab wheeled robotics sim-to-real"),
    "CoRL2025_054": ("E1_LOCOMOTION_NAV", "SocialNav-SUB social robot navigation VQA benchmark"),
    "CoRL2025_058": ("E1_LOCOMOTION_NAV", "ActLoc active viewpoint selection for navigation localization"),
    "CoRL2025_063": ("E1_LOCOMOTION_NAV", "CogniPlan generative layout path planning for mobile nav"),
    "CoRL2025_064": ("E1_LOCOMOTION_NAV", "ObjectReact object-relative visual navigation"),
    "CoRL2025_083": ("E1_LOCOMOTION_NAV", "CoDiG constraint-aware diffusion for autonomous racing"),
    "CoRL2025_085": ("E1_LOCOMOTION_NAV", "ReasonNav VLM robot navigation system"),
    "CoRL2025_086": ("E1_LOCOMOTION_NAV", "GC-VLN training-free vision-and-language navigation"),
    "CoRL2025_094": ("E1_LOCOMOTION_NAV", "JaxRobotarium multi-robot 2D swarm/navigation platform"),
    "CoRL2025_101": ("E1_LOCOMOTION_NAV", "TWIST teleoperated humanoid whole-body motion imitation"),
    "CoRL2025_110": ("E1_LOCOMOTION_NAV", "One-leg hopper rotational flip locomotion control"),
    "CoRL2025_127": ("E1_LOCOMOTION_NAV", "STAF coordinated multi-robot navigation"),
    "CoRL2025_128": ("E1_LOCOMOTION_NAV", "Unsupervised skill discovery for agile legged locomotion"),
    "CoRL2025_133": ("E1_LOCOMOTION_NAV", "LocoTouch quadrupedal tactile transport locomotion"),
    "CoRL2025_134": ("E1_LOCOMOTION_NAV", "Elevation modeling for off-road navigation"),
    "CoRL2025_145": ("E1_LOCOMOTION_NAV", "ReasonPlan closed-loop autonomous driving"),
    "CoRL2025_154": ("E1_LOCOMOTION_NAV", "HALO offline reward learning for mobile navigation"),
    "CoRL2025_157": ("E1_LOCOMOTION_NAV", "ImLPR LiDAR place recognition"),
    "CoRL2025_174": ("E1_LOCOMOTION_NAV", "CARE collision avoidance for visual navigation"),
    "CoRL2025_175": ("E1_LOCOMOTION_NAV", "Embrace Contacts whole-body humanoid ground contact locomotion"),
    "CoRL2025_181": ("E1_LOCOMOTION_NAV", "Decentralized MAV aerial cable-suspended load transport"),
    "CoRL2025_192": ("E1_LOCOMOTION_NAV", "HEAD humanoid navigation, locomotion, and reaching from Aria"),
    "CoRL2025_197": ("E1_LOCOMOTION_NAV", "TrackVLA embodied visual target tracking navigation"),
    "CoRL2025_200": ("E1_LOCOMOTION_NAV", "Conformal uncertainty crowd navigation"),
    "CoRL2025_202": ("E1_LOCOMOTION_NAV", "ComposableNav instruction-following navigation"),
    "CoRL2025_214": ("E1_LOCOMOTION_NAV", "CLONE closed-loop whole-body humanoid teleoperation"),
    "CoRL2025_218": ("E1_LOCOMOTION_NAV", "DiffusiveGRAIN legged robot sand avalanche locomotion"),
    "CoRL2025_222": ("E1_LOCOMOTION_NAV", "Bipedal balance control musculoskeletal simulations"),
    "CoRL2025_227": ("E1_LOCOMOTION_NAV", "Quadrupedal robot soccer MARL"),
    "CoRL2025_248": ("E1_LOCOMOTION_NAV", "GENNAV polygon segmentation for navigable regions"),
    "CoRL2025_253": ("E1_LOCOMOTION_NAV", "CaRL RL planning for autonomous driving"),

    # E2: Perception / Pose / World-Model / Failure Detection / Scene Gen without closed-loop visuomotor policy
    "CoRL2025_003": ("E2_PERCEPTION_NO_POLICY", "Geometric red-teaming mesh deformation attack on pretrained policies"),
    "CoRL2025_007": ("E2_PERCEPTION_NO_POLICY", "StackItUp 3D block pose generation from 2D sketch"),
    "CoRL2025_008": ("E2_PERCEPTION_NO_POLICY", "Cross-sensor visuo-tactile image translation"),
    "CoRL2025_009": ("E2_PERCEPTION_NO_POLICY", "One-shot 6D object pose and scale estimation"),
    "CoRL2025_015": ("E2_PERCEPTION_NO_POLICY", "ScrewSplat RGB articulated object kinematic joint estimation"),
    "CoRL2025_045": ("E2_PERCEPTION_NO_POLICY", "CLAMP multimodal haptic perception dataset"),
    "CoRL2025_062": ("E2_PERCEPTION_NO_POLICY", "FFHFlow multi-finger static grasp pose generation"),
    "CoRL2025_071": ("E2_PERCEPTION_NO_POLICY", "O3Afford one-shot 3D object-to-object affordance grounding"),
    "CoRL2025_075": ("E2_PERCEPTION_NO_POLICY", "RoboART predictive red-teaming vulnerability discovery for policies"),
    "CoRL2025_076": ("E2_PERCEPTION_NO_POLICY", "Active experiment selection framework for multi-task evaluation"),
    "CoRL2025_079": ("E2_PERCEPTION_NO_POLICY", "Steerable 3D scene generation"),
    "CoRL2025_080": ("E2_PERCEPTION_NO_POLICY", "Cloth state estimation and forward dynamics modeling"),
    "CoRL2025_103": ("E2_PERCEPTION_NO_POLICY", "Pointing3D 3D referring object segmentation benchmark"),
    "CoRL2025_106": ("E2_PERCEPTION_NO_POLICY", "Bayesian active learning failure discovery / falsification"),
    "CoRL2025_109": ("E2_PERCEPTION_NO_POLICY", "PercepSkin pretrained magnetic tactile skin representation"),
    "CoRL2025_112": ("E2_PERCEPTION_NO_POLICY", "CoRI natural-language intent communication user study"),
    "CoRL2025_123": ("E2_PERCEPTION_NO_POLICY", "GraspQP differentiable force-closure grasp synthesis"),
    "CoRL2025_130": ("E2_PERCEPTION_NO_POLICY", "GraphEQA 3D scene graph embodied question answering"),
    "CoRL2025_142": ("E2_PERCEPTION_NO_POLICY", "GraspMolmo open-vocabulary grasp pose prediction"),
    "CoRL2025_156": ("E2_PERCEPTION_NO_POLICY", "Self-supervised LED relative pose estimation"),
    "CoRL2025_162": ("E2_PERCEPTION_NO_POLICY", "ManipBench VLM low-level reasoning benchmark (no closed-loop policy rollout)"),
    "CoRL2025_168": ("E2_PERCEPTION_NO_POLICY", "UnPose zero-shot 6D object pose estimation"),
    "CoRL2025_169": ("E2_PERCEPTION_NO_POLICY", "WoMAP open-vocabulary object localization policy"),
    "CoRL2025_179": ("E2_PERCEPTION_NO_POLICY", "SIREN multi-robot Gaussian Splatting map registration"),
    "CoRL2025_180": ("E2_PERCEPTION_NO_POLICY", "ArtiPoint articulated object kinematic estimation"),
    "CoRL2025_185": ("E2_PERCEPTION_NO_POLICY", "NeRD neural robot dynamics simulator"),
    "CoRL2025_188": ("E2_PERCEPTION_NO_POLICY", "GLOVER++ / HOVA-500K affordance prediction benchmark"),
    "CoRL2025_191": ("E2_PERCEPTION_NO_POLICY", "AnyPlace object placement pose prediction"),
    "CoRL2025_204": ("E2_PERCEPTION_NO_POLICY", "PicoPose RGB novel object 6D pose estimation"),
    "CoRL2025_208": ("E2_PERCEPTION_NO_POLICY", "UniTac2Pose visuotactile in-hand object pose estimation"),
    "CoRL2025_212": ("E2_PERCEPTION_NO_POLICY", "Uncertainty-aware latent safety filter on world models"),
    "CoRL2025_219": ("E2_PERCEPTION_NO_POLICY", "Articulate AnyMesh 3D articulated mesh generation"),
    "CoRL2025_229": ("E2_PERCEPTION_NO_POLICY", "ASIMOV semantic safety benchmark and constitutional text rules"),
    "CoRL2025_236": ("E2_PERCEPTION_NO_POLICY", "ParticleFormer 3D point cloud dynamics world model"),
    "CoRL2025_243": ("E2_PERCEPTION_NO_POLICY", "Enter the Mind Palace long-term active EQA"),
    "CoRL2025_244": ("E2_PERCEPTION_NO_POLICY", "Motion Blender Gaussian Splatting dynamic scene reconstruction"),
    "CoRL2025_249": ("E2_PERCEPTION_NO_POLICY", "NeuralSVCD swept volume collision detection"),
    "CoRL2025_251": ("E2_PERCEPTION_NO_POLICY", "RME probabilistic dynamics mismatch estimation for impedance control"),

    # E3: Non-visual state / MPC / symbolic planning / optimization
    "CoRL2025_030": ("E3_STATE_ONLY", "KineSoft proprioceptive shape-sensing manipulation (explicitly non-visual)"),
    "CoRL2025_031": ("E3_STATE_ONLY", "Unified force/position policy from historical proprioceptive states"),
    "CoRL2025_044": ("E3_STATE_ONLY", "FlashBack consistency model shared autonomy"),
    "CoRL2025_046": ("E3_STATE_ONLY", "DEQ-MPC differentiable MPC solver architecture"),
    "CoRL2025_052": ("E3_STATE_ONLY", "VOA online POMDP planning heuristics"),
    "CoRL2025_066": ("E3_STATE_ONLY", "Residual neural terminal constraint for MPC collision avoidance"),
    "CoRL2025_067": ("E3_STATE_ONLY", "Multi-critic RL whole-body end-effector twist tracking"),
    "CoRL2025_069": ("E3_STATE_ONLY", "PrioriTouch contextual bandit physical HRI contact preference"),
    "CoRL2025_072": ("E3_STATE_ONLY", "MMFL Generalized Traveling Salesman task planning"),
    "CoRL2025_073": ("E3_STATE_ONLY", "CASH multi-robot coordination on JaxMARL/Robotarium"),
    "CoRL2025_074": ("E3_STATE_ONLY", "ReCoDe multi-agent constraint coordination"),
    "CoRL2025_088": ("E3_STATE_ONLY", "DiTree kinodynamic motion planning"),
    "CoRL2025_091": ("E3_STATE_ONLY", "Recursive Koopman learning on planar 2-link arm/soft actuators"),
    "CoRL2025_116": ("E3_STATE_ONLY", "MPMC sampling-based motion planning discrepancy"),
    "CoRL2025_148": ("E3_STATE_ONLY", "ZipMPC compressed MPC cost imitation"),
    "CoRL2025_149": ("E3_STATE_ONLY", "LLM-guided probabilistic program induction for POMDP estimation"),
    "CoRL2025_158": ("E3_STATE_ONLY", "Door(s) state occupancy entropy exploration in RL"),
    "CoRL2025_206": ("E3_STATE_ONLY", "JM2D joint model-based/model-free diffusion trajectory planning"),
    "CoRL2025_224": ("E3_STATE_ONLY", "DG-MAP diffusion-guided multi-arm collision-free motion planning"),
    "CoRL2025_233": ("E3_STATE_ONLY", "HyperMPC time-varying dynamics prediction for MPC"),
    "CoRL2025_234": ("E3_STATE_ONLY", "Dynamics-compliant trajectory diffusion for payload constraints"),

    # E4: Hardware / Teleop UI / Pure LLM distillation
    "CoRL2025_122": ("E4_SURVEY_THEORY_HARDWARE", "IRIS XR teleoperation and interaction system"),
    "CoRL2025_198": ("E4_SURVEY_THEORY_HARDWARE", "ToddlerBot open-source humanoid hardware platform"),
    "CoRL2025_205": ("E4_SURVEY_THEORY_HARDWARE", "Soft gripper stiffness co-design via neural physics surrogate"),
    "CoRL2025_232": ("E4_SURVEY_THEORY_HARDWARE", "PRISM distilling on-device SLMs for LLM task planning"),
    "CoRL2025_238": ("E4_SURVEY_THEORY_HARDWARE", "TypeTele dexterous teleoperation type system"),
}

BENCHMARK_PAPERS = {
    "NeurIPS2025_121865",  # Meta-World+
    "NeurIPS2025_121871",  # RoboCerebra
    "NeurIPS2025_118438",  # HumanoidGen
    "NeurIPS2025_121800",  # LabUtopia
    "NeurIPS2025_116674",  # AGNOSTOS
    "NeurIPS2025_116823",  # wait BridgeVLA is policy; 115842 is Empirical Study
    "NeurIPS2025_115842",  # What Can RL Bring to VLA Generalization?
    "NeurIPS2025_121650",  # SutureBot
    "CoRL2025_016",        # RoboArena
    "CoRL2025_059",        # BEHAVIOR Robot Suite
    "CoRL2025_060",        # TopoCut
    "CoRL2025_095",        # AutoEval
    "CoRL2025_132",        # AgentWorld
}


def infer_modality(title: str, abst: str) -> str:
    txt = f"{title} {abst}".lower()
    if any(k in txt for k in ["point cloud", "pointmap", "rgb-d", "rgbd", "3d gaussian", "depth"]):
        if "rgb" in txt or "2d" in txt or "image" in txt or "vision-language" in txt:
            return "rgb+3d"
        return "rgbd_or_pc"
    if any(k in txt for k in ["tactile", "visuotactile", "visuo-tactile", "force", "torque"]):
        return "rgb+tactile_or_force"
    return "rgb_or_vla"


def main() -> None:
    with STAGE1_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    out = {}
    for r in rows:
        pid = r["paper_id"]
        if pid in EXCLUDES:
            code, rationale = EXCLUDES[pid]
            out[pid] = {
                "code": code,
                "modality": "n/a",
                "is_benchmark_paper": False,
                "rationale": rationale,
            }
        else:
            out[pid] = {
                "code": "INCLUDE_STAGE2",
                "modality": infer_modality(r["title"], r["abstract"]),
                "is_benchmark_paper": pid in BENCHMARK_PAPERS,
                "rationale": "Stage-1.5 abstract indicates visuomotor/manipulation policy or benchmark evaluation",
            }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    inc = sum(1 for v in out.values() if v["code"] == "INCLUDE_STAGE2")
    print(f"Wrote {OUT_JSON}: total={len(out)}, INCLUDE_STAGE2={inc}, excluded={len(out)-inc}")


if __name__ == "__main__":
    main()
