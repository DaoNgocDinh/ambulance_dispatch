"""Đánh giá chính sách và kiểm định kết quả huấn luyện Q-learning."""

from __future__ import annotations

import ast
import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Protocol, Tuple

from ambulance_q_learning_adapter import AmbulanceDispatchAdapter
from dispatch_env import (
    AmbulanceDispatchEnv,
    AmbulanceStatus,
    DEFAULT_MAX_OVERTIME,
    DEFAULT_MAX_TIME,
    DEFAULT_NUM_AMBULANCES,
    DEFAULT_POISSON_LAMBDA,
)
from q_learning import QLearningAgent


class EpisodeRunner(Protocol):
    def __call__(
        self,
        env: AmbulanceDispatchEnv,
        adapter: AmbulanceDispatchAdapter,
        agent: QLearningAgent | None,
        *,
        training: bool,
        seed: int,
    ) -> dict[str, Any]: ...


def evaluate_policy(
    make_env: Callable[[int], AmbulanceDispatchEnv],
    adapter: AmbulanceDispatchAdapter,
    agent: QLearningAgent,
    seeds: List[int],
    *,
    run_episode: EpisodeRunner,
) -> Tuple[float, float]:
    """Đánh giá nhanh chính sách hiện tại (explore=False) trên tập validation seeds."""
    results = [
        run_episode(make_env(seed), adapter, agent, training=False, seed=seed)
        for seed in seeds
    ]
    valid_succ = [float(row["success_rate"]) for row in results if row["success_rate"] is not None]
    avg_success = sum(valid_succ) / len(valid_succ) if valid_succ else 0.0
    avg_reward = sum(float(row["total_reward"]) for row in results) / len(results)
    return avg_success, avg_reward


def verify_correctness_gate(
    make_env: Callable[[int], AmbulanceDispatchEnv],
    adapter: AmbulanceDispatchAdapter,
    agent: QLearningAgent,
    evaluation_rows: List[Dict[str, Any]],
    q_table_before_eval: Dict[Tuple[str, int], float],
    repro_seed: int,
    *,
    run_episode: EpisodeRunner,
) -> Dict[str, Tuple[str, str]]:
    """Kiểm tra Correctness Gate theo Mục 7 của RL Standard v1.0.

    Trả về ``{check_name: (status, detail)}`` với ``status`` thuộc ``PASS``, ``FAIL``, ``UNVERIFIED``.
    """
    q_rows = [row for row in evaluation_rows if row["strategy"] == "Q-learning"]

    # G1: Observation keys & enum mapping
    sample_env = make_env(repro_seed)
    sample_obs = sample_env.reset(seed=repro_seed)
    required_keys = {"current_minute", "call_slots", "action_mask", "ambulances", "edges_by_id", "total_reward"}
    g1_obs_ok = required_keys.issubset(sample_obs.keys()) and (
        AmbulanceStatus.IDLE.value == adapter.IDLE_STATUS_STR
    )

    # G2: Action Mask compliance across all evaluation episodes
    total_mask_violations = sum(int(row["mask_violations"]) for row in evaluation_rows)
    g2_mask_ok = total_mask_violations == 0

    # G3: Kiểm tra công thức Bellman một bước với alpha cố định và terminal.
    math_agent = QLearningAgent(alpha=0.5, gamma=0.9, seed=1)
    math_agent.q_table[("s2", 1)] = 10.0
    math_agent.update("s1", 1, 2.0, "s2", [1], done=False)
    expected_q = 0.5 * (2.0 + 0.9 * 10.0)
    g3_bellman_ok = abs(math_agent.q_table[("s1", 1)] - expected_q) < 1e-9
    math_agent.update("s_term", 1, 4.0, "s2", [1], done=True)
    g3_terminal_ok = abs(math_agent.q_table[("s_term", 1)] - 2.0) < 1e-9

    probe_agent = QLearningAgent(
        alpha=agent.alpha,
        gamma=agent.gamma,
        epsilon=agent.epsilon,
        epsilon_min=agent.epsilon_min,
        epsilon_decay=agent.epsilon_decay,
        seed=repro_seed,
        initial_q=agent.initial_q,
    )
    probe_result = run_episode(
        make_env(repro_seed), adapter, probe_agent, training=True, seed=repro_seed
    )
    probe_has_decisions = int(probe_result["decision_steps"]) > 0
    g3_probe_updated = (len(probe_agent.q_table) > 0) if probe_has_decisions else True
    g3_finite_ok = all(math.isfinite(v) for v in probe_agent.q_table.values()) and all(
        math.isfinite(v) for v in agent.q_table.values()
    )
    g3_ok = g3_bellman_ok and g3_terminal_ok and g3_probe_updated and g3_finite_ok

    # G4: Reward reconciliation (t=0 + sum(step_rewards) == env.total_reward) & call accounting
    g4_reward_ok = all(bool(row["reward_reconciled"]) for row in evaluation_rows)
    accounting_ok = all(
        int(row["served"]) + int(row["failed"]) + int(row["unresolved"]) == int(row["calls"])
        for row in evaluation_rows
    )

    # G5: Đánh giá giữ nguyên bảng Q.
    g5_no_eval_update = agent.q_table == q_table_before_eval

    # G6: Environment Integrity (AST static check + default config + git clean check nếu khả dụng)
    project_root = Path(__file__).resolve().parent
    rl_files = ("q_learning.py", "ambulance_q_learning_adapter.py", "train_q_learning.py")
    env_mutations: List[str] = []
    q_core_env_imports: List[str] = []
    ast_checked = True
    try:
        for fname in rl_files:
            src = (project_root / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if fname == "q_learning.py":
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.split(".", 1)[0] in {"dispatch_env", "map_env"}:
                                q_core_env_imports.append(alias.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.split(".", 1)[0] in {"dispatch_env", "map_env"}:
                            q_core_env_imports.append(node.module)
                if isinstance(node, (ast.Assign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tgt in targets:
                        if (
                            isinstance(tgt, (ast.Attribute, ast.Subscript))
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id in {"env", "obs", "city_map"}
                        ):
                            env_mutations.append(f"{fname}:{node.lineno}")
    except OSError:
        ast_checked = False

    g6_config_ok = (
        sample_env.num_ambulances == DEFAULT_NUM_AMBULANCES
        and sample_env.max_time == DEFAULT_MAX_TIME
        and sample_env.max_overtime == DEFAULT_MAX_OVERTIME
        and abs(float(sample_env.poisson_lambda) - float(DEFAULT_POISSON_LAMBDA)) < 1e-12
    )
    g6_static_ok = ast_checked and not env_mutations and not q_core_env_imports and g6_config_ok

    g6_git_status = "UNVERIFIED"
    g6_git_detail = "giới hạn: không kiểm được git diff cho dispatch_env/ & map_env/"
    try:
        git_proc = subprocess.run(
            ["git", "status", "--porcelain", "--", "dispatch_env/", "map_env/"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if git_proc.returncode == 0:
            dirty_lines = [
                line
                for line in git_proc.stdout.splitlines()
                if line.strip() and "__pycache__" not in line
            ]
            if dirty_lines:
                g6_git_status = "FAIL"
                g6_git_detail = f"phát hiện thay đổi chưa commit: {dirty_lines[:3]}"
            else:
                g6_git_status = "PASS"
                g6_git_detail = "sạch so với HEAD (giới hạn: không kiểm được thay đổi đã commit trước)"
        else:
            g6_git_detail = f"UNVERIFIED: git trả mã lỗi {git_proc.returncode} (không có git repo)"
    except FileNotFoundError:
        g6_git_detail = "UNVERIFIED: hệ thống không có lệnh git"

    # G7: Reproducibility on identical seed
    run_a = run_episode(make_env(repro_seed), adapter, agent, training=False, seed=repro_seed)
    run_b = run_episode(make_env(repro_seed), adapter, agent, training=False, seed=repro_seed)
    g7_reproducible = (
        abs(float(run_a["total_reward"]) - float(run_b["total_reward"])) < 1e-9
        and int(run_a["served"]) == int(run_b["served"])
        and int(run_a["failed"]) == int(run_b["failed"])
        and run_a["action_trace"] == run_b["action_trace"]
    )

    checks: Dict[str, Tuple[str, str]] = {
        "G1_observation_and_status_mapping": (
            "PASS" if g1_obs_ok else "FAIL",
            "Observation đủ khóa chuẩn và khớp AmbulanceStatus.IDLE",
        ),
        "G2_action_mask_zero_violations": (
            "PASS" if g2_mask_ok else "FAIL",
            f"mask_violations={total_mask_violations}",
        ),
        "G3_learning_update_correctness": (
            "PASS" if g3_ok else "FAIL",
            f"Bellman một bước/Terminal + 1-ep probe Q={len(probe_agent.q_table)} cặp, finite={g3_finite_ok}",
        ),
        "G4_reward_reconciliation_with_t0": (
            "PASS" if (g4_reward_ok and accounting_ok) else "FAIL",
            "t0 + sum(step_rewards) == total_reward & served+failed+unresolved == calls",
        ),
        "G5_eval_policy_frozen": (
            "PASS" if g5_no_eval_update else "FAIL",
            "Q-table bất biến trong đánh giá",
        ),
        "G6_env_static_and_config": (
            "PASS" if g6_static_ok else "FAIL",
            f"AST mutations={len(env_mutations)}, core_env_imports={len(q_core_env_imports)}, default_config={g6_config_ok}",
        ),
        "G6_env_git_working_tree": (
            g6_git_status,
            g6_git_detail,
        ),
        "G7_seed_reproducibility": (
            "PASS" if (g7_reproducible and bool(q_rows)) else "FAIL",
            f"Lặp lại seed={repro_seed} khớp reward/served/failed/action_trace",
        ),
    }
    return checks
