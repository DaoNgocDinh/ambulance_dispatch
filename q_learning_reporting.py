"""Thống kê, biểu đồ và xuất báo cáo huấn luyện Q-learning."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ambulance_q_learning_adapter import AmbulanceDispatchAdapter
from dispatch_env import AmbulanceDispatchEnv, AmbulanceStatus
from q_learning import QLearningAgent


HIGH_SEVERITY_LEVEL = 3  # Định nghĩa thống nhất V-03: mức độ nghiêm trọng cao nhất (deadline = 30 phút).


def _decision_rate(count: int, decisions: int) -> float | None:
    """Tỷ lệ chỉ có nghĩa khi episode có ít nhất một quyết định."""
    if decisions <= 0:
        return None
    return count / decisions


def collect_episode_metrics(
    env: AmbulanceDispatchEnv,
    adapter: AmbulanceDispatchAdapter,
    agent: QLearningAgent | None,
    seed: int,
    obs: Mapping[str, Any],
    capture_log: bool,
):
    """Ghi KPI từng bước và tổng hợp khi episode kết thúc."""
    t0_reset_reward = float(obs.get("last_step_reward", 0.0))
    total_reward = t0_reset_reward
    log_lines: List[str] = []

    decision_steps = 0
    decision_noop = 0
    total_steps = 0
    total_noop = 0
    state_hits = 0
    mask_violations = 0

    wait_penalty_sum = 0.0
    failure_penalty_sum = 0.0
    distance_penalty_sum = 0.0
    completion_bonus_sum = 0.0

    slack_values: List[float] = []
    priority_violations = 0
    busy_amb_minutes = 0
    action_trace: List[int] = []

    seen_states = {state for (state, _) in agent.q_table} if agent is not None else set()
    last_info: Dict[str, Any] = {}

    def record_step(pre_obs, info, reward, action_id, is_decision, state, training):
        nonlocal total_steps, decision_steps, busy_amb_minutes, mask_violations
        nonlocal total_noop, decision_noop, state_hits, last_info, priority_violations
        nonlocal wait_penalty_sum, failure_penalty_sum, distance_penalty_sum
        nonlocal completion_bonus_sum, total_reward

        total_steps += 1
        decision_steps += int(is_decision)
        busy_amb_minutes += sum(
            amb["status"] != AmbulanceStatus.IDLE.value
            for amb in pre_obs["ambulances"].values()
        )
        mask_violations += int(not pre_obs["action_mask"][action_id])
        total_noop += int(action_id == 0)
        decision_noop += int(is_decision and action_id == 0)
        if agent is not None:
            state_hits += int(is_decision and state in seen_states)
            if training:
                seen_states.add(state)
        action_text = "Heuristic auto_dispatch" if agent is None else f"Q-learning action_id={action_id}"
        action_trace.append(action_id)
        last_info = info

        # Ghi nhận Slack tại thời điểm điều phối & Priority Violation từ pre_obs + info["decoded_action"].
        dispatched_pairs = list(info.get("decoded_action", []))
        if is_decision and dispatched_pairs:
            call_by_id = {
                int(c["call_id"]): c
                for c in pre_obs["call_slots"]
                if c is not None
            }
            ambs_by_id = {int(aid): a for aid, a in pre_obs["ambulances"].items()}
            t_disp = float(pre_obs["current_minute"])
            for amb_id, call_id in dispatched_pairs:
                c_dict = call_by_id.get(int(call_id))
                a_dict = ambs_by_id.get(int(amb_id))
                if c_dict is not None and a_dict is not None:
                    eta = adapter.compute_eta_from_obs(
                        pre_obs,
                        int(a_dict["current_edge_id"]),
                        float(a_dict["distance_from_start"]),
                        int(c_dict["edge_id"]),
                        float(c_dict["dist"]),
                    )
                    slack_values.append(float(c_dict["deadline"]) - (t_disp + eta))
            priority_violations += _count_priority_violation(adapter, pre_obs, dispatched_pairs)

        breakdown = info.get("reward_breakdown", {})
        wait_penalty_sum += float(breakdown.get("wait_penalty", 0.0))
        failure_penalty_sum += float(breakdown.get("failure_penalty", 0.0))
        distance_penalty_sum += float(breakdown.get("distance_penalty", 0.0))
        completion_bonus_sum += float(breakdown.get("completion_bonus", 0.0))

        total_reward += reward
        if capture_log:
            log_lines.append(f"Quyết định: {action_text}\n{env.format_log_step()}")

    def finish_episode(obs):
        # Đọc read-only lịch sử env.calls theo Mục 6.2 #5 để phân tách KPI theo severity & Unresolved.
        calls = list(env.calls.values())
        call_count = len(calls)
        served_count = int(env.served_calls_count)
        failed_count = int(env.failed_calls_count)

        # Unresolved (Mục 6.2 #2): chỉ tính pending + waiting + at_scene (không tính en_route_hospital/at_hospital).
        if bool(last_info.get("truncated")) and isinstance(last_info.get("backlog"), dict):
            backlog = last_info["backlog"]
            unresolved_count = (
                len(backlog.get("pending_calls", []))
                + len(backlog.get("waiting_calls", []))
                + len(backlog.get("at_scene_calls", []))
            )
        else:
            unresolved_count = sum(
                1
                for call in calls
                if call.status.value in ("Yêu cầu xử lý", "Đợi xe cứu thương", "Đang xử lý")
            )

        high_calls = [c for c in calls if int(c.severity) == HIGH_SEVERITY_LEVEL]
        high_served = sum(1 for c in high_calls if c.status.value == "Hoàn thành")
        high_failed = sum(1 for c in high_calls if c.status.value == "Thất bại")
        high_responses = [
            float(c.arrived_at_scene_time) - float(c.created_time)
            for c in high_calls
            if c.arrived_at_scene_time is not None
        ]

        avg_wait_time = (sum(float(c.wait_time) for c in calls) / call_count) if call_count > 0 else None
        total_distance = sum(
            float(amb["total_distance_traveled"]) for amb in obs["ambulances"].values()
        )
        num_ambs = max(1, len(obs["ambulances"]))
        amb_utilization = busy_amb_minutes / max(1, num_ambs * total_steps)
        reward_reconciled = abs(total_reward - float(obs["total_reward"])) < 1e-6

        return {
            "seed": seed,
            "total_reward": total_reward,
            "t0_reset_reward": t0_reset_reward,
            "reward_reconciled": reward_reconciled,
            "wait_penalty": wait_penalty_sum,
            "failure_penalty": failure_penalty_sum,
            "distance_penalty": distance_penalty_sum,
            "completion_bonus": completion_bonus_sum,
            "calls": call_count,
            "served": served_count,
            "failed": failed_count,
            "unresolved": unresolved_count,
            "perfect": int(env.perfect_calls_count),
            "success_rate": (served_count / call_count) if call_count > 0 else None,
            "failure_rate": (failed_count / call_count) if call_count > 0 else None,
            "unresolved_rate": (unresolved_count / call_count) if call_count > 0 else None,
            "perfect_rate": (int(env.perfect_calls_count) / call_count) if call_count > 0 else None,
            "high_sev_calls": len(high_calls),
            "high_sev_served": high_served,
            "high_sev_failed": high_failed,
            "high_sev_response_count": len(high_responses),
            "high_sev_served_rate": (high_served / len(high_calls)) if high_calls else None,
            "high_sev_failed_rate": (high_failed / len(high_calls)) if high_calls else None,
            "high_sev_response_time": (
                sum(high_responses) / len(high_responses) if high_responses else None
            ),
            "avg_wait_time": avg_wait_time,
            "avg_slack_at_dispatch": (
                sum(slack_values) / len(slack_values) if slack_values else None
            ),
            "priority_violations": priority_violations,
            "priority_violation_rate": _decision_rate(priority_violations, decision_steps),
            "total_distance": total_distance,
            "ambulance_utilization": amb_utilization,
            "decision_steps": decision_steps,
            "decision_noop_rate": _decision_rate(decision_noop, decision_steps),
            "total_noop_rate": total_noop / max(1, total_steps),
            "state_hit_rate": _decision_rate(state_hits, decision_steps),
            "mask_violations": mask_violations,
            "steps": int(obs["current_minute"]),
            "truncated": bool(last_info.get("truncated", False)),
            "action_trace": action_trace,
            "log": "\n\n".join(log_lines),
        }

    return record_step, finish_episode


def _count_priority_violation(
    adapter: AmbulanceDispatchAdapter,
    obs: Mapping[str, Any],
    dispatched_pairs: List[Tuple[int, int]],
) -> int:
    """Đếm vi phạm ưu tiên tại bước quyết định (cùng định nghĩa cho Q-learning và Auto-dispatch).

    Vi phạm xảy ra khi có ít nhất 1 cuộc gọi khả thi mức cao hơn (ETA <= deadline - t)
    bị bỏ lại chưa phân công trong khi một xe được giao cho cuộc gọi mức thấp hơn
    vẫn có thể tới kịp cuộc gọi mức cao hơn đó.
    """
    if not dispatched_pairs:
        return 0

    pending_calls = [c for c in obs["call_slots"] if c is not None]
    if len(pending_calls) < 2:
        return 0

    current_minute = float(obs["current_minute"])
    assigned_call_ids = {int(cid) for _, cid in dispatched_pairs}
    call_by_id = {int(c["call_id"]): c for c in pending_calls}
    idle_ambs = adapter.get_idle_ambulances_from_obs(obs)
    if not idle_ambs:
        return 0

    # Các cuộc gọi khả thi bị bỏ lại chưa được giao xe ở bước này.
    unassigned_feasible = []
    for call_dict in pending_calls:
        cid = int(call_dict["call_id"])
        if cid in assigned_call_ids:
            continue
        rem = max(0.0, float(call_dict["deadline"]) - current_minute)
        best_eta = min(
            adapter.compute_eta_from_obs(
                obs,
                int(amb["current_edge_id"]),
                float(amb["distance_from_start"]),
                int(call_dict["edge_id"]),
                float(call_dict["dist"]),
            )
            for amb in idle_ambs
        )
        if best_eta <= rem:
            unassigned_feasible.append(call_dict)

    if not unassigned_feasible:
        return 0

    ambs_by_id = {int(a["id"]): a for a in idle_ambs}
    for amb_id, cid in dispatched_pairs:
        low_call = call_by_id.get(int(cid))
        amb = ambs_by_id.get(int(amb_id))
        if low_call is None or amb is None:
            continue
        for high_call in unassigned_feasible:
            if int(high_call["severity"]) > int(low_call["severity"]):
                rem_high = max(0.0, float(high_call["deadline"]) - current_minute)
                eta_to_high = adapter.compute_eta_from_obs(
                    obs,
                    int(amb["current_edge_id"]),
                    float(amb["distance_from_start"]),
                    int(high_call["edge_id"]),
                    float(high_call["dist"]),
                )
                if eta_to_high <= rem_high:
                    return 1
    return 0

def print_episode_progress(
    phase: str,
    episode: int,
    total_episodes: int,
    started_at: float,
    result: Dict[str, object],
    details: str = "",
) -> None:
    """In một dòng tiến độ có cùng bố cục cho huấn luyện và đánh giá."""
    elapsed = time.perf_counter() - started_at
    average_seconds = elapsed / episode
    remaining_seconds = average_seconds * (total_episodes - episode)
    calls = int(result["calls"])
    served = int(result["served"])
    failed = int(result["failed"])
    succ_val = result["success_rate"]
    wait_val = result["avg_wait_time"]
    succ_str = f"{100 * float(succ_val):5.1f}%" if succ_val is not None else "  N/A "
    wait_str = f"{float(wait_val):4.1f}p" if wait_val is not None else " N/A "
    progress = 100 * episode / total_episodes

    message = (
        f"[{phase:<9}] {episode:>3}/{total_episodes:<3} ({progress:5.1f}%) | "
        f"Reward {float(result['total_reward']):>9.2f} | "
        f"Cuộc gọi {served:>3}/{calls:<3} hoàn thành ({succ_str}), "
        f"thất bại {failed:>3}, chờ TB {wait_str} | "
        f"Đã chạy {elapsed / 60:5.1f}p, còn ~{remaining_seconds / 60:5.1f}p"
    )
    if details:
        message += f" | {details}"

    print(message, flush=True)


def _stats(
    values: Sequence[Optional[object]], scale: float = 1.0
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], int]:
    """Tính Mean, Std, Min, Max và số mẫu hữu hiệu (loại bỏ None và NaN)."""
    valid: List[float] = []
    for raw in values:
        if raw is None or raw == "":
            continue
        fv = float(raw)
        if math.isnan(fv):
            continue
        valid.append(fv * scale)
    if not valid:
        return None, None, None, None, 0
    mean_v = statistics.mean(valid)
    std_v = statistics.stdev(valid) if len(valid) > 1 else 0.0
    return mean_v, std_v, min(valid), max(valid), len(valid)


def print_final_summary(
    strategy: str,
    rows: List[Dict[str, object]],
) -> None:
    """In Mean, Std, Min, Max kèm số lượng mẫu thực tế của từng KPI theo chuẩn báo cáo Mục 9."""
    metrics = [
        ("Served Rate (%)", "success_rate", 100.0),
        ("Failed Rate (%)", "failure_rate", 100.0),
        ("High-Sev Served (%)", "high_sev_served_rate", 100.0),
        ("High-Sev Resp (p)", "high_sev_response_time", 1.0),
        ("Avg Wait (p)", "avg_wait_time", 1.0),
        ("Avg Slack (p)", "avg_slack_at_dispatch", 1.0),
        ("Prio Violation (%)", "priority_violation_rate", 100.0),
        ("Episode Reward", "total_reward", 1.0),
        ("Total Distance (km)", "total_distance", 1.0),
        ("Utilization (%)", "ambulance_utilization", 100.0),
        ("No-op QĐ (%)", "decision_noop_rate", 100.0),
        ("State Hit (%)", "state_hit_rate", 100.0),
    ]
    total_episodes = len(rows)
    total_high_calls = sum(int(r.get("high_sev_calls", 0)) for r in rows)
    total_high_reached = sum(int(r.get("high_sev_response_count", 0)) for r in rows)
    total_high_served = sum(int(r.get("high_sev_served", 0)) for r in rows)
    print(
        f"\n  [{strategy}] (N={total_episodes} evaluation seeds | "
        f"Mức {HIGH_SEVERITY_LEVEL}: {total_high_calls} ca, tiếp cận {total_high_reached}, hoàn thành {total_high_served})"
    )
    for label, key, scale in metrics:
        mean_v, std_v, min_v, max_v, n_valid = _stats([r.get(key) for r in rows], scale=scale)
        if mean_v is None or std_v is None or min_v is None or max_v is None:
            print(f"    {label:<21}:      N/A ±    N/A  (min=     N/A, max=     N/A, n=0/{total_episodes})")
        else:
            print(
                f"    {label:<21}: {mean_v:8.2f} ± {std_v:6.2f}  "
                f"(min={min_v:8.2f}, max={max_v:8.2f}, n={n_valid}/{total_episodes})"
            )


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    """Ghi metrics thành CSV; bỏ các trường log/trace dài khỏi bảng chỉ số."""
    if not rows:
        raise ValueError("Không có kết quả để ghi CSV.")
    path.parent.mkdir(parents=True, exist_ok=True)
    excluded = {"log", "action_trace"}
    columns = [key for key in rows[0] if key not in excluded]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)


def plot_results(
    training_rows: List[Dict[str, object]],
    evaluation_rows: List[Dict[str, object]],
    path: Path,
) -> None:
    """Vẽ reward, tỷ lệ hoàn thành trong huấn luyện và so sánh đánh giá."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    rewards = [float(row["total_reward"]) for row in training_rows]
    window = min(15, max(1, len(rewards) // 5))
    reward_avg = [
        sum(rewards[max(0, i - window + 1):i + 1]) / len(rewards[max(0, i - window + 1):i + 1])
        for i in range(len(rewards))
    ]
    axes[0].plot(range(1, len(rewards) + 1), rewards, alpha=0.3, label="Reward mỗi episode")
    axes[0].plot(range(1, len(reward_avg) + 1), reward_avg, linewidth=2, label=f"TB trượt ({window})")
    axes[0].set(title="Reward trong huấn luyện", xlabel="Episode", ylabel="Tổng reward")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    successes = [
        100 * float(row["success_rate"]) if row["success_rate"] is not None else 0.0
        for row in training_rows
    ]
    succ_avg = [
        sum(successes[max(0, i - window + 1):i + 1]) / len(successes[max(0, i - window + 1):i + 1])
        for i in range(len(successes))
    ]
    axes[1].plot(range(1, len(successes) + 1), successes, alpha=0.3, label="Hoàn thành mỗi episode")
    axes[1].plot(range(1, len(succ_avg) + 1), succ_avg, linewidth=2, color="#d95f02", label=f"TB trượt ({window})")
    axes[1].set(ylim=(0, 100), title="Tỷ lệ hoàn thành trong huấn luyện", xlabel="Episode", ylabel="Phần trăm (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    strategies = ("Q-learning", "Auto-dispatch")
    means = []
    for strategy in strategies:
        rates = [
            100 * float(row["success_rate"])
            for row in evaluation_rows
            if row["strategy"] == strategy and row["success_rate"] is not None
        ]
        means.append(sum(rates) / max(1, len(rates)))
    axes[2].bar([0, 1], means, color=["#2878b5", "#888888"])
    axes[2].set_xticks([0, 1], strategies)
    axes[2].set(ylim=(0, 100), title="Đánh giá trên seed mới", ylabel="Hoàn thành (%)")
    axes[2].grid(axis="y", alpha=0.25)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_summary_csv(path: Path, evaluation_rows: List[Dict[str, object]]) -> None:
    """Ghi bảng tổng kết Mean, Std, Min, Max, n_valid của 2 chiến lược ra file CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("Served Rate (%)", "success_rate", 100.0),
        ("Failed Rate (%)", "failure_rate", 100.0),
        ("Unresolved Rate (%)", "unresolved_rate", 100.0),
        ("High-Sev Served (%)", "high_sev_served_rate", 100.0),
        ("High-Sev Failed (%)", "high_sev_failed_rate", 100.0),
        ("High-Sev Resp (p)", "high_sev_response_time", 1.0),
        ("Avg Wait (p)", "avg_wait_time", 1.0),
        ("Avg Slack (p)", "avg_slack_at_dispatch", 1.0),
        ("Prio Violation (%)", "priority_violation_rate", 100.0),
        ("Episode Reward", "total_reward", 1.0),
        ("Total Distance (km)", "total_distance", 1.0),
        ("Utilization (%)", "ambulance_utilization", 100.0),
        ("No-op QĐ (%)", "decision_noop_rate", 100.0),
        ("State Hit (%)", "state_hit_rate", 100.0),
    ]
    rows = []
    strategies = ("Q-learning", "Auto-dispatch")
    for strat in strategies:
        strat_rows = [r for r in evaluation_rows if r["strategy"] == strat]
        n_total = len(strat_rows)
        for label, key, scale in metrics:
            mean_v, std_v, min_v, max_v, n_valid = _stats([r.get(key) for r in strat_rows], scale=scale)
            rows.append({
                "Strategy": strat,
                "Metric": label,
                "Mean": round(mean_v, 2) if mean_v is not None else "N/A",
                "Std": round(std_v, 2) if std_v is not None else "N/A",
                "Min": round(min_v, 2) if min_v is not None else "N/A",
                "Max": round(max_v, 2) if max_v is not None else "N/A",
                "N_Valid": n_valid,
                "Total_Episodes": n_total,
            })
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Strategy", "Metric", "Mean", "Std", "Min", "Max", "N_Valid", "Total_Episodes"])
        writer.writeheader()
        writer.writerows(rows)


def plot_evaluation_comparison(evaluation_rows: List[Dict[str, object]], path: Path) -> None:
    """Vẽ biểu đồ so sánh chuyên sâu 6 chỉ số chính giữa Q-learning và Auto-dispatch."""
    kpis = [
        ("Served Rate (%)", "success_rate", 100.0, (0, 100)),
        ("High-Sev Served (%)", "high_sev_served_rate", 100.0, (0, 100)),
        ("Avg Wait Time (p)", "avg_wait_time", 1.0, None),
        ("Episode Reward", "total_reward", 1.0, None),
        ("Utilization (%)", "ambulance_utilization", 100.0, (0, 100)),
        ("No-op QĐ (%)", "decision_noop_rate", 100.0, (0, 100)),
    ]
    strategies = ("Q-learning", "Auto-dispatch")
    colors = ["#1f77b4", "#7f7f7f"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    flat_axes = axes.flatten()

    for idx, (title, key, scale, ylim) in enumerate(kpis):
        ax = flat_axes[idx]
        means = []
        stds = []
        for strat in strategies:
            strat_rows = [r for r in evaluation_rows if r["strategy"] == strat]
            mean_v, std_v, _, _, _ = _stats([r.get(key) for r in strat_rows], scale=scale)
            means.append(mean_v if mean_v is not None else 0.0)
            stds.append(std_v if std_v is not None else 0.0)

        bars = ax.bar(strategies, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
        ax.set_title(title, fontsize=12, fontweight="bold")
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, mean_val in zip(bars, means):
            y_pos = bar.get_height()
            va = "bottom" if y_pos >= 0 else "top"
            offset = 1.0 if y_pos >= 0 else -1.0
            ax.annotate(
                f"{mean_val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                xytext=(0, offset * 3),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=10,
                fontweight="bold",
            )

    fig.suptitle("So sánh hiệu năng điều phối: Q-learning vs Auto-dispatch (10 Eval Seeds)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_training_report(
    path: Path,
    args: argparse.Namespace,
    elapsed_training: float,
    elapsed_eval: float,
    gate_checks: Dict[str, Tuple[str, str]],
    evaluation_rows: List[Dict[str, object]],
    agent: QLearningAgent,
    best_episode: int,
    best_val_score: Optional[Tuple[float, float]],
) -> None:
    """Ghi báo cáo toàn diện training_report.txt theo chuẩn RL Standard v1.0."""
    lines = []
    lines.append("=" * 80)
    lines.append("BÁO CÁO KẾT QUẢ HUẤN LUYỆN & ĐÁNH GIÁ TABULAR Q-LEARNING")
    lines.append("Dự án: Ambulance Dispatch Simulation")
    lines.append(f"Thời gian tạo báo cáo: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append("1. CẤU HÌNH HUẤN LUYỆN (HYPERPARAMETERS)")
    lines.append("-" * 80)
    lines.append(f"  Số episodes huấn luyện: {args.episodes}")
    lines.append(f"  Tốc độ học cố định (alpha): {args.alpha}")
    lines.append(f"  Hệ số chiết khấu (gamma): {args.gamma}")
    lines.append(f"  Khám phá (epsilon): start={args.epsilon_start}, min={args.epsilon_min}")
    lines.append(f"  Hạt giống cơ sở (seed): {args.seed}")
    lines.append(f"  Hạt giống huấn luyện: {args.seed} .. {args.seed + args.episodes - 1}")
    lines.append(f"  Hạt giống validation: {args.seed + 50_000} .. {args.seed + 50_009} (chu kỳ val: {args.val_interval} ep)")
    lines.append(f"  Hạt giống đánh giá: {args.seed + args.eval_seed_offset} .. {args.seed + args.eval_seed_offset + args.evaluation_episodes - 1}")
    lines.append(f"  Top-K điều phối mỗi slot: {args.top_k}")
    lines.append(f"  Thời gian huấn luyện: {elapsed_training / 60:.2f} phút ({elapsed_training:.1f} giây)")
    lines.append(f"  Thời gian đánh giá: {elapsed_eval / 60:.2f} phút ({elapsed_eval:.1f} giây)")
    lines.append(f"  Checkpoint tốt nhất: Episode {best_episode} (Val score={100 * best_val_score[0]:.2f}%, {best_val_score[1]:.2f})" if best_val_score else "")
    lines.append(f"  Kích thước Q-table: {len(agent.q_table):,} cặp trạng thái-hành động")
    lines.append("")
    lines.append("2. KẾT QUẢ KIỂM CHỨNG CORRECTNESS GATE (G1 - G7)")
    lines.append("-" * 80)
    for check_name, (status, detail) in gate_checks.items():
        lines.append(f"  [{status:<4}] {check_name:<38} | {detail}")
    lines.append("")
    lines.append("3. BẢNG KẾT QUẢ CHI TIẾT TỪNG SEED ĐÁNH GIÁ (EVALUATION PER SEED)")
    lines.append("-" * 80)
    lines.append(f"  {'Seed':<8} {'Chiến lược':<15} {'Hoàn thành':<14} {'Thất bại':<12} {'Tỉ lệ (%)':<12} {'Reward':<12} {'No-op (%)':<10}")
    for r in evaluation_rows:
        succ_str = f"{100 * float(r['success_rate']):5.1f}%" if r["success_rate"] is not None else "  N/A "
        noop_str = f"{100 * float(r['decision_noop_rate']):5.1f}%" if r["decision_noop_rate"] is not None else "  N/A "
        lines.append(
            f"  {r['seed']:<8} {r['strategy']:<15} {r['served']:>3}/{r['calls']:<3} ca ({succ_str}) "
            f"{r['failed']:>3} ca      {succ_str:<12} {float(r['total_reward']):>10.2f}  {noop_str:<10}"
        )
    lines.append("")
    lines.append("4. BẢNG TỔNG KẾT THỐNG KÊ TOÀN DIỆN (MEAN ± STD, MIN, MAX)")
    lines.append("-" * 80)
    for strategy in ("Q-learning", "Auto-dispatch"):
        strat_rows = [r for r in evaluation_rows if r["strategy"] == strategy]
        lines.append(f"  [{strategy}] (N={len(strat_rows)} seeds):")
        metrics = [
            ("Served Rate (%)", "success_rate", 100.0),
            ("Failed Rate (%)", "failure_rate", 100.0),
            ("Unresolved Rate (%)", "unresolved_rate", 100.0),
            ("High-Sev Served (%)", "high_sev_served_rate", 100.0),
            ("High-Sev Resp (p)", "high_sev_response_time", 1.0),
            ("Avg Wait (p)", "avg_wait_time", 1.0),
            ("Avg Slack (p)", "avg_slack_at_dispatch", 1.0),
            ("Prio Violation (%)", "priority_violation_rate", 100.0),
            ("Episode Reward", "total_reward", 1.0),
            ("Total Distance (km)", "total_distance", 1.0),
            ("Utilization (%)", "ambulance_utilization", 100.0),
            ("No-op QĐ (%)", "decision_noop_rate", 100.0),
            ("State Hit (%)", "state_hit_rate", 100.0),
        ]
        for label, key, scale in metrics:
            mean_v, std_v, min_v, max_v, n_valid = _stats([r.get(key) for r in strat_rows], scale=scale)
            if mean_v is None:
                lines.append(f"    {label:<21}:      N/A ±    N/A  (min=     N/A, max=     N/A, n=0/{len(strat_rows)})")
            else:
                lines.append(f"    {label:<21}: {mean_v:8.2f} ± {std_v:6.2f}  (min={min_v:8.2f}, max={max_v:8.2f}, n={n_valid}/{len(strat_rows)})")
    lines.append("")
    lines.append("=" * 80)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
