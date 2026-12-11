"""Huấn luyện và đánh giá Tabular Q-learning """
from __future__ import annotations
import argparse
import math
import time
from pathlib import Path
from functools import partial
from collections.abc import Iterable, Iterator
from typing import Any, Dict, List, Mapping, Optional, Tuple
from dispatch_env import (
    AmbulanceDispatchEnv,
    DEFAULT_MAX_OVERTIME,
    DEFAULT_MAX_TIME,
    DEFAULT_NUM_AMBULANCES,
    DEFAULT_POISSON_LAMBDA,
    DEFAULT_SEED,
)
from q_learning import QLearningAgent
from ambulance_q_learning_adapter import AmbulanceDispatchAdapter
from q_learning_checks import (
    evaluate_policy as _evaluate_policy,
    verify_correctness_gate as _verify_correctness_gate,
)
from q_learning_reporting import (
    HIGH_SEVERITY_LEVEL,
    _stats as _stats,
    collect_episode_metrics,
    plot_evaluation_comparison,
    plot_results,
    print_episode_progress,
    print_final_summary,
    write_csv,
    write_summary_csv,
    write_training_report,
)
def run_episodes(
    episodes: Iterable[tuple[int, AmbulanceDispatchEnv]],
    adapter: AmbulanceDispatchAdapter,
    agent: QLearningAgent | None,
    training: bool,
    capture_log: bool = False,
) -> Iterator[dict[str, Any]]:
    """Chạy luồng cho các episode được cung cấp."""
    
    # Lặp qua từng episode.
    for seed, env in episodes:
        #  Reset mô phỏng và khởi tạo S.
        obs = env.reset(seed=seed)
        state = adapter.encode_state(env, obs=obs) if agent is not None else ""
        record_step, finish_episode = collect_episode_metrics(env, adapter, agent, seed, obs, capture_log)
        done = False
        # B4, B9: Lặp từng bước đến khi kết thúc.
        while not done:
            pre_obs = obs
            is_decision = adapter.is_decision_state_from_obs(obs)
            if agent is None:
                next_state = state
                obs, reward, done, info = env.step(auto_dispatch=True)
                action_id = int(info["action_id"])
            else:
                # B5: Chọn A từ S bằng epsilon-greedy khi học.
                actions, keys = _action_options(env, adapter, obs, is_decision)
                action_id = (
                    agent.choose_action(state, actions, explore=training, action_keys=keys)
                    if is_decision else 0
                )
                # B6: Thực hiện A, nhận R và quan sát S'.
                obs, reward, done, info = adapter.step(env, action_id)
                next_state = "TERMINAL" if done else adapter.encode_state(env, obs=obs)
                if training:
                    # B7: Cập nhật Q(S, A) bằng công thức Bellman một bước.
                    next_actions, next_keys = _action_options(
                        env, adapter, obs, not done and adapter.is_decision_state_from_obs(obs)
                    ) if not done else ([], {})
                    agent.update(
                        state, action_id, reward, next_state, next_actions, done,
                        action_key=keys[action_id], next_action_keys=next_keys,
                    )
            # B8: S nhận giá trị của S' sau khi cập nhật Q.
            previous_state = state
            state = next_state
            record_step(pre_obs, info, reward, action_id, is_decision, previous_state, training)
        yield finish_episode(obs)


def run_episode(
    env: AmbulanceDispatchEnv,
    adapter: AmbulanceDispatchAdapter,
    agent: Optional[QLearningAgent],
    training: bool,
    seed: int,
    capture_log: bool = False,
) -> dict[str, Any]:
    """Chạy một episode qua cùng vòng lặp dùng khi huấn luyện."""
    return next(run_episodes(((seed, env),), adapter, agent, training, capture_log))


def _action_options(
    env: AmbulanceDispatchEnv,
    adapter: AmbulanceDispatchAdapter,
    obs: Mapping[str, Any],
    is_decision: bool,
) -> tuple[list[int], dict[int, int]]:
    if not is_decision:
        return [0], {0: 0}
    actions = adapter.candidate_actions(env, obs=obs)
    return actions, adapter.get_action_keys(env, actions, obs=obs)


# Dùng cùng vòng lặp episode để đánh giá và kiểm định.
evaluate_policy = partial(_evaluate_policy, run_episode=run_episode)
verify_correctness_gate = partial(_verify_correctness_gate, run_episode=run_episode)


def main() -> None:
    """Đọc tùy chọn, huấn luyện, kiểm tra Correctness Gate, đánh giá và ghi kết quả."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200, help="Số episode huấn luyện.")
    parser.add_argument(
        "--evaluation-episodes",
        "--eval-seeds",
        dest="evaluation_episodes",
        type=int,
        default=10,
        help="Số seed đánh giá (Mục 5.3: 10).",
    )
    parser.add_argument("--max-time", type=int, default=DEFAULT_MAX_TIME)
    parser.add_argument("--max-overtime", type=int, default=DEFAULT_MAX_OVERTIME)
    parser.add_argument("--poisson", type=float, default=DEFAULT_POISSON_LAMBDA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--epsilon-start", type=float, default=0.8)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--initial-q", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--val-interval", type=int, default=40)
    parser.add_argument("--eval-seed-offset", type=int, default=200_000, help="Offset cho evaluation seeds (mặc định 200_000 -> seeds 200042..200051).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/q_learning_figure_6_12"))
    args = parser.parse_args()

    if args.episodes < 1 or args.evaluation_episodes < 1:
        parser.error("episodes và evaluation-episodes phải lớn hơn 0.")
    if args.max_time < 1 or args.max_overtime < 0:
        parser.error("max-time phải lớn hơn 0 và max-overtime không được âm.")
    if not math.isfinite(args.poisson) or args.poisson < 0:
        parser.error("poisson phải là số hữu hạn và không âm.")

    def make_env(seed: int) -> AmbulanceDispatchEnv:
        return AmbulanceDispatchEnv(
            num_ambulances=DEFAULT_NUM_AMBULANCES,
            max_time=args.max_time,
            max_overtime=args.max_overtime,
            poisson_lambda=args.poisson,
            seed=seed,
        )

    decay_steps = max(1, int(0.8 * args.episodes))
    epsilon_decay = (args.epsilon_min / max(args.epsilon_min, args.epsilon_start)) ** (1.0 / decay_steps)

    # B1: Tạo agent và bảng Q ban đầu.
    agent = QLearningAgent(
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=epsilon_decay,
        seed=args.seed,
        initial_q=args.initial_q,
    )
    adapter = AmbulanceDispatchAdapter(top_k_per_slot=args.top_k)

    # Tập validation độc lập (seed + 50_000) tách biệt khỏi train (seed + 0..) và test (seed + 100_000..).
    val_seeds = [args.seed + 50_000 + i for i in range(10)]
    best_val_score: Optional[Tuple[float, float]] = None
    best_q_table: Optional[Dict[Tuple[str, int], float]] = None
    best_episode = 0

    training_rows: List[Dict[str, object]] = []
    training_started_at = time.perf_counter()

    episodes = ((seed, make_env(seed)) for seed in range(args.seed, args.seed + args.episodes))
    for episode, result in enumerate(run_episodes(episodes, adapter, agent, training=True)):
        result["episode"] = episode + 1
        result["epsilon"] = agent.epsilon
        result["q_table_size"] = len(agent.q_table)
        training_rows.append(result)

        val_note = ""
        if args.val_interval > 0 and ((episode + 1) % args.val_interval == 0 or episode + 1 == args.episodes):
            val_succ, val_rew = evaluate_policy(make_env, adapter, agent, val_seeds)
            score = (round(val_succ, 4), val_rew)
            if best_val_score is None or score > best_val_score:
                best_val_score = score
                best_q_table = dict(agent.q_table)
                best_episode = episode + 1
            val_note = f" | Val: {100 * val_succ:.1f}% ({val_rew:.1f})"

        print_episode_progress(
            phase="Huấn luyện",
            episode=episode + 1,
            total_episodes=args.episodes,
            started_at=training_started_at,
            result=result,
            details=(
                f"eps={agent.epsilon:.3f} | Q={len(agent.q_table)} cặp{val_note}"
            ),
        )
        agent.decay_exploration()

    if best_q_table is not None and best_val_score is not None:
        agent.q_table = best_q_table
        print(
            f"[Checkpoint] Đã chọn Q-table tốt nhất từ episode {best_episode} "
            f"(Val score={100 * best_val_score[0]:.2f}%, {best_val_score[1]:.2f}).",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "training_metrics.csv", training_rows)
    agent.save(args.output_dir / "q_table.json")

    q_table_before_eval = dict(agent.q_table)

    evaluation_rows: List[Dict[str, Any]] = []
    sample_log = ""
    evaluation_started_at = time.perf_counter()
    for index in range(args.evaluation_episodes):
        seed = args.seed + args.eval_seed_offset + index
        q_result = run_episode(
            make_env(seed),
            adapter,
            agent,
            training=False,
            seed=seed,
            capture_log=index == 0,
        )
        if index == 0:
            sample_log = str(q_result["log"])
        q_result.update({"episode": index + 1, "strategy": "Q-learning"})
        evaluation_rows.append(q_result)

        baseline = run_episode(
            make_env(seed),
            adapter,
            agent=None,
            training=False,
            seed=seed,
        )
        baseline.update({"episode": index + 1, "strategy": "Auto-dispatch"})
        evaluation_rows.append(baseline)
        base_succ = baseline["success_rate"]
        base_succ_str = f"{100 * float(base_succ):.1f}%" if base_succ is not None else "N/A"
        print_episode_progress(
            phase="Đánh giá",
            episode=index + 1,
            total_episodes=args.evaluation_episodes,
            started_at=evaluation_started_at,
            result=q_result,
            details=(
                f"Auto-dispatch={base_succ_str} "
                f"({float(baseline['total_reward']):.1f})"
            ),
        )

    gate_checks = verify_correctness_gate(
        make_env=make_env,
        adapter=adapter,
        agent=agent,
        evaluation_rows=evaluation_rows,
        q_table_before_eval=q_table_before_eval,
        repro_seed=args.seed + args.eval_seed_offset,
    )

    write_csv(args.output_dir / "evaluation_per_seed.csv", evaluation_rows)
    write_csv(args.output_dir / "evaluation_metrics.csv", evaluation_rows)
    write_summary_csv(args.output_dir / "evaluation_summary.csv", evaluation_rows)
    (args.output_dir / "q_learning_episode.log").write_text(sample_log + "\n", encoding="utf-8")
    plot_results(training_rows, evaluation_rows, args.output_dir / "q_learning_results.png")
    plot_evaluation_comparison(evaluation_rows, args.output_dir / "evaluation_comparison.png")

    elapsed_training = evaluation_started_at - training_started_at
    elapsed_eval = time.perf_counter() - evaluation_started_at

    write_training_report(
        path=args.output_dir / "training_report.txt",
        args=args,
        elapsed_training=elapsed_training,
        elapsed_eval=elapsed_eval,
        gate_checks=gate_checks,
        evaluation_rows=evaluation_rows,
        agent=agent,
        best_episode=best_episode,
        best_val_score=best_val_score,
    )


    print("\n" + "=" * 95)
    print("CORRECTNESS GATE (RL Standard v1.0 - Mục 7)")
    print("-" * 95)
    for check_name, (status, detail) in gate_checks.items():
        print(f"  {check_name:<38}: {status:<10} | {detail}")

    print("\n" + "=" * 95)
    print(f"TỔNG KẾT ĐÁNH GIÁ (High-Severity = Mức {HIGH_SEVERITY_LEVEL}, bao gồm penalty t=0)")
    print("-" * 95)
    for strategy in ("Q-learning", "Auto-dispatch"):
        rows = [row for row in evaluation_rows if row["strategy"] == strategy]
        print_final_summary(strategy, rows)
    print("-" * 95)
    print(
        f"Checkpoint: episode {best_episode} | Q-table: {len(agent.q_table):,} cặp "
    )
    print(f"Thư mục kết quả: {args.output_dir.resolve()}")
    print("=" * 95)


if __name__ == "__main__":
    main()
