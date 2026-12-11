"""Lõi Q-learning dạng bảng, không phụ thuộc vào môi trường mô phỏng cụ thể.

Môi trường bên ngoài cung cấp state key, action ID hợp lệ và reward.
Lớp này chỉ thực hiện lựa chọn hành động, cập nhật Q-value và lưu bảng học.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union


class QLearningAgent:
    """Lưu và cập nhật Q(s, a) cho từng cặp trạng thái - hành động.

    Q-table dùng khóa (state, action_key). Nếu một cặp chưa từng xuất hiện,
    giá trị Q ban đầu được khởi tạo bằng ``initial_q`` (mặc định 0.0).
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
        seed: Optional[int] = None,
        *,
        initial_q: float = 0.0,
    ) -> None:
        # Kiểm tra tham số trước khi tạo agent để tránh chạy với cấu hình sai.
        if not 0 < alpha <= 1:
            raise ValueError("alpha phải nằm trong (0, 1].")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma phải nằm trong [0, 1].")
        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon và epsilon_min phải nằm trong [0, 1].")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay phải nằm trong (0, 1].")
        self.alpha = alpha  # Tốc độ học cố định.
        self.gamma = gamma  # Hệ số chiết khấu: mức độ coi trọng phần thưởng tương lai.
        self.epsilon = epsilon  # Xác suất chọn ngẫu nhiên để tiếp tục khám phá.
        self.epsilon_min = epsilon_min  # Mức khám phá thấp nhất sau khi giảm dần.
        self.epsilon_decay = epsilon_decay  # Hệ số giảm epsilon sau mỗi episode.
        self.initial_q = initial_q  # Giá trị Q khởi tạo cho cặp (s, a) chưa từng gặp.
        self.rng = random.Random(seed)  # Bộ sinh số riêng giúp kết quả có thể lặp lại.

        # B1: Khởi tạo bảng Q rỗng. Cặp (S, A) chưa gặp dùng initial_q.
        self.q_table: Dict[Tuple[str, int], float] = {}

    def choose_action(
        self,
        state: str,
        valid_actions: Sequence[int],
        explore: bool = True,
        action_keys: Optional[Mapping[int, int]] = None,
    ) -> int:
        """Chọn hành động theo epsilon-greedy, chỉ trong danh sách hợp lệ.

        Khi ``action_keys`` được cung cấp, nhiều hành động thô đối xứng có thể
        dùng chung một canonical action key trong Q-table để khái quát hóa tốt hơn.
        """
        if not valid_actions:
            raise ValueError("Phải cung cấp ít nhất một action hợp lệ.")

        # B5: Khám phá với xác suất epsilon, chọn theo nhóm khóa Q nếu có.
        if explore and self.rng.random() < self.epsilon: #chọn ngẫu nhiên hợp lệ.
            if action_keys is None:
                return self.rng.choice(list(valid_actions))
            grouped: Dict[int, List[int]] = {}
            for action in valid_actions:
                key = self._resolve_key(action, action_keys)
                grouped.setdefault(key, []).append(action)
            chosen_key = self.rng.choice(list(grouped.keys()))
            return self.rng.choice(grouped[chosen_key])

        # Nhánh khai thác: chọn giá trị Q lớn nhất trong các hành động được phép.
        q_values = [
            (action, self.q_table.get((state, self._resolve_key(action, action_keys)), self.initial_q))
            for action in valid_actions
        ]
        best_value = max(value for _, value in q_values)
        best_actions = [action for action, value in q_values if value == best_value]
        if not explore:
            dispatch_bests = [a for a in best_actions if a != 0]
            if dispatch_bests:
                return dispatch_bests[0]
            return best_actions[0]
        return self.rng.choice(best_actions)

    def update(
        self,
        state: str,
        action: int,
        reward: float,
        next_state: str,
        next_valid_actions: Sequence[int],
        done: bool,
        *,
        action_key: Optional[int] = None,
        next_action_keys: Optional[Mapping[int, int]] = None,
    ) -> None:
        """Cập nhật Q-table."""
        key = (state, action if action_key is None else action_key)
        old_q = self.q_table.get(key, self.initial_q)
        # B7: Khi kết thúc, giá trị tương lai bằng 0.
        best_next_q = 0.0 if done else max(
            (
                self.q_table.get((next_state, self._resolve_key(a, next_action_keys)), self.initial_q)
                for a in next_valid_actions
            ),
            default=0.0,
        )
        # B7: Q mới = Q cũ + alpha * (R + gamma * max Q(S', a) - Q cũ).
        self.q_table[key] = old_q + self.alpha * (reward + self.gamma * best_next_q - old_q)

    @staticmethod
    def _resolve_key(action: int, action_keys: Optional[Mapping[int, int]]) -> int:
        if action_keys is None:
            return action
        return action_keys.get(action, action)

    def decay_exploration(self) -> None:
        """Giảm xác suất khám phá sau mỗi episode, giữ epsilon không dưới giới hạn."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: Union[Path, str]) -> None:
        """Lưu Q-table thành JSON để có thể tiếp tục dùng hoặc kiểm tra."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"state": state, "action_id": action, "q_value": value}
            for (state, action), value in self.q_table.items()
        ]
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_checkpoint(cls, path: Union[Path, str], **kwargs) -> "QLearningAgent":
        """Khởi tạo agent và nạp Q-table từ đường dẫn đã cho."""
        agent = cls(**kwargs)
        agent.load(path)
        return agent

    # Tên được bộ điều phối giao diện dùng để nạp checkpoint.
    load_from_file = from_checkpoint

    def load(self, path: Union[Path, str]) -> None:
        """Đọc Q-table JSON và báo lỗi rõ nếu cấu trúc dữ liệu không đúng."""
        path = Path(path)
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("Q-table phải là danh sách các dòng JSON.")

        loaded: Dict[Tuple[str, int], float] = {}
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("state"), str)
                or not isinstance(row.get("action_id"), int)
                or not isinstance(row.get("q_value"), (int, float))
            ):
                raise ValueError("Dòng dữ liệu không hợp lệ trong Q-table.")
            loaded[(row["state"], row["action_id"])] = float(row["q_value"])
        self.q_table = loaded
