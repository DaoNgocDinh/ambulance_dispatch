# BÁO CÁO TÁI DỰNG 3 PROMPT PHÁT TRIỂN THUẬT TOÁN TABULAR Q-LEARNING
**Dự án:** Mô phỏng Điều phối Xe Cứu thương Đô thị (`ambulance_dispatch`)  
**Môn học:** Học tăng cường và ứng dụng  
**Branch thực nghiệm:** `q-learning`  
**Tài liệu tham chiếu:** `BAO_CAO_MDP.md`, `README/bao_cao.md`, `results/q_learning_final/`, `results/q_learning_final_v2/`

---

## 1. Giới thiệu Dự án & Mục tiêu Ứng dụng Q-Learning

### 1.1. Bối cảnh dự án
Dự án **Ambulance Dispatch Simulation** mô phỏng bài toán điều phối cứu thương trong đô thị trên mạng lưới đồ thị gồm **80 nút giao thông**, **172 cung đường có hướng**, **6 xe cứu thương**, **4 bệnh viện** và tối đa **3 cuộc gọi chờ xử lý đồng thời** (3 call slots: Slot 0, Slot 1, Slot 2). Mỗi cuộc gọi có mức độ nghiêm trọng từ 1 đến 3 (với mức 3 là ca nguy cấp nhất, deadline chỉ 30 phút), phân bố xuất hiện theo tiến trình Poisson ($\lambda = 0.1$ cuộc gọi/phút).

### 1.2. Mục tiêu nghiên cứu Tabular Q-learning
Trong khuôn khổ bài tập lớn môn **Học tăng cường và ứng dụng**, nhiệm vụ là nghiên cứu, thiết kế, triển khai và tối ưu hóa thuật toán **Tabular Q-learning** (học tăng cường dựa trên bảng) nhằm:
1. Tối ưu hóa quyết định điều phối xe cứu thương đến hiện trường kịp thời trước thời hạn thất bại (deadline).
2. Tối đa hóa tỷ lệ phục vụ thành công (`Served Rate`), giảm tỷ lệ cuộc gọi thất bại (`Failed Rate`), rút ngắn thời gian phản hồi cho các ca bệnh nguy cấp (`High-Severity Response Time`).
3. Vượt qua hiệu năng của thuật toán luật kinh nghiệm cơ sở (**Heuristic Auto-dispatch Baseline**).
4. Đảm bảo tính toàn vẹn của môi trường mô phỏng (`dispatch_env/`, `map_env/` không bị can thiệp) và tuân thủ chuẩn kiểm thử khoa học **Correctness Gate G1–G7**.

Do quá trình tương tác, nghiên cứu và thử nghiệm diễn ra qua nhiều phiên làm việc, tài liệu này **tái dựng lại 3 prompt cốt lõi** phản ánh chính xác 3 cột mốc kỹ thuật quan trọng nhất trong quá trình phát triển thuật toán.

---

## 2. Prompt 1 – Khảo Sát Dự Án & Thiết Kế Kiến Trúc Tabular Q-Learning

> **Mục đích:** Khảo sát toàn diện môi trường MDP mô phỏng hiện có, phân tích các thành phần cốt lõi và xây dựng kiến trúc phân tầng độc lập nhằm tích hợp thuật toán Tabular Q-learning mà không vi phạm tính toàn vẹn của mã nguồn môi trường.

```markdown
Bạn là chuyên gia Reinforcement Learning (RL), đóng vai trò kiến trúc sư thuật toán cho bài tập lớn môn "Học tăng cường và ứng dụng". Dự án chúng ta đang phát triển là mô phỏng điều phối xe cứu thương đô thị (Ambulance Dispatch Simulation).

### 1. Yêu cầu khảo sát hệ thống
Hãy tiến hành khảo sát và phân tích toàn bộ mã nguồn của dự án (tập trung vào thư mục `dispatch_env/`, `map_env/` và tài liệu mô tả MDP `BAO_CAO_MDP.md`):
1. **Phân tích mô hình MDP của bài toán:**
   - Cấu trúc không gian quan sát (Observation Space): Các trường dữ liệu trong quan sát trả về từ `env.get_observation()`, đặc biệt là cấu trúc `call_slots` (3 slot cuộc gọi chờ), `ambulances` (trạng thái xe, tọa độ, cung đường hiện tại), tình trạng giao thông (`edge_congestion`) và thời gian mô phỏng.
   - Không gian hành động (Action Space) & Action Masking: Cơ chế tổ hợp cách ghép giữa 6 xe cứu thương và 3 slot cuộc gọi (|A_potential| = 229 hành động tiềm năng), vai trò của `action_id = 0` (WAIT - không điều phối) và mảng boolean `action_mask` kiểm soát tính hợp lệ tại mỗi bước thời gian.
   - Hàm phần thưởng (Reward Function): Công thức tính phần thưởng tức thời $r_t$ (bao gồm điểm phạt chờ theo phút, phạt thất bại, chi phí nhiên liệu di chuyển và điểm thưởng hoàn thành ca bệnh theo mức độ nghiêm trọng).
   - Động lực học chuyển trạng thái (Transition Dynamics): Cơ chế di chuyển liên tục qua mạng lưới 80 nút / 172 cung đường, thời gian sơ cứu tại hiện trường và thời gian bàn giao tại 4 bệnh viện.

2. **Ranh giới can thiệp (BẮT BUỘC):**
   - Tuyệt đối KHÔNG chỉnh sửa môi trường mô phỏng: giữ nguyên 100% mã nguồn trong `dispatch_env/`, `map_env/`, không sửa hàm sinh cuộc gọi Poisson, logic giao thông hay cấu hình phần thưởng.
   - Thuật toán bắt buộc phải là **Tabular Q-learning** (học trên bảng giá trị Q), không chuyển sang Deep RL (DQN, PPO, Actor-Critic).

### 2. Yêu cầu thiết kế giải pháp
Hãy đề xuất thiết kế chi tiết kiến trúc thuật toán Tabular Q-learning đáp ứng các tiêu chuẩn sau:
1. **Kiến trúc mô-đun 3 tầng phân lập:**
   - `q_learning.py`: Lõi thuật toán Q-learning thuần túy, hoàn toàn độc lập, không import bất kỳ thành phần nào của `dispatch_env` hay `map_env`. Quản lý Q-table, công thức cập nhật Bellman, cơ chế khám phá $\epsilon$-greedy.
   - `ambulance_q_learning_adapter.py`: Adapter làm cầu nối chuyển đổi giữa môi trường mô phỏng và lõi RL. Đảm nhận nhiệm vụ trích xuất observation, mã hóa state key, lọc candidate actions hợp lệ theo mask.
   - `train_q_learning.py`: Pipeline điều phối quá trình huấn luyện, lưu trữ checkpoint, đánh giá đối đầu với Baseline và xuất báo cáo.
2. **Thiết kế State Representation (Mã hóa trạng thái):**
   - Vì không gian trạng thái thực tế của mạng lưới 80 nút là vô hạn, hãy thiết kế giải pháp State Encoder để trừu tượng hóa trạng thái thành chuỗi khóa rời rạc (state key) nhỏ gọn, nắm bắt được các thông tin trọng yếu:
     + Số lượng xe rảnh khả dụng (nhóm bucket).
     + Đặc trưng của từng slot cuộc gọi (mức độ nghiêm trọng, tính khả thi của thời gian đến dự kiến ETA so với deadline).
     + Cờ xung đột xe tối ưu giữa các cuộc gọi.
     + Chữ ký cấu hình môi trường (`env_signature`) để tách biệt namespace tránh nhầm lẫn khi đổi cấu hình mô phỏng.
3. **Cơ chế Action Space & Canonical Action Key:**
   - Làm thế nào để giảm không gian hành động từ 229 hành động thô xuống tập Candidate Actions nhỏ gọn (ví dụ Top-K xe gần nhất cho mỗi slot) mà vẫn đảm bảo giữ lại hành động WAIT khi được phép?
   - Thiết kế cơ chế mã hóa hành động dạng đối xứng (canonical key) theo thứ hạng ETA để tránh bùng nổ Q-table do hoán vị ID xe cứu thương.
4. **Cơ chế học Semi-MDP:**
   - Trong bài toán này, các quyết định điều phối diễn ra không đều đặn theo từng phút (macro-step kéo dài $\Delta t$ phút giữa các thời điểm có sự kiện quyết định). Hãy xác định công thức cập nhật Bellman Semi-MDP với hệ số chiết khấu $\gamma^{\Delta t}$ và xử lý trạng thái kết thúc (terminal state).
5. **Kế hoạch huấn luyện và đánh giá đối đầu:**
   - Xác định quy trình huấn luyện phân tách rõ ràng với quy trình đánh giá.
   - Phương pháp so sánh công bằng với thuật toán Heuristic Auto-dispatch của môi trường trên cùng tập hạt giống (seed).

Hãy trình bày bản thiết kế chi tiết, chỉ rõ cấu trúc dữ liệu, công thức toán học và sơ đồ luồng dữ liệu giữa các thành phần.
```

---

## 3. Prompt 2 – Triển Khai, Huấn Luyện & Kiểm Thử Toàn Diện Q-Learning

> **Mục đích:** Trực tiếp hiện thực hóa bản thiết kế thành mã nguồn hoàn chỉnh, thiết lập pipeline huấn luyện 200 episodes kèm cơ chế validation checkpoint, tích hợp bộ 12 chỉ số KPI chuẩn và kiểm chứng tự động toàn bộ 7 cổng Correctness Gate G1–G7.

```markdown
Bạn là chuyên gia triển khai Reinforcement Learning. Dựa trên bản thiết kế kiến trúc phân tầng đã thống nhất, hãy trực tiếp lập trình hoàn thiện mã nguồn cho thuật toán Tabular Q-learning trong dự án mô phỏng điều phối xe cứu thương (`ambulance_dispatch`).

### 1. Triển khai các file mã nguồn cốt lõi

1. **Hoàn thiện file `q_learning.py` (Lõi Tabular Q-learning):**
   - Xây dựng lớp `QLearningAgent`:
     + Quản lý bảng giá trị `q_table: Dict[Tuple[str, int], float]` và bảng đếm lượt thăm `visit_counts: Dict[Tuple[str, int], int]`.
     + Lựa chọn hành động $\epsilon$-greedy: Khi khám phá (`explore=True`), chọn ngẫu nhiên trong danh sách `valid_actions`; khi khai thác (`explore=False`), chọn hành động có giá trị Q cao nhất.
     + Công thức cập nhật Bellman Semi-MDP:
       $$Q(s, a) \leftarrow Q(s, a) + \alpha_{\text{eff}}(s, a) \left[ r_{\text{macro}} + \gamma^{\Delta t} \max_{a' \in \mathcal{A}(s')} Q(s', a') - Q(s, a) \right]$$
     + Xử lý trạng thái kết thúc (`done=True`): Giá trị tương lai bằng `0.0`.
     + Cơ chế tốc độ học thích ứng (`adaptive_alpha`): Giảm dần $\alpha$ theo quy tắc Robbins-Monro dựa trên số lần thăm cặp trạng thái-hành động $\alpha_{\text{eff}} = \max(\alpha_{\min}, \frac{\alpha_0}{1 + \text{decay} \times N(s, a)})$.
     + Tích hợp bộ nhớ kinh nghiệm (Experience Replay Buffer): Dung lượng 15.000 mẫu, huấn luyện theo mini-batch 128 mẫu sau mỗi episode để tăng cường hiệu quả sử dụng mẫu.
     + Hàm lưu và nạp Q-table ra tệp JSON (`save`, `load`).
     + Đảm bảo KHÔNG import bất kỳ module nào từ `dispatch_env/` hay `map_env/`.

2. **Hoàn thiện file `ambulance_q_learning_adapter.py` (Adapter cầu nối):**
   - Xây dựng lớp `AmbulanceDispatchAdapter`:
     + `encode_state(env, obs)`: Sinh chuỗi khóa trạng thái dạng tuple: `(env_signature, idle_bucket, call_features, has_top1_conflict)` trong đó `call_features` phân loại tính khả thi ETA của từng slot thành 3 mức: 0 (rất khả thi, ETA <= 0.6*deadline), 1 (khả thi, ETA <= deadline), 2 (không kịp giờ, ETA > deadline).
     + `candidate_actions(env, obs)`: Lọc tập hành động ứng viên từ Action Mask của môi trường, luôn giữ lại hành động WAIT (`action_id = 0`), hỗ trợ phân công từng phần (partial dispatch) và phân công Top-K (`K = 2`) xe có ETA ngắn nhất cho mỗi slot.
     + `get_action_keys(env, candidates, obs)`: Chuyển đổi action_id sang canonical action key theo thứ hạng ETA của các slot (hệ cơ số 5) để triệt tiêu tính đối xứng hoán vị xe.
     + `compute_eta_from_obs(...)`: Tính toán thời gian di chuyển dự kiến ETA bằng thuật toán đường đi ngắn nhất Dijkstra có tính đến hệ số tắc đường hiện tại.

3. **Hoàn thiện file `train_q_learning.py` (Pipeline Train, Gate & Evaluation):**
   - Hàm `run_episode`: Thực thi 1 lượt mô phỏng, tích lũy reward theo macro-step giữa các bước quyết định, bảo toàn phần thưởng gốc tại thời điểm $t=0$ (`last_step_reward`), thu thập dữ liệu hành động và đo lường 12 chỉ số KPI.
   - Quá trình Huấn luyện (Training Phase):
     + Huấn luyện 200 episodes với lịch trình giảm $\epsilon$ (decay từ 0.80 xuống 0.02 trong 80% số episode đầu).
     + Cơ chế Validation Checkpoint: Định kỳ mỗi 40 episodes, tạm dừng và đánh giá chính sách đóng băng trên 10 validation seeds độc lập (`50042`–`50051`). Lưu lại snapshot Q-table có điểm số cao nhất để sử dụng làm mô hình chính thức.
   - Quá trình Đánh giá (Evaluation Phase):
     + Đóng băng hoàn toàn mô hình (`explore=False`, không cập nhật Q-table, $\epsilon = 0$).
     + Chạy đánh giá đối đầu trực tiếp giữa Q-learning và Heuristic Auto-dispatch trên 10 evaluation seeds độc lập (`200042`–`200051`).
   - Tự động kiểm chứng Correctness Gate G1–G7:
     + G1: Cấu trúc Observation và ánh xạ `AmbulanceStatus.IDLE`.
     + G2: Số vi phạm Action Mask bằng 0 (`mask_violations == 0`).
     + G3: Tính đúng đắn toán học của cập nhật Bellman Semi-MDP, terminal state và adaptive alpha.
     + G4: Đối soát phần thưởng tuyệt đối: $t_0 + \sum r_t == \text{env.total\_reward}$ và cân đối số lượng cuộc gọi $\text{served} + \text{failed} + \text{unresolved} == \text{total\_calls}$.
     + G5: Bất biến Q-table và `visit_counts` trong suốt quá trình đánh giá.
     + G6: Tính toàn vẹn tĩnh của môi trường: AST mutations = 0, không có import trái phép, git working tree sạch.
     + G7: Tái lập tuyệt đối kết quả trên seed 200042 (khớp từng quyết định và từng chữ số thập phân).
   - Xuất đầy đủ 9 artifacts tại thư mục kết quả:
     1. `training_metrics.csv`
     2. `evaluation_per_seed.csv`
     3. `evaluation_summary.csv`
     4. `q_table.json`
     5. `q_learning_results.png`
     6. `evaluation_comparison.png`
     7. `training_report.txt`
     8. `q_learning_episode.log`
     9. Checkpoint loadable kiểm chứng thành công.

4. **Xây dựng bộ kiểm thử unit tests `tests/test_q_learning.py`:**
   - Viết các test case kiểm tra: Chọn action hợp lệ theo mask, tính nhất quán của state key, phân tách namespace khi đổi cấu hình, cô lập không import môi trường vào lõi, kiểm toán công thức Bellman, lưu/nạp Q-table, xử lý an toàn `None`/`NaN` cho KPI ca khẩn cấp và kiểm định Gate G3, G6.

Sau khi cài đặt xong, hãy chạy toàn bộ unit tests và chạy quy trình huấn luyện thực nghiệm để báo cáo kết quả ban đầu.
```

---

## 4. Prompt 3 – Phân Tích Hiện Tượng WAIT Loop & Tối Ưu Hóa Thuật Toán

> **Mục đích:** Xuất phát từ kết quả thực nghiệm chưa đạt ở bản đầu (`results/q_learning_final/` bị kẹt vòng lặp không ra quyết định), yêu cầu AI tiến hành điều tra bản chất toán học của lỗi WAIT loop, tái cấu trúc cơ chế gán tín chỉ phần thưởng và cơ chế tie-breaking, huấn luyện lại đạt hiệu năng vượt Heuristic và vượt qua 100% Correctness Gate.

```markdown
Bạn là chuyên gia tối ưu hóa Reinforcement Learning. Chúng ta vừa hoàn thành đợt chạy thực nghiệm đầu tiên của Tabular Q-learning trên branch `q-learning` với kết quả lưu tại `results/q_learning_final/`. 

### 1. Phân tích hiện trạng và vấn đề nghiêm trọng: Vòng lặp WAIT Loop
Kết quả đánh giá đối đầu trên 10 seeds độc lập của bản thử nghiệm đầu tiên cho thấy thuật toán đang gặp thất bại nghiêm trọng trước Baseline Heuristic Auto-dispatch:
- **Tỷ lệ phục vụ (Served Rate):** Q-learning chỉ đạt **45.42%** (trong khi Auto-dispatch đạt **65.70%** $\rightarrow$ thua kém tới 20.28%).
- **Tỷ lệ thất bại (Failed Rate):** Tăng vọt lên **54.58%**.
- **Tổng điểm thưởng (Episode Reward):** Rất thấp, trung bình đạt **-1165.91** điểm.
- **Tỷ lệ quyết định No-op (WAIT):** Chiếm tới **90.20%** tổng số quyết định.
- **Hiệu suất sử dụng xe cứu thương (Utilization):** Chỉ đạt **39.88%** (xe phần lớn nằm chờ vô ích).
- **Phân tích Q-table:** Có tới **188 trên tổng số 288 trạng thái** đã học xem `WAIT` (action 0) là hành động có giá trị Q cao nhất.

Agent đã rơi vào bẫy **WAIT loop** (bẫy chờ thụ động): Agent học được rằng "ngồi yên không làm gì" an toàn hơn việc xuất xe đi cứu nạn nhân.

### 2. Yêu cầu điều tra nguyên nhân gốc rễ
Hãy phân tích sâu về mặt toán học và cơ chế học tăng cường để tìm ra các nguyên nhân dẫn đến hiện tượng này:
1. **Bất đối xứng chiết khấu Semi-MDP (Temporal Discount Asymmetry):**
   - Khi chọn hành động `WAIT`, bước thời gian macro-step chỉ kéo dài 1 phút, hệ số chiết khấu tương lai là $\gamma^1 = 0.96^1 = 0.96$.
   - Khi chọn hành động `DISPATCH`, mô phỏng tua nhanh 5–15 phút tới sự kiện tiếp theo, hệ số chiết khấu suy giảm sâu thành $\gamma^{15} \approx 0.54$. Điều này khiến giá trị tương lai của hành động điều phối bị chiết khấu quá nặng so với hành động chờ.
2. **Độ trễ và gán nhầm tín chỉ phần thưởng (Delayed & Spurious Credit Assignment):**
   - Xe cứu thương sau khi điều phối phải mất 20–30 phút di chuyển và sơ cứu mới đem bệnh nhân đến viện và kích hoạt điểm thưởng hoàn thành (`completion_bonus` từ +50 đến +70). Tuy nhiên, transition của bước điều phối ban đầu đã đóng từ phút thứ 5–10 chỉ với toàn bộ là điểm phạt di chuyển và xăng xe.
   - Ngược lại, tại phút thứ 30 khi xe hoàn thành nhiệm vụ, nếu lúc đó agent đang phân vân và chọn `WAIT` cho một cuộc gọi khác, toàn bộ điểm thưởng hoàn thành +70 lại bị cộng dồn vào `macro_reward` của hành động `WAIT`! Điều này làm sai lệch nghiêm trọng hàm giá trị Q của hành động chờ.
3. **Cơ chế Tie-breaking mặc định chọn 0 trên trạng thái mới:**
   - Trên các trạng thái chưa từng gặp trong quá trình huấn luyện ($Q(s, a) = 0.0$), hàm `choose_action` chọn hành động có Q lớn nhất bằng `argmax`. Khi các giá trị Q bằng nhau, thuật toán luôn chọn phần tử đầu tiên trong danh sách (`best_actions[0]`), và phần tử này luôn luôn là `action_id = 0` (`WAIT`). Điều này biến mọi trạng thái mới thành cái bẫy chờ vô tận.

### 3. Nhiệm vụ tối ưu hóa và triển khai cải tiến
Hãy trực tiếp cải tiến mã nguồn trong 3 file (`q_learning.py`, `ambulance_q_learning_adapter.py`, `train_q_learning.py`) theo các nguyên tắc sau:
1. **Triển khai cơ chế Immediate Dispatch Credit Assignment (trong `train_q_learning.py`):**
   - Khi agent đưa ra quyết định điều phối (`action_id != 0`), tính toán trước phần thưởng hoàn thành kỳ vọng ($+50, +65, +70$) cho các cuộc gọi khả thi ($ETA \le \text{deadline} - t$) và cộng trực tiếp vào `macro_reward` của bước điều phối đó.
   - Đồng thời, loại trừ khoản điểm thưởng hoàn thành phát sinh trễ (`step_comp`) ở các bước sau để ngăn chặn tuyệt đối việc gán nhầm điểm thưởng cho hành động `WAIT`.
   - *Lưu ý quan trọng:* Cơ chế này chỉ áp dụng để định hình phần thưởng học tập lúc `training=True`. Tổng điểm thưởng tích lũy của episode `total_reward` và toàn bộ pha đánh giá vẫn phải tính toán trên 100% phần thưởng gốc của môi trường để đảm bảo vượt qua Cổng kiểm soát G4 (Reward Reconciliation).
2. **Triển khai Smart Deterministic Tie-breaking (trong `q_learning.py`):**
   - Trong hàm `choose_action()` khi khai thác (`explore=False`), nếu có nhiều hành động hòa giá trị Q cao nhất (đặc biệt tại các unseen states với $Q = 0.0$), thuật toán phải lọc danh sách các hành động điều phối khả thi (`a != 0`) và ưu tiên chọn hành động điều phối đầu tiên thay vì mặc định chọn `WAIT`. Đảm bảo tính tất định 100% để vượt qua Cổng kiểm soát G7.
3. **Bảo toàn nguyên tắc tự nhiên:**
   - Tuyệt đối KHÔNG cấm hành động WAIT, KHÔNG ép xe rảnh phải nhận cuộc gọi nếu việc chờ đợi mang lại lợi ích tốt hơn (ví dụ: các cuộc gọi đã quá muộn không thể cứu kịp thì nên chờ giữ xe cho cuộc gọi mới).
   - Giữ nguyên bản chất Tabular Q-learning, không chuyển sang Deep RL.
   - Tuyệt đối không can thiệp vào `dispatch_env/` hay `map_env/`.

### 4. Đánh giá thực nghiệm & Xuất báo cáo kết quả
- Chạy lại toàn bộ 200 episodes huấn luyện và đánh giá trên 10 seeds độc lập (`200042`–`200051`).
- Lưu toàn bộ kết quả mới vào thư mục `results/q_learning_final_v2/` (bảo toàn nguyên vẹn thư mục kết quả cũ để đối chiếu).
- Kiểm tra lại 100% các cổng Correctness Gate G1–G7.
- So sánh định lượng chi tiết giữa phiên bản cũ (`results/q_learning_final`) và phiên bản mới (`results/q_learning_final_v2`), đồng thời so sánh trực tiếp với Baseline Heuristic Auto-dispatch. Báo cáo trung thực mọi chỉ số.
```

---

## 5. Bảng Đối Chiếu Căn Cứ Thực Nghiệm & Mã Nguồn

Để đảm bảo tính trung thực và cơ sở khoa học, bảng dưới đây đối chiếu chi tiết từng prompt với mã nguồn, tài liệu và artifacts thực nghiệm thực tế trong dự án:

| Hạng mục đối chiếu | PROMPT 1 (Khảo sát & Thiết kế) | PROMPT 2 (Triển khai & Kiểm thử) | PROMPT 3 (Tối ưu WAIT Loop) |
| :--- | :--- | :--- | :--- |
| **Mã nguồn lõi liên quan** | • `dispatch_env/environment.py`<br>• `map_env/city_map.py`<br>• Khảo sát Action Space (229 actions) & Mask. | • `q_learning.py` (Lớp `QLearningAgent`)<br>• `ambulance_q_learning_adapter.py`<br>• `train_q_learning.py`<br>• `tests/test_q_learning.py` (11 test). | • `train_q_learning.py` (L204–L238: Immediate Credit Assignment)<br>• `q_learning.py` (L109–L125: Smart Tie-breaking)<br>• Adapter Top-K ETA. |
| **Tài liệu căn cứ** | • `BAO_CAO_MDP.md`<br>• `M1_AUDIT_SIMULATION_ENVIRONMENT.md`<br>• `M2_MDP_SPECIFICATION.md` | • `RL Algorithm Development & Evaluation Standard v1.0`<br>• `M3_IMPLEMENTATION_REPORT.md`<br>• `M4_DOCUMENTATION_HANDOFF.md` | • `results/q_learning_final/training_report.txt`<br>• `results/q_learning_final_v2/training_report.txt`<br>• `README/bao_cao.md` (Mục 3.3, 5.4, 5.5). |
| **Dữ liệu thực nghiệm chứng minh** | Phân tích lý thuyết không gian trạng thái $S$ và tổ hợp hành động: $1 + 18 + 90 + 120 = 229$ cách ghép slot. | • Kết quả bản ban đầu lưu tại `results/q_learning_final/`.<br>• Khẳng định hiện tượng WAIT loop: 188/288 state chọn WAIT. | • Dữ liệu `results/q_learning_final_v2/`:<br>  - Served: **65.71%** (vượt Heuristic 62.82%)<br>  - Reward: **-534.44** (vượt Heuristic -687.26)<br>  - State Hit Rate: **96.96%**<br>  - Q-table: 922 cặp. |
| **Kiểm chứng tính đúng đắn** | Đảm bảo tính toàn vẹn Environment (`dispatch_env/` và `map_env/` không bị sửa). | 11/11 Unit Tests PASS, kiểm định 7 cổng kiểm soát G1–G7 đạt chuẩn. | Đạt tuyệt đối 8/8 mục kiểm chứng Gate G1–G7 trong `training_report.txt` của bản v2. |

---


# PHẦN II: BÁO CÁO Q-LEARNING TRONG DỰ ÁN

## 1. Lý Thuyết 

1. **Phạm vi áp dụng của Q-learning:**
   Áp dụng cho các bài toán ra quyết định tuần tự rời rạc (MDP hoặc Semi-MDP), nơi tác tử (Agent) cần tìm chính sách tối ưu mà không biết trước mô hình toán học (xác suất chuyển trạng thái, hàm phần thưởng) của môi trường (Model-free). Trong bài toán cứu thương: dùng để quyết định điều xe nào đi ca nào hoặc chờ (`WAIT`) dựa trên phản hồi thưởng/phạt từ mô phỏng thành phố.

2. **Phương pháp học sai biệt thời gian (Temporal Difference - TD):**
   Q-learning thuộc họ TD vì nó cập nhật giá trị $Q(S, A)$ ngay sau từng bước hành động bằng cách lấy ước lượng ở trạng thái kế tiếp để cập nhật cho trạng thái trước (**bootstrapping**). Nó không cần chờ đến khi kết thúc toàn bộ episode như Monte Carlo (MC), cũng không cần ma trận xác suất chuyển trạng thái $P$ như Quy hoạch động (DP).

3. 
   Trong Q-learning, hành động thực tế tương tác với môi trường được chọn theo chính sách hành vi $\epsilon$-greedy (có yếu tố ngẫu nhiên để khám phá). Nhưng khi cập nhật giá trị Q, thuật toán sử dụng toán tử $\max_a Q(S', a)$ — tức là giả định từ bước sau trở đi Agent sẽ hành động tham lam tuyệt đối theo chính sách tối ưu. Nhờ tính off-policy, Q-learning có thể lưu trữ dữ liệu vào bộ nhớ đệm (Experience Replay) để học lại nhiều lần mà không làm sai lệch giá trị hội tụ của chính sách tối ưu.

4. **Lý do không để $\epsilon = 0$ ngay từ đầu?**
   Nếu để $\epsilon = 0$ ngay từ đầu, Agent chỉ khai thác những hành động đầu tiên có điểm Q cao (vốn mới là ước lượng sơ sài sau vài bước ngẫu nhiên đầu) và không bao giờ thử các phương án điều phối khác. Khi đó chính sách rất dễ bị kẹt ở mức dưới tối ưu (đặc biệt dễ dính bẫy WAIT loop — ngồi chờ vì chưa từng thử điều phối).

5. **Q-learning không cần biết ma trận chuyển trạng thái $P$:**
   Vì Q-learning là Model-free, nó ước lượng kỳ vọng hàm giá trị thông qua việc lấy mẫu trải nghiệm thực tế từ môi trường thay cho phép tính kỳ vọng giải tích theo $P$ như Dynamic Programming. Môi trường mô phỏng tự vận hành các quy luật giao thông và cuộc gọi để sinh ra các bước chuyển thực tế.

6. **Các bước thực hiện thuật toán  Q-learning:**
   - **Bước 1: Khởi tạo giá trị:**
     Khởi tạo bảng $Q(s, a) = 0$ cho mọi cặp trạng thái $s \in \mathcal{S}$ và hành động $a \in \mathcal{A}(s)$. Đặt giá trị tại trạng thái kết thúc bằng 0: $Q(\text{terminal}, \cdot) = 0$.
   - **Bước 2: Lặp lại qua mỗi tập (Episode):**
     Thiết lập trạng thái ban đầu $S$ của môi trường khi bắt đầu một tập mới (`env.reset()`). Bắt đầu vòng lặp tương tác qua từng bước thời gian cho đến khi gặp trạng thái kết thúc.
   - **Bước 3: Chọn hành động $A$ (Chiến lược $\epsilon$-greedy):**
     + Với xác suất $\epsilon$ (Khám phá): Chọn ngẫu nhiên một hành động trong tập $\mathcal{A}(S)$ hợp lệ theo Action Mask.
     + Với xác suất $1 - \epsilon$ (Khai thác): Chọn hành động có giá trị Q cao nhất: $A = \arg\max_a Q(S, a)$. (Khi hòa điểm, ưu tiên hành động điều phối $a \ne 0$).
   - **Bước 4: Thực thi hành động và quan sát:**
     Thực hiện hành động $A$ vào môi trường mô phỏng. Ghi nhận phần thưởng tức thời $R$ và trạng thái mới kế tiếp $S'$.
   - **Bước 5: Cập nhật giá trị $Q(S, A)$:**
     $$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma \max_{a} Q(S', a) - Q(S, A) \right]$$
     *(Trong đó: $\alpha$ là tốc độ học thích ứng giảm dần theo số lần thăm $N(S, A)$, $\gamma$ là hệ số chiết khấu theo thời gian thực $\gamma^{\Delta t}$, $\max_a Q(S', a)$ là giá trị hành động tối ưu ước lượng ở trạng thái kế tiếp).*
   - **Bước 6: Chuyển trạng thái & Kết thúc:**
     Gán trạng thái hiện tại bằng trạng thái kế tiếp: $S \leftarrow S'$. Quay lại Bước 3 cho bước thời gian tiếp theo. Tập dừng lại khi đạt trạng thái kết thúc (hoàn thành hết ca cấp cứu hoặc hết thời gian mô phỏng). Thuật toán hội tụ khi bảng $Q(s, a)$ ổn định qua nhiều episode.

---

## 2. Phân Tích Mã Nguồn 3 File Cốt Lõi

### 1. Vai trò của từng file
- **`q_learning.py` — chứa riêng thuật toán, class `QLearningAgent`:**  
  Thuật toán không được biết gì về xe cứu thương — nó chỉ làm việc với `(state, action, reward)` trừu tượnG.
   Thực hiện chọn hành động, cập nhật Q-value theo công thức Bellman, quản lý Q-table và lưu/tải dữ liệu học.
   Không phụ thuộc vào bài toán xe cứu thương, có thể tái sử dụng cho môi trường khác.
- **`ambulance_q_learning_adapter.py` — bộ phiên dịch (chuyển đổi) giữa env và agent:**  
  Môi trường mô phỏng nói "ngôn ngữ" khác hẳn agent: state là dict lồng nhau đầy vị trí liên tục (80 nút, 172 cung đường, 6 xe, 3 slot), action là 229 cách ghép phức tạp. 
  Kết nối Agent với môi trường mô phỏng xe cứu thương.
  Chuyển Observation phức tạp thành State gọn, dễ học.
  Tính ETA, lọc hành động hợp lệ bằng Action Mask và Top-K ETA.
  Chuẩn hóa trạng thái, hành động để giảm trùng lặp do hoán vị ID xe (Canonical Keys).
  
- **`train_q_learning.py` — chương trình train + bộ điều khiển đánh giá**

 Kết nối Environment, Adapter và Agent; tổ chức vòng lặp huấn luyện.

Quản lý reward, validation và lựa chọn checkpoint tốt nhất.

Kiểm tra Correctness Gate G1–G7 và đánh giá các KPI.

So sánh Q-learning với Heuristic Auto-dispatch trên cùng tập evaluation seeds.
---

### 2. Chi tiết vai trò của từng file

#### a. `q_learning.py`
- **Thư viện:** Chỉ dùng thư viện chuẩn Python (`json`, `math`, `random`, `pathlib.Path`, `typing`), tuyệt đối không import `dispatch_env` hay `map_env`.
- **`__init__`:** Khởi tạo bảng `q_table` rỗng dạng dict lưu cặp `(state, action_key) -> float`, bộ đếm số lần thăm `visit_counts`, tham số $\alpha = 0.1$, $\gamma = 0.95$, $\epsilon = 0.995 \to 0.02$, bộ nhớ `replay_buffer` dung lượng 15.000 mẫu và seed ngẫu nhiên cố định 42 để tái lập kết quả.
- **`choose_action`:** Hiện thực của chính sách $\epsilon$-greedy — khi `explore=True` với xác suất $\epsilon$ chọn ngẫu nhiên trong `valid_actions`; ngược lại lấy $\arg\max Q$ trên `valid_actions`. Điểm đặc biệt: khi `explore=False`, nếu hòa giá trị Q cao nhất (đặc biệt khi $Q=0$ trên state mới), thuật toán ưu tiên chọn hành động điều phối $a \ne 0$ (**Smart Deterministic Tie-breaking**) để triệt tiêu bẫy kẹt WAIT loop.
- **`_effective_alpha`:** Tính tốc độ học giảm thích ứng theo điều kiện hội tụ Robbins-Monro: $\alpha / (1 + \text{decay} \times N(s, a))$, giúp bảng Q hội tụ ổn định không bị dao động.
- **`_apply_bellman_update`:** Trái tim thuật toán — cập nhật Bellman Semi-MDP: chiết khấu $\gamma^{\text{steps}}$, nếu là trạng thái kết thúc (`done=True` hoặc `next_state == "TERMINAL"`) thì giá trị tương lai bằng 0; tính TD Error và cập nhật ô giá trị $Q(s, a)$.
- **`update`:** Cập nhật ngay transition hiện tại vào bảng Q và đẩy mẫu vào `replay_buffer`.
- **`replay_experiences`:** Bốc ngẫu nhiên mini-batch 128 mẫu từ buffer 15.000 mẫu để cập nhật lại bảng Q sau mỗi episode, giúp lan truyền điểm thưởng nhanh gấp nhiều lần.
- **`decay_exploration`:** Giảm dần $\epsilon$ sau mỗi episode huấn luyện, chặn ở sàn $\epsilon_{\min} = 0.02$.
- **`save` / `load`:** Đóng gói và phục hồi toàn bộ bảng Q-table ra/vào file `q_table.json`.

#### b) `ambulance_q_learning_adapter.py`
- **Thư viện:** `heapq` (hàng đợi ưu tiên cho Dijkstra), `hashlib` (sinh mã SHA-256), `dispatch_env.AmbulanceDispatchEnv`, `dispatch_env.AmbulanceStatus`.
- **`_environment_signature`:** Sinh chuỗi băm SHA-256 16 ký tự từ cấu hình môi trường để tự động đổi namespace state key khi đổi số xe, bản đồ hay bảng reward, tránh áp nhầm Q-table.
- **`compute_eta_from_obs`:** Chạy thuật toán Dijkstra trên đồ thị 80 nút tính thời gian di chuyển ngắn nhất có tính đến hệ số tắc đường hiện tại (`congestion` $\in \{1, 2, 3\}$).
- **`is_decision_state_from_obs`:** Nhận diện bước quyết định — chỉ kích hoạt khi có ít nhất 1 xe rảnh và ít nhất 1 slot có cuộc gọi chờ.
- **`encode_state`:** Nén trạng thái môi trường thành bộ 4 khóa rời rạc: `(env_sig, idle_bucket, call_features, has_top1_conflict)`:
  - `idle_bucket`: số xe rảnh gom nhóm `1`, `2`, `3+`.
  - `call_features`: lưu `(severity, feasibility)` của 3 slot với 3 mức khả thi ETA (0: rất khả thi, 1: khả thi, 2: không kịp giờ).
  - `has_top1_conflict`: cờ báo hiệu 2 slot cùng tranh nhau 1 xe gần nhất.
- **`candidate_actions`:** Lọc từ 229 action thô của môi trường theo Action Mask, luôn giữ lại WAIT (`action_id = 0`) và chỉ giữ các xe thuộc Top-2 ETA cho mỗi slot.
- **`get_action_keys`:** Dịch hành động sang Canonical Action Key theo thứ hạng ETA của từng slot bằng hệ cơ số 5: $\text{rank}_0 \times 25 + \text{rank}_1 \times 5 + \text{rank}_2$, triệt tiêu hoàn toàn tính đối xứng do hoán vị ID xe cứu thương (giúp State Hit Rate đạt **96.96%**).
- **`step`:** Thực thi `env.step(action=action_id)` và trả về `(obs, reward, done, info)`.

#### c) `train_q_learning.py`
- **Thư viện:** `argparse`, `ast`, `csv`, `statistics`, `subprocess`, `matplotlib`, `time`, `dispatch_env`, `q_learning`, `ambulance_q_learning_adapter`.
- **`run_episode`:** Vòng lặp chạy 1 episode mô phỏng:
  - Thu thập cả điểm phạt phát sinh tại $t=0$ (`t0_reset_reward`) vào `total_reward` để đảm bảo Cổng G4 đối soát reward chuẩn xác tuyệt đối.
  - **Immediate Dispatch Credit Assignment:** Khi điều phối ca khả thi ($ETA \le \text{deadline} - t$), cộng trước điểm thưởng hoàn thành kỳ vọng (+50, +65, +70) vào `macro_reward` của bước điều phối đó, đồng thời trừ điểm thưởng trễ ở các bước sau để ngăn chặn triệt để việc gán nhầm điểm thưởng cho hành động WAIT (nguyên nhân gây WAIT loop).
  - Tích lũy bước nhảy thời gian thực $\Delta t$ cho Semi-MDP và gọi `agent.replay_experiences()` ở cuối episode.
  - Thu thập đầy đủ 12 chỉ số KPI.
- **`evaluate_policy`:** Đánh giá nhanh chính sách đóng băng trên 10 validation seeds để phục vụ việc chọn checkpoint.
- **`verify_correctness_gate`:** Tự động kiểm chứng 7 cổng Correctness Gate G1–G7 (Observation, Action mask violations = 0, Bellman math, Reward reconciliation, Frozen policy, Code static integrity, Reproducibility).
- **`main`:** Quản lý toàn bộ quy trình: chạy 200 episodes train (seeds `42..241`), validation checkpoint định kỳ mỗi 40 episodes để chọn snapshot Q-table tốt nhất (Ep 120), đánh giá đối đầu 10 seeds mới (`200042..200051`) với Heuristic và xuất 9 artifacts báo cáo.

---

### 3. Luồng chạy hệ thống
1. Chương trình khởi tạo môi trường `AmbulanceDispatchEnv` chuẩn (6 xe, 80 nút, 4 BV), khởi tạo `AmbulanceDispatchAdapter` và `QLearningAgent` với bảng Q rỗng.
2. **Trong mỗi episode huấn luyện:**
   - `env.reset(seed)` $\rightarrow$ vòng lặp từng phút mô phỏng:
   - Nếu là bước quyết định: `adapter.encode_state()` $\rightarrow$ lấy `candidate_actions()` $\rightarrow$ `agent.choose_action(explore=True)` $\rightarrow$ tính Immediate Credit Assignment $\rightarrow$ `env.step()` $\rightarrow$ cập nhật Bellman Semi-MDP và lưu vào Replay Buffer.
   - Nếu không phải bước quyết định: tự động chọn WAIT (`action_id = 0`) và tích lũy thời gian macro-step $\Delta t$.
   - Cuối episode: gọi `agent.replay_experiences()` để học lại 128 mẫu từ buffer và `agent.decay_exploration()` để giảm $\epsilon$.
3. **Cứ mỗi 40 episode:** Tạm dừng huấn luyện, chạy kiểm tra trên 10 validation seeds độc lập để lưu snapshot bảng Q có điểm số cao nhất (`best_q_table` tại Episode 120).
4. **Sau khi hoàn tất 200 episodes:** Nạp `best_q_table`, đóng băng hoàn toàn chính sách (`explore=False`, $\epsilon = 0$), chạy đánh giá đối đầu trên 10 seeds hoàn toàn mới (`200042`–`200051`) song song với Auto-dispatch Heuristic trên cùng điều kiện, tự động kiểm tra Correctness Gate G1–G7 và xuất toàn bộ 9 artifacts (CSV, đồ thị PNG, báo cáo TXT).
