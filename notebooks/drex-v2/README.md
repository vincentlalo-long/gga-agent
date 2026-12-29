# Phiên bản v2: Drex Max với Soft Control Prior và Stuck-Escape

Tài liệu này mô tả thiết kế kỹ thuật, mô hình hóa toán học và phân tích thực nghiệm của tác tử phiên bản `v2` (`nguyendanglong0708/gga-drex-max-v2`) trong cuộc thi Kaggle Generalist Gaming Agent (GGA). Phiên bản này chuyển từ mô hình ngôn ngữ thị giác sinh tự hồi quy ở `v1` (Gemma 4 31B, Public LB `0.075`) sang mô hình quyết định một lượt truyền thẳng **Drex Max** (`nace-ai/drex-max/Transformers/v1/1`) trên không gian hành động rời rạc 255 lựa chọn, kết hợp ba cơ chế điều khiển bổ trợ: tiền nghiệm điều khiển mềm (`build_control_prior`), phát hiện và thoát trạng thái kẹt dựa trên sai khác thị giác (`frame_signature` và `action_penalties`), cùng chế độ giữ phím không ngắt quãng (`Action('skip')`). Trên bảng xếp hạng công khai, `v2` đạt **Public LB `0.083`** (tăng `0.008` điểm so với `v1`), với thời gian khởi động `3m39s` và độ trễ trung vị `1.02s` mỗi lượt trong bài kiểm thử cục bộ 30 giây.

## 1. Đặt vấn đề và động lực cải tiến

Trong môi trường GGA, một tác tử duy nhất phải chơi tuần tự 32 trò chơi trình duyệt theo thời gian thực (tốc độ khung hình `20 FPS`, mỗi trò chơi kéo dài tối đa 10 phút), trong khi trò chơi vẫn tiếp diễn trong lúc tác tử tính toán quyết định. Phiên bản nền `v1` sử dụng mô hình thị giác ngôn ngữ đa dụng (Gemma 4 31B) sinh văn bản theo từng token, đạt `0.075` Public LB nhưng tồn tại hai điểm yếu cốt lõi: độ trễ và độ bất định khi giải mã cú pháp hành động tự do, cùng xu hướng lặp lại thao tác không hiệu quả tại màn hình khởi đầu hoặc góc bản đồ.

Phiên bản `v2` trong [gga-drex-v2.ipynb](file:///home/danglong/projects/gga-agent/notebooks/drex-v2/gga-drex-v2.ipynb) giải quyết các hạn chế này bằng bốn thay đổi kiến trúc trực tiếp:

1. **Suy luận quyết định một lượt (single-forward-pass)**: Thay vì sinh chuỗi token hành động, `DecisionModel` từ `nace-ai/drex-max/Transformers/v1/1` đánh giá đồng thời 255 lựa chọn cố định qua đầu đọc `readout.safetensors` và trả về trực tiếp phân phối xác suất cho mọi hành động.
2. **Loại bỏ độ trễ chờ nhân tạo**: Đặt `REPLY_SECONDS = 0.0` để gửi hành động ngay sau khi suy luận kết thúc thay vì chèn `time.sleep` nhằm cố định chu kỳ phản hồi.
3. **Ràng buộc mềm theo mô tả điều khiển (soft control prior)**: Trích xuất tập phím được nhắc tới trong `obs.info['controls']` và `obs.info['description']` nhằm giảm trọng số các phím nhiễu không liên quan, đồng thời vẫn giữ khả năng nhấp chuột và các phím cơ bản cho menu hoặc nút bắt đầu.
4. **Cơ chế thoát kẹt thị giác và giữ phím ổn định**: Đo biến thiên điểm ảnh trên ảnh xám thu nhỏ $64 \times 64$ để phạt lũy tiến các hành động lặp vô ích, đồng thời gửi `Action('skip')` khi giữ liên tục cùng một phím di chuyển trên màn hình đang tiến triển nhằm tránh nhịp nhả phím 40 ms gây khựng chuyển động.

## 2. Mô hình hóa toán học và kiến trúc

### 2.1. Không gian hành động rời rạc 255 lựa chọn

Đầu đọc của Drex Max hỗ trợ tối đa 255 lựa chọn trắc nghiệm (`QUESTION['type'] = 'choice'`). Không gian hành động $\mathcal{A}$ (`OPTIONS`, `OPTION_ITEMS`) có kích thước $|\mathcal{A}| = 255$, được phân hoạch thành ba tập rời nhau:

$$\mathcal{A} = \mathcal{A}_{\text{wait}} \cup \mathcal{A}_{\text{key}} \cup \mathcal{A}_{\text{click}}, \qquad |\mathcal{A}| = 1 + 59 + 195 = 255$$

Cụ thể:

- **Hành động chờ ($\mathcal{A}_{\text{wait}}$, kích thước 1)**: Gồm duy nhất nhãn `'wait'` (ánh xạ tới `None`), thực thi `Action('wait', {'duration_ms': 1, 'release_inputs': True})` để nhả toàn bộ phím và nút chuột đang giữ.
- **Tập phím và tổ hợp phím ($\mathcal{A}_{\text{key}}$, kích thước 59, biến `KEYS`)**: Mỗi phần tử $a \in \mathcal{A}_{\text{key}}$ biểu diễn một danh sách phím $K(a)$ với nhãn `'hold ' + ' and '.join(K(a))`, gồm:
  - 15 phím điều khiển cốt lõi: `Space`, `Enter`, `ArrowLeft`, `ArrowRight`, `ArrowUp`, `ArrowDown`, `w`, `a`, `s`, `d`, `Shift`, `Control`, `Escape`, `Tab`, `Backspace`.
  - 32 phím chữ và số đơn còn lại: 22 chữ cái thuộc tập `bcefghijklmnopqrtuvxyz` (loại trừ `w, a, s, d`) và 10 chữ số từ `0` đến `9`.
  - 4 tổ hợp mũi tên chéo: $\{\text{ArrowUp}, \text{ArrowDown}\} \times \{\text{ArrowLeft}, \text{ArrowRight}\}$.
  - 4 tổ hợp WASD chéo: $\{w, s\} \times \{a, d\}$.
  - 4 tổ hợp di chuyển kèm nhảy: $\{\text{ArrowLeft}, \text{ArrowRight}, a, d\} \times \{\text{Space}\}$.
- **Lưới nhấp chuột rời rạc ($\mathcal{A}_{\text{click}}$, kích thước 195, biến `GRID = (15, 13)`)**: Phủ đều màn hình bằng lưới $G_x = 15$ cột và $G_y = 13$ hàng ($15 \times 13 = 195$). Tâm chuẩn hóa $(x_c, y_r) \in (0, 1)^2$ của ô $(c, r)$ trong `CELLS` được định nghĩa:

$$x_c = \frac{c + 0.5}{15}, \quad y_r = \frac{r + 0.5}{13}, \qquad c \in \{0, \dots, 14\},\; r \in \{0, \dots, 12\}$$

Khi thực thi trên màn hình kích thước $(W, H) = (\text{obs.info['width']}, \text{obs.info['height']})$, tọa độ điểm ảnh $(u_c, v_r)$ truyền vào `Action('click', ...)` được làm tròn:

$$u_c = \operatorname{round}\!\left(x_c (W - 1)\right), \qquad v_r = \operatorname{round}\!\left(y_r (H - 1)\right)$$

### 2.2. Hàm chấm điểm và tiền nghiệm điều khiển mềm

Tại lượt $t$, mô hình nhận ảnh khung hình $I_t$ (đã thu nhỏ giữ tỷ lệ với `frame.thumbnail((640, 640))`) cùng chuỗi trạng thái văn bản $x_t$ và xuất ra véc-tơ xác suất thô $p_\theta(\cdot \mid I_t, x_t) \in [0, 1]^{255}$ (`raw_probs`). Tác tử chọn hành động bằng quy tắc nhân trọng số xác suất:

$$s_t(a) = p_\theta(a \mid I_t, x_t) \cdot \pi_{\text{ctrl}}(a) \cdot \rho_t(a), \qquad \hat{a}_t = \arg\max_{a \in \mathcal{A}} s_t(a)$$

Do hàm $\log$ đơn điệu tăng trên $(0, +\infty)$, phép chọn trên tương đương với cơ chế cộng độ lệch trong không gian log-xác suất (logit biasing):

$$\hat{a}_t = \arg\max_{a \in \mathcal{A}} \left[ \log p_\theta(a \mid I_t, x_t) + \log \pi_{\text{ctrl}}(a) + \log \rho_t(a) \right]$$

Véc-tơ tiền nghiệm $\pi_{\text{ctrl}} \in \mathbb{R}_+^{255}$ được khởi tạo một lần cho mỗi trò chơi mới trong `_reset_game` (kích hoạt khi phát hiện đồng hồ trò chơi đặt lại `obs.elapsed_s < self.last_elapsed`) thông qua hàm `build_control_prior`. Gọi $T$ là chuỗi chữ thường ghép từ `controls_text` và `description_text`. Tập phím được đề cập $M(T)$ được xây dựng bằng luật khớp từ khóa (`arrow`, `left/right`, `up/down`, `cursor key`, `wasd`, `space`, `enter`/`return`, `shift`, `ctrl`/`control`, `esc`, `tab`, cùng `left`/`right` khi không chứa `click`), kết hợp biểu thức chính quy tách ký tự chữ số đứng độc lập `(?<![a-z0-9])([a-z0-9])(?![a-z0-9])` và các dải số từ `1` đến `9`, `5`, hoặc `4`.

Đặt tập phím sàn an toàn $\mathcal{K}_{\text{safe}} = \{\text{Space}, \text{Enter}, \text{ArrowLeft}, \text{ArrowRight}, \text{ArrowUp}, \text{ArrowDown}, w, a, s, d\}$ (`SAFE_FLOOR_KEYS`) và chỉ báo chuột $\mathbb{I}_{\text{mouse}}(T) \in \{0, 1\}$ bằng $1$ nếu $T$ chứa ít nhất một từ trong $\{\text{mouse}, \text{click}, \text{aim}, \text{drag}, \text{cursor}\}$. Trọng số tiền nghiệm $\pi_{\text{ctrl}}(a)$ được gán theo hàm từng khúc:

$$\pi_{\text{ctrl}}(a) = \begin{cases} 0.85, & a \in \mathcal{A}_{\text{wait}} \\ 1.15, & a \in \mathcal{A}_{\text{key}},\; K(a) \subseteq M(T) \\ 0.75, & a \in \mathcal{A}_{\text{key}},\; K(a) \not\subseteq M(T) \text{ và } K(a) \subseteq \mathcal{K}_{\text{safe}} \\ 0.35, & a \in \mathcal{A}_{\text{key}},\; K(a) \not\subseteq M(T) \text{ và } K(a) \not\subseteq \mathcal{K}_{\text{safe}} \\ 1.05, & a \in \mathcal{A}_{\text{click}},\; \mathbb{I}_{\text{mouse}}(T) = 1 \\ 0.90, & a \in \mathcal{A}_{\text{click}},\; \mathbb{I}_{\text{mouse}}(T) = 0 \end{cases}$$

Trong không gian log, hệ số `0.35` áp đặt mức phạt khoảng $\ln(0.35) \approx -1.050$ đối với các phím lạ không xuất hiện trong hướng dẫn, trong khi các hành động nhấp chuột chỉ bị giảm nhẹ tối đa xuống `0.90` ($\ln(0.90) \approx -0.105$) để không vô hiệu hóa việc bấm nút trên menu trò chơi bàn phím.

### 2.3. Phát hiện trạng thái kẹt bằng sai khác thị giác và cơ chế thoát kẹt

Để phát hiện các lượt thao tác không tạo ra chuyển biến trên màn hình, hàm `frame_signature` chuyển đổi khung hình RGB $I_t$ sang ảnh xám $64 \times 64$ bằng nội suy song tuyến tính (`Image.BILINEAR`, mode `'L'`, kiểu `float32`), thu được ma trận chữ ký $S_t \in [0, 255]^{64 \times 64}$. Độ sai khác tuyệt đối trung bình (Mean Absolute Difference, MAD) giữa hai lượt liên tiếp được tính tại $t \ge 1$:

$$d_t = \frac{1}{64 \times 64} \sum_{i=1}^{64} \sum_{j=1}^{64} \left| S_t(i, j) - S_{t-1}(i, j) \right|$$

Với ngưỡng $\tau_{\text{mad}} = 1.8$, biến trạng thái `screen_changed`, bộ đếm kẹt $c_t$ (`stuck_steps`), và véc-tơ hệ số phạt trực tuyến $\rho_t \in (0, 1]^{255}$ (`action_penalties`, khởi tạo $\rho_0 \equiv 1$) được cập nhật như sau:

- **Khi màn hình đứng yên ($d_t < 1.8$)**: Gán `screen_changed = False`, tăng bộ đếm $c_t = c_{t-1} + 1$, và nhân suy giảm lũy thừa lên hành động vừa thực hiện $\hat{a}_{t-1}$:

$$\rho_t(\hat{a}_{t-1}) = 0.35 \cdot \rho_{t-1}(\hat{a}_{t-1}), \qquad \rho_t(a) = \rho_{t-1}(a) \;\; \forall a \neq \hat{a}_{t-1}$$

- **Khi màn hình thay đổi ($d_t \ge 1.8$)**: Gán `screen_changed = True`, đặt lại $c_t = 0$, và phục hồi tuyến tính kết hợp nhân toàn bộ véc-tơ phạt về $1.0$:

$$\rho_t(a) = \min\!\left(1.0,\; 1.25 \cdot \rho_{t-1}(a) + 0.05\right), \qquad \forall a \in \mathcal{A}$$

- **Phạt bổ sung khi hệ thống từ chối hành động**: Nếu `obs.last_action` là từ điển có `ok is False`, hành động vừa chọn chịu thêm một bước nhân suy giảm:

$$\rho_t(\hat{a}_{t-1}) \leftarrow 0.25 \cdot \rho_t(\hat{a}_{t-1})$$

- **Cảnh báo mức ngữ cảnh (prompt injection)**: Khi $c_t \ge 2$, chuỗi trạng thái $x_t$ (chứa `Brief`, `Controls`, và lịch sử 4 hành động gần nhất từ `deque(maxlen=4)`) được nối thêm thông báo: `Warning: screen unchanged for {c_t} turns; try a different input or click a button.` Cơ chế này vừa tác động trực tiếp lên điểm hậu nghiệm qua $\rho_t$, vừa cung cấp tín hiệu ngôn ngữ để Drex Max dịch chuyển phân phối $p_\theta$.

### 2.4. Thực thi giữ phím theo thời gian không ngắt quãng

Định nghĩa tập phím nhấn rời $\mathcal{K}_{\text{tap}} = \{\text{Space}, \text{Enter}, \text{Escape}, \text{Tab}, \text{Backspace}\}$ (`TAP_KEYS`). Khi $\hat{a}_t \in \mathcal{A}_{\text{key}}$, hàm kiểm tra tính liên tục $\text{is\_continuous}(\hat{a}_t) \triangleq \mathbb{I}[K(\hat{a}_t) \cap \mathcal{K}_{\text{tap}} = \emptyset]$ quyết định gói lệnh gửi tới trình duyệt:

$$u(\hat{a}_t) = \begin{cases} \texttt{Action('skip')}, & \text{nếu } \hat{a}_t = \hat{a}_{t-1} \;\land\; K(\hat{a}_t) \cap \mathcal{K}_{\text{tap}} = \emptyset \;\land\; \text{screen\_changed}_t \\ \texttt{Action('sequence', [release 40ms, hold } K(\hat{a}_t)\texttt{])}, & \text{ngược lại} \end{cases}$$

Cơ chế này đảm bảo hai tính chất: các phím di chuyển liên tục (như `ArrowRight`, `w`, hoặc tổ hợp chéo `w and d`) tiếp tục được giữ mà không chèn khoảng nhả `40 ms` khi màn hình vẫn tiến triển; ngược lại, các phím cần kích hoạt cạnh lên như `Space` hay `Enter` (hoặc các tổ hợp chứa `Space` như `ArrowRight and Space`) luôn thực hiện chu trình nhả `40 ms` rồi nhấn lại, đồng thời nếu màn hình bị kẹt (`screen_changed = False`), phím di chuyển cũng được tái kích hoạt thay vì bỏ qua.

### 2.5. Sơ đồ luồng quyết định

```mermaid
flowchart LR
    Obs["Quan sat (obs.image, info, elapsed_s)"] --> Reset{"elapsed_s < last_elapsed?"}
    Reset -->|"Co"| Prior["build_control_prior -> pi_ctrl (255)"]
    Reset -->|"Khong"| Sig["frame_signature (64x64 grayscale)"]
    Prior --> Sig
    Sig --> Stuck["MAD(S_t, S_t-1) < 1.8 va check refusal -> rho_t"]
    Stuck --> State["Tao prompt (Brief, Controls, 4 actions, stuck_note)"]
    State --> Model["DecisionModel.predict (frame <= 640x640) -> p_theta"]
    Model --> Score["Argmax: p_theta * pi_ctrl * rho_t"]
    Score --> Exec{"Loai hanh dong?"}
    Exec -->|"wait"| ActWait["Action('wait', release_inputs=True)"]
    Exec -->|"key"| Hold{"Trung prev_idx, continuous, screen_changed?"}
    Hold -->|"Co"| ActSkip["Action('skip')"]
    Hold -->|"Khong"| ActSeq["Action('sequence': release 40ms + hold)"]
    Exec -->|"click"| ActClick["Action('click', u_c, v_r)"]
```

## 3. Chi tiết triển khai

Toàn bộ triển khai nằm trong [gga-drex-v2.ipynb](file:///home/danglong/projects/gga-agent/notebooks/drex-v2/gga-drex-v2.ipynb) cùng cấu hình môi trường thực thi tại [kernel-metadata.json](file:///home/danglong/projects/gga-agent/notebooks/drex-v2/kernel-metadata.json).

### 3.1. Hạ tầng tải trọng số và thực thi cục bộ

- **Môi trường phần cứng**: Kaggle Notebook chạy ngoại tuyến (`enable_internet: false`), GPU `NvidiaRtxPro6000`, màn hình ảo `Xvfb :99 -screen 0 1920x1080x24`, hạt giống `GGA_SEED = '0'`.
- **Tối ưu đọc trọng số song song**: Do thư mục `/kaggle/input` có thông lượng đơn luồng thấp, cell khởi tạo đọc trước toàn bộ tệp `*.safetensors` theo từng khối `PIECE = 64 * 2**20` (64 MiB) bằng `ThreadPoolExecutor(16)` (16 luồng song song) để nạp vào bộ nhớ đệm hệ điều hành trong lúc nhập mô-đun `drex_max.model.DecisionModel` và cài đặt song song Chromium/Playwright vào `/tmp/browsers`.
- **Bảo vệ cell chạy thử khi chấm điểm**: Cell chơi thử cục bộ (`GAME = 'asteroid_capitalist'`, `PLAY_SECONDS = 30`) được bọc bởi điều kiện `if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):` để tránh tiêu tốn thời gian khởi động khi Kaggle chạy lại trên tập 32 trò chơi. Giao diện máy chủ chấm điểm được xuất qua `/kaggle/working/agent.py` và `GGAInferenceServer().run()`.

### 3.2. Bảng tham số và hằng số trích xuất từ mã nguồn

| Thành phần | Biến / Phương thức | Giá trị trong mã nguồn | Vai trò kỹ thuật |
|---|---|---|---|
| Mô hình lõi | `model_sources` / `DecisionModel` | `nace-ai/drex-max/Transformers/v1/1` | Mô hình quyết định 255 lựa chọn một lượt (`readout.safetensors`) |
| Đọc song song | `PIECE`, `ThreadPoolExecutor` | `64 MiB`, `16` luồng | Làm ấm cache bộ nhớ khi đọc `*.safetensors` |
| Độ trễ phản hồi | `REPLY_SECONDS` | `0.0` giây | Trả hành động ngay sau suy luận, bỏ `time.sleep` |
| Không gian hành động | `KEYS`, `GRID`, `OPTIONS` | `1` wait + `59` phím + `15 x 13 = 195` click | Tổng cộng `255` lựa chọn cố định |
| Tiền nghiệm phím | `build_control_prior` | `1.15` (nhắc tên), `0.75` (`SAFE_FLOOR_KEYS`), `0.35` (phím lạ) | Giảm xác suất phím nhiễu nhưng bảo toàn phím cốt lõi |
| Tiền nghiệm click / wait | `build_control_prior` | `1.05` (có từ khóa chuột), `0.90` (khác), `0.85` (`wait`) | Giữ thao tác bấm menu và hạn chế đứng yên `wait` |
| Chữ ký ảnh | `frame_signature` | `64 x 64`, `Image.BILINEAR`, grayscale `float32` | Biểu diễn gọn để đo biến thiên hình ảnh giữa hai lượt |
| Ngưỡng kẹt thị giác | `mad < 1.8` | `1.8` (trên thang cường độ `[0, 255]`) | Phân biệt khung hình đứng yên và khung hình có tiến triển |
| Phạt lặp khi kẹt | `action_penalties[last_idx]` | Nhân `0.35` mỗi lượt kẹt | Suy giảm lũy thừa hành động không làm đổi màn hình |
| Phục hồi hệ số phạt | `action_penalties` | `min(1.0, p * 1.25 + 0.05)` | Nới lỏng dần về `1.0` khi trò chơi tiếp diễn bình thường |
| Phạt hành động bị từ chối | `obs.last_action['ok'] is False` | Nhân `0.25` | Hạn chế lặp lại lệnh bị harness từ chối |
| Ngưỡng cảnh báo prompt | `self.stuck_steps >= 2` | `2` lượt liên tiếp | Chèn cảnh báo đổi thao tác vào `state` |
| Lịch sử hành động | `self.recent_actions` | `deque(maxlen=4)` | Lưu 4 nhãn hành động gần nhất đưa vào ngữ cảnh |
| Kích thước ảnh đầu vào | `frame.thumbnail((640, 640))` | Tối đa `640 x 640` pixel | Chuẩn hóa kích thước ảnh đưa vào `model.predict` |
| Nhóm phím nhấn rời | `TAP_KEYS` | `{'Space', 'Enter', 'Escape', 'Tab', 'Backspace'}` | Bắt buộc nhả `40 ms` trước khi nhấn lại để kích hoạt cạnh lên |
| Thời lượng nhả phím | `Action('sequence', ...)` | `duration_ms = 40` (nhả), `duration_ms = 0` (giữ) | Đảm bảo tách nhịp nhấn khi đổi phím hoặc nhấn `TAP_KEYS` |

## 4. Kết quả thực nghiệm và phân tích giới hạn

### 4.1. So sánh định lượng giữa `v1` và `v2`

Dữ liệu đối chứng từ nhật ký thử nghiệm tại [README.md](file:///home/danglong/projects/gga-agent/README.md) và phiên chạy kiểm thử cục bộ 30 giây trên `asteroid_capitalist`:

| Chỉ số | `v1` (`basic-baseline`, Gemma 4 31B) | `v2` (`drex-v2`, Drex Max) | Chênh lệch / Nhận xét |
|---|---|---|---|
| Public LB | `0.075` | **`0.083`** | `+0.008` tuyệt đối (`+10.7%` tương đối) |
| Thời gian khởi động (startup) | `47s` | `3m39s` (`219s`) | Chậm hơn `4.66x`, vẫn nằm trong giới hạn `15 phút` của server |
| Số lượt trong bài thử 30s (`asteroid_capitalist`) | Không ghi nhận tương đương | `23` lượt | Tần suất quyết định trung bình `~0.77` lượt/giây |
| Độ trễ suy luận trung vị (local 30s) | Không ghi nhận tương đương | `1.02s` / lượt | Tương đương `~20` khung hình game ở `20 FPS` cho mỗi quyết định |
| Hành động bị từ chối (`refused`) | Không ghi nhận tương đương | `0` | Không phát sinh lỗi giao thức hành động |

### 4.2. Chẩn đoán nút thắt cổ chai và trần năng lực kiến trúc

Mặc dù `v2` cải thiện điểm số từ `0.075` lên `0.083` và loại bỏ hoàn toàn lỗi từ chối lệnh (`0 refused`), hiệu năng vẫn bị chặn bởi bốn giới hạn mang tính cấu trúc:

1. **Chi phí khởi động cao (`3m39s`) và độ trễ suy luận `~1.02s` mỗi lượt**: Dù đã đọc song song 16 luồng cho `*.safetensors`, tổng thời gian đọc đĩa, khởi tạo `DecisionModel(weights)` và cài đặt Chromium kéo dài tới `219s` (so với `47s` ở `v1`). Quan trọng hơn, trong vòng lặp chơi thời gian thực `20 FPS`, độ trễ trung vị `1.02s` khiến trạng thái trò chơi đã trôi qua khoảng `20` khung hình từ lúc chụp ảnh đến lúc hành động có hiệu lực. Ở các trò chơi hành động, né đạn hoặc nhảy nền đòi hỏi phản xạ dưới `200 ms`, độ trễ này làm giảm trực tiếp độ chính xác của điều khiển ngay cả khi đã đặt `REPLY_SECONDS = 0.0`.
2. **Trần biểu diễn của không gian hành động cố định 255 lựa chọn**:
   - **Lượng tử hóa không gian nhấp chuột thô**: Lưới `15 x 13` tạo bước nhảy `6.67%` theo chiều ngang và `7.69%` theo chiều dọc. Sai số vị trí tối đa bằng nửa ô lưới (`~3.3%` bề rộng và `~3.8%` bề cao màn hình), đủ lớn để bấm trượt các nút giao diện nhỏ, ô bàn cờ mật độ cao hoặc mục tiêu đang di chuyển.
   - **Thiếu thao tác chuột nâng cao và tổ hợp phím mở rộng**: Tác tử không thể thực hiện kéo thả (`drag`), di chuột ngắm (`hover`/`move`), nhấp đúp, hoặc các tổ hợp phím ngoài 59 mục cứng trong `KEYS` (ví dụ `Shift + ArrowRight`, `z + ArrowLeft`, hay tổ hợp 3 phím như `w + d + Space`).
3. **Thiếu bối cảnh thời gian thị giác và lập luận đa bước**: Mỗi lần gọi `model.predict` chỉ truyền vào một khung hình đơn lẻ `images: [frame]` (thu nhỏ tối đa `640 x 640`) cùng 4 nhãn hành động văn bản gần nhất. Tác tử không quan sát được vận tốc, gia tốc hay hướng di chuyển của vật thể từ chuỗi khung hình liên tiếp, đồng thời kiến trúc một lượt truyền thẳng không có cơ chế lập kế hoạch dài hạn hay tự điều chỉnh chiến lược ở mức cao.
4. **Giới hạn của luật heuristic trong `build_control_prior` và bộ phát hiện kẹt MAD**:
   - Biểu thức chính quy `(?<![a-z0-9])([a-z0-9])(?![a-z0-9])` quét toàn bộ `description_text` tiếng Anh sẽ khớp nhầm các từ đơn như `'a'` hoặc `'i'` trong câu mô tả thông thường và cộng chúng vào tập `mentioned`, làm sai lệch tiền nghiệm cho phím `a` và `i`.
   - Độ đo MAD toàn cục trên ảnh xám `64 x 64` với ngưỡng cố định `1.8` nhạy với nhiễu nền: khi nhân vật bị kẹt nhưng trò chơi có hoạt ảnh nền, đồng hồ đếm thời gian hoặc hiệu ứng hạt làm `mad >= 1.8`, cơ chế thoát kẹt không được kích hoạt; ngược lại, trong cảnh tối hoặc trò chơi ô lưới có thay đổi điểm ảnh rất nhỏ, thao tác hợp lệ vẫn có thể đạt `mad < 1.8` và bị phạt nhầm `0.35`.

Những chẩn đoán này là cơ sở trực tiếp để các phiên bản tiếp theo (`v3` trở đi) tách rời vai trò điều khiển và lập chiến lược (Actor và Coach), bổ sung đầu vào đa khung hình kết hợp cắt vùng quan tâm (crop), và vượt qua giới hạn không gian hành động rời rạc 255 điểm.
