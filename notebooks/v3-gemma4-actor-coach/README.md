# Phiên bản v3: Gemma 4 31B Actor và Scheduled Mini-Coach

## 1. Đặt vấn đề và động lực thiết kế

Trong bài toán Generalist Gaming Agent (GGA), tác nhân phải điều khiển các trò chơi trình duyệt chưa từng gặp ở tốc độ 20 FPS trong môi trường không tạm dừng khi mô hình đang suy luận. Hai phiên bản tiền nhiệm chỉ ra rõ các điểm nghẽn cơ bản khi dùng mô hình thị giác ngôn ngữ (VLM) trực tiếp:

1. **Giới hạn của v1 (`0.075` Public LB, khởi động 47s)**: Sử dụng `gemma-4-31b-it-qat-w4a16-ct` ở dạng nền tảng với một khung hình thô mỗi lượt. Tác nhân thiếu thông tin vận tốc theo thời gian, thường nhắm lệch do viền đen letterbox/pillarbox chiếm diện tích ảnh, và dễ bị đứng yên giữa các lượt trả lời do không dùng chương trình chuỗi hành động (`sequence`).
2. **Giới hạn của v2 (`0.083` Public LB, khởi động 3m39s)**: Bổ sung tiên nghiệm điều khiển và cơ chế thoát kẹt, cải thiện điểm nhẹ so với v1 nhưng vẫn thiếu khung hình quá khứ để ước lượng chuyển động, đồng thời thời gian khởi động tăng cao.

Phiên bản **v3** ([gga-v3-gemma4-actor-coach.ipynb](gga-v3-gemma4-actor-coach.ipynb), cấu hình tại [kernel-metadata.json](kernel-metadata.json)) giữ nguyên trọng số `gemma-4-31b-it-qat-w4a16-ct` và quy trình nạp song song nhanh của v1, nhưng tái thiết kế toàn bộ vòng lặp nhận thức và ra quyết định xoay quanh năm mục tiêu kỹ thuật:

- Loại bỏ viền nền tĩnh bằng bộ cắt khung tự động (Auto-Crop) kết hợp lưới vạch tọa độ chuẩn hóa `[0, 999]` nhằm nâng cao độ chính xác khi nhấp chuột và ngắm bắn.
- Phân loại tự động trò chơi thời gian thực so với trò chơi theo lượt/tĩnh dựa trên sai phân khung hình, từ đó gửi cặp khung hình `[PREV, NOW]` cho trò chơi thời gian thực hoặc một khung độ phân giải cao hơn (`704px`) cho màn hình tĩnh.
- Ép đầu ra JSON đơn dòng (forced JSON prefix) kết hợp Prompt Lookup Decoding và kiểm duyệt đầy đủ 11 công cụ, ưu tiên biên dịch chuỗi hành động `sequence` để duy trì tín hiệu điều khiển trong khoảng trễ giữa hai lượt suy luận.
- Bổ sung bộ lập kế hoạch chiến lược định kỳ (**Scheduled Mini-Coach**) chạy tuần tự trên cùng một GPU để tránh xung đột luồng CUDA, duy trì thẻ chiến lược 4 dòng cô đọng.
- Xây dựng bộ nhớ hành động kết quả (Action-Effect Memory) và cơ chế thoát kẹt phân tầng (cảnh báo, tăng nhiệt độ lấy mẫu, và thăm dò menu tiền định).

## 2. Mô hình hóa toán học và kiến trúc

### 2.1. Tổng quan luồng xử lý mỗi lượt

Mỗi lần gọi `Agent.step(obs, tools)` thực thi tuần tự từ tiền xử lý thị giác, kiểm tra điều kiện bảo vệ/thoát kẹt, cập nhật chiến lược định kỳ, đến suy luận hành động và kiểm duyệt tham số.

```mermaid
flowchart LR
    Obs["Quan sát RGB và metadata"] --> Pre["Auto-Crop bbox và MAD 64x64"]
    Pre --> Gate{"Bảo vệ drag hoặc kẹt nặng?"}
    Gate -->|"Có"| Bypass["Trả về skip hoặc Probe chu kỳ"]
    Gate -->|"Không"| CoachGate{"Mini-Coach kích hoạt?"}
    CoachGate -->|"Có (đồng bộ)"| Coach["Mini-Coach 512px (tối đa 88 token)"]
    Coach --> Mode["Đóng gói khung ảnh và Strategy Card"]
    CoachGate -->|"Không"| Mode
    Mode --> Actor["Actor Gemma 4 31B (JSON, tối đa 84 token)"]
    Actor --> Val["Biên dịch 11 tool và ánh xạ tọa độ"]
    Val --> Exec["Thực thi hành động (20 FPS)"]
    Bypass --> Exec
```

### 2.2. Phát hiện vùng chơi tự động và ánh xạ tọa độ afin

Cho khung hình RGB đầy đủ $I \in \{0, \dots, 255\}^{H \times W \times 3}$ (kiểu `int16`). Nếu $W < 64$ hoặc $H < 64$, hộp bao được giữ nguyên $B = (0, 0, W, H)$. Ngược lại, hàm `detect_game_bbox` ước lượng màu nền $\mathbf{b} \in \mathbb{R}^3$ bằng trung vị theo từng kênh trên tập bốn điểm ảnh góc:

$$\mathcal{C} = \{I(0, 0),\, I(0, W - 1),\, I(H - 1, 0),\, I(H - 1, W - 1)\}, \qquad \mathbf{b} = \operatorname{median}(\mathcal{C})$$

Độ lệch màu tại điểm ảnh $(y, x)$ được tính theo chuẩn $L_\infty$ qua ba kênh màu:

$$D(y, x) = \max_{c \in \{R, G, B\}} \left| I_c(y, x) - b_c \right|$$

Một hàng $y$ hoặc cột $x$ được coi là tích cực khi tỷ lệ điểm ảnh có độ lệch vượt ngưỡng $\tau_{\text{bg}} = 14$ lớn hơn $\rho_{\text{act}} = 0.02$:

$$r(y) = \mathbb{I}\!\left(\frac{1}{W} \sum_{x=0}^{W-1} \mathbb{I}(D(y, x) > 14) > 0.02\right), \qquad c(x) = \mathbb{I}\!\left(\frac{1}{H} \sum_{y=0}^{H-1} \mathbb{I}(D(y, x) > 14) > 0.02\right)$$

Đặt $\mathcal{X} = \{x : c(x) = 1\}$ và $\mathcal{Y} = \{y : r(y) = 1\}$. Khi cả hai tập khác rỗng, hộp bao bán mở ứng viên là $B_{\text{cand}} = (x_0, y_0, x_1, y_1)$ với:

$$x_0 = \min \mathcal{X}, \quad x_1 = \max \mathcal{X} + 1, \quad y_0 = \min \mathcal{Y}, \quad y_1 = \max \mathcal{Y} + 1$$

Để loại bỏ trường hợp cắt nhầm vùng quá nhỏ hoặc viền không đáng kể, $B_{\text{cand}}$ chỉ được chấp nhận khi thỏa đồng thời điều kiện diện tích tối thiểu và biên cắt đủ rõ:

$$B = \begin{cases} (0, 0, W, H), & \text{nếu } (x_1 - x_0) < \lfloor 0.35 W \rfloor \lor (y_1 - y_0) < \lfloor 0.35 H \rfloor \\ (0, 0, W, H), & \text{nếu } (x_1 - x_0) > \lfloor 0.98 W \rfloor \land (y_1 - y_0) > \lfloor 0.98 H \rfloor \\ (x_0, y_0, x_1, y_1), & \text{ngược lại} \end{cases}$$

Hộp bao $B$ được tính lại ở ba lượt đầu tiên ($t \le 3$), định kỳ mỗi 25 lượt ($t \bmod 25 = 0$), và ngay lập tức khi phát hiện chuyển cảnh lớn ($\text{MAD}_t > 28.0$). Trên ảnh đã cắt và thu nhỏ, hàm `add_grid_overlay` vẽ các vạch thước màu vàng `RGB(255, 255, 0)` dài 9 điểm ảnh dọc bốn cạnh tại các tỷ lệ $f \in \{0.2, 0.4, 0.6, 0.8\}$ kèm nhãn `200`, `400`, `600`, `800`.

Khi Actor sinh tọa độ chuẩn hóa $(n_x, n_y)$ trên lưới $[0, 999]^2$, hàm `_norm_to_px` thực hiện kẹp nguyên (giá trị mặc định $500$ nếu lỗi phân tích) và áp dụng phép ánh xạ afin về miền điểm ảnh gốc $[x_0, x_1 - 1] \times [y_0, y_1 - 1] \subseteq [0, W - 1] \times [0, H - 1]$:

$$\hat{n}_x = \operatorname{clip}(\operatorname{round}(n_x), 0, 999), \qquad \hat{n}_y = \operatorname{clip}(\operatorname{round}(n_y), 0, 999)$$

$$c_w = \max(1,\, x_1 - x_0 - 1), \qquad c_h = \max(1,\, y_1 - y_0 - 1)$$

$$p_x = \operatorname{clip}\!\left(x_0 + \operatorname{round}\!\left(\frac{\hat{n}_x \cdot c_w}{999}\right),\, 0,\, W - 1\right), \qquad p_y = \operatorname{clip}\!\left(y_0 + \operatorname{round}\!\left(\frac{\hat{n}_y \cdot c_h}{999}\right),\, 0,\, H - 1\right)$$

### 2.3. Tiêu chuẩn sai phân khung hình, phân loại chế độ và phát hiện kẹt

Ảnh sau cắt $I_t^{\text{crop}}$ được thu nhỏ song tuyến về chữ ký mức xám $S_t \in [0, 255]^{64 \times 64}$ (`float32`). Tại lượt $t = 1$, sai phân mặc định $\text{MAD}_1 = 99.0$. Với $t \ge 2$, sai phân tuyệt đối trung bình giữa hai lượt liên tiếp là:

$$\text{MAD}_t = \frac{1}{64^2} \sum_{i=1}^{64} \sum_{j=1}^{64} \left| S_t(i, j) - S_{t-1}(i, j) \right|$$

Từ $\text{MAD}_t$, tác nhân cập nhật bộ đếm trạng thái kẹt $k_{\text{stuck}, t}$, cờ chuyển cảnh lớn $\text{shift}_t$, và chuỗi nhị phân chuyển động $m_t$ trong cửa sổ trượt $\mathcal{M}_t$ có độ dài tối đa $L_m = 10$:

$$m_t = \mathbb{I}(\text{MAD}_t \ge 1.6), \qquad k_{\text{stuck}, t} = \begin{cases} k_{\text{stuck}, t-1} + 1, & \text{nếu } \text{MAD}_t < 1.6 \\ 0, & \text{nếu } \text{MAD}_t \ge 1.6 \end{cases}$$

$$\text{shift}_t = \mathbb{I}(\text{MAD}_t > 28.0)$$

Chế độ thời gian thực được suy luận từ tỷ lệ khung hình biến đổi trong cửa sổ $\mathcal{M}_t$:

$$\text{is\_realtime}_t = \mathbb{I}\!\left(|\mathcal{M}_t| \ge 4 \;\land\; \frac{1}{|\mathcal{M}_t|} \sum_{m \in \mathcal{M}_t} m \ge 0.35\right)$$

Quy tắc đóng gói thị giác cho Actor phụ thuộc trực tiếp vào $\text{is\_realtime}_t$ và cờ an toàn đa ảnh `multi_image_ok`:

$$\mathcal{V}_t = \begin{cases} \left[\,\text{prep}(I_{t-1}^{\text{crop}},\, 384,\, \text{False}),\; \text{prep}(I_t^{\text{crop}},\, 576,\, \text{True})\,\right], & \text{nếu } \text{multi\_image\_ok} \land I_{t-1}^{\text{crop}} \neq \emptyset \land \text{is\_realtime}_t = 1 \\ \left[\,\text{prep}(I_t^{\text{crop}},\, 576,\, \text{True})\,\right], & \text{nếu } \text{is\_realtime}_t = 1 \text{ và điều kiện đa ảnh không thỏa} \\ \left[\,\text{prep}(I_t^{\text{crop}},\, 704,\, \text{True})\,\right], & \text{nếu } \text{is\_realtime}_t = 0 \end{cases}$$

Nếu lời gọi sinh văn bản với 2 ảnh phát sinh ngoại lệ, tác nhân tắt vĩnh viễn `multi_image_ok = False` và chạy lại ngay trên khung hình hiện tại `[images[-1]]`.

### 2.4. Bảo vệ thao tác kéo, cam kết chương trình chuỗi và phân tầng thoát kẹt

Trước khi gọi mô hình, hai nhánh rẽ tốc độ cao được kiểm tra theo thứ tự ưu tiên:

1. **Bảo vệ chương trình `drag` đang chạy**: Nếu công cụ lượt trước là `drag`, thời gian chương trình còn lại thỏa $\text{program\_left\_s} > 0.15\text{ s}$, và $k_{\text{stuck}, t} = 0$, tác nhân trả về `Action('skip')` ngay lập tức để không hủy thao tác kéo giữa chừng.
2. **Thăm dò thoát kẹt nghiêm trọng**: Khi $k_{\text{stuck}, t} \ge 8$ và $k_{\text{stuck}, t} \equiv 2 \pmod{3}$ (tức $k_{\text{stuck}, t} \in \{8, 11, 14, \dots\}$), tác nhân bỏ qua cả Mini-Coach lẫn Actor để phát luân phiên chu kỳ 4 lệnh thăm dò theo chỉ số `probe_idx % 4`: nhấp tâm vùng cắt $(c_x, c_y)$, nhấn `Enter` (`120 ms`), nhấn `Space` (`120 ms`), và nhấp vùng dưới tâm $(c_x, \lfloor y_0 + 0.65(y_1 - y_0) \rfloor)$.

Với các trạng thái kẹt nhẹ hơn, tác nhân áp dụng hai tầng can thiệp lên Actor:
- Khi $k_{\text{stuck}, t} \ge 2$: chèn dòng cảnh báo `WARNING: Screen UNCHANGED for k turns! Do NOT repeat last action.` vào prompt cùng 4 bản ghi gần nhất từ bộ nhớ hành động kết quả (phân nhãn `REFUSED`, `NO_CHANGE`, hoặc `CHANGED`).
- Khi $k_{\text{stuck}, t} \ge 3$: chuyển chiến lược giải mã từ tham lam ($T = 0.0$, `prompt_lookup_num_tokens=20`) sang lấy mẫu nhẹ ($T = 0.45$, `top_p=0.9`).

Đối với công cụ `sequence`, bộ biên dịch (`parse_and_validate_action`) cam kết một chuỗi bước $P = (s_1, \dots, s_M)$ với $1 \le M \le \min(12, \text{MAX\_STEPS})$. Mỗi bước $s_j$ là ảnh chụp trạng thái đầu vào đầy đủ gồm tập phím hợp lệ (`|keys| <= MAX_KEYS`), tập nút chuột hợp lệ thuộc `BUTTONS`, cặp tọa độ afin $(p_x, p_y)$ (chỉ ghi nhận khi cả `x` và `y` đều có mặt và khác `None`), và thời lượng $d_j$ tính bằng `duration_frames` $\in [0, 200]$ (nếu chỉ có `duration_frames`) hoặc `duration_ms` $\in [0, \text{MAX\_HOLD\_MS}]$ (mặc định `0`). Theo quy ước trong prompt, bước cuối có $d_M = 0$ nhằm giữ nguyên trạng thái phím và nút chuột xuyên suốt thời gian mô hình suy luận lượt tiếp theo.

### 2.5. Lịch kích hoạt Scheduled Mini-Coach

Để đảm bảo an toàn bộ nhớ và tránh tranh chấp luồng CUDA trên một GPU duy nhất, Mini-Coach dùng chung thể hiện `model` với Actor và chạy tuần tự ngay trước Actor khi điều kiện kích hoạt $\text{due}_t$ đúng. Đặt $\Delta t_{\text{coach}} = t - t_{\text{last\_coach}}$ (khởi tạo $t_{\text{last\_coach}} = 0$ ở đầu mỗi ván chơi):

$$\text{due}_t = (t = 2) \;\lor\; (\Delta t_{\text{coach}} \ge 18) \;\lor\; \Big(\Delta t_{\text{coach}} \ge 6 \;\land\; \big(k_{\text{stuck}, t} \ge 3 \;\lor\; \text{shift}_t = 1\big)\Big)$$

Khi kích hoạt, Mini-Coach nhận ảnh đơn `512px` kèm vạch thước, lịch sử tối đa 5 hành động gần nhất và thẻ chiến lược cũ, sau đó sinh tối đa 88 token với tiền tố ép `'MODE: '` (giải mã tham lam, `prompt_lookup_num_tokens=20`). Kết quả được chuẩn hóa tối đa 5 dòng không rỗng và cắt ở 420 ký tự để cập nhật `self.strategy_card` theo cấu trúc 4 trường `MODE`, `GOAL`, `CONTROLS`, `TACTIC`.

## 3. Chi tiết triển khai

### 3.1. Quy trình khởi động và nạp mô hình

Notebook triển khai tối ưu I/O cho môi trường Kaggle offline (GPU `NvidiaRtxPro6000`):
- Sao chép trình duyệt Chromium ra `/tmp/browsers`, cấp quyền thực thi, cài đặt gói `.deb`, `playwright`, `compressed-tensors` và khởi chạy `Xvfb :99` ở độ phân giải `1920x1080x24` song song với quá trình đọc trọng số.
- Đọc trước tệp `model.safetensors` vào bộ đệm hệ điều hành bằng `ThreadPoolExecutor(16)` qua `os.pread` với kích thước mỗi khối `PIECE = 64 MiB` đồng thời nạp các thư viện PyTorch/Transformers.
- Giải nén trọng số QAT 4-bit sang `torch.bfloat16` trực tiếp khi tải (`config.quantization_config['dequantize'] = True`) lên `cuda`, sau đó gọi `remove_dispatch(model)` để gỡ bỏ lớp bọc `compressed-tensors` trên từng tầng, tránh phụ phí ở mỗi bước sinh token.

### 3.2. Bảng tham số hệ thống trích xuất từ mã nguồn

| Nhóm cấu phần | Tham số / Hằng số | Giá trị thực tế trong mã | Vai trò kỹ thuật |
|---|---|---|---|
| Hạ tầng & Mô hình | Model checkpoint | `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2` | VLM dày 31B, giải nén sang `bfloat16` trên `cuda` |
| Hạ tầng & Mô hình | `PIECE`, luồng đọc | `64 MiB`, `16` luồng (`os.pread`) | Nạp trước trọng số vào page cache để rút ngắn thời gian khởi động |
| Đặt lại ván chơi | Điều kiện `_reset_game` | `elapsed_s < last_elapsed` hoặc `(turns > 0 and elapsed_s <= 0.5 and not obs.last_action)` | Tự động đặt lại trạng thái khi máy chủ chuyển sang trò chơi mới |
| Auto-Crop | $\tau_{\text{bg}}$, $\rho_{\text{act}}$ | `diff > 14`, tỷ lệ hàng/cột `> 0.02` | Phân tách vùng chơi khỏi nền tĩnh 4 góc |
| Auto-Crop | Cận diện tích, chu kỳ quét | Rộng/cao $\ge 0.35$, không vượt đồng thời `0.98`; quét tại $t \le 3$, $t \bmod 25 = 0$, $\text{MAD} > 28.0$ | Tránh cắt quá hẹp hoặc cắt thừa và cập nhật lại khi chuyển cảnh |
| Thước tọa độ | Vạch lưới & miền chuẩn hóa | `0.2, 0.4, 0.6, 0.8` (nhãn `200..800`), lưới `[0, 999]^2` | Neo thị giác cho thao tác nhấp, kéo và ngắm |
| Sai phân khung hình | Kích thước chữ ký, $\tau_{\text{stuck}}$, $\tau_{\text{shift}}$ | `64x64` grayscale, `MAD < 1.6`, `MAD > 28.0` | Phát hiện màn hình đứng yên và chuyển cảnh lớn |
| Phân loại chế độ | `motion_window`, ngưỡng RT | `maxlen=10`, kích hoạt RT khi độ dài $\ge 4$ và trung bình $\ge 0.35$ | Phân biệt trò chơi thời gian thực với trò chơi theo lượt/tĩnh |
| Đa khung hình | Độ phân giải ảnh đầu vào | RT: `[384px, 576px+overlay]`; tĩnh: `704px+overlay`; fallback RT 1 ảnh: `576px+overlay` | Cân bằng tín hiệu vận tốc và độ sắc nét chi tiết |
| Actor VLM | Tiền tố, giới hạn token, giải mã | `START = '{"tool":"'`, `max_new=84`, `T=0.0` + `prompt_lookup_num_tokens=20` (khi kẹt $\ge 3$: `T=0.45`, `top_p=0.9`) | Ép định dạng JSON đơn dòng và tăng tốc sinh token |
| Scheduled Mini-Coach | Ảnh, tiền tố, giới hạn token, lịch | `512px+overlay`, prefill `'MODE: '`, `max_new=88`, $t=2$ / $\Delta t \ge 18$ / ($\Delta t \ge 6$ và kẹt $\ge 3$ hoặc shift) | Cập nhật Strategy Card (tối đa 5 dòng, 420 ký tự) tuần tự không xung đột GPU |
| Bộ nhớ & Thoát kẹt | `recent_log`, bảo vệ drag, probe | `maxlen=5` (Actor dùng 4 mục cuối), `program_left_s > 0.15`, probe khi $k_{\text{stuck}} \ge 8$ và $k_{\text{stuck}} \bmod 3 = 2$ | Ghi nhận `CHANGED`/`NO_CHANGE`/`REFUSED`, bảo vệ `drag` và phá vòng lặp kẹt |
| Kiểm duyệt 11 tool | Giới hạn tham số | `sequence <= min(12, MAX_STEPS)`, `duration_frames in [0, 200]`, `scroll dx/dy in [-3000, 3000]`, `press_key` mặc định `120 ms`, `hold_keys` `350 ms`, `wait` `200 ms` | Loại bỏ lỗi cú pháp và tham số ngoài biên (rơi về `Action('skip')` khi không hợp lệ) |

## 4. Kết quả thực nghiệm và phân tích giới hạn

### 4.1. Kết quả kiểm thử smoke và bảng xếp hạng

Kiểm thử smoke được thực hiện cục bộ trong notebook trên trò chơi `asteroid_capitalist` trong 30 giây (tự động bỏ qua khi biến môi trường `KAGGLE_IS_COMPETITION_RERUN` được bật), kết hợp đánh giá trên Public LB Kaggle (GPU `NvidiaRtxPro6000`):

| Phiên bản | Kiến trúc tóm tắt | Thời gian khởi động | Chỉ số smoke (30s `asteroid_capitalist`) | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Gemma 4 31B nền tảng | 47s | Không áp dụng trong bảng v3 | `0.075` |
| v2 (`drex-v2`) | Drex Max, tiên nghiệm điều khiển, thoát kẹt | 3m39s | Không áp dụng trong bảng v3 | `0.083` |
| **v3 (`v3-gemma4-actor-coach`)** | **Gemma 4 31B, Auto-Crop, đa khung, Sequence, Mini-Coach** | **62s** | **14 lượt, trung vị 1.75s, cực đại 4.60s, `coach_calls=1`, `multi_img=True`, `refused=0`** | **`0.113`** |

Các số liệu quan sát được từ chạy smoke của v3 xác nhận hệ thống vận hành ổn định:
- Thời gian khởi động `62s` nằm rất xa giới hạn 15 phút của cuộc thi, dù tăng 15 giây so với v1 nhưng thấp hơn rõ rệt so với v2 (`3m39s`).
- Không có hành động nào bị môi trường từ chối (`refused = 0`), xác nhận bộ phân tích JSON và kiểm duyệt 11 công cụ loại bỏ hiệu quả các tham số sai định dạng.
- Cơ chế đa khung hình vận hành ổn định trên `gemma-4-31b-it-qat-w4a16-ct` (`multi_img = True`, không phát sinh ngoại lệ phải hạ xuống nhánh 1 ảnh), và Mini-Coach được kích hoạt đúng 1 lần (`coach_calls = 1`, tại lượt $t = 2$) trong cửa sổ 30 giây.

### 4.2. Nguyên nhân v3 vượt v1 và v2

Điểm Public LB tăng từ `0.075` (v1) và `0.083` (v2) lên `0.113` (tương ứng tăng `+50.7%` so với v1 và `+36.1%` so với v2) đến từ bốn cải tiến cộng hưởng:

1. **Định vị không gian chính xác hơn**: Auto-Crop cắt bỏ vùng nền letterbox/pillarbox giúp toàn bộ lưới `[0, 999]` tập trung vào đúng khu vực chơi, kết hợp vạch thước vàng `200..800` làm giảm sai số khi nhấp nút menu và nhắm mục tiêu.
2. **Nhận thức chuyển động và duy trì hành động**: Hai khung hình `[PREV, NOW]` cung cấp thông tin hướng dịch chuyển trong trò chơi thời gian thực, trong khi lệnh `sequence` với bước cuối `duration_ms = 0` giữ phím và nút chuột hoạt động liên tục trong khoảng trống gần 1.75 giây giữa hai phản hồi.
3. **Vòng phản hồi chiến lược và chống lặp**: Thẻ chiến lược 4 dòng từ Mini-Coach giữ mục tiêu dài hạn ổn định qua các lượt, còn `recent_log` gắn nhãn `NO_CHANGE`/`REFUSED` kết hợp phân tầng thoát kẹt làm giảm số lượt mắc kẹt trên màn hình tiêu đề hoặc nút bấm vô hiệu.
4. **Độ tin cậy thực thi cao**: Toàn bộ đầu ra đều đi qua kiểm duyệt khóa/nút/biên độ và cơ chế dự phòng `Action('skip')`, đạt tỷ lệ từ chối `0` trong bài kiểm thử.

### 4.3. Phân tích giới hạn và nút thắt cổ chai

Mặc dù vượt trội so với v1 và v2, điểm số `0.113` bộc lộ các giới hạn kiến trúc cốt lõi của hướng tiếp cận dùng mô hình dày 31B chạy đồng bộ bằng HuggingFace Transformers:

1. **Độ trễ suy luận quá cao cho trò chơi thời gian thực 20 FPS**: Với thời gian phản hồi trung vị `1.75s` (14 lượt trong 30 giây, tần suất ra quyết định khoảng `0.47 Hz`), trung bình có khoảng $1.75 \times 20 = 35$ khung hình trôi qua giữa hai quyết định kế tiếp. Mô hình `gemma-4-31b-it-qat-w4a16-ct` bị giải nén hoàn toàn sang `bfloat16` dày (không dùng động cơ suy luận tối ưu KV-cache hay nhân ma trận lượng tử hóa chuyên dụng), khiến cả pha prefill ảnh đa khung lẫn pha giải mã tuần tự đều chậm. Trong các trò chơi né đạn, phản xạ nhanh hoặc ngắm mục tiêu di động, độ trễ 35 khung hình khiến dự đoán từ khung hình cũ nhanh chóng lỗi thời.
2. **Mini-Coach đồng bộ gây xung trễ chặn vòng lặp điều khiển**: Vì Mini-Coach chia sẻ GPU và chạy nối tiếp ngay trước Actor trong cùng một hàm `step()`, lượt kích hoạt Coach phải thực hiện hai lần suy luận VLM 31B liên tiếp (tối đa 88 token cho Coach và 84 token cho Actor). Điều này đẩy độ trễ cực đại lên `4.60s`, tương đương khoảng $92$ khung hình (hơn 4.6 giây) trò chơi tiếp diễn mà không nhận được cập nhật phản hồi mới. Trên các trò chơi có nhịp độ cao, một lần nghẽn 4.6 giây ngay ở lượt $t = 2$ hoặc tại thời điểm chuyển cảnh lớn đủ để mất mạng hoặc kết thúc màn chơi.
3. **Đánh đổi tốc độ khi bật lấy mẫu thoát kẹt**: Khi $k_{\text{stuck}} \ge 3$, nhánh giải mã chuyển sang `do_sample=True` (`temperature=0.45`) và tắt `prompt_lookup_num_tokens=20`, làm mất tăng tốc suy đoán n-gram đúng vào thời điểm tác nhân cần phản hồi nhanh để thoát kẹt.
4. **Giới hạn của heuristic phát hiện và thăm dò mù**: Các ngưỡng cố định ($\tau_{\text{bg}} = 14$, $\tau_{\text{stuck}} = 1.6$, $\tau_{\text{shift}} = 28.0$, tỷ lệ chuyển động `0.35`) có thể nhận diện sai trên trò chơi có nền động tinh vi hoặc trò chơi giải đố chỉ thay đổi vài điểm ảnh mỗi bước. Bên cạnh đó, chuỗi 4 lệnh probe tiền định khi $k_{\text{stuck}} \ge 8$ chỉ phù hợp vượt qua màn hình menu cơ bản, không giải quyết được các bài toán đòi hỏi suy luận trạng thái nhiều bước hoặc điều khiển vi mô tần suất cao.

Những giới hạn này trực tiếp định hướng cho các phiên bản kế tiếp: chuyển sang động cơ phục vụ thông lượng cao với mô hình nhẹ hơn cho vòng lặp phản xạ nhanh, tách tác vụ lập kế hoạch ra khỏi đường găng thời gian thực, và bổ sung các mô-đun nhận thức/giải thuật chuyên biệt cho lớp trò chơi đòi hỏi độ chính xác và tốc độ vượt ngưỡng của VLM thuần túy.
