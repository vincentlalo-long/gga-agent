# Phiên bản v1: Baseline Gemma 4 31B trên Transformers

Tài liệu này mô tả thiết kế, chi tiết triển khai và kết quả thực nghiệm của phiên bản **v1 (`basic-baseline`)** trong cuộc thi Kaggle *Generalist Gaming Agent* (GGA). Phiên bản v1 đóng vai trò mốc chuẩn (baseline) thuần mô hình ngôn ngữ thị giác (VLM) chạy offline trên GPU `NvidiaRtxPro6000`, sử dụng trực tiếp trọng số `gemma-4-31b-it-qat-w4a16-ct` qua thư viện `transformers` với vòng lặp quan sát và phản hồi đơn bước. Trên môi trường chấm thi thực tế, v1 đạt thời gian khởi động **47 giây**, thông lượng smoke test **31 lượt trong 30 giây** trên `asteroid_capitalist` (độ trễ trung vị **0,82 giây**, chậm nhất **1,27 giây**, **0 lượt bị từ chối**) và điểm **Public LB `0.075`**.

## 1. Đặt vấn đề và mục tiêu

Bài toán GGA yêu cầu xây dựng một đối tượng `Agent` duy nhất chạy hoàn toàn offline (không truy cập Internet) để chơi tuần tự nhiều trò chơi trình duyệt thuộc nhiều thể loại khác nhau mà không có mã nguồn chuyên biệt cho từng trò chơi. Mỗi lượt tương tác tuân theo hợp đồng `gga.protocol` (API v1.3): trò chơi vận hành liên tục theo thời gian thực ở tốc độ $20\text{ FPS}$ với điểm quyết định (decision grid point) lặp lại sau mỗi $4$ khung hình ($200\text{ ms}$), không tạm dừng trong lúc mô hình suy luận. Toàn bộ quá trình khởi động máy chủ `GGAInferenceServer` phải hoàn tất trong vòng $15$ phút, mỗi lời gọi `Agent.step(obs, tools)` có giới hạn tối đa $90$ giây, và mỗi trò chơi trên hệ thống chấm thi kéo dài $10$ phút.

Chất lượng của agent được đánh giá qua điểm chuẩn hóa trung bình trên $N$ trò chơi ($N = 16$ trên Public LB gồm $4$ trò chơi mẫu và $12$ trò chơi ẩn; $N = 16$ trên Private LB gồm $16$ trò chơi ẩn hoàn toàn khác):

$$\bar{S} = \frac{1}{N} \sum_{i=1}^{N} \min\!\left(1,\; \max\!\left(0,\; \frac{v_i - v_i^{\text{floor}}}{v_i^{\text{human}} - v_i^{\text{floor}}}\right)\right)$$

trong đó $v_i$ là điểm thô đạt được ở trò chơi thứ $i$, $v_i^{\text{floor}}$ là ngưỡng sàn và $v_i^{\text{human}}$ là mốc tham chiếu của người chơi.

Mục tiêu kỹ thuật của phiên bản v1 gồm ba điểm cụ thể:
1. Xác lập một pipeline chạy đầu cuối (end-to-end) ổn định trên phần cứng `NvidiaRtxPro6000` (tải trọng số offline, khởi tạo `Xvfb` và Chromium không lỗi, kết nối `GGAInferenceServer` nhanh dưới ngưỡng $15$ phút).
2. Loại bỏ độ trễ chờ nhân tạo (`REPLY_SECONDS = 0.0`) so với mã khởi đầu, bổ sung bộ nhớ hành động ngắn hạn và chuyển tiếp phản hồi từ chối (`obs.last_action`) để giảm lỗi lặp thao tác không hợp lệ.
3. Đo đạc đường cơ sở định lượng về thời gian khởi động, độ trễ suy luận trên `transformers` và điểm Public LB, từ đó xác định nút thắt kiến trúc cho các phiên bản v2 và v3.

## 2. Mô hình hóa và kiến trúc

### 2.1. Vòng lặp quan sát và hành động thời gian thực (Real-time Lockstep)

Xét hệ thống chạy ở tần số khung hình $f_{\text{fps}} = 20\text{ FPS}$ ($\Delta t_{\text{frame}} = 50\text{ ms}$) và chu kỳ lưới quyết định $G = 4$ khung hình ($\Delta t_{\text{grid}} = G / f_{\text{fps}} = 200\text{ ms}$). Tại lượt $t$, agent nhận quan sát tại khung hình $f_t$:

$$o_t = \left(I_t,\; t_{\text{el}, t},\; m_t,\; r_{t-1}\right)$$

trong đó $I_t \in \{0, \dots, 255\}^{H \times W \times 3}$ là ảnh chụp khung hình hiện tại (`obs.image`), $t_{\text{el}, t}$ là thời gian đã trôi qua trong tập (`obs.elapsed_s`), $m_t$ chứa siêu dữ liệu trò chơi (`description`, `controls`, kích thước viewport $W \times H$), và $r_{t-1}$ là trạng thái thực thi của lượt trước (`obs.last_action`). Các trường bổ sung trong `Observation` như chuỗi lịch sử ảnh `obs.history`, danh sách khung hình trung gian `obs.frames`, trạng thái phím đang giữ `obs.held`, chương trình đang chạy `obs.program` và danh sách `tools` không được v1 sử dụng.

Khi `Agent.step` tiêu tốn độ trễ suy luận thực tế $\tau_t$ (`agent.thought_s`), theo quy tắc khóa nhịp trong `gga/protocol.py`, phản hồi được tính là đến tại khung hình:

$$f_t^{\text{recv}} = \max\!\left(f_t^{\text{run}},\; f_t + \lfloor \tau_t \cdot f_{\text{fps}} \rfloor\right)$$

và chỉ bắt đầu có hiệu lực tại điểm lưới đầu tiên ngay sau $f_t^{\text{recv}}$, đồng thời tạo ra quan sát kế tiếp tại khung hình:

$$f_{t+1} = f_t + G \cdot \left\lceil \frac{f_t^{\text{recv}} - f_t + 1}{G} \right\rceil$$

Từ phương trình trên, một phản hồi chỉ kịp khớp điểm lưới kế tiếp ($f_{t+1} = f_t + 4$, tức độ trễ $200\text{ ms}$) khi đến trong phạm vi tối đa $G - 1 = 3$ khung hình ($150\text{ ms}$). Với tốc độ chạy đúng thời gian thực, khoảng cách thời gian giữa hai lần agent nhìn thấy màn hình là $\Delta t_t = (f_{t+1} - f_t) / f_{\text{fps}}$.

### 2.2. Cửa sổ lịch sử hữu hạn, chính sách sinh chuỗi và chiếu tọa độ

Để giữ ngữ cảnh ngắn gọn mà không làm phình kích thước prompt theo thời gian, v1 duy trì một hàng đợi FIFO hữu hạn kích thước $K = 3$ (`deque(maxlen=3)`):

$$\mathcal{H}_t = \left(s_{t-k}, \dots, s_{t-1}\right), \qquad k = \min(t, 3)$$

chứa chuỗi JSON thô của tối đa $3$ hành động liền trước. Khi phát hiện chuyển sang trò chơi mới theo điều kiện $t_{\text{el}, t} < t_{\text{el}, t-1}$, trạng thái nội bộ được đặt lại ($\mathcal{H}_t \leftarrow \emptyset$, $s_{t-1} \leftarrow \texttt{"none"}$).

Ảnh đầu vào $I_t$ được chuyển sang không gian màu RGB và thu nhỏ giữ nguyên tỷ lệ khung hình bằng `Image.thumbnail((768, 768))` để thu được $\tilde{I}_t$ thỏa mãn $\max(\tilde{W}, \tilde{H}) \le 768$. Nếu $r_{t-1}$ báo bị từ chối (`ok is False` và tồn tại chuỗi `error`), thông điệp lỗi $e_{t-1}$ được nối vào cuối prompt.

Agent cố định chuỗi tiền tố $p_0 = \texttt{\{"tool":"}$ ngay sau thẻ mở đầu lượt trả lời của chat template và sinh tối đa $L_{\max} = 64$ token theo giải mã tham lam (`do_sample=False`) kết hợp giải mã suy đoán tra cứu prompt (`prompt_lookup_num_tokens=20`):

$$y_{t,j} = \arg\max_{v \in \mathcal{V}} P_\theta\!\left(v \mid R,\; \tilde{I}_t,\; m_t,\; \mathcal{H}_t,\; e_{t-1},\; p_0,\; y_{t,<j}\right), \qquad j = 1, \dots, L \le 64$$

Chuỗi hợp nhất $s_t = p_0 \oplus y_t$ được tách đối tượng JSON đầu tiên bằng `json.JSONDecoder().raw_decode`. Mọi tọa độ $(u, v)$ trên lưới chuẩn hóa $[0, 999]^2$ (áp dụng cho cả `params` trực tiếp lẫn từng phần tử trong `params["steps"]`) được ánh xạ sang tọa độ pixel nguyên $(x, y) \in \{0, \dots, W - 1\} \times \{0, \dots, H - 1\}$ qua hàm `to_pixels`:

$$x = \left\lfloor \frac{\min(\max(\lfloor u \rfloor, 0), 999) \cdot (W - 1)}{999} \right\rfloor, \qquad y = \left\lfloor \frac{\min(\max(\lfloor v \rfloor, 0), 999) \cdot (H - 1)}{999} \right\rfloor$$

Nếu quá trình giải mã JSON hoặc truy xuất khóa `tool` phát sinh ngoại lệ (`ValueError`, `TypeError`, `KeyError`, `AttributeError`), agent trả về hành động dự phòng an toàn $a_t = \texttt{Action('skip')}$.

### 2.3. Sơ đồ luồng suy luận

```mermaid
flowchart LR
    Env["Game Harness (20 FPS, 200 ms grid)"] -->|"obs (image, info, last_action)"| Pre["Episode Reset & Preprocess (RGB, thumbnail 768x768)"]
    Pre --> Prompt["Prompt Builder (RULES, brief, history k=3, refusal)"]
    Prompt -->|"chat template + START prefix"| VLM["Gemma 4 31B BF16 (greedy, lookup=20, max_new_tokens=64)"]
    VLM -->|"decoded token suffix"| Parse["raw_decode & to_pixels (0..999 to WxH)"]
    Parse -->|"Action(tool, params) / fallback skip"| Env
```

## 3. Chi tiết triển khai

### 3.1. Môi trường thực thi và tối ưu hóa nạp mô hình

Notebook [gga-basic-baseline.ipynb](gga-basic-baseline.ipynb) được cấu hình qua [kernel-metadata.json](kernel-metadata.json) để chạy trên máy `NvidiaRtxPro6000` (tắt Internet, bật GPU) với nguồn mô hình `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`. Giai đoạn khởi động (Cell 1) áp dụng bốn kỹ thuật rút ngắn thời gian chuẩn bị xuống còn **47 giây**:

1. **Cài đặt Chromium song song**: Sao chép thư mục `{kit}/browsers` ra `/tmp`, cấp quyền thực thi (`chmod -R +x`) và cài các gói `.deb` bằng `subprocess.Popen` chạy nền trong lúc tiến trình chính đọc trọng số mô hình. Môi trường hiển thị ảo được mở sẵn qua `Xvfb :99 -screen 0 1920x1080x24`, đồng thời cài offline `playwright` và `compressed-tensors` từ `{kit}/wheels`.
2. **Làm nóng bộ nhớ đệm trang (page cache) đa luồng**: Hệ thống lưu trữ `/kaggle/input` bị giới hạn băng thông trên từng luồng đơn. Notebook đọc trước toàn bộ tệp `model.safetensors` theo khối `PIECE = 64 MiB` bằng `os.pread` trên `ThreadPoolExecutor(16)`, đồng thời import `torch`, `transformers` và nạp `AutoProcessor` song song.
3. **Giải nén QAT 4-bit sang `bfloat16` trực tiếp lên GPU**: Thiết lập `config.quantization_config['dequantize'] = True` và nạp qua `AutoModelForImageTextToText.from_pretrained(..., dtype=torch.bfloat16, device_map='cuda')`, tận dụng dung lượng VRAM lớn của RTX Pro 6000 để chạy thẳng trên định dạng `bfloat16`.
4. **Gỡ bỏ wrapper của `compressed-tensors`**: Gọi `remove_dispatch(model)` ngay sau khi nạp để loại bỏ lớp bọc dispatch trên từng tầng mô hình vốn gây chi phí phụ ở mỗi bước sinh token.

### 3.2. Bảng tham số cấu hình từ mã nguồn

| Thành phần | Tham số / Ký hiệu | Giá trị thực tế trong mã nguồn | Ghi chú chức năng |
|---|---|---|---|
| Phần cứng & Runtime | `machine_shape`, `enable_internet` | `NvidiaRtxPro6000`, `false` | Chạy offline trên Kaggle |
| Trọng số mô hình | `model_sources` | `gemma-4-31b-it-qat-w4a16-ct/2` | Giải nén QAT 4-bit sang `torch.bfloat16` |
| Đọc trọng số song song | `PIECE`, số luồng `ThreadPoolExecutor` | `64 MiB` (`64 * 2**20`), `16` luồng | Làm nóng page cache qua `os.pread` |
| Màn hình ảo | `Xvfb` | `:99`, `1920x1080x24` | Cấp `DISPLAY=:99` cho Playwright/Chromium |
| Tiền xử lý ảnh | `frame.thumbnail` | `(768, 768)`, hệ màu `RGB` | Giữ nguyên tỷ lệ, chỉ dùng 1 khung hình `obs.image` |
| Lịch sử hành động | `HISTORY_LEN` | `3` (`deque(maxlen=3)`) | Lưu chuỗi JSON của 3 lượt gần nhất |
| Độ trễ nghỉ nhân tạo | `REPLY_SECONDS` | `0.0` giây | Trả lời ngay khi giải mã xong |
| Tiền tố ép định dạng | `START` | `'{"tool":"'` | Nối thẳng sau chat template để bỏ phần mở đầu |
| Giải mã sinh token | `max_new_tokens`, `do_sample` | `64`, `False` | Giải mã tham lam, giới hạn ngắn |
| Suy đoán tăng tốc | `prompt_lookup_num_tokens` | `20` | Đối khớp n-gram từ chính prompt và ví dụ `RULES` |
| Lưới tọa độ | `to_pixels` | `[0, 999]` sang `[0, W-1] x [0, H-1]` | Chuyển đổi số nguyên bằng phép chia lấy phần nguyên |
| Smoke test cục bộ | `GAME`, `PLAY_SECONDS`, `AGENT_VIEW` | `'asteroid_capitalist'`, `30`, `False` | Tự động bỏ qua khi có biến `KAGGLE_IS_COMPETITION_RERUN` |

### 3.3. Cấu trúc Prompt và cơ chế phân tích hành động

Prompt hệ thống (`RULES`) mô tả vai trò chơi game thời gian thực và giới thiệu 4 khuôn mẫu công cụ dưới dạng JSON:
- `click`: nhấn chuột trái tại `(x, y)`.
- `move`: di chuyển con trỏ đến `(x, y)` không nhấn.
- `press_key`: nhấn phím đơn (ví dụ `"Space"`).
- `sequence`: một danh sách bước (`steps`) gồm `keys`, `buttons`, `(x, y)` và `duration_ms` (trong ví dụ minh họa của `RULES`, `steps` chỉ có đúng $1$ phần tử với `duration_ms: 0` để giữ trạng thái cho tới lượt tiếp theo).

Prompt người dùng (`brief`) ghép trực tiếp ảnh $\tilde{I}_t$ với đoạn văn bản: mô tả trò chơi (`obs.info['description']`), hướng dẫn điều khiển (`obs.info['controls']`), chuỗi lịch sử 3 hành động ngăn cách bởi `'; '` (`Recent actions: ...`), dòng cảnh báo từ chối nếu có (`Last action was refused: <error>. Pick a valid action.`), và kết thúc bằng `Your action:`.

Nhờ kỹ thuật nối cứng `START = '{"tool":"'` trước khi gọi `model.generate`, mô hình buộc phải điền ngay tên công cụ và phần tham số JSON thay vì sinh văn bản giải thích tự do. Đồng thời, `prompt_lookup_num_tokens=20` tận dụng chính các mẫu khóa JSON lặp lại trong `RULES` và `Recent actions` để kiểm chứng nhiều token trong một lượt forward pass mà không làm thay đổi phân phối đầu ra tham lam. Ở đầu ra, `json.JSONDecoder().raw_decode` chỉ đọc đối tượng JSON hợp lệ đầu tiên và bỏ qua mọi ký tự dư thừa theo sau; nếu đối tượng thiếu khóa `'tool'` hoặc cấu trúc hỏng, khối `except` đảm bảo không làm sập máy chủ đánh giá bằng cách trả về `Action('skip')`.

Cuối notebook (Cell 7), tệp `/kaggle/working/agent.py` được tạo với nội dung `from __main__ import Agent` và bàn giao cho `GGAInferenceServer().run()`.

## 4. Kết quả thực nghiệm và phân tích giới hạn

### 4.1. Các chỉ số thực nghiệm đã quan sát

Toàn bộ kết quả dưới đây là số liệu quan sát trực tiếp (Observed) từ lần chạy commit trên GPU `NvidiaRtxPro6000` và lần nộp chấm điểm trên hệ thống Kaggle:

| Hạng mục đo đạc | Kết quả quan sát | Điều kiện đo |
|---|---|---|
| Thời gian khởi động (Startup) | **47 giây** | Cài đặt offline, đọc 16 luồng, nạp & giải nén Gemma 4 31B BF16, khởi tạo Chromium |
| Số lượt quyết định (Smoke test) | **31 lượt** | `asteroid_capitalist`, thời lượng $30$ giây |
| Độ trễ suy luận trung vị (`median`) | **0,82 giây / lượt** | `agent.thought_s` trên 31 lượt |
| Độ trễ suy luận lớn nhất (`max`) | **1,27 giây / lượt** | Đỉnh trễ trong smoke test 30 giây |
| Số hành động bị trò chơi từ chối (`refused`) | **0 lượt** | Tỷ lệ hợp lệ schema $31/31$ ($100\%$) |
| Điểm **Public LB** | **`0.075`** | Trung bình chuẩn hóa trên 16 trò chơi (4 mẫu + 12 ẩn) |

Đối chiếu mô hình toán học ở Mục 2.1 với số liệu thực nghiệm: với độ trễ trung vị $\tau_{\text{med}} = 0,82\text{ s}$, số khung hình trò chơi trôi qua trong lúc suy luận là $\lfloor 0,82 \times 20 \rfloor = 16$ khung hình, nên phản hồi rơi vào điểm lưới kế tiếp sau $\Delta f = 4 \cdot \lceil (16 + 1)/4 \rceil = 20$ khung hình ($1,00\text{ s}$). Giá trị lý thuyết này khớp sát với chu kỳ thực tế quan sát được trong smoke test là $30\text{ s} / 31\text{ lượt} \approx 0,97\text{ s/lượt}$, tương đương tần suất điều khiển hiệu dụng chỉ khoảng **1,0 Hz** so với nhịp lưới tối đa **5,0 Hz** của môi trường.

### 4.2. Phân tích nguyên nhân điểm Public LB dừng ở `0.075`

Dù thời gian khởi động rất tốt ($47\text{ s}$, thấp xa ngưỡng $15$ phút) và tỷ lệ tuân thủ cú pháp JSON đạt $100\%$ trên smoke test, điểm Public LB `0.075` bị chặn trên bởi năm giới hạn cấu trúc của v1:

1. **Nút thắt độ trễ và phản ứng đơn hành động**: Với độ trễ trung vị $0,82\text{ s}$ (đỉnh $1,27\text{ s}$), trò chơi đã trôi qua $16$ đến $26$ khung hình trước khi hành động có hiệu lực. Việc v1 chủ yếu phát ra từng thao tác rời (`click`, `press_key` mặc định giữ $100\text{ ms}$) hoặc `sequence` một bước đơn lẻ khiến nhân vật phần lớn thời gian đứng yên hoặc hành động trễ nhịp trong các trò chơi hành động thời gian thực.
2. **Mù chuyển động và độ phân giải chi tiết thấp**: Mỗi lượt v1 chỉ truyền duy nhất $1$ ảnh tĩnh `obs.image` thu nhỏ vào khung $768 \times 768$ (bao gồm cả viền đen hoặc giao diện thừa của trình duyệt nếu có) và bỏ qua hoàn toàn `obs.frames` lẫn `obs.history`. Từ một khung hình đơn lẻ, VLM không thể ước lượng vận tốc, quỹ đạo đạn, hướng di chuyển của kẻ địch hay xác nhận liệu hành động trước có thực sự làm thay đổi màn hình hay không.
3. **Thiếu phát hiện kẹt (stuck detection) dưới giải mã tham lam**: Khi dùng `do_sample=False` cùng cửa sổ lịch sử $3$ chuỗi JSON ngắn mà không có tín hiệu thay đổi hình ảnh (pixel diff) hoặc cơ chế phạt hành động lặp, agent dễ rơi vào chu kỳ lặp vô hạn trên menu, góc tường hoặc nút bấm không có tác dụng.
4. **Không có bộ nhớ chiến thuật dài hạn và suy luận kế hoạch**: Tiền tố ép `START = '{"tool":"'` rút ngắn độ trễ sinh token nhưng đồng thời triệt tiêu mọi không gian lập luận (chain-of-thought) và ghi nhớ quy luật trò chơi qua thời gian. Với các trò chơi giải đố, quản lý tài nguyên hoặc cần chuỗi điều kiện nhiều bước trong $10$ phút, cửa sổ $3$ hành động vừa qua không đủ để duy trì mục tiêu.
5. **Bỏ trống không gian công cụ và trạng thái giao thức**: Prompt `RULES` chỉ minh họa $4/11$ công cụ của `gga.protocol` (bỏ qua `drag`, `scroll`, `hold_keys`, `key_down`, `key_up`, `wait`), đồng thời agent không đọc `obs.held` hay `obs.program_left_s`, dẫn đến việc tự ý ghi đè chương trình đang chạy hoặc thiếu thao tác kéo thả và cuộn trang cần thiết ở nhiều trò chơi ẩn.

### 4.3. Định hướng cải tiến sang v2 và v3

Các giới hạn đo được từ v1 dẫn trực tiếp đến hai hướng thử nghiệm kế tiếp trong chuỗi thực nghiệm:
- **Hướng v2 (`notebooks/drex-v2/`, Public LB `0.083`)**: Thử nghiệm mô hình quyết định đầu ra rời rạc $255$ hành động (Drex Max) kết hợp luật ưu tiên phím điều khiển (control prior) trích từ `obs.info['controls']` và cơ chế phát hiện kẹt dựa trên sai khác ảnh để thoát vòng lặp tĩnh.
- **Hướng v3 (`notebooks/v3-gemma4-actor-coach/`, Public LB `0.113`)**: Giữ nguyên đúng mô hình nền Gemma 4 31B như v1 nhưng thay đổi hoàn toàn kiến trúc agent: tự động cắt vùng chơi (auto-crop) để tăng mật độ chi tiết trên khung ảnh đầu vào, ghép đa khung hình (multi-frame) để nhận biết chuyển động, khai thác chuỗi hành động nhiều bước (`sequence`), và tách thêm vai trò chiến lược (Coach) duy trì bộ nhớ mục tiêu. Việc giữ nguyên trọng số mô hình nhưng nâng điểm Public LB từ `0.075` lên `0.113` ($+50,7\%$) xác nhận rằng giới hạn chính của v1 nằm ở kiến trúc nhận thức và điều khiển hơn là năng lực thô của mô hình nền.
