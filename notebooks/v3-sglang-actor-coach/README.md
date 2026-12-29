# Phiên bản v4: Qwen3.8-Flash-Next SGLang Fast Actor và Async Coach

Tài liệu này mô tả thiết kế, cấu hình hạ tầng suy luận, cơ chế vận hành và phân tích hậu kiểm (post-mortem) cho phiên bản **v4** (`notebooks/v3-sglang-actor-coach/gga-v3-sglang-actor-coach.ipynb`, kernel `nguyendanglong0708/gga-v3-sglang-actor-coach`, phiên bản nộp bài v3, mã tham chiếu `60173457`). Dù tốc độ suy luận trung vị nhanh gấp 3 lần so với v3 Gemma 4 31B (`0.58s` so với `1.75s`), v4 chỉ đạt **Public LB `0.036`** (giảm mạnh từ `0.113` của v3). Báo cáo phân tích rõ các bằng chứng quan sát được (`Observed`) và các nguyên nhân gốc rễ suy luận từ mã nguồn (`Inferred`), làm cơ sở trực tiếp cho kiến trúc v5.

## 1. Đặt vấn đề và động lực chuyển đổi hạ tầng

Ở phiên bản v3 (`v3-gemma4-actor-coach`, Public LB `0.113`), mô hình Gemma 4 31B chạy trực tiếp qua `transformers` có thời gian khởi động ngắn (`62s`), nhưng độ trễ mỗi bước suy luận tương đối cao (trung vị `1.75s`, cực đại `4.60s`, chỉ đạt `14` lượt trong smoke test `30s`). Trong môi trường Generalist Gaming Agent (GGA), trò chơi chạy thời gian thực ở tần số $f_{\text{game}} = 20\text{ FPS}$ ($\Delta_{\text{frame}} = 50\text{ ms}$) và không tạm dừng trong lúc tác nhân suy luận. Do đó, độ trễ `1.75s` đồng nghĩa tác nhân bỏ qua khoảng $35$ khung hình giữa hai quyết định liên tiếp, đồng thời mọi lượt gọi Mini-Coach trên v3 đều chặn trực tiếp vòng lặp điều khiển chính.

Phiên bản v4 được xây dựng nhằm giải quyết hai nút thắt đó theo hướng tác nhân thuần tổng quát (không dùng solver viết tay cho các trò chơi mẫu):

1. **Chuyển đổi mô hình và máy chủ suy luận**: Thay thế Gemma 4 31B chạy đồng bộ bằng `Qwen3.8-Flash-Next` (kiến trúc MoE 125B tổng tham số, 6B tham số kích hoạt mỗi token, lượng tử hóa W4A16 AutoRound) kết hợp bộ nháp suy đoán đa token (MTP speculative drafter `albucino`) phục vụ qua máy chủ SGLang (nhánh Pennyroyal v2.5.3) trên GPU `NVIDIA RTX PRO 6000 Blackwell Server Edition` (kiến trúc SM120, dung lượng khả dụng `94.17 GB`).
2. **Tách rời hai luồng tư duy bất đồng bộ**: Tận dụng khe xử lý đồng thời (`max_running_requests = 2`) và bộ đệm tiền tố RadixAttention để chạy song song một luồng phản xạ nhanh (System 1: Fast Actor, `enable_thinking=False`) và một luồng lập kế hoạch nền không chặn (System 2: Async Thinking Coach, `enable_thinking=True`).

Vì gói wheelhouse Pennyroyal chỉ biên dịch cho CPython 3.12 (`cp312`) trong khi môi trường Kaggle mặc định dùng Python 3.13, v4 tách máy chủ SGLang sang một môi trường ảo độc lập (`/tmp/sgl-intel/venv`, chạy `/usr/bin/python3.12`) và giải nén sẵn bộ đệm biên dịch SM120 từ `ozertuu/gga-0-397-sglang-cache-builder` (`sgl-intel-prebuilt.tar.gz`). Tiến trình notebook Python 3.13 chỉ giao tiếp với máy chủ qua giao thức HTTP cục bộ tại `http://127.0.0.1:8001/v1/chat/completions`.

## 2. Mô hình hóa và kiến trúc hai luồng bất đồng bộ

### 2.1. Tiền xử lý thị giác: Tự động cắt khung trò chơi và ánh xạ tọa độ

Ở bước $t$, ảnh chụp màn hình đầu vào là tensor RGB $I_t \in \{0, \dots, 255\}^{H \times W \times 3}$. Hàm `detect_game_bbox` ước lượng màu nền viền (letterbox hoặc pillarbox) bằng trung vị theo từng kênh màu của bốn điểm ảnh góc:

$$\mathbf{b}_t = \operatorname{median}\big(I_t(0, 0),\, I_t(0, W-1),\, I_t(H-1, 0),\, I_t(H-1, W-1)\big) \in \mathbb{R}^3.$$

Độ lệch chuẩn $L_\infty$ tại mỗi tọa độ $(y, x)$ được tính theo công thức:

$$D_t(y, x) = \max_{c \in \{R, G, B\}} \big|I_t(y, x, c) - b_{t, c}\big|.$$

Tập hàng hoạt động $\mathcal{Y}_t$ và cột hoạt động $\mathcal{X}_t$ được xác định bằng ngưỡng biên độ $\tau_d = 14$ và mật độ điểm ảnh $\rho = 0.02$:

$$\mathcal{Y}_t = \left\{y : \frac{1}{W}\sum_{x=0}^{W-1} \mathbb{I}[D_t(y, x) > 14] > 0.02\right\}, \qquad \mathcal{X}_t = \left\{x : \frac{1}{H}\sum_{y=0}^{H-1} \mathbb{I}[D_t(y, x) > 14] > 0.02\right\}.$$

Khung cắt ứng viên $B_t = (x_0, y_0, x_1, y_1) = (\min \mathcal{X}_t,\, \min \mathcal{Y}_t,\, \max \mathcal{X}_t + 1,\, \max \mathcal{Y}_t + 1)$ chỉ được chấp nhận khi thỏa điều kiện kích thước tối thiểu $x_1 - x_0 \ge 0.35 W$, $y_1 - y_0 \ge 0.35 H$ và không phủ gần toàn màn hình (không đồng thời $x_1 - x_0 > 0.98 W$ và $y_1 - y_0 > 0.98 H$); ngược lại hệ thống giữ nguyên $(0, 0, W, H)$. Khung cắt $B_t$ được cập nhật tại $t \le 3$, định kỳ khi $t \equiv 0 \pmod{25}$, hoặc khi xảy ra chuyển cảnh mạnh ($\text{MAD}_t > 28.0$).

Trước khi mã hóa JPEG, hàm `add_grid_overlay` vẽ các vạch thước màu vàng `(255, 255, 0)` tại các mốc $200, 400, 600, 800$ dọc bốn cạnh của ảnh đã cắt. Khi mô hình trả về tọa độ chuẩn hóa $(u, v) \in [0, 999]^2$, hàm `_norm_to_px` ánh xạ ngược về tọa độ điểm ảnh trên viewport gốc:

$$p_x = \operatorname{clip}\!\left(x_0 + \operatorname{round}\!\left(\frac{\operatorname{clip}(u, 0, 999) \cdot \max(1, x_1 - x_0 - 1)}{999}\right),\, 0,\, W - 1\right),$$

$$p_y = \operatorname{clip}\!\left(y_0 + \operatorname{round}\!\left(\frac{\operatorname{clip}(v, 0, 999) \cdot \max(1, y_1 - y_0 - 1)}{999}\right),\, 0,\, H - 1\right).$$

### 2.2. Phát hiện chế độ thời gian thực và xây dựng đầu vào đa khung hình

Ảnh đã cắt $C_t = \operatorname{crop}(I_t, B_t)$ được thu nhỏ song tuyến tính về ảnh xám kích thước $64 \times 64$, ký hiệu $S_t \in \mathbb{R}^{64 \times 64}$. Độ sai lệch tuyệt đối trung bình (MAD) giữa hai lượt liên tiếp là:

$$\text{MAD}_t = \frac{1}{4096} \sum_{i=1}^{64}\sum_{j=1}^{64} \big|S_t(i, j) - S_{t-1}(i, j)\big|.$$

Chỉ báo chuyển động nhị phân $m_t = \mathbb{I}[\text{MAD}_t \ge 1.6]$ được đưa vào cửa sổ trượt $\mathcal{W}_t$ có kích thước tối đa $10$, đồng thời cập nhật bộ đếm kẹt liên tiếp $s_t = (s_{t-1} + 1)(1 - m_t)$. Trạng thái thời gian thực $r_t \in \{0, 1\}$ và tập ảnh đầu vào $\mathcal{V}_t$ cho Fast Actor được xác định bởi:

$$r_t = \mathbb{I}\!\left[|\mathcal{W}_t| \ge 4 \;\land\; \frac{1}{|\mathcal{W}_t|}\sum_{m \in \mathcal{W}_t} m \ge 0.35\right],$$

$$\mathcal{V}_t = \begin{cases} \big[\operatorname{Enc}_{512, 80, \text{off}}(C_{t-1}),\; \operatorname{Enc}_{576, 85, \text{on}}(C_t)\big], & \text{nếu } r_t = 1 \text{ và } C_{t-1} \neq \varnothing, \\ \big[\operatorname{Enc}_{704, 88, \text{on}}(C_t)\big], & \text{ngược lại}, \end{cases}$$

trong đó $\operatorname{Enc}_{d, q, g}$ ký hiệu nén JPEG với cạnh tối đa $d$ pixel, chất lượng $q$ và cờ vẽ thước biên $g \in \{\text{on}, \text{off}\}$.

### 2.3. Ngân sách độ trễ, nhịp trò chơi và điều phối hai luồng

Gọi $L_{\text{actor}}(t)$ là thời gian xử lý thực tế (wall-clock) của `Agent.step` ở lượt $t$. Do môi trường không dừng trong lúc suy luận, tần số ra quyết định hiệu dụng $f_{\text{act}}$ và số khung hình trôi qua $\Delta F_t$ giữa hai lệnh liên tiếp tuân theo:

$$f_{\text{act}} \approx \frac{1}{\operatorname{median}_t L_{\text{actor}}(t)}, \qquad \Delta F_t \approx \left\lfloor f_{\text{game}} \cdot L_{\text{actor}}(t) \right\rfloor.$$

Với giá trị đo được ở v4 là $\operatorname{median}(L_{\text{actor}}) = 0.58\text{ s}$ (cực đại $1.75\text{ s}$), tần số điều khiển đạt $f_{\text{act}} \approx 1.72\text{ Hz}$ ($\Delta F \approx 11.6$ khung hình), cải thiện rõ rệt so với $0.57\text{ Hz}$ ($\Delta F \approx 35$ khung hình) ở v3.

Ở luồng nền, Async Thinking Coach chỉ được kích hoạt trên một daemon thread khi `coach_busy = False`, `server_ready = True` và thỏa điều kiện:

$$\text{Trigger}(t) \iff \big(t_{\text{coach}} = 0 \land t \ge 2\big) \;\lor\; \big(\Delta t_{\text{coach}} \ge 14.0\text{ s}\big) \;\lor\; \big(\Delta t_{\text{coach}} \ge 5.0\text{ s} \land (s_t \ge 3 \lor \text{MAD}_t > 28.0)\big),$$

với $\Delta t_{\text{coach}} = t_{\text{now}} - t_{\text{coach}}$ là thời gian kể từ lần khởi chạy Coach gần nhất. Để ngăn phản hồi trễ của trò chơi cũ tràn sang trò chơi mới, bộ đếm thế hệ đơn điệu $g$ (`game_gen`, bảo vệ bởi khóa `threading.Lock`) được tăng lên mỗi khi `elapsed_s < last_elapsed` hoặc đầu trò chơi mới; luồng Coach chỉ ghi đè `strategy_card` khi điều kiện $g_{\text{worker}} = g_{\text{current}}$ còn đúng. Tuy nhiên, kiến trúc v4 không có ngưỡng hết hạn (TTL) trong nội bộ cùng một trò chơi và không khóa hàng đợi GPU riêng biệt giữa hai luồng.

```mermaid
sequenceDiagram
    participant Env as "GGA Env (20 FPS)"
    participant Agent as "Agent.step (Lock + game_gen)"
    participant Coach as "Async Coach Thread"
    participant SGL as "SGLang Server (MAXREQ=2)"

    Env->>Agent: "obs (frame, info, held, last_action)"
    Agent->>Agent: "Auto-crop B_t, 64x64 MAD_t, mode r_t"
    alt "Trigger(t) true and coach_busy false"
        Agent->>Coach: "Spawn worker (gen=g, <=3 crops, 6 logs)"
        Coach->>SGL: "POST chat (enable_thinking=True, max_tokens=1100, T=0.4)"
    end
    Agent->>SGL: "POST chat (enable_thinking=False, max_tokens=128, V_t, card)"
    SGL->>Agent: "Single-line JSON action"
    Agent->>Agent: "parse_and_validate_action (fallback skip)"
    Agent->>Env: "Action (sequence, click, hold_keys, skip)"
    SGL->>Coach: "5-line Strategy Card (or reasoning fallback)"
    Coach->>Agent: "Commit strategy_card if gen == game_gen"
```

## 3. Chi tiết triển khai SGLang và tác nhân

### 3.1. Hạ tầng và tham số phục vụ SGLang

Toàn bộ cấu hình máy chủ được trích trực tiếp từ từ điển `CFG`, hàm `_prepare_flashnext` (Cell 3) và bản ghi `serve.log`:

| Nhóm cấu hình | Tham số / Khóa `CFG` | Giá trị triển khai | Vai trò kỹ thuật |
|---|---|---|---|
| Mô hình đích | `model_path` | `intel-qwen3.8-flash-next-w4a16-autoround` | Qwen3.8-Flash-Next 125B MoE (6B active), 38 shard safetensors, AutoRound INT4 (`bits=4`), `dtype=bfloat16`, bật `ple_offload_embedding`. |
| Bộ nháp MTP | `speculative_draft_model_path` | `albucino-qwen3-8-flash-next-drafter` (draft view) | Compressed-tensors INT4 đối xứng (`group_size=32`), 2 shard liên kết mềm qua `prepare_draft_view`, chỉnh regex `mtp.layers.0.mlp.experts`. |
| Suy đoán & FR-Spec | `SPEC`, `SPEC_STEPS`, `FRSPEC` | `NEXTN` (`EAGLE`), 3 bước, `topk=1`, 4 draft token, `hot_tokens_64k.pt` | Tăng tốc giải mã với `speculative_accept_threshold_single=1.0`, `acc=1.0`, `gdn_mtp_cache_mode=none`, xác thực SHA-256 của token map và tokenizer. |
| Bộ nhớ & KV Cache | `CTX`, `MEMFRAC`, `KVDTYPE` | `32768`, `0.92`, `fp8_e4m3` | Giữ ngữ cảnh 32k cho Actor và Coach; KV cache FP8 E4M3 áp dụng cho cả mô hình đích và mô hình nháp. |
| Mamba / Linear Attn | `MAMBA_CACHE`, `SSM_DTYPE`, `MAMBA_RADIX`, `LINEAR_BACKEND` | `16` slot, `bfloat16`, `extra_buffer`, `flashinfer` | Cấp 8 slot Mamba cho mỗi yêu cầu, `mamba_track_interval=64`, backend FlashInfer cho prefill/decode tuyến tính và attention. |
| Đồng thời & CUDA Graph | `MAXREQ`, `CUDAGRAPH_MAXBS`, `CHUNK`, `MAX_PREFILL` | `2`, `[1, 2]`, `8192`, `16384` | Tối đa 2 yêu cầu song song (Actor + Coach), `page_size=64`, chính sách lập lịch `lpm`, tắt prefill CUDA graph (do mô hình đa phương thức). |
| Đa phương thức & Cờ SM120 | `mm_feature_transport`, `image_processor_backend`, env SM120 | `cpu`, `pil`, `TORCH_CUDA_ARCH_LIST=12.0` | Xử lý ảnh trên CPU, bật `SGLANG_ENABLE_SM120_LOWM_BF16_GEMM=1`, tắt các đường dẫn FP8 thử nghiệm trên SM120. |
| Nạp trọng số & Precache | `PREFETCH_CHECKPOINTS`, `DROP_CACHE_AFTER_LOAD`, `precache` | `True`, `True`, `threads=16` (wheels) / `threads=8` (weights) | Đọc trước theo khối 32 MiB (`32 * 1024 * 1024` byte), lookahead 1 shard (tối đa 4 luồng đọc), `enable_multithread_load=false`. |
| Parser & Chat Template | `reasoning_parser`, `tool_call_parser`, `default_chat_template_kwargs` | `qwen3`, `qwen3_coder`, `{"preserve_thinking": true}` | Dùng `chat_template.jinja` của checkpoint; bật `warmups=structured_output`, `watchdog_timeout=1800`. |

### 3.2. Cấu hình hai luồng tác nhân và cơ chế bảo vệ

Các siêu tham số điều khiển tác nhân trong Cell 5 được tóm tắt như sau:

| Thành phần | Tham số | Giá trị | Ghi chú hành vi |
|---|---|---|---|
| System 1 (Fast Actor) | `enable_thinking`, `max_tokens`, `temperature`, `stop` | `False`, `128`, `0.0` (`0.35` khi $s_t \ge 3$), `None` | Đầu ra 1 JSON trên một dòng (`click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `sequence`, `wait`, `skip`). Timeout `30.0s` cho 2 lệnh đầu, `15.0s` sau đó. |
| System 2 (Async Coach) | `enable_thinking`, `max_tokens`, `temperature`, `timeout` | `True`, `1100`, `0.4`, `35.0s` | Nhận tối đa 3 khung ảnh gần nhất (`max_side=512`, `quality=80`, chỉ ảnh cuối có lưới), 6 dòng nhật ký gần nhất, trả về thẻ chiến lược tối đa 8 dòng (cắt ở 700 ký tự). |
| Ngưỡng thời gian khởi động | `SERVE_AT_S`, `COMMIT_WAIT_S` | `810s` (13.5 phút), `1680s` (28.0 phút) | Giới hạn khởi động cứng của cuộc thi là 15 phút (`900s`). Nếu vượt `SERVE_AT_S` khi rerun, notebook vẫn chạy `GGAInferenceServer`. |
| Bảo vệ kẹt & Drag | `stuck_steps`, `prog_left`, `_fallback_probe` | $s_t \ge 2$ (cảnh báo), $s_t \ge 8$ & $s_t \equiv 2 \pmod 3$ (probe), `drag` với `prog_left > 0.15` | Chỉ bảo vệ `drag` bằng `Action('skip')`. Probe tuần hoàn 4 lệnh cố định: click tâm, `Enter`, `Space`, click `(cx, y0 + 0.65 * ch)`. |
| Xác thực hành động | `parse_and_validate_action` | Chuẩn hóa phím qua `gga.protocol.normalize_key` | Giới hạn bước `sequence` ở $\min(12, \text{MAX\_STEPS})$; mọi lỗi phân tích JSON, khóa không hợp lệ hoặc danh sách rỗng đều âm thầm chuyển thành `Action('skip')`. |

## 4. Kết quả thực nghiệm và phân tích thất bại

### 4.1. Bằng chứng thực nghiệm quan sát được (`Observed`)

Bảng dưới đây đối chiếu tiến trình thử nghiệm của v4 (qua hai bản ghi lỗi timeout khởi động ban đầu trong `data/v3_logs/`, `data/v3_v2_logs/` và lần nộp chính thức ở commit `eb16fc9` / `2f71d6f` / `1792afa`) với các phiên bản lân cận trong cùng kho mã:

| Phiên bản / Lần chạy | Mô hình & Hạ tầng | Khởi động | Kết quả Smoke Test (`asteroid_capitalist`, 30s) | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Gemma 4 31B (`transformers`) | `47s` | `31` lượt, trung vị `0.82s`, `0` refused | `0.075` |
| v2 (`drex-v2`) | Drex Max 255-way | `219s` | `23` lượt, trung vị `1.02s`, `0` refused | `0.083` |
| v3 (`v3-gemma4-actor-coach`) | Gemma 4 31B + Crop + Multi-frame + Mini-Coach | `62s` | `14` lượt, trung vị `1.75s` (max `4.60s`), `coach_calls=1`, `0` refused | `0.113` |
| v4 nháp 1 (`data/v3_logs`) | Qwen3.8 SGLang (`SERVE_AT_S=780s`, precache 3 luồng sau giải nén) | `>781.5s` (`ready=False`, `16/38` shard) | `149` lượt, trung vị `0.01s`, chỉ chạy `_fallback_probe`, `coach_updates=0` | Không nộp |
| v4 nháp 2 (`data/v3_v2_logs`) | Qwen3.8 SGLang (`SERVE_AT_S=780s`, precache 8 luồng trước giải nén, `185.40 GB` trong `342.99s`) | `>781.7s` (`ready=False`, `23/38` shard) | `147` lượt, trung vị `0.01s`, chỉ chạy `_fallback_probe`, `coach_updates=0` | Không nộp |
| **v4 chính thức (`ref 60173457`)** | **Qwen3.8-Flash-Next SGLang + MTP + Fast Actor + Async Coach** | **`691.2s`** (`~11.52` phút) | **`35` lượt, `actor_calls=35`, `coach_updates=2`, trung vị `0.58s` (max `1.75s`), `0` refused** | **`0.036`** |
| v5 (`v5-pure-ozertuu`) | Pure Generalist Qwen3.8 (`StartStep`, Coach có trạng thái 64k, commit window, controller 5 Hz) | `29s` commit (tối ưu cache SM120 cho rerun) | Triển khai trên cùng họ mô hình Qwen3.8-Flash-Next | `0.189` |

Một chi tiết quan trọng quan sát được trong `data/v3_v2_logs/serve.log` là tốc độ nạp shard safetensors không đồng đều: 16 shard đầu mất khoảng `15s` đến `22s/shard`, nhưng từ shard 17 đến shard 23 tốc độ giảm mạnh xuống còn `30.1s` đến `51.54s/shard`. Sự suy giảm băng thông đọc này phản ánh xung đột I/O đĩa và tràn bộ đệm trang hệ điều hành khi luồng `precache` 8 luồng đọc đồng thời `185.40 GB` song song với SGLang đang bật `weight_loader_drop_cache_after_load=True`.

### 4.2. Chẩn đoán nguyên nhân thất bại: Phân tách `Observed` và `Inferred`

Sự sụt giảm từ `0.113` (v3) xuống `0.036` (v4) bất chấp độ trễ trung vị cải thiện từ `1.75s` xuống `0.58s` xuất phát từ sự cộng hưởng của nhiều lỗ hổng thiết kế và lỗi cài đặt có thể kiểm chứng trực tiếp trong mã nguồn:

1. **Rủi ro vượt ngưỡng khởi động và lỗi `NameError` ẩn trong `wait_for_flash`**:
   - *Observed*: Thời gian khởi động đo được ở commit run là `691.2s`, chỉ còn khoảng `118.8s` dự phòng trước ngưỡng `SERVE_AT_S = 810s` (và `208.8s` trước giới hạn cứng `900s`). Ở hai lần chạy trước đó trên cùng phần cứng, biến động I/O khiến quá trình nạp bị kẹt tại `16/38` và `23/38` shard ở mốc `780s`. Ngoài ra, trong hàm độc lập `wait_for_flash` (Cell 5), nhánh `except Exception as exc:` tham chiếu nhầm `self.err_prints` dù hàm này không thuộc lớp `Agent`; nếu tệp `serve.log` chưa kịp tạo ở lần đọc đuôi log đầu tiên, ngoại lệ `NameError` sẽ lập tức làm dừng quá trình chờ khởi động.
   - *Inferred*: Trên cụm máy rerun ẩn của Kaggle với đĩa lạnh và biến thiên băng thông đọc cao, khả năng SGLang khởi động vượt `810s` khiến các trò chơi đầu (hoặc toàn bộ lượt chạy) rơi vào chế độ `_fallback_probe` mù là rất cao, kéo điểm trung bình toàn bảng xuống sát 0.

2. **Thiếu tầng thoát menu chuyên biệt (`StartStep`) và điều kiện kẹt bị vô hiệu hóa bởi hoạt ảnh**:
   - *Observed*: v4 không có bộ xử lý màn hình tiêu đề riêng trước khi giao quyền cho VLM. Tác nhân phó mặc hoàn toàn việc thoát menu cho Fast Actor không tư duy (`enable_thinking=False`) và chỉ gọi `_fallback_probe` khi `stuck_steps >= 8` (và chỉ 1 lần mỗi 3 lượt). Tuy nhiên, `stuck_steps` bị đặt lại về `0` mỗi khi $\text{MAD}_t \ge 1.6$.
   - *Inferred*: Ở nhiều trò chơi có màn hình tiêu đề động (nền sao chuyển động, nút Play nhấp nháy, chế độ demo chạy nền), $\text{MAD}_t$ luôn lớn hơn `1.6`, khiến bộ đếm kẹt không bao giờ tăng và cơ chế nhắc kẹt hay probe thoát menu không bao giờ kích hoạt.

3. **Triệt tiêu chuỗi lệnh do thiếu cửa sổ cam kết chương trình (Program Commit Window)**:
   - *Observed*: `ACTOR_SYSTEM` yêu cầu mô hình phát ra `sequence` gồm 1 đến 3 bước kéo dài `150` đến `400 ms` mỗi bước (tổng thời lượng đến `1.2s`). Tuy nhiên, trong `Agent.step`, mã nguồn chỉ kiểm tra `program_left_s > 0.15` cho riêng công cụ `drag` (`if self.last_tool == 'drag'`), hoàn toàn bỏ qua `sequence` và `hold_keys`.
   - *Inferred*: Trớ trêu là tốc độ suy luận nhanh (`0.58s`) lại khuếch đại tác hại này: trước khi một chuỗi `sequence` kéo dài `0.8s` đến `1.2s` kịp hoàn thành bước thứ hai hoặc thứ ba, lượt suy luận kế tiếp đã gửi lệnh mới đè lên, liên tục hủy trạng thái nhấn giữ phím và làm nhân vật rung lắc tại chỗ.

4. **Gán sai quy chiếu nhân quả đầu vào (Off-by-One Input Attribution) và thiếu bộ nhớ lượt**:
   - *Observed*: Nhật ký `recent_log` gán trực tiếp độ lệch ảnh $\text{MAD}_t$ tại thời điểm $t$ cho `self.last_action` của lượt $t-1$. Khi nhánh bảo vệ `drag` trả về sớm `Action('skip')`, biến `self.last_action` không được cập nhật thành `'skip'`, nên hiệu ứng của lượt kế tiếp bị quy sai cho hành động `drag` cũ. Hơn nữa, trong `SGLangClient.chat`, ảnh luôn được đặt trước văn bản trong `user` message và không duy trì hội thoại nhiều lượt, khiến RadixAttention hầu như không tái sử dụng được tiền tố vượt ra ngoài `ACTOR_SYSTEM`.
   - *Inferred*: Trong trò chơi thời gian thực, phần lớn $\text{MAD}_t$ đến từ chuyển động tự trị của môi trường thay vì tác động tức thời của hành động vừa phát ra. Nhãn `CHANGED(mad=...)` tạo phản hồi giả tích cực cho cả những phím vô hiệu, làm lệch đánh giá của cả Actor lẫn Coach.

5. **Nhiễu thị giác từ hai khung hình độ phân giải thấp và trôi khung cắt (Crop Drift)**:
   - *Observed*: Ngay khi cửa sổ chuyển động 10 bước đạt ít nhất 35% khung có $\text{MAD}_t \ge 1.6$, chế độ `REAL-TIME` giảm cạnh tối đa của ảnh hiện tại từ `704 px` xuống `576 px` để nhường ngân sách cho ảnh trước (`512 px`), đồng thời nhân đôi số lượng token ảnh cần prefill. Bên cạnh đó, `detect_game_bbox` dùng trung vị 4 góc và ngưỡng `diff > 14`, có thể cắt vào vùng chơi có nền tối (như đã quan sát `bbox=(0, 14, 1600, 878)` trong smoke test) và tính lại khung cắt khi $t \equiv 0 \pmod{25}$ hoặc $\text{MAD}_t > 28.0$.
   - *Inferred*: Độ phân giải `576 px` kết hợp vạch thước vàng vẽ đè lên biên HUD làm giảm độ chính xác nhận diện chữ số, mục tiêu nhỏ và nút bấm; việc thay đổi `bbox` đột ngột giữa trận làm lệch ánh xạ tọa độ `0-999` mà Coach vừa ghi trong Strategy Card.

6. **Coach phi trạng thái, rò rỉ chuỗi suy nghĩ và cạnh tranh tài nguyên trên `MAXREQ=2`**:
   - *Observed*: Coach không có ngữ cảnh hội thoại kéo dài mà chỉ nhận lại thẻ chiến lược 700 ký tự cũ và 3 ảnh. Khi mô hình suy luận chạm trần `max_tokens=1100` trước khi kết thúc thẻ `<think>`, `content` sẽ rỗng và `SGLangClient.chat` rơi vào nhánh dự phòng `out = msg.get('reasoning_content')`, cắt lấy 8 dòng đầu (700 ký tự) của nháp suy luận chưa hoàn chỉnh ghi thẳng vào `strategy_card`. Đồng thời, trên GPU với `MAXREQ=2`, phiên Coach 3 ảnh chạy chung lô suy luận với Fast Actor, đẩy độ trễ đỉnh của Actor lên `1.75s`.
   - *Observed + Inferred về chỉ số `0 refused`*: Chỉ số `refused=0` trong smoke test `30s` mang tính đánh lừa, vì `parse_and_validate_action` âm thầm biến mọi lỗi cú pháp JSON, tên phím lạ hoặc chuỗi rỗng thành `Action('skip')` (được harness chấp nhận với `ok=True`). Do máy chủ bật mặc định `preserve_thinking=True` trong khi Actor không dùng giải mã ràng buộc ngữ pháp (constrained decoding), tỷ lệ phát sinh `skip` ẩn trên các trò chơi lạ có thể rất cao mà không bị phát hiện qua bộ đếm `refused`.

7. **Thiếu chế độ trò chơi theo lượt (Turn Mode) và bộ điều khiển vòng kín tốc độ cao**:
   - *Observed*: Dù có biến `is_realtime`, v4 không có cơ chế chờ màn hình ổn định (turn settle), không bảo vệ chuột ở trò chơi theo lượt và không có bộ điều khiển Python vòng kín (5 Hz) để bám mục tiêu giữa hai lần gọi VLM.
   - *Inferred*: Ở các trò chơi giải đố hoặc chiến thuật theo lượt, việc bắn lệnh mỗi `0.58s` mà không đợi hoạt ảnh lượt trước kết thúc dễ dẫn đến nhấn đúp hoặc bỏ lỡ trạng thái bàn cờ mới.

### 4.3. Bài học rút ra và động lực trực tiếp cho phiên bản v5

Thất bại `0.036` của v4 chứng minh một kết luận thực nghiệm cốt lõi: **tốc độ suy luận cao của mô hình MoE chỉ chuyển hóa thành điểm số khi đi kèm kỷ luật điều khiển, khởi động an toàn và ngữ cảnh chiến lược có trạng thái**. Toàn bộ các điểm yếu chẩn đoán từ v4 đã định hình trực tiếp kiến trúc của phiên bản v5 (`v5-pure-ozertuu`, đạt **Public LB `0.189`**, tăng hơn 5.2 lần trên cùng mô hình Qwen3.8-Flash-Next):

1. Bổ sung tầng `StartStepAgent` tự động vượt màn hình tiêu đề và menu trước khi bàn giao cho VLM.
2. Thay thế Coach phi trạng thái bằng Thinking Coach có trạng thái đa lượt (ngữ cảnh 64k) kèm kiểm soát hết hạn phản hồi (loại bỏ phản hồi quá `12s` thời gian trò chơi) và tách bạch cấu trúc đầu ra.
3. Chuyển Fast Actor về đầu vào 1 ảnh sắc nét, bổ sung cửa sổ cam kết chương trình (`1.5s` program commit window) để không hủy chuỗi lệnh giữa chừng, và sửa triệt để lỗi gán nhân quả đầu vào lệch một bước (off-by-one).
4. Tích hợp bộ điều khiển vòng kín Python 5 Hz cùng cơ chế Turn Mode chuyên biệt và tối ưu hóa đường dẫn khởi động SGLang xuống còn khoảng `6.5` phút.
