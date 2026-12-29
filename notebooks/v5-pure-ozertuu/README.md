# Phiên bản v5: Pure Generalist Qwen3.8-Flash-Next (Stateful Coach và AutoPILOT)

Tài liệu kỹ thuật cho phiên bản **v5 (`v5-pure-ozertuu`)** trong dự án Generalist Gaming Agent (GGA), được triển khai tại [gga-v5-pure-generalist-qwen38.ipynb](./gga-v5-pure-generalist-qwen38.ipynb) với cấu hình thực thi tại [kernel-metadata.json](./kernel-metadata.json). Phiên bản này thiết lập mốc chuẩn **Pure Generalist** (tổng quát thuần túy, không sử dụng bất kỳ bộ giải viết tay nào cho 4 trò chơi mẫu), đạt **Public LB `0.189`** (tăng **5.25 lần** so với mức `0.036` của v4) với thời gian commit notebook rút xuống **29 giây**.

## 1. Đặt vấn đề và động lực thiết kế

Trong bài toán GGA, tác tử phải chơi liên tiếp các trò chơi trình duyệt chưa từng thấy ở tần số quan sát cố định $5\text{ Hz}$ (mỗi bước cách nhau $200\text{ ms}$) trong thời gian thực mà môi trường không dừng chờ suy luận. Ở phiên bản v4 (`v3-sglang-actor-coach`, Public LB `0.036`, thời gian khởi động `691s`), hệ thống Qwen3.8-Flash-Next trên SGLang tuy đã loại bỏ bộ giải mẫu nhưng vẫn bộc lộ bốn điểm nghẽn cấu trúc:

1. **Đánh đồng tín hiệu đánh giá giữa Public LB và Private LB**: Tập kiểm tra công khai gồm $16$ trò chơi, trong đó có $4$ trò chơi mẫu đã biết trước. Các giải pháp ghép 4 bộ giải pixel viết tay có thể nâng Public LB thêm khoảng $0.18$ đến $0.25$ điểm, nhưng hoàn toàn không đóng góp vào Private LB (vốn không chứa 4 trò chơi mẫu). Động lực của v5 (Option A) là loại bỏ toàn bộ `solvers/` và bộ định tuyến `Dispatch` để $100\%$ trò chơi đi qua một tác tử tổng quát duy nhất `StartStepAgent(QwenAgent)`, đo trực tiếp năng lực tổng quát hóa thật sự trên bảng xếp hạng.
2. **Lệch pha quy gán phản hồi đầu vào (off-by-one) và cắt đứt chuỗi lệnh**: Trong kiến trúc Actor/Coach thế hệ cũ, mọi phản hồi gửi ở bước $t_{k-1}$ chỉ có hiệu lực ở điểm lưới kế tiếp $t_k$, dẫn đến việc nhật ký thay đổi màn hình, bộ nhớ hành động vô hiệu (`noop`) và bộ phát hiện lặp bị lệch một bước. Đồng thời, chu kỳ gọi Actor khoảng $0.4\text{ s}$ ghi đè ngay lập tức chương trình đang chạy, khiến các tổ hợp lệnh dài hơn $0.4\text{ s}$ không bao giờ hoàn tất.
3. **Băng thông điều khiển VLM quá chậm cho game hành động thời gian thực**: Thử nghiệm đo độ trễ trên trò chơi `off_line` ghi nhận trong mã nguồn cho thấy điểm số của tác tử hoàn hảo giảm từ `0.825` (độ trễ $0\text{ s}$) xuống `0.259` ($0.4\text{ s}$) và `0.118` ($1.25\text{ s}$). Tần số ra quyết định $\approx 2\text{ Hz}$ của VLM không đủ cho các trò chơi bắn súng, né đạn, lái xe hoặc đỡ bóng; ngược lại, các trò chơi theo lượt dùng chuột lại dễ bị phá hỏng bởi các cú nhấp mù của Actor chạy liên tục.
4. **Chi phí khởi động và tính ổn định hạ tầng SGLang trên RTX Pro 6000**: Việc cài đặt wheelhouse và biên dịch lại nhân CUDA SM120 khiến thời gian khởi động kéo dài và rủi ro vượt trần $15$ phút của máy chủ suy luận Kaggle.

Để giải quyết đồng bộ bốn bài toán trên, v5 tích hợp kiến trúc từ hệ sinh thái công khai (`ozertuu`, `kindasomethin`, `kozykappa`, `lightningv08`, `nihilisticneuralnet`, `dfranzen`) gồm năm trụ cột: bộ vượt màn hình mở đầu `StartStepAgent`, căn chỉnh pha `run_entry`/`next_entry` kèm cửa sổ commit động, Stateful 64k Thinking Coach với bộ nhớ tiền tố `CoachConvo`, chế độ theo lượt Turn Mode v2, và bộ điều khiển Python vòng kín $5\text{ Hz}$ theo hướng AutoPILOT.

## 2. Mô hình hóa toán học và kiến trúc

### 2.1. Phân rã điểm Public LB và Private LB cho tác tử tổng quát thuần túy

Gọi $s_i \in [0, 1]$ là điểm chuẩn hóa bị chặn (capped normalized score) của trò chơi thứ $i$ giữa mốc không hành động ($0$) và mốc người chơi ($1$). Tập trò chơi Public LB gồm $\mathcal{S}_{\text{pub}} = \mathcal{S}_{\text{sample}} \cup \mathcal{S}_{\text{hidden,pub}}$ với $|\mathcal{S}_{\text{sample}}| = 4$, $|\mathcal{S}_{\text{hidden,pub}}| = 12$ và $|\mathcal{S}_{\text{pub}}| = 16$. Trong khi đó, tập xếp hạng cuối cùng $\mathcal{S}_{\text{priv}}$ thỏa mãn $\mathcal{S}_{\text{priv}} \cap \mathcal{S}_{\text{sample}} = \emptyset$.

Với một hệ thống lai (hybrid) gắn 4 bộ giải cứng đạt $s_i^{\text{solver}} \approx 1$, điểm Public LB bị chi phối bởi thành phần không chuyển giao được sang Private LB:

$$
\text{LB}_{\text{pub}}^{\text{hybrid}} = \frac{1}{16}\left(\sum_{i \in \mathcal{S}_{\text{sample}}} s_i^{\text{solver}} + \sum_{j \in \mathcal{S}_{\text{hidden,pub}}} s_j^{\text{gen}}\right) \approx \frac{4}{16} + \frac{12}{16}\bar{s}_{\text{hidden,pub}}^{\text{gen}}
$$

Trong v5, toàn bộ 4 bộ giải cứng bị loại bỏ nên mọi trò chơi đều sử dụng chính sách tổng quát $s_i = s_i^{\text{gen}}$:

$$
\text{LB}_{\text{pub}}^{\text{v5}} = \frac{1}{16}\sum_{i=1}^{16} s_i^{\text{gen}} = 0.189
$$

Hệ quả là toàn bộ giá trị `0.189` là tín hiệu tổng quát hóa thuần túy (100% generalist signal), phản ánh trực tiếp hiệu quả cải thiện kiến trúc từ v4 (`0.036`) sang v5 mà không bị nhiễu bởi điểm cộng cứng từ 4 trò chơi mẫu.

### 2.2. Căn chỉnh pha quy gán đầu vào tại điểm lưới lockstep $t_k$

Môi trường GGA vận hành theo bước lưới lockstep $\Delta t_{\text{grid}} = 0.2\text{ s}$ tại các thời điểm $t_0 < t_1 < \dots < t_k$. Tại thời điểm $t_k$, tác tử nhận ảnh khung hình $I_k$, chuyển về ảnh xám độ phân giải thấp $S_k \in [0, 1]^{54 \times 96}$ (`_small`) và đo mức biến đổi khung hình liên bước cùng chuyển động nội cửa sổ (từ `obs.frames`):

$$
\delta_k = \frac{1}{54 \times 96}\sum_{u,v}\left|S_k(u,v) - S_{k-1}(u,v)\right|, \qquad \alpha_k = \max(\delta_k, m_k)
$$

Do hành động $a_{k-1}$ gửi đi khi xử lý $o_{k-1}$ chỉ bắt đầu thực thi tại điểm lưới kế tiếp $t_k$, biến đổi hình ảnh $(\delta_k, \alpha_k)$ quan sát được tại $t_k$ thuộc về chương trình $e_{\text{run}}$ đang chạy trong khoảng $[t_{k-1}, t_k)$, không thuộc về $e_{\text{next}}$ (chương trình vừa được gửi ở $t_{k-1}$). Vòng cập nhật trạng thái trong `QwenAgent._step()` thực thi chuyển dịch hai thanh ghi:

$$
\begin{aligned}
e_{\text{run}}.\text{change} &\leftarrow \max(e_{\text{run}}.\text{change},\; \delta_k), & e_{\text{run}}.\text{active} &\leftarrow \max(e_{\text{run}}.\text{active},\; \alpha_k) \\
\text{nếu } e_{\text{next}} \neq \varnothing:\quad & \text{finalize}(e_{\text{run}}), & (e_{\text{run}}, e_{\text{next}}) &\leftarrow (e_{\text{next}}, \varnothing)
\end{aligned}
$$

Trong hàm `_finish(e_run)`, nếu $e_{\text{run}}.\text{active} < \varepsilon_{\text{frozen}} = 0.004$ (`FROZEN_EPS`), lệnh tương ứng mới được đưa vào tập vô hiệu $\mathcal{N}(h(S_{k-1}))$ theo khóa băm thô `_screen_key` (lưới $9 \times 16$, lượng tử hóa $8$ mức). Cách tách biệt `run_entry` và `next_entry` khử hoàn toàn lỗi lệch pha 1 bước trong nhật ký `_log_text`, cảnh báo no-op và bộ phát hiện vòng lặp `_looping()`.

### 2.3. Ước lượng độ trễ EMA và cửa sổ cam kết chương trình (Program Commit Window)

Khi chương trình $e_{\text{next}}$ chuyển sang trạng thái thực thi `run_entry` tại thời điểm $t_k$, độ trễ thực tế từ lúc gửi đến lúc bắt đầu chạy là $\ell_k = t_k - t_{\text{send}}(e_{\text{run}})$. Tác tử ước lượng độ trễ này bằng trung bình trượt hàm mũ (EMA) bị chặn:

$$
\hat{\ell}_k = \operatorname{clip}\!\Big(0.7\,\hat{\ell}_{k-1} + 0.3\,(t_k - t_{\text{send}}(e_{\text{run}})),\; 0.2,\; 1.5\Big), \qquad \hat{\ell}_0 = 0.4\text{ s}
$$

Với mỗi chuỗi lệnh `sequence` được biên dịch bởi `Compiler.sequence()`, thời lượng cam kết chỉ tính phần có thời hạn $T_{\text{committed}} = \max(0, T_{\text{total}} - T_{\text{open}})$ (loại trừ lệnh `hold` mở ở cuối vốn dùng `TRAIL_HOLD_MS = 1600` ms) và bị chặn trên bởi `COMMIT_MAX_S = 1.8` s:

$$
t_{\text{commit}} = t_k + \min\!\left(\frac{T_{\text{committed}}}{1000},\; 1.8\right)
$$

Ở các bước quan sát tiếp theo tại thời điểm $t$, tác tử giữ nguyên chương trình đang chạy bằng cách trả về `Action('skip')` (`mode = 'commit'`, `pad = 0.0`) chừng nào điều kiện sau còn thỏa mãn:

$$
t + \hat{\ell}_k < t_{\text{commit}} - \epsilon \quad \wedge \quad \delta_k \le \Delta_{\text{big}} \quad \wedge \quad \neg \text{refused}_k
$$

với biên an toàn $\epsilon = 0.05\text{ s}$ và ngưỡng chuyển cảnh lớn $\Delta_{\text{big}} = 0.22$ (`BIG_CHANGE`). Nhờ bù trừ trước $\hat{\ell}_k$, VLM Actor được đánh thức sớm vừa đủ để lời gọi kế tiếp hạ cánh đúng thời điểm phần cam kết của chuỗi lệnh hiện tại kết thúc, đồng thời ngắt ngay nếu xảy ra chuyển cảnh hoặc từ chối lệnh.

### 2.4. Băng thông điều khiển 5 Hz của AutoPILOT so với nhịp ~2 Hz của VLM Actor

Trong chế độ VLM Actor thông thường, mỗi chu kỳ phản hồi tốn thời gian suy luận cộng đệm đồng bộ `ACT_SECONDS = 0.25` s (thực tế thường đạt $T_{\text{act}} \approx 0.4\text{ đến }0.5\text{ s}$), tương ứng tần số điều khiển vòng kín:

$$
f_{\text{act}} = \frac{1}{T_{\text{act}}} \approx 2.0\text{ đến }2.5\text{ Hz} < f_{\text{grid}} = \frac{1}{\Delta t_{\text{grid}}} = 5.0\text{ Hz}
$$

Ngược lại, bộ điều khiển Python `control(s)` do Coach sinh ra chạy trực tiếp trên CPU tại mọi điểm lưới quan sát với giới hạn thời gian thực thi $\tau_{\text{ctl}} \le 0.12\text{ s} < \Delta t_{\text{grid}}$ và không chèn đệm (`pad = 0.0`), khôi phục trọn vẹn băng thông $f_{\text{ctl}} = 5.0\text{ Hz}$ (nhanh hơn $2.0$ đến $2.5$ lần so với Actor).

Để định vị đối tượng ở $5\text{ Hz}$, `CtlTracker` ước lượng dịch chuyển camera $(\Delta x_c, \Delta y_c)$ giữa hai khung hình xám có cửa sổ Hanning $W$ bằng tương quan pha FFT 2 chiều (`ctl_scene_shift`):

$$
R(u, v) = \frac{\mathcal{F}\{W \cdot \tilde{I}_k\} \cdot \mathcal{F}\{W \cdot \tilde{I}_{k-1}\}^*}{\left|\mathcal{F}\{W \cdot \tilde{I}_k\} \cdot \mathcal{F}\{W \cdot \tilde{I}_{k-1}\}^*\right| + 10^{-9}}
$$

Đối với từng vết đối tượng (track) ghép theo màu và kích thước, chuyển động riêng đã khử cuộn cảnh là $\mathbf{r}_k = (\Delta x_k - \Delta x_c, \Delta y_k - \Delta y_c)$. Bộ theo dõi định danh người chơi `s.me()` bằng hệ số tương quan Pearson cực đại (độ trễ $0$ hoặc $1$ bước) giữa vector hướng phím $\mathbf{u}_k \in \mathbb{R}^2$ và $\mathbf{r}_k$, yêu cầu $r \ge 0.75$ (`CTL_ME_R`), hệ số khuếch đại $\text{gain} \ge 2.0$, tối thiểu `CTL_ME_N = 10` mẫu và `CTL_ME_EV = 3` lần đổi phím. Khi ngắm mục tiêu di động, hàm `s.lead(blob, dt)` sử dụng vận tốc làm mượt $\mathbf{v}_k = \frac{2\mathbf{v}_{\text{cur}} + \mathbf{v}_{\text{prev}}}{3}$ (chỉ hợp lệ khi $0.08 \le \Delta t \le 0.85\text{ s}$) để dự đoán tọa độ dẫn trước trên lưới $0\text{..}999$:

$$
\hat{\mathbf{p}}(t + \Delta t) = \operatorname{clip}\!\Big(\operatorname{round}\!\big(\mathbf{p}(t) + \operatorname{clip}(\mathbf{v}_k \cdot \min(\Delta t, 0.45),\; -100,\; 100)\big),\; 0,\; 999\Big)
$$

### 2.5. Sơ đồ luồng điều khiển tổng thể

```mermaid
flowchart LR
    OBS["Observation 5 Hz (RGB frame + info)"] --> SS["StartStepAgent (o1_agent + o1_perception)"]
    SS -->|"on_menu and gate open"| MENU["o1_actions start_candidates"]
    SS -->|"in-game"| TRACK["Crop + Delta + run_entry/next_entry + CtlTracker"]
    TRACK --> COACH_Q["BackgroundCoach (Async Thread, CoachConvo 64k)"]
    COACH_Q -->|"notes + MODE + CODE"| TRACK
    TRACK -->|"ctl active (5 Hz)"| CTL["AutoPILOT control(s) + ctl_trial"]
    TRACK -->|"MODE: turns + mouse"| TURN["Turn Mode v2 (turn / turn-wait)"]
    TRACK -->|"t + lat_est < t_commit - 0.05"| SKIP["Commit Window (Action skip)"]
    TRACK -->|"live fallback (~2 Hz)"| ACT["VLM Actor (1024px + Grid, 64 tok)"]
    CTL --> COMP["Compiler (sequence / single tool)"]
    TURN --> COMP
    ACT --> COMP
    MENU --> ENV["GGA Browser Harness"]
    SKIP --> ENV
    COMP --> ENV
```

## 3. Chi tiết triển khai

### 3.1. Lớp vượt màn hình mở đầu (`StartStepAgent`)

Khái niệm `StartStepAgent(QwenAgent)` trong mô tả notebook được cài đặt cụ thể ở cell 20 qua lớp `Agent(TwoTierAgent)` kế thừa từ `o1_agent.py`, đặt trước `MODEL_AGENT = QwenAgent` và sử dụng ba mô đun viết ra `/kaggle/working/o1/`:

- **`o1_perception.py` (`Scene`)**: Giảm khung hình về lưới `GRID = (96, 60)` bằng phép nội suy `NEAREST` để giữ màu nét mảnh; lượng tử hóa $8$ mức/kênh (`>> 5`) để trích bố cục `ink()` (loại bỏ các màu nền chiếm từ `INK_SHARE = 0.10` diện tích trở lên, yêu cầu tối thiểu `MIN_INK = 0.01`), tính độ khớp menu `ink_match(menu)` và khoảng cách phân phối màu $64$ thùng `distance()`.
- **`o1_actions.py` (`start_candidates`, `InputState`)**: Phân tích chuỗi mô tả `controls` để rút các phím khởi động (`Space`, `Enter`, ký tự in hoa gắn với từ khóa `start/play/restart/continue`) và sinh lưới quét nhấp chuột từ trên xuống bắt đầu ở cột giữa `START_CLICK_GRID` ($x \in \{50, 30, 70\}\%$, $y \in \{20, 26, \dots, 92\}\%$).
- **`o1_agent.py` (`TwoTierAgent`) và cổng bảo vệ ở cell 20**: Nhận diện màn hình mở đầu trong cửa sổ `OPENING_WINDOW_S = 3.0` s với ngưỡng khớp `MENU_MATCH = 0.6`, phát ứng viên khởi động mỗi `START_EVERY = 2` bước trong `START_PATIENCE_S = 10.0` s đầu. Ở cell 20, các probe menu chỉ được phép chạy khi bộ điều khiển `ctl` không bật, không ở `turn_hold`, và thỏa mãn `obs.elapsed_s <= PROBE_OPEN_S` (`15.0` s) hoặc `coach_reads_menu(notes)` khớp biểu thức chính quy `MENU_SCREEN_RE`.

### 3.2. Cấu hình máy chủ SGLang và bản vá BYOD Docker

SGLang chạy trên bản fork Pennyroyal v2.5.3 (`dfranzen/pennyroyal-v253`) trong môi trường ảo CPython 3.12 riêng biệt (`/tmp/sgl-intel/venv`) tách khỏi Python 3.13 của Kaggle notebook. Để tránh biên dịch lại từ đầu, cell 9 giải nén trực tiếp bản dựng sẵn và bộ nhớ đệm nhân CUDA SM120 (`sgl-intel-prebuilt.tar*`) từ `ozertuu/gga-0-397-sglang-cache-builder`, đồng thời tải trước trọng số mô hình ở luồng nền (`threads = 8`) và làm nóng nhân ViT ở hai tỷ lệ khung hình Actor `1024x640` (16:10) và `1024x576` (16:9).

| Tham số / Thành phần | Giá trị trong v5 | Vai trò kỹ thuật |
|---|---|---|
| Mô hình đích (`FLASH_MODEL_DIR`) | `intel-qwen3.8-flash-next-w4a16-autoround` | Qwen3.8-Flash-Next 125B MoE (6B hoạt động), lượng tử hóa AutoRound INT4 |
| Mô hình nháp (`FLASH_DRAFT_DIR`) | `albucino-qwen3-8-flash-next-drafter` | MTP drafter INT4 group32 (`NEXTN`), `SPEC_STEPS = 3`, `FRSPEC = True` (`hot_tokens_64k.pt`) |
| `CTX` / `CHUNK` / `MAX_PREFILL` | `65536` / `8192` / `16384` | Đủ dung lượng cho hội thoại Coach dài tới ~44k token |
| `MEMFRAC` / `MAXREQ` / `CUDAGRAPH_MAXBS` | `0.94` / `2` / `2` | Dành 1 khe cho Actor, 1 khe cho Background Coach; tối ưu CUDA Graph |
| `KVDTYPE` / `SSM_DTYPE` / `LINEAR_BACKEND` | `fp8_e4m3` / `bfloat16` / `flashinfer` | Tiết kiệm VRAM KV-cache, tăng tốc tầng Mamba/Linear Attention |
| `MAMBA_CACHE` / `MAMBA_RADIX` / `schedule-policy` | `16` / `extra_buffer` / `lpm` | Tái sử dụng tiền tố Mamba/KV cho `CoachConvo` (`mamba-track-interval = 64`) |
| `GDN_MTP_CACHE_MODE` / `SPEC_ACCEPT_*` | `none` / `1.0` (single & acc) | Cấu hình giải mã suy đoán bảo toàn đầu ra tham lam |
| Phần cứng (`machine_shape`) | `NvidiaRtxPro6000` (`TORCH_CUDA_ARCH_LIST=12.0`) | Kiến trúc Blackwell SM120, mạng tắt (`enable_internet = false`) |
| Giới hạn chờ khởi động (`SERVE_AT_S`) | `810` s (`13.5 * 60`) | Đảm bảo mở `GGAInferenceServer` trước trần cứng 15 phút |

**Bản vá BYOD CUDA Docker và quy trình commit nhanh 29 giây**:
Trong quá trình triển khai v5 (commit `d5bc718`), ảnh nền Kaggle chuẩn `gcr.io/kaggle-images/python@sha256:17b2fc7f...` được thay bằng ảnh BYOD đã kiểm chứng tương thích trình điều khiển CUDA cho RTX Pro 6000 là `gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435`. Đồng thời, cờ `FULL_COMMIT = False` cho phép phiên bản commit thông thường bỏ qua bước khởi chạy SGLang và hoàn tất chỉ trong **29 giây** (trong khi lúc chấm bài thật `KAGGLE_IS_COMPETITION_RERUN=1` đặt `RERUN = True`, luôn tự động khởi chạy SGLang và chờ tối đa `SERVE_AT_S = 810` s, có cơ chế `BackendManager` tự khởi động lại tối đa 2 lần nếu máy chủ gặp sự cố).

### 3.3. Tham số Actor, Stateful 64k Coach và Turn Mode v2

| Phân hệ | Hằng số mã nguồn | Giá trị | Ghi chú triển khai |
|---|---|---|---|
| **Actor** | `ACT_SECONDS` / `ACT_MAX_TOKENS` | `0.25` s / `64` | Tăng từ `56` lên `64` token; dừng ở `\n`, `temperature = 0.0`, `enable_thinking = False`, timeout `15` s |
| **Actor** | `COMMIT_MAX_S` / `TRAIL_HOLD_MS` / `MAX_PROGRAM_MS` | `1.8` s / `1600` ms / `5000` ms | Tăng trần commit từ `1.5` s lên `1.8` s; `hold` mở ở cuối không tính vào `committed_ms` |
| **Actor** | `IMG_SIDE` / `UPSCALE_TO` / `GRID_OVERLAY` | `1024` px / `448` px / `True` | Cắt vùng chơi (`CROP_TOL = 20`, `CROP_MIN_CUT = 0.15`, `CROP_MIN_SIDE = 0.2`, `CROP_MARGIN = 0.03`), phóng tối đa $3\times$ bằng `NEAREST`, vẽ lưới 0..999 cache sẵn |
| **Actor** | `FROZEN_EPS` / `BIG_CHANGE` / `UNSTICK_AFTER` | `0.004` / `0.22` / `6` | Chuyển sang `repeat` (`_last_good`) khi lỗi parse và `frozen < 3`; phát 10 probe `UNSTICK` khi kẹt menu hoặc `frozen >= 60` |
| **Coach** | `PLAN_EVERY_S` / `PLAN_MIN_GAP_S` / `CTL_PLAN_EVERY_S` | `12.0` s / `6.0` s / `6.0` s | Rút `PLAN_EVERY_S` từ `15.0` s xuống `12.0` s; gọi sớm hơn khi `frozen >= 3`, `delta > 0.22`, hoặc `_looping()` |
| **Coach** | `COACH_THINK` / `PLAN_MAX_TOKENS` / `COACH_STALE_S` | `2000` / `1000` / `75.0` s | `temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `preserve_thinking = True`, timeout `150` s; có nhánh fallback non-thinking (timeout `60` s) |
| **CoachConvo** | `CONVO_TRIM_AT` / `CONVO_KEEP_PAIRS` | `44000` tok / `3` cặp | Giữ nguyên tiền tố giữa các lần cắt; khi cắt, xóa ảnh ở `kept[:-2]` và ghép đầu `brief` + `journal` (`JOURNAL_N = 8`, tối đa `4000` ký tự) |
| **Coach Visual** | `_plan_images` / `DIFF_EPS` / `DIFF_MIN_SHARE` | `-8s, -3s, NOW` / `24` / `0.0005` | Lượt đầu 3 ảnh, các lượt sau `imgs[-2:]`, kèm khung `big_before` trước khi chuyển cảnh và ảnh `CHANGES` |
| **Turn Mode v2** | `TURN_SETTLE_S` / `TURN_SETTLE_MAX_S` | `0.8` s / `3.0` s | Chỉ kích hoạt khi `MODE: turns` có thao tác chuột (`click/clicks/drag/hold+buttons`) và `ctl` tắt; chờ 3 tick tĩnh hoặc tối đa `3.0` s thêm |
| **Turn Mode v2** | `TURN_QUIET_S` / `TURN_LIVE_EPS` | `3.0` s / `0.008` | Cảnh báo Coach nếu màn hình tự chuyển động $>0.8\%$ sau `3.0` s tĩnh; hủy giữ lượt nếu quá `COACH_STALE_S + 15.0 = 90.0` s |

Một điểm bảo vệ quan trọng của Turn Mode v2 là biến `coach_reply_can_act`: nếu một biến đổi lớn `delta > BIG_CHANGE` xảy ra trong lúc yêu cầu Coach đang chạy nền, cờ này chuyển về `False` khiến phản hồi Coach đến muộn chỉ được cập nhật vào `notes`/`journal` mà không kích hoạt `ctl` hay `turn_hold` trên cảnh mới.

### 3.4. Bộ điều khiển vòng kín AutoPILOT (`CtlState`, `ctl_trial`, hộp cát thực thi)

Khi Coach trả về khối mã `def control(s):` trong trường `CODE:`, hệ thống biên dịch qua `ctl_compile()` và kiểm thử khô bằng `ctl_trial()` trên `ctl_samples` (3 khung hình `ctl_view` gần nhất) trước khi bật thật. Mọi lệnh không thể phân tích bởi `parse_program` hoặc phát sinh ngoại lệ trong lúc chạy thử đều bị từ chối và phản hồi nguyên nhân cho Coach qua `self.ctl_note`.

| Nhóm cấu hình | Hằng số mã nguồn | Giá trị | Ý nghĩa kiểm soát |
|---|---|---|---|
| **Biểu diễn ảnh** | `CTL_SIDE` / `CTL_CELL` / `CTL_TOL` | `256` px / `4` px / `30` | Gộp block giữ pixel khác màu nền nhất; nối thành phần liên thông 8 hướng theo ô $4 \times 4$ px |
| **Theo dõi & Người chơi** | `CTL_STATIC_S` / `CTL_TRACK_R` / `CTL_SHIFT_MIN` | `5.0` s / `120` / `0.12` | Gắn cờ `blob.static` (khi $\ge 90\%$ pixel tĩnh 5 s); bán kính khớp track 120 đơn vị lưới; ngưỡng đỉnh cuộn cảnh |
| **Xác nhận `s.me()`** | `CTL_ME_N` / `CTL_ME_EV` / `CTL_ME_R` | `10` / `3` / `0.75` | Tối thiểu 10 quan sát rõ ràng, 3 lần đổi phím, tương quan $r \ge 0.75$, `gain >= 2.0`, ít nhất 2 đáp ứng độc lập |
| **Hộp cát & An toàn** | `CTL_SRC_MAX` / `CTL_MAX_LINES` / `CTL_SLOW_S` | `3000` ký tự / `20000` dòng / `0.12` s | Cấm `Import`, `While`, `ClassDef`, `With`, thuộc tính `_`, lời gọi nguy hiểm; giới hạn dòng bằng `sys.settrace` |
| **Vòng đời chạy** | `CTL_MAX_S` / `CTL_MAX_ERR` / `CTL_STILL` | `75.0` s / `3` lỗi / `8` tick | Dừng khi quá 75 s không gia hạn, 3 lỗi liên tiếp, 8 tick liên tục có $< 4$ pixel đổi (`CTL_STILL_PX = 4`), chuyển cảnh, bị từ chối hoặc trả về `DONE` |
| **Gửi lệnh & Truy vết** | `CTL_RESEND_S` / `CTL_TRACE` | `1.0` s / `50` lần gọi | Gửi lại `hold` mở sau 1 s; bảo vệ lệnh định thời lặp khi `el + 0.20 < commit_until - 0.05`; tóm tắt kết quả `s.find`/`s.moving`/`s.me` cho Coach |

## 4. Kết quả thực nghiệm và phân tích giới hạn

### 4.1. So sánh thực nghiệm với các phiên bản trước

Dữ liệu thực nghiệm ghi nhận trong [README.md](../../README.md) của kho dự án:

| Phiên bản | Kiến trúc cốt lõi | Bộ giải mẫu | Trạng thái / Khởi động | Public LB |
|---|---|---|---|---|
| v1 (`basic-baseline`) | Gemma 4 31B cơ sở | 0 | 47s startup | `0.075` |
| v2 (`drex-v2`) | Drex Max + control prior + stuck-escape | 0 | 3m39s startup | `0.083` |
| v3 (`v3-gemma4-actor-coach`) | Gemma 4 31B + crop + multi-frame + coach | 0 | 62s startup | `0.113` |
| v4 (`v3-sglang-actor-coach`) | Qwen3.8-Flash-Next SGLang (không có bộ giải) | 0 | 691s startup | `0.036` |
| **v5 (`v5-pure-ozertuu`)** | **Pure Generalist Qwen3.8 (Stateful Coach + AutoPILOT + Turn v2)** | **0** | **29s commit (BYOD CUDA)** | **`0.189`** |
| v6 (`v6-hybrid-looks-lab`) | Hybrid B20+ (`Looks` + `Lab`, `MAXREQ=4`) | 4 | 363s smoke OK | `0.389` |
| v6.1 (`v6-hybrid-looks-lab`) | v6 + pending-press + turn-scene guard | 4 | 29s commit, 8/8 tests | `0.410` |

Bước nhảy từ **`0.036` (v4) lên `0.189` (v5)** tương ứng mức cải thiện **+5.25 lần** trên cùng mô hình Qwen3.8-Flash-Next và cùng điều kiện không có bộ giải mẫu, đồng thời vượt xa cả ba mốc Gemma/Drex tổng quát trước đó (v1 `0.075`, v2 `0.083`, v3 `0.113`). Bốn nguyên nhân trực tiếp tạo ra bước nhảy này đã được xác nhận trong cấu trúc mã nguồn:

1. **Khắc phục lệch pha phản hồi và cho phép chuỗi lệnh hoàn tất**: Sửa lỗi off-by-one (`run_entry`/`next_entry`) giúp Coach và Actor đọc đúng hiệu ứng hành động, còn cửa sổ commit chặn việc ghi đè sớm các chuỗi thao tác di chuyển và tương tác.
2. **Tách chế độ chơi theo bản chất động học của trò chơi**: AutoPILOT $5\text{ Hz}$ giải phóng các trò chơi phản xạ khỏi độ trễ $\sim 0.45\text{ s}$ của VLM; Turn Mode v2 với bộ lọc chuột giữ cho trò chơi giải đố theo lượt không bị phá trạng thái trong khi vẫn không làm chậm các trò chơi bàn phím nhanh như 2048.
3. **Coach có trạng thái 64k với ảnh sai phân `CHANGES` và bộ nhớ `CoachConvo`**: Tái sử dụng tiền tố trên SGLang giúp Coach duy trì bối cảnh liên tục trong suốt 10 phút chơi thay vì suy luận rời rạc từng khung hình.
4. **Hạ tầng khởi động tin cậy**: Prebuilt SM120 cache kết hợp ảnh BYOD CUDA rút rủi ro treo khởi động vốn làm suy giảm nghiêm trọng hiệu suất ở v4 (`691s startup`).

### 4.2. Phân tích các điểm nghẽn còn tồn tại ở v5

Dù đạt mức tăng trưởng mạnh ở vai trò Pure Generalist, phân tích trực tiếp mã nguồn v5 chỉ ra bốn giới hạn kỹ thuật rõ ràng (cũng là cơ sở thiết kế các phiên bản v6/v6.1 và v7.0 sau này):

1. **Giới hạn thị giác của `s.me()` và `s.find()` đơn sắc trong AutoPILOT**:
   - `CtlTracker.me_track()` chỉ nhận diện người chơi khi có tương quan tuyến tính giữa 4 hướng phím `_DIRS` và độ dịch chuyển trên màn hình sau khi trừ `ctl_scene_shift`. Do đó, `s.me()` bị mù (`None`) trong mọi trò chơi điều khiển bằng chuột, trò chơi lái xe xoay góc theo mũi xe, hoặc trò chơi cuộn cảnh có camera bám nhân vật (`self.follow == True`). Ngay cả khi hợp lệ, việc đòi hỏi `CTL_ME_N = 10` mẫu và `CTL_ME_EV = 3` lần đổi phím tạo ra độ trễ khởi động định danh đáng kể.
   - `s.find((r, g, b), tol)` tách đối tượng theo ngưỡng hình lập phương đơn sắc trong không gian RGB, dễ gãy vỡ trước sprite đa sắc, hiệu ứng đổ bóng, ánh sáng nền biến thiên hoặc đối tượng trùng màu địa hình. Ngoài ra, `ctl_view()` gộp pixel theo khoảng cách tới một màu nền trội duy nhất, kém ổn định khi nền game có nhiều lớp kết cấu phức tạp.
2. **Ba tham số nhịp (`PLAN_EVERY_S = 12.0`, `ACT_MAX_TOKENS = 64`, `COMMIT_MAX_S = 1.8`) chưa qua kiểm thử tách biến**:
   - Rút chu kỳ Coach từ `15.0` s xuống `12.0` s tăng tần suất suy luận $2000$ token, làm tăng tranh chấp khe `MAXREQ = 2` với Actor và đẩy hội thoại chạm ngưỡng cắt `CONVO_TRIM_AT = 44000` sớm hơn (mất toàn bộ prefix cache trước điểm cắt).
   - Kéo dài `COMMIT_MAX_S` từ `1.5` s lên `1.8` s làm tăng độ trễ phản ứng trong các trò chơi hành động nhanh vì cửa sổ commit chỉ ngắt sớm khi `delta > 0.22`, trong khi đạn hoặc chướng ngại vật nhỏ không bao giờ gây sai khác $22\%$ diện tích khung hình.
   - Tăng `ACT_MAX_TOKENS` lên `64` cho phép Actor phát sinh chuỗi dài không cần thiết khi một lệnh ngắn $15$ đến $25$ token đã đủ.
3. **Không có bộ giải cho 4 trò chơi mẫu trên Public LB**:
   - Loại bỏ 4 bộ giải cứng giúp đo sạch năng lực tổng quát nhưng khiến Public LB thấp hơn tối đa khoảng $0.18$ đến $0.25$ điểm so với các kiến trúc lai (như v6 `0.389` và v6.1 `0.410`) vốn tận dụng solver trên 4 trò chơi mẫu công khai. Cần lưu ý đây chỉ là chênh lệch trên thước đo Public LB và không phản ánh ưu thế của bộ giải mẫu trên Private LB.
4. **Thiếu một số cơ chế bảo vệ biên khi chạy thực tế**:
   - Ở `Controller`, việc chuyển tiếp giữa các lệnh bấm rời (tap/click) chưa có lớp bảo vệ phím đang chờ (`pending-press`), và ở Turn Mode v2 chưa có lớp bảo vệ khi màn hình chuyển cảnh trong lúc đang chờ lượt (`turn-scene guard`). Những giới hạn này chỉ bắt đầu được xử lý từ phiên bản v6.1 trở đi.
