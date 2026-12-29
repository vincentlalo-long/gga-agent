# Phiên bản v7.0: Hybrid B19+ (Bỏ LabWorker và 6 Bản vá Kiểm chứng từ Trajectory)

Tài liệu kỹ thuật cho nhánh triển khai **v7.0 (`v7-b19-plus`, Hybrid B19+)** của tác tử tổng quát trên bài toán Kaggle Generalist Gaming Agent (GGA). Phiên bản này quay lại kiến trúc nền **B19** sạch (`Looks` không kèm `LabWorker`, cấu hình phục vụ SGLang `MAXREQ=2`, `CUDAGRAPH_MAXBS=2`, `MAMBA_CACHE=16`), giữ toàn bộ 5 cơ chế bảo vệ đã kiểm chứng từ `v6.1` (`0.410` Public LB), đồng thời tích hợp 6 cơ chế mới trích xuất từ phân tích lỗi quỹ đạo (trajectory failure modes) và bản sửa lỗi `ctl_trial` dừng sớm khi gặp lỗi khung hình đầu tiên.

Mã nguồn lắp ráp xác định nằm tại [build_v7_notebook.py](build_v7_notebook.py), bộ kiểm thử ngoại tuyến và end-to-end nằm tại [test_v7_offline.py](test_v7_offline.py), siêu dữ liệu đẩy Kaggle nằm tại [kernel-metadata.json](kernel-metadata.json), và sản phẩm notebook hoàn chỉnh là [gga-v7-b19-plus.ipynb](gga-v7-b19-plus.ipynb).

## 1. Đặt vấn đề và cơ sở thực nghiệm loại bỏ LabWorker

### 1.1. Tắc nghẽn GPU và bộ nhớ trạng thái ở kiến trúc v6.1 (B20 + Lab)

Ở nhánh `v6` (`0.389` Public LB) và `v6.1` (`0.410` Public LB), hệ thống chạy nền B20 với ba luồng suy luận đồng thời trên một GPU đơn (Nvidia RTX Pro 6000): Fast Actor, Background Coach và `LabWorker`, kéo theo cấu hình SGLang `MAXREQ=4`. Mặc dù `LabWorker` kỳ vọng bổ sung khả năng thử nghiệm ngoại tuyến mã điều khiển, bằng chứng thực nghiệm đối chứng từ chuỗi thử nghiệm của `goodpjw2008` chỉ ra rằng chi phí tranh chấp tài nguyên lớn hơn lợi ích kỳ vọng:

| Kiến trúc nền | Cấu hình phục vụ SGLang | Kết quả Public LB / Đối chứng trên 10 jam games | Nhận định tài nguyên |
|---|---|---|---|
| **B19 (`Looks`, không `Lab`)** | `MAXREQ=2`, `CUDAGRAPH_MAXBS=2`, `MAMBA_CACHE=16` | Trung bình `0.380` qua 12 lượt đọc Public LB; tỷ số **7 thắng / 0 hòa / 3 thua (7/0/3)** trên 10 open jam games | Toàn bộ ngân sách KV-cache và 8 khe Mamba/yêu cầu phục vụ trực tiếp Actor và Coach |
| **B20 (`Looks + Lab`)** | `MAXREQ=4`, tranh chấp luồng nền thứ 3 (`LabWorker`) | Tỷ số **3 thắng / 0 hòa / 7 thua (3/0/7)** trên cùng 10 open jam games; tỷ lệ điểm trung bình nhân (geomean) chỉ đạt **`0.71`** so với B19 | Luồng nền thứ 3 làm tăng độ trễ đuôi của Fast Actor và chia nhỏ ngân sách trạng thái SSM/KV |

Trên mô hình kiến trúc lai Mamba/Transformer (`intel-qwen3.8-flash-next-w4a16-autoround` kèm bộ đoán trước MTP `albucino-qwen3-8-flash-next-drafter`), giảm `MAXREQ` từ `4` xuống `2` với `MAMBA_CACHE=16` và `CUDAGRAPH_MAXBS=2` cho phép giữ đầy đủ `8` khe trạng thái Mamba cho mỗi luồng đang chạy (tương ứng đúng hai luồng trực tuyến: Actor phản xạ nhanh và Coach lập kế hoạch nền), đồng thời tránh hiện tượng luồng phụ làm chậm nhịp 0.2 s của Actor trong các trò chơi thời gian thực.

### 1.2. Các dạng lỗi quỹ đạo tồn đọng sau v6.1

Phân tích nhật ký chạy thực tế trên hệ thống GGA cho thấy 6 điểm gãy rời rạc ở tầng giao tiếp Coach/Controller và tầng ánh xạ đầu vào:

1. **Mất bộ điều khiển khi Coach quên nhãn `CODE:`**: Coach đôi khi xuất trực tiếp khối mã `def control(s):` hợp lệ dưới `MODE: live` nhưng bỏ qua tiền tố `CODE:`, khiến `_ctl_advice` loại bỏ hoàn toàn dù mã có thể chạy tốt.
2. **Watchdog yên lặng cắt nhầm bộ điều khiển vừa khôi phục**: Sau khi bộ điều khiển bị dừng tạm thời (do chuyển cảnh thoáng qua hoặc chờ Coach) và được bật lại bằng `CODE: keep` hay `OURS_CTL_RESUME`, mốc thời gian lệnh cuối `last_t` đã cũ hơn 15 s; ngay khi `control(s)` trả chuỗi rỗng `''` để giữ trạng thái, watchdog so sánh `el - max(t0, last_t) > 15.0` và lập tức hủy bộ điều khiển.
3. **Vi phạm hợp đồng đầu vào trên trò chơi đơn phương thức**: Ở các trò chơi chỉ nhận bàn phím, chỉ nhận chuột, hoặc chỉ nhận phím `Space`, lệnh hỗn hợp như `hold d+Mouse 500 500` chứa thành phần bị cấm dẫn đến từ chối đầu vào hoặc sai hành vi, nhưng việc hủy cả câu lệnh lại làm mất luôn thao tác hợp lệ đi kèm.
4. **Kẹt đòn đánh cận chiến khi giữ phím tấn công**: Trong các trò chơi đối kháng/cận chiến kích hoạt theo sườn xung (edge-triggered), bộ điều khiển trả `hold d+j` liên tục giữ chặt phím tấn công `j` (hoặc chuột trái), khiến đòn đánh chỉ tung ra một lần đầu tiên thay vì lặp lại nhịp tấn công trong khi nhân vật di chuyển.
5. **Chờ ổn định dư thừa trên bàn chơi theo lượt có hoạt ảnh nhẹ**: Ở `MODE: turns`, khi nền hoặc giao diện có hoạt ảnh nhỏ với sai khác khung hình nằm trong khoảng $[\text{FROZEN\_EPS}, \text{TURN\_LIVE\_EPS}) = [0.004, 0.008)$, bộ đếm `turn_still` không bao giờ chạm ngưỡng `3`, buộc hệ thống luôn chờ trọn `TURN_SETTLE_MAX_S = 3.0 s` mỗi lượt dù bàn chơi thực tế đã tĩnh.
6. **Sai lệch gán nhãn hướng di chuyển trong `CtlTracker` / `s.me()`**: Trước `v7.0`, bộ theo dõi nhân vật nhận nguyên chuỗi lệnh thô `ran['cmd']` trong suốt 2.0 s kể từ lúc gửi. Với chuỗi lệnh nhiều bước đổi hướng (ví dụ `hold a 200; hold d 200; hold a 200`), mọi khung hình trong cửa sổ quan sát đều nhận chung một nhãn hướng tĩnh, làm giảm độ tương quan khi ước lượng vị trí nhân vật `s.me()`.

Ngoài 6 cơ chế trên, `v7.0` sửa hàm `ctl_trial` để trả về lỗi ngay tại khung hình mẫu đầu tiên gặp ngoại lệ (`if error: return error`), thay vì khởi tạo lại `shadow` và có nguy cơ che khuất lỗi nếu các khung hình sau không gặp ngoại lệ.

## 2. Mô hình hóa toán học các cơ chế mới và kiến trúc

### 2.1. Kiến trúc luồng xử lý Hybrid B19+

```mermaid
flowchart LR
    Obs["Observation (frame, el, info)"] --> Init["Per-game init: Contract + MeleePulse"]
    Init --> Route{"Active mode?"}
    Route -->|"Sample game (USE_SOLVERS)"| Solvers["4 Scripted Solvers"]
    Route -->|"CTL active"| Ctl["CtlStep: PendingPress + ResumeT + MeleePulse"]
    Route -->|"Turns mode"| Turn["TurnMode: TurnRace + SceneGuard + CalmSettle"]
    Route -->|"Live or Unstick"| Actor["Fast Actor (MAXREQ=2) + MenuRecovery"]
    Obs -->|"Async (MAXREQ=2)"| Coach["Background Coach (Looks, No Lab)"]
    Coach -->|"CODE or Unlabelled AST"| Swap["ctl_compile + ctl_trial + SafeCtlSwap"]
    Swap --> Ctl
    Ctl --> Filter["strict_contract_ops + Compiler"]
    Turn --> Filter
    Actor --> Filter
    Filter -->|"motion_steps + [t_obs, el]"| Window["movement_window -> CtlTracker / s.me()"]
    Filter --> Out["Action (sequence / skip)"]
```

### 2.2. Tích phân cửa sổ vận động chính xác (`OURS_MOTION_WINDOW`)

Khi `Compiler.compile` biên dịch một chương trình hành động thành danh sách bước thời gian, `v7.0` lưu chuỗi cặp $(d_i, K_i)$ vào `motion_steps`, trong đó $d_i \ge 0$ (tính bằng mili-giây) là thời lượng bước thứ $i$ và $K_i$ là tập phím nhấn. Gọi $s_i = \sum_{j < i} d_j$ và $e_i = s_i + d_i$ là biên trái và biên phải của bước thứ $i$ trên trục thời gian cục bộ kể từ thời điểm hành động thực sự bắt đầu $t_{\text{start}}$ (`entry['started']`, chỉ được đóng dấu khi hành động không bị từ chối và không có cờ `receipt['dropped']`).

Với hai mốc quan sát liên tiếp $[t_{\text{obs}}, t]$ (tương ứng `observed_from` và `el` tính bằng giây), cửa sổ chồng lấp theo mili-giây là:

$$t_{\text{lo}} = 1000\,(t_{\text{obs}} - t_{\text{start}}), \qquad t_{\text{hi}} = 1000\,(t - t_{\text{start}})$$

Gọi $\mathbf{u}_i = \text{ctl\_keys\_dir}(K_i) \in \mathbb{R}^2$ là vector đơn vị hướng di chuyển chuẩn hóa trên lưới tọa độ $0\text{..}999$ (trục $y$ hướng xuống; phím đối nhau tự triệt tiêu; trả $\mathbf{0}$ nếu không có phím phương hướng). Vector dịch chuyển kỳ vọng tích phân trên đoạn $[t_{\text{lo}}, t_{\text{hi}}]$ được định nghĩa bởi:

$$\mathbf{v} = (v_x, v_y) = \sum_{i} \max\!\bigl(0,\; \min(e_i, t_{\text{hi}}) - \max(s_i, t_{\text{lo}})\bigr)\,\mathbf{u}_i$$

Đặt cường độ cực đại theo chuẩn vô cùng $\text{peak} = \max(|v_x|, |v_y|)$. Nếu $\text{peak} < 15\text{ ms}$, cửa sổ quan sát không có tín hiệu di chuyển đủ rõ (trả `None`, ví dụ khi hành động đảo chiều đối xứng triệt tiêu nhau hoàn toàn). Ngược lại, tập nhãn hướng cấp cho `CtlTracker.update` gồm đúng các trục thỏa mãn điều kiện tỷ số ngưỡng:

$$\mathcal{A}(\mathbf{v}) = \bigl\{a \in \{+x, -x, +y, -y\} \;\big|\; v_a > 0.45\,\text{peak}\bigr\}$$

trong đó $+x, -x, +y, -y$ ánh xạ tương ứng tới `ArrowRight`, `ArrowLeft`, `ArrowDown`, `ArrowUp`. Ngưỡng tỷ số $0.45$ giữ nguyên chuyển động chéo ($\cos 45^\circ \approx 0.707 > 0.45$) nhưng loại bỏ nhiễu trục phụ do sai lệch lượng tử hóa khung hình.

### 2.3. Quy tắc dừng thích nghi trên bàn chơi tĩnh (`OURS_CALM_TURN_SETTLE`)

Trong chế độ theo lượt (`turn_hold = True`, không có bộ điều khiển hoạt động), sau khi thực thi nước đi của Coach và chờ tối thiểu $t_{\text{until}} = t_{\text{send}} + \hat{\tau}_{\text{lat}} + \tau_{\text{prog}} + \tau_{\text{settle}}$ (với $\tau_{\text{settle}} = 0.8\text{ s}$), hệ thống theo dõi sai khác khung hình trung bình $\text{active}_k \in [0, 1]$ tại mỗi bước quan sát $k$.

Biến đếm đuôi êm $q_k$ (`quiet_tail`) tiến hóa theo trạng thái:

$$q_k = \begin{cases} 0 & \text{nếu } \text{turn\_ops} \ne \varnothing \lor t_k < t_{\text{until}} \lor \Delta_k > \Delta_{\text{big}} \lor \text{refused}_k \lor \text{active}_k \ge \varepsilon_{\text{live}} \\ q_{k-1} + 1 & \text{nếu } \text{turn\_ops} = \varnothing \land t_k \ge t_{\text{until}} \land \neg \text{refused}_k \land \text{active}_k < \varepsilon_{\text{live}} \end{cases}$$

với $\Delta_{\text{big}} = 0.22$ (`BIG_CHANGE`) và $\varepsilon_{\text{live}} = 0.008$ (`TURN_LIVE_EPS`). Điều kiện kích hoạt yêu cầu Coach lập kế hoạch tiếp theo (`need_plan`) là:

$$\text{need\_plan}(t_k) = \mathbb{I}\!\bigl[\text{turn\_ops} = \varnothing \land t_k \ge t_{\text{until}}\bigr] \cdot \Bigl(\mathbb{I}\!\bigl[\text{turn\_still}_k \ge 3\bigr] \;\lor\; \mathbb{I}\!\bigl[t_k \ge t_{\text{until}} + 3.0\bigr] \;\lor\; \mathbb{I}\!\bigl[q_k \ge 4 \land t_k \ge t_{\text{until}} + 2.55\bigr]\Bigr)$$

Nhờ quy tắc phân nhánh này:
- Trên bàn chơi đứng im hoàn toàn ($\text{active}_k < \text{FROZEN\_EPS} = 0.004$), nhánh $\text{turn\_still}_k \ge 3$ kết thúc sớm như thiết kế gốc.
- Trên bàn chơi có hoạt ảnh nền nhẹ ($\text{active}_k \in [0.004, 0.008)$), 4 quan sát liên tiếp cho phép dừng sớm tại $t_{\text{until}} + 2.55\text{ s}$, rút ngắn $0.45\text{ s}$ mỗi lượt so với hạn trần $T_{\max} = 3.0\text{ s}$.
- Trên bàn chơi đang chuyển động mạnh ($\text{active}_k \ge 0.008$), $q_k$ bị đặt lại về $0$ và hệ thống bảo toàn nguyên vẹn trần `TURN_SETTLE_MAX_S = 3.0 s`.

### 2.4. Bất biến gia hạn của watchdog yên lặng (`OURS_CTL_RESUME_T`)

Đối với một bộ điều khiển đang chạy có mốc khởi tạo $t_0$, mốc gửi lệnh gần nhất $t_{\text{last}}$, và mốc khôi phục $t_{\text{resume}}$ (khởi tạo $t_{\text{resume}} = t_0$), điều kiện dừng do im lặng (khi `control(s)` trả chuỗi rỗng `''`) được định nghĩa bởi:

$$\Delta t_{\text{quiet}}(t) = t - \max(t_0, t_{\text{last}}, t_{\text{resume}}) > \tau_{\text{quiet}}, \qquad \tau_{\text{quiet}} = \begin{cases} 15.0\text{ s} & \text{nếu } \text{OURS\_CTL\_QUIET} = \text{True} \\ 5.0\text{ s} & \text{ngược lại} \end{cases}$$

Cơ chế cập nhật $t_{\text{resume}}$ tuân theo quy tắc bất biến gia hạn (renewal invariance):

$$t_{\text{resume}}^{(k+1)} = \begin{cases} t & \text{nếu chuyển trạng thái } (\text{on}=0 \to \text{on}=1) \text{ qua } \texttt{CODE: keep}\text{, mã trùng, hoặc auto-resume} \\ t_{\text{resume}}^{(k)} & \text{nếu gia hạn khi bộ điều khiển đang hoạt động } (\text{on}=1 \to \text{on}=1) \end{cases}$$

Tính bất biến này đảm bảo hai tính chất đối ngẫu: (i) một bộ điều khiển vừa được đánh thức sau thời gian tạm dừng lâu hơn 15 s có đủ cửa sổ 15 s mới để chờ thời cơ hành động, và (ii) một bộ điều khiển bị treo ngầm trả `''` liên tục không thể vô hạn hóa thời gian sống nhờ các gói `CODE: keep` định kỳ của Coach.

### 2.5. Phân rã dạng sóng xung cận chiến (`OURS_MELEE_PULSE`)

Hàm nhận diện `melee_buttons(info)` chỉ kích hoạt khi mô tả trò chơi khớp nhóm từ khóa cận chiến/đối kháng và đồng thời không chứa bất kỳ ràng buộc tài nguyên hoặc nạp đòn nào (`ammo`, `stamina`, `recharge`, `charge`, `energy`, `mana`, `durability`, hoặc cụm `hold/keep/charge ... attack/smash/punch/strike`), trích xuất tối đa bộ phím tấn công nhanh/nặng $K_{\text{atk}}$.

Trong `_ctl_step`, khi bộ điều khiển đang chạy hợp lệ (`mode == 'ctl'`, `ctl.on`, $\Delta \le 0.22$, không có `pending press`), bộ biến đổi `MeleePulse` theo dõi hành động giữ phím $s_{\text{hold}}$ có thời lượng $d_0 \ge 170\text{ ms}$ (các bước kế tiếp rỗng) và lưu mốc $t_{\text{hold}}$. Nếu hành động chứa phím tấn công thuộc $K_{\text{atk}}$ hoặc nút chuột trái `'left'`, chỉ dùng các phím di chuyển chuẩn cùng tối đa 3 phím nền $K_{\text{base}} = K \setminus K_{\text{atk}}$ ($|K_{\text{base}}| \le 3$), và thỏa điều kiện cửa sổ thời gian lẫn thời gian hồi:

$$t - t_{\text{hold}} \le 1.24\text{ s} \qquad \land \qquad t - t_{\text{last}} \ge 0.16\text{ s}$$

thì cả lệnh gửi mới lẫn khung hình `Action('skip')` ở trạng thái `(keep)` đều được thay thế bằng chuỗi 3 pha tuần tự:

$$\bigl(K_{\text{base}} \cup K_{\text{atk}},\; B,\; 100\text{ ms}\bigr) \;\longrightarrow\; \bigl(K_{\text{base}},\; \varnothing,\; 200\text{ ms}\bigr) \;\longrightarrow\; \bigl(\varnothing,\; \varnothing,\; 0\text{ ms}\bigr)$$

Cấu trúc $(100\text{ ms}, 200\text{ ms}, 0\text{ ms})$ tạo sườn xuống rõ ràng sau 100 ms để trò chơi nhận diện lần nhả phím đánh, duy trì di chuyển liên tục trong 200 ms tiếp theo bằng tập phím nền $K_{\text{base}}$, và kết thúc sạch trạng thái giữ tại 0 ms mà không làm đứt nhịp di chuyển của nhân vật.

### 2.6. Khôi phục bộ điều khiển thiếu nhãn (`OURS_CTL_UNLABELLED`) và lọc hợp đồng đầu vào (`OURS_INPUT_CONTRACT`)

- **Ràng buộc AST của `ctl_reply_payload`**: Nếu phản hồi Coach có nhãn `CODE:`, hành vi giữ nguyên tuyệt đối. Nếu không có `CODE:`, hệ thống chỉ cứu khi `MODE:` vắng mặt hoặc chỉ xuất hiện duy nhất một dòng `MODE:` thuộc nhóm `live`/`ctl`/`real-time` (từ chối tuyệt đối khi `MODE: turns`). Nếu có rào mã, bắt buộc tồn tại đúng một khối rào (`len(fences) == 1` và `count('```') == 2`), không có định nghĩa `def control(` nằm ngoài rào, độ dài phần thân sau khử thụt lề thỏa $0 < L \le 2 \cdot \text{CTL\_SRC\_MAX} = 6000$ ký tự. Phân tích cú pháp bằng `ast.parse` phải xác nhận chính xác một `FunctionDef` cấp cao nhất tên `control` và tổng số định nghĩa `control` (kể cả lồng nhau hoặc `AsyncFunctionDef`) đúng bằng 1. Mã cứu được vẫn bắt buộc đi qua đủ ba cửa ải `ctl_compile`, `ctl_trial` và `OURS_SAFE_CTL_SWAP`.
- **Chiếu bảo toàn thành phần hợp lệ của `strict_contract_ops`**: Hợp đồng `strict_control_contract(controls)` chỉ nhận diện ràng buộc toàn cục tường minh (`'space'`, `'keyboard'`, `'mouse'`) và chủ động tắt về `''` nếu văn bản có mệnh đề ngoại lệ (`except`/`unless`) hoặc xuất hiện đồng thời hai phương thức mâu thuẫn. Khi áp dụng trong `_send` và `_turn_advice`, hàm lọc loại bỏ thao tác bị cấm nhưng giữ lại thành phần hợp lệ trong lệnh hỗn hợp: với `'keyboard'`, `hold d+Mouse 500 500` được rút gọn thành `hold d` (`buttons=[], xy=None`); với `'mouse'`, lệnh `hold` chỉ còn tọa độ con trỏ `xy` sau khi xóa phím bàn phím sẽ chuyển thành `move` (tránh biến thành thao tác click ngoài ý muốn), còn `scroll` chỉ giữ lại khi schema công cụ hỗ trợ cuộn gốc.

## 3. Chi tiết triển khai và bảng cờ tính năng

### 3.1. Cấu hình suy luận SGLang và siêu dữ liệu Kaggle

Từ [gga-v7-b19-plus.ipynb](gga-v7-b19-plus.ipynb) (Cell 4) và [kernel-metadata.json](kernel-metadata.json):

| Tham số | Giá trị trong v7.0 | Vai trò |
|---|---|---|
| Mô hình mục tiêu | `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` | Mô hình nền AutoRound INT4 phục vụ Actor và Coach |
| Mô hình đoán trước | `dfranzen/albucino-qwen3-8-flash-next-drafter` | MTP speculative decoding (`SPEC_STEPS=3`, `FRSPEC=True`) |
| `MAXREQ` / `CUDAGRAPH_MAXBS` | `2` / `2` | Cấu hình B19 sạch: đúng 2 luồng trực tuyến (Actor + Coach) |
| `MAMBA_CACHE` | `16` | 8 khe trạng thái Mamba cho mỗi yêu cầu đang chạy |
| `CTX` / `CHUNK` / `MAX_PREFILL` | `65536` / `8192` / `16384` | Đáp ứng hội thoại Coach giữ trạng thái (trim tại `44000` token) |
| `MEMFRAC` / `KVDTYPE` / `SSM_DTYPE` | `0.94` / `fp8_e4m3` / `bfloat16` | Tối ưu băng thông VRAM trên `NvidiaRtxPro6000` |
| `USE_SOLVERS` / `FULL_COMMIT` | `True` / `False` | Chế độ Hybrid (4 sample solvers + Generalist); fast commit không bật SGLang khi `RERUN=False` |

### 3.2. Bảng cờ tính năng đầy đủ trong `QwenAgent`

| Cờ tính năng | Nhóm phiên bản | Mặc định | Tóm tắt chức năng và bộ đếm `OURS_STATS` |
|---|---|---|---|
| `OURS_CTL_UNLABELLED` | **v7.0 (mới)** | `True` | Khôi phục duy nhất một hàm `def control(s)` thiếu nhãn `CODE:` bằng AST (`ctl_unlabelled_rescued`) |
| `OURS_CTL_RESUME_T` | **v7.0 (mới)** | `True` | Neo watchdog yên lặng vào `resume_t` thực tế, bất biến khi gia hạn đang chạy |
| `OURS_INPUT_CONTRACT` | **v7.0 (mới)** | `True` | Lọc đầu vào vi phạm hợp đồng toàn cục, bảo toàn phần hợp lệ (`contract_filtered`) |
| `OURS_MELEE_PULSE` | **v7.0 (mới)** | `True` | Nhả xung đánh cận chiến 100 ms / 200 ms / 0 ms giữ hướng di chuyển (`melee_pulse_fires`) |
| `OURS_CALM_TURN_SETTLE` | **v7.0 (mới)** | `True` | Dừng sớm 2.55 s trên bàn chơi tĩnh (`quiet_tail >= 4`, `active < 0.008`), giữ 3.0 s khi hoạt động (`calm_turn_early`) |
| `OURS_MOTION_WINDOW` | **v7.0 (mới)** | `True` | Tích phân chồng lấp phím di chuyển theo đoạn `[observed_from, el]` cho `CtlTracker` / `s.me()` |
| `OURS_SAFE_CTL_SWAP` | v6.0 (kế thừa) | `True` | Thử nghiệm bộ điều khiển thay thế trên khung hình live `ctl_vnow` trước khi thay (`ctl_swap_blocked`) |
| `OURS_TURN_RACE` | v6.0 (kế thừa) | `True` | Chặn click trễ của Coach nếu Actor đã click cùng vùng bán kính 14 (`turn_race_blocked`) |
| `OURS_MENU_RECOVERY` | v6.0 (kế thừa) | `True` | Xóa ghi chú menu cũ có chọn lọc, phát hiện vòng lặp A-B-A-B đứng hình, thử phím thay thế sau 3 lần thất bại (`menu_alt_used`, `menu_notes_wiped`) |
| `OURS_CTL_PENDING_PRESS` | v6.1 (kế thừa) | `True` | Bảo vệ phím/nút sắp nhấn trong vòng `<= 0.6 s` của chuỗi `sequence` đang chạy (`ctl_pending_press`) |
| `OURS_TURN_SCENE_GUARD` | v6.1 (kế thừa) | `True` | Hủy `turn_ops` chờ sẵn khi `delta > BIG_CHANGE = 0.22` (`turn_scene_dropped`) |
| `OURS_LOOKS` | B19 (nền) | `True` | Theo dõi đối tượng theo ngoại hình (`LOOK_SIDE=400`, `LOOK_KEEP=0.50`, `LOOK_OUT=0.15`) |
| `OURS_DIGIT_KEYS` | B19 (nền) | `True` | Ánh xạ chữ số đơn sau `tap`/`hold` thành `Digit1`..`Digit9` thay vì số lần lặp |
| `OURS_FIELDS` / `OURS_REFLECT` | B19 (nền) | `True` | Cứu trường định dạng markdown và lưu nhật ký phản chiếu `REFLECT` (`fields_rescued`, `reflect`) |
| `OURS_CTL_RESUME` / `OURS_CTL_QUIET` | B19 (nền) | `True` | Tự động bật lại bộ điều khiển sau chớp sáng (`ctl_resume`) và kéo dài ngưỡng yên lặng lên `15.0 s` |
| `OURS_START_CAP` / `OURS_STALL_FRAME` | B19 (nền) | `True` | Giới hạn bước khởi động và phát hiện khung hình đứng hình |

### 3.3. Bộ kiểm thử 12 đơn vị nhúng và kiểm thử đầu-cuối

Notebook nhúng sẵn hàm `_run_v7_unit_tests()` (tự động chạy mỗi lần commit khi `RERUN=False`) gồm 12 kiểm thử đơn vị phủ toàn bộ tham số B19 và các cờ tính năng, kết hợp với 7 kịch bản end-to-end và red-green flag toggle trong [test_v7_offline.py](test_v7_offline.py):

1. **Test 1 (B19 CFG và `OURS_DIGIT_KEYS`)**: Xác nhận `MAXREQ == 2`, `MAMBA_CACHE == 16`, `CUDAGRAPH_MAXBS == 2`, phân tích `tap 4 2 -> Digit4`.
2. **Test 2 (`OURS_FIELDS` và `OURS_REFLECT`)**: Cứu trường markdown `**screen**`, `**reflect**` vào `notes` và `reflections`.
3. **Test 3 (`OURS_LOOKS`)**: Học hộp ngoại hình `player` và định vị lại qua `st.see('player')` trong sai số 40 đơn vị lưới.
4. **Test 4 (`OURS_CTL_UNLABELLED` và `OURS_SAFE_CTL_SWAP`)**: Cứu `def control(s)` thiếu `CODE:` dưới `MODE: live`, từ chối dưới `MODE: turns`, và chặn bộ điều khiển lỗi `1 / 0` trên `ctl_vnow`.
5. **Test 5 (`OURS_CTL_RESUME_T`)**: Xác nhận `resume_t = 30.0` khi khôi phục, không bị watchdog cắt ở `32.0 s` dù `last_t = 5.0`, và giữ nguyên `resume_t = 30.0` khi gia hạn lúc đang chạy ở `40.0 s`.
6. **Test 6 (`OURS_INPUT_CONTRACT`)**: Kiểm chứng nhận diện `keyboard`/`mouse`/`space`, bỏ qua câu có `except` hay hai phương thức, giữ `d` trong `hold d+Mouse 500 500`, chuyển `hold` chuột có `xy` thành `move`, và loại bỏ `ACT` chuột sai hợp đồng trong `_turn_advice`.
7. **Test 7 (`OURS_MELEE_PULSE`)**: Kiểm chứng `melee_buttons` nhận diện `('j', 'k')`, loại trừ trò chơi `stamina` và `charge`, và xác nhận chuỗi đầu ra `(100 ms, 200 ms, 0 ms)` cho cả lần gọi đầu và khung `(keep)`.
8. **Test 8 (`OURS_MOTION_WINDOW`)**: Kiểm chứng `movement_window` trên chuỗi đổi hướng `[(200, 'a'), (200, 'd'), (100, '')]` trả `ArrowLeft`, `ArrowRight`, `None` đúng từng đoạn và kiểm tra `Compiler` ghi `motion_steps`.
9. **Test 9 (`OURS_CALM_TURN_SETTLE`)**: Kiểm chứng đặt lại `quiet_tail = 0` khi `active = 0.015 >= 0.008` và kích hoạt dừng sớm ở `12.60 s >= 10.0 + 2.55` sau 4 quan sát êm.
10. **Test 10 (`OURS_TURN_RACE`)**: Kiểm chứng 12 trường hợp biên của `_turn_already_played` (tọa độ gần/xa, khung crop `box`, thay đổi điểm ảnh cục bộ, `dblclick`/`rclick`, `live` mode) và đặt lại trạng thái ở `reset_game()`.
11. **Test 11 (`OURS_MENU_RECOVERY`)**: Kiểm chứng phát hiện vòng lặp A-B-A-B trên màn hình đóng băng, tắt phát hiện khi `active = 0.05`, và gợi ý `'tap Enter'` qua `menu_alternative`.
12. **Test 12 (`OURS_CTL_PENDING_PRESS` và `Dispatch`)**: Xác nhận `_pending_press` giữ chuỗi khi còn phím `Space` ở khung `206` trong cửa sổ `0.6 s`, không giữ khi chỉ còn bước nhả rỗng, và định tuyến đúng trò chơi mẫu (`asteroid_capitalist`) so với trò chơi ẩn (`None`).

Bộ [test_v7_offline.py](test_v7_offline.py) bổ sung kiểm thử trực tiếp qua vòng lặp `QwenAgent.step()` (xác nhận không tồn tại `LAB_ON`/`LabWorker`, bật/tắt cờ red-green cho `OURS_CALM_TURN_SETTLE` và `OURS_CTL_UNLABELLED`, kiểm thử đầu-cuối cho hợp đồng đầu vào, `MeleePulse`, `movement_window` với `ctl_track.update` spy, và `OURS_CTL_RESUME` sau khung chớp sáng).

## 4. Trạng thái kiểm thử, giả thuyết kỳ vọng và hạn chế

### 4.1. Phân tách mức độ bằng chứng hiện tại

- **Đã quan sát (`Observed`)**:
  - **Kiểm thử ngoại tuyến cục bộ**: Thực thi `python3 notebooks/v7-b19-plus/test_v7_offline.py` trong môi trường hiện tại trả mã thoát `0`, vượt qua toàn bộ 12 unit test nhúng trong notebook và 7 kịch bản end-to-end / red-green (`ALL 12 v7.0 OFFLINE UNIT TESTS PASSED!` và `ALL v7.0 END-TO-END & RED-GREEN TESTS PASSED!`).
  - **Commit trên Kaggle (`NvidiaRtxPro6000`)**: Bản `v7.0` (`nguyendanglong0708/gga-v7-0-hybrid-b19-generalist-agent`) hoàn tất fast commit trong **127 giây** với **12/12 unit test đạt PASS** trực tiếp trên hạ tầng Kaggle.
  - **Mốc đối chứng liền trước**: Phiên bản `v6.1` (`v6-hybrid-looks-lab`, chạy B20 + `LabWorker` với `MAXREQ=4`) đã ghi nhận **`0.410` Public LB**.
- **Chưa có dữ liệu (`Unknown`)**:
  - **Điểm Public LB của `v7.0`**: Đang chờ kết quả chấm (pending). Chưa có số liệu thực nghiệm trực tiếp xác nhận chênh lệch điểm giữa `v7.0` (B19+ không `Lab`) và `v6.1` (`0.410` Public LB) trên tập trò chơi ẩn của Kaggle.
  - **Độ trễ SGLang thực tế khi `RERUN=True`**: Vì bản fast commit đặt `FULL_COMMIT = False`, quá trình khởi chạy SGLang thực tế của `v7.0` chỉ được kiểm chứng ở lần chấm ẩn; tuy nhiên cấu hình `CFG` giữ nguyên bộ tham số B19 đã hoạt động ổn định trước đó.

### 4.2. Giả thuyết kỳ vọng và hạn chế

- **Giả thuyết kỳ vọng cho `v7.0`**: Loại bỏ tranh chấp luồng nền `LabWorker` giúp giảm độ trễ phản hồi của Fast Actor trong trò chơi hành động tốc độ cao, trong khi 6 bản vá nhắm trực tiếp vào các điểm rơi điểm số đã thấy trên quỹ đạo (mất controller thiếu nhãn `CODE:`, watchdog cắt nhầm sau resume, lệnh hỗn hợp sai hợp đồng, kẹt phím cận chiến, trễ lượt trên bàn chơi hoạt ảnh nhẹ, và nhiễu nhãn hướng trong `s.me()`). Nếu giả thuyết này đúng trên tập ẩn, `v7.0` kỳ vọng cải thiện vượt mốc `0.410` của `v6.1`.
- **Hạn chế và đánh đổi cần theo dõi**:
  - **Phụ thuộc mẫu biểu thức chính quy (regex)**: Cả `strict_control_contract` và `melee_buttons` đều vận hành theo luật bảo thủ trên văn bản `info['description']` và `info['controls']`. Thiết kế bảo thủ hạn chế kích hoạt nhầm (false positive), nhưng có thể bỏ sót trò chơi mô tả bằng cách diễn đạt không chuẩn (false negative).
  - **Không còn thí nghiệm tự động `LabWorker`**: Trên một số ít trò chơi yêu cầu tinh chỉnh tham số bộ điều khiển qua nhiều lần thử lặp, việc bỏ `LabWorker` đặt toàn bộ gánh nặng sửa lỗi mã lên vòng lặp phản hồi 6 s của Background Coach (thông qua `CONTROLLER` trace và `ctl_note`).
  - **Ràng buộc hình học `MeleePulse`**: Hiện chỉ áp dụng cho các thao tác có tối đa 3 phím nền và nút chuột trái; các trò chơi cận chiến dùng chuột phải hoặc phím chức năng ngoài danh sách chuẩn sẽ không kích hoạt xung nhả.

### 4.3. Hướng thử nghiệm tiếp theo (`v7.1` và chuyển dịch sang Qwen4)

1. **Đánh giá đối chứng sau khi có điểm Public LB `v7.0`**: Nếu `v7.0` vượt `0.410`, cố định B19 (`MAXREQ=2`) làm nền mặc định cho nhánh `v7.1`; nếu giảm điểm, phân tích tương tác giữa việc bỏ `LabWorker` với từng nhóm trò chơi để quyết định giữ 6 bản vá trên nền B19 hay thử nghiệm bật lại cơ chế tinh chỉnh nhẹ không tranh chấp Actor.
2. **Tinh chỉnh `v7.1` dựa trên thống kê `OURS_STATS`**: Thu thập tần suất kích hoạt thực tế của các bộ đếm mới (`ctl_unlabelled_rescued`, `contract_filtered`, `melee_pulse_fires`, `calm_turn_early`) khi chạy smoke test hoặc đánh giá nội bộ để loại bỏ cơ chế không đóng góp hoặc mở rộng mẫu nhận diện còn thiếu.
3. **Nâng cấp xương sống mô hình (nhánh Qwen4)**: Tách bạch cải tiến hệ thống tác tử (tầng `QwenAgent` và 6 bản vá `v7.0` độc lập mô hình) khỏi tầng suy luận SGLang, cho phép kiểm chứng trực tiếp mô hình nền thế hệ mới (Qwen4) trên cùng giao diện `Agent` và cùng bộ kiểm thử ngoại tuyến 12 đơn vị mà không trộn lẫn biến nhiễu kiến trúc.
