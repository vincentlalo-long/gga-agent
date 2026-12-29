# Phiên bản v6 và v6.1: Hybrid B20+ (Solvers, Looks, LabWorker và Bảo vệ Đồng bộ)

Tài liệu kỹ thuật cho hệ thống tác tử chơi game tổng quát **v6 (`0.389` Public LB)** và bản tinh chỉnh **v6.1 (`0.410` Public LB)** trong cuộc thi Kaggle Generalist Gaming Agent (GGA, giao thức `gga.protocol` v1.3). Hệ thống kế thừa nền tảng Qwen3.8-Flash-Next phục vụ qua SGLang trên GPU NVIDIA RTX Pro 6000 (96 GB VRAM, kiến trúc Blackwell SM120, ngoại tuyến hoàn toàn) và kết hợp kiến trúc lai bốn tầng: bộ giải pixel cho bốn trò chơi mẫu (`USE_SOLVERS = True`), bảy bản vá lõi từ dòng B2, bộ theo dõi đối tượng theo ngoại hình `Looks`, luồng kiểm thử mô phỏng `LabWorker`, cùng các cơ chế bảo vệ đồng bộ trạng thái giữa Actor, Coach và Controller.

## 1. Đặt vấn đề và tiến hóa từ v5 lên v6 / v6.1

### 1.1. Phân rã điểm Public LB và bài toán phương sai

Bảng xếp hạng công khai của GGA đánh giá tác tử trên $16$ trò chơi trong một lần chạy kéo dài tối đa $9$ giờ ($10$ phút mỗi trò chơi), gồm $4$ trò chơi mẫu công khai (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`) và $12$ trò chơi ẩn:

$$\text{LB}_{\text{pub}} = \frac{4}{16}\bar{s}_{\text{sample}} + \frac{12}{16}\bar{s}_{\text{hidden}}$$

Trong khi đó, Private LB đánh giá trên $16$ trò chơi ẩn hoàn toàn khác ($\frac{0}{16}$ trò chơi mẫu). Ở phiên bản `v5` (`notebooks/v5-pure-ozertuu/`, Pure Generalist không dùng bộ giải mẫu), tác tử chỉ đạt `0.189` Public LB. Đồng thời, thống kê thực nghiệm của cộng đồng (`goodpjw2008`, $68$ lượt nộp trên $19$ biến thể nhỏ của nhánh `ozertuu v21` có bộ giải mẫu) cho thấy điểm trung bình chỉ đạt $\mu = 0.362$ với độ lệch chuẩn thực nghiệm $\sigma \approx 0.020$ (giá trị đo $0.019$, khoảng $80\%$ rơi vào $[0.341, 0.384]$, $p = 0.64$). Điều này chứng tỏ hai hệ quả quan trọng:

1. Chỉ gắn lại $4$ bộ giải mẫu lên nền `v5` sẽ tạo sàn xấp xỉ $0.24$ đến $0.25$ từ phần $\frac{4}{16}\bar{s}_{\text{sample}}$ và kỳ vọng tổng quanh $0.365$, chưa đủ để vượt ngưỡng $0.40$ một cách có cơ sở.
2. Để nâng thực chất $\bar{s}_{\text{hidden}}$ (quyết định cả Public LB lẫn Private LB), cần giải quyết trực tiếp bốn nút thắt cấu trúc của kiến trúc Actor / Coach / Controller trên trò chơi ẩn.

### 1.2. Các nút thắt cấu trúc và hướng nâng cấp của v6 và v6.1

- **Controller 5 Hz bị "mù" đối tượng**: Trên trò chơi thực tế, phép dò chuyển động tương quan phím `s.me()` thường thất bại và phép lọc màu đơn sắc `s.find()` dễ dính nền. Phiên bản `v6` tích hợp bộ theo dõi ngoại hình `Looks` (`OURS_LOOKS = True`), biến các hộp biên `OBJECTS:` do Coach chỉ định thành mô hình biểu đồ màu phân biệt kết hợp so khớp mẫu đa hướng (`s.see` và `s.all`).
- **Controller viết mù từ một ảnh đơn lẻ gây lãng phí thời gian chơi**: Coach sinh mã Python `control(s)` mà không chạy thử, dễ phát sinh lỗi thực thi hoặc truy vấn rỗng. Phiên bản `v6` mở luồng suy luận bất đồng bộ thứ ba `LabWorker` (`LAB_ON = True`, SGLang `MAXREQ = 4`, `MAMBA_CACHE = 32`) nối với tiến trình phụ cô lập `lab_worker.py` để phân tích và chạy phát lại trên bản ghi $30$ giây gần nhất khi điểm bị chững ít nhất $25.0$ giây.
- **Xung đột đồng bộ và lỗi biên trong đa luồng**: Khi Actor, Coach và Lab cùng vận hành bất đồng bộ, phát sinh bốn lỗi thực tế: (i) Coach hồi đáp trễ ghi đè hoặc tắt mất controller vừa được Lab kiểm chứng; (ii) vòng lặp Lab kích hoạt liên tục trên trò chơi không đọc được điểm số (`SCORE: ?`); (iii) cú nhấp chuột trễ của Coach trong chế độ theo lượt (`MODE: turns`) hủy ngược thao tác bật/tắt ô vừa được Actor thực hiện (`Turn-Race`); và (iv) vòng lặp `A-B-A-B` trên màn hình đóng băng hoặc ghi chú menu cũ còn sót lại sau khi đã vào màn chơi. `v6` xử lý toàn bộ bằng khóa sở hữu `LAB_PROTECT_S = 12.0`, thời gian chờ thích ứng, `OURS_SAFE_CTL_SWAP`, `OURS_TURN_RACE` và `OURS_MENU_RECOVERY`.
- **Tinh chỉnh vi mô ở `v6.1`**: Sau khi `v6` đạt `0.389` trên Public LB, `v6.1` khắc phục thêm bốn điểm rơi hiệu năng đo được trong chuỗi hành động: (i) controller 5 Hz tự hủy lệnh nhấn phím/chuột trong chuỗi `sequence` chưa kịp kích hoạt (`OURS_CTL_PENDING_PRESS`); (ii) hàng đợi `turn_ops` còn tồn đọng bấm nhầm sang màn hình mới sau `BIG_CHANGE` (`OURS_TURN_SCENE_GUARD`); (iii) `Lab._round` lùi lịch sử hội thoại khi có ngoại lệ hoặc hủy epoch thay vì cắt cụt phản hồi vòng hợp lệ; và (iv) rút ngắn `TURN_SETTLE_MAX_S` từ $3.0$ giây xuống $2.5$ giây để tăng nhịp chơi theo lượt.

## 2. Mô hình hóa toán học và kiến trúc hệ thống

### 2.1. Kiến trúc tổng thể và luồng điều khiển

```mermaid
flowchart LR
    OBS["Observation (20 FPS, grid 200ms)"] --> DISP["Dispatch (USE_SOLVERS)"]
    DISP -->|"4 game mau"| SOLV["Pixel Solvers (4 bo giai)"]
    DISP -->|"Game an"| START["StartStepAgent (OURS_START_CAP)"]
    START -->|"Man hinh cho"| PROBE["Menu Probe"]
    START -->|"Vao game"| V6["QwenAgent v6 / v6.1"]
    V6 --> CTL["Controller 5 Hz (Looks + Pending-Press)"]
    V6 --> TURN["Turn Mode (Turn-Race + Scene Guard)"]
    V6 --> ACT["Fast Actor (Slot 1, 0.25s)"]
    V6 --> COACH["Async Coach (Slot 2, 64k ctx)"]
    V6 --> LAB["Async LabWorker (Slot 3, lab_worker.py)"]
    COACH -->|"OBJECTS + CODE (Safe Swap)"| CTL
    LAB -->|"Replay OK + LAB_PROTECT_S=12s"| CTL
```

### 2.2. Mô hình hóa bộ theo dõi ngoại hình `Looks` (`s.see` và `s.all`)

Khung hình trò chơi sau khi cắt vùng hoạt động (`fbox`) được thu nhỏ sao cho cạnh lớn nhất không vượt quá $\text{LOOK\_SIDE} = 400$ pixel bằng phép lấy trung bình hộp (`BOX`). Khi Coach hoặc Lab cung cấp hộp biên chuẩn hóa $(x, y, w, h)$ trên lưới $[0, 999]$, `Look` quy đổi sang tọa độ pixel $(x_0, y_0, W_b, H_b)$ với ràng buộc $\text{LOOK\_MIN} = 6$ pixel và tỷ lệ tối đa $\text{LOOK\_MAX} = 0.45$ kích thước ảnh.

**Biểu đồ màu phân biệt 3D (Discriminative Color Histogram)**: Mỗi điểm ảnh RGB được lượng tử hóa về không gian $16 \times 16 \times 16$ bin bằng phép dịch bit $q_c = \lfloor I_c / 16 \rfloor$ ($c \in \{R, G, B\}$). Biểu đồ đếm $h \in \mathbb{R}^{16 \times 16 \times 16}$ được làm mịn lần lượt dọc ba trục màu bằng nhân tích chập rời rạc $\left[\frac{1}{4}, \frac{2}{4}, \frac{1}{4}\right]$ để kháng nhiễu nén JPEG. Gọi $B$ là tập pixel trong hộp biên, $O \subseteq B$ là tập pixel thuộc đối tượng (loại bỏ pixel tĩnh nếu có ít nhất $\max(8, 0.25|B|)$ pixel động trong $B$), và $R_{\text{near}}$ là vành đai lân cận quanh $B$ với biên đệm $m = \max(4, \lfloor W_b/2 \rfloor, \lfloor H_b/2 \rfloor)$. Sau khi chuẩn hóa phân phối $\hat{h}_{\text{in}}, \hat{h}_{\text{out}}, \hat{h}_{\text{ring}}$, độ nổi bật cục bộ so với nền gần và bảng tra cứu độ phân biệt màu $\text{LUT}$ được định nghĩa:

$$\text{stands\_out} = 1 - \sum_{b \in \{0,\dots,15\}^3} \min\!\left(\hat{h}_{\text{in}}(b),\, \hat{h}_{\text{ring}}(b)\right)$$

$$\text{LUT}(b) = \frac{\hat{h}_{\text{in}}(b)}{\hat{h}_{\text{in}}(b) + 4.0\,\hat{h}_{\text{out}}(b) + 10^{-6}}$$

Nếu $\text{stands\_out} < \text{LOOK\_OUT} = 0.15$, hộp biên bị loại là nền rỗng (`'empty'`). Tại mỗi khung hình mới kích thước $(H, W)$, bản đồ xác suất màu $p(u, v) = \text{LUT}(q(u, v))$ (đặt bằng $0$ trên mặt nạ tĩnh nếu đối tượng không cố định) được tính tổng cửa sổ $W_b \times H_b$ trong độ phức tạp $O(HW)$ nhờ ảnh tích phân 2D $I$, cho phản hồi màu chuẩn hóa theo giá trị tham chiếu ban đầu $r_{\text{ref}} = \max(10^{-6}, C_0(x_c, y_c))$:

$$C(x, y) = \frac{1}{W_b H_b} \sum_{u,v \in \text{Box}(x, y)} p(u, v), \qquad s_{\text{col}}(x, y) = \min\!\left(1.0,\, \frac{C(x, y)}{r_{\text{ref}}}\right)$$

**Ràng buộc liên tục không gian và so khớp mẫu đa hướng**: Với truy vấn đơn mục tiêu `s.see`, nếu đối tượng được nhìn thấy cách đó $\Delta t_{\text{gone}} < 3.0$ giây tại $(x_{\text{prev}}, y_{\text{prev}})$, bản đồ điểm chịu phạt khoảng cách chuẩn hóa:

$$s(x, y) = s_{\text{col}}(x, y) - \lambda \min\!\left(1.0,\, \frac{1}{0.3}\sqrt{\left(\frac{x - x_{\text{prev}}}{W}\right)^2 + \left(\frac{y - y_{\text{prev}}}{H}\right)^2}\right)$$

trong đó $(\lambda, \tau_{\text{keep}}) = (0.5, 0.38)$ khi $\Delta t_{\text{gone}} < 1.0$ giây và $(0.25, 0.50)$ khi $\Delta t_{\text{gone}} \ge 1.0$ giây (còn `s.all` đặt $\text{near} = \text{None}$ và $\tau_{\text{keep}} = \text{LOOK\_KEEP} = 0.50$). Tập mẫu $\mathcal{T}$ gồm ảnh gốc `patch`, ảnh lật ngang `patch[:, ::-1]`, và khi `LOOK_ROT = True` với tỷ lệ khung $0.5 < W_b / H_b < 2$ sẽ bổ sung thêm ba phép xoay $90^\circ$ ($k \in \{1, 3, 2\}$, co giãn lại về $(W_b, H_b)$ khi cần). Với mỗi ứng viên đỉnh cục bộ vượt $0.8\,\tau_{\text{keep}}$ (sau triệt cực đại cục bộ bán kính $r_x = \max(2, \lfloor 2W_b/3 \rfloor)$, $r_y = \max(2, \lfloor 2H_b/3 \rfloor)$), `Look._pattern` tìm tương quan chéo chuẩn hóa `TM_CCOEFF_NORMED` tốt nhất $t^*$ trên vùng lân cận biên $m_p = 3 + \max(W_b, H_b)//3$ và tổng hợp điểm cuối:

$$t^* = \max_{T \in \mathcal{T}} \max_{(p_x, p_y) \in \text{ROI}} \text{NCC}(\text{ROI}, T)(p_x, p_y), \qquad v = 0.6\,s(x, y) + 0.4\,t^*$$

Nếu $t^* > 0.6$, tâm đối tượng được hiệu chỉnh về tọa độ mẫu $(t_x^*, t_y^*)$; ứng viên được giữ khi $v \ge \tau_{\text{keep}}$ và cách các ứng viên đã chọn quá $W_b/2$ hoặc $H_b/2$.

### 2.3. Bộ lọc không gian và cường độ cho `Turn-Race` (`_turn_already_played`)

Trong trò chơi theo lượt, Coach tính toán bất đồng bộ từ ảnh chụp $S_{\text{plan}}$ tại thời điểm gửi yêu cầu $t_{\text{plan}}$. Trong lúc chờ Coach, Fast Actor có thể đã nhấp vào một ô bật/tắt; nếu Coach trả về cùng cú nhấp đó ở `MODE: turns`, tác tử sẽ vô tình tắt ngược lựa chọn vừa mở. Bộ lọc `OURS_TURN_RACE` chặn cú nhấp trễ khi đề xuất của Coach là một lệnh `click` đơn tại $(x, y)$ trên lưới $[0, 999]$ và hành động hoàn tất gần nhất sau $t_{\text{plan}}$ là một lệnh `click` đơn của Actor (`source == 'act'`) dùng cùng nút chuột tại $(u, v)$ thỏa mãn điều kiện bán kính Euclid:

$$(x - u)^2 + (y - v)^2 \le 14^2$$

Tọa độ $(x, y)$ trong khung cắt $(l, t, r, b)$ trên ảnh gốc $(W, H)$ được ánh xạ về ảnh thu nhỏ $96 \times 54$ (`prev_small`, `plan_view`):

$$c_x = \left\lfloor \frac{\big(l + (r - l)\cdot x / 1000\big)\cdot 96}{W} \right\rfloor, \qquad c_y = \left\lfloor \frac{\big(t + (b - t)\cdot y / 1000\big)\cdot 54}{H} \right\rfloor$$

Đặt bản đồ chênh lệch tuyệt đối $D = |S_{\text{prev}} - S_{\text{plan}}|$ và mảnh cục bộ kích thước tối đa $5 \times 5$ quanh tâm $(c_x, c_y)$ là $P = D[\max(0, c_y - 2):c_y + 3,\, \max(0, c_x - 2):c_x + 3]$. Cú nhấp bị coi là đã được thực thi và bị hủy bỏ (`turn_ops = None`, `turn_until = last_elapsed`) khi đồng thời thỏa mãn ngưỡng mật độ và độ tương phản cục bộ so với nền:

$$\sum_{(i,j) \in P} \mathbb{I}(P_{i,j} > 0.12) \ge 4 \quad \land \quad \bar{P} > 0.06 + 3\bar{D}$$

Điều kiện $\bar{P} > 0.06 + 3\bar{D}$ loại trừ trường hợp thay đổi toàn màn hình hoặc nhiễu HUD làm kích hoạt nhầm.

### 2.4. Giao thức thời gian chờ thích ứng và quyền sở hữu giữa Coach và `LabWorker`

Điều kiện kích hoạt vòng phân tích mới `_lab_due(t)` yêu cầu đồng thời: không trong `turn_hold`, đã có `notes`, không ở màn hình menu, bộ đệm ghi hình đạt $|\mathcal{R}_{\text{lab}}| \ge \text{LAB\_MIN\_FRAMES} = 25$ (trên sức chứa `LAB_REC = 150` tương đương $30$ giây ở $5$ Hz), khoảng cách từ vòng trước $t - t_{\text{lab}} \ge \text{LAB\_GAP\_S} = 5.0$ giây, điểm số không tăng trong $t - t_{\text{rise}} \ge \text{LAB\_STALL\_S} = 25.0$ giây, và đã qua mốc mở khóa thích ứng $t \ge t_{\text{next\_ok}}$.

Thay vì dùng khoảng chờ cố định $5$ giây như bản gốc B20 (gây lặp vô ích trên trò chơi `SCORE: ?`), `v6` cập nhật mốc $t_{\text{next\_ok}}$ theo kết quả vòng Lab tại thời điểm $t$ và số vòng rỗng/lỗi/từ chối liên tiếp $k_{\text{empty}}$:

$$t_{\text{next\_ok}} = \begin{cases} t + 15.0 & \text{nếu cài đặt mới hoặc giữ nguyên controller } (\text{LAB\_INSTALL\_GAP\_S}), \\ t + 20.0 & \text{nếu vòng hết hạn/rỗng/lỗi/từ chối với } k_{\text{empty}} < 2 \text{ } (\text{LAB\_EMPTY\_GAP\_S}), \\ t + 30.0 & \text{nếu vòng rỗng/lỗi/từ chối với } k_{\text{empty}} \ge 2 \text{ } (\text{LAB\_EMPTY\_GAP\_LONG\_S}). \end{cases}$$

Biến $k_{\text{empty}}$ được đặt lại về $0$ khi cài đặt thành công, khi điểm số tăng ($v_{\text{score}} > v_{\text{prev}}$), hoặc khi bản ghi bị làm mới do đổi khung cắt hay gián đoạn khung hình trên $3.0$ giây.

Để triệt tiêu tranh chấp ghi đè giữa Coach và Lab:

1. **Bảo vệ controller và hộp `Looks` của Lab khỏi Coach**: Khi phản hồi Coach gửi đi ở thời điểm $t_{\text{req}}$ quay về lúc $t_{\text{now}}$, nếu controller hiện hành đang bật với `ctl_owner == 'lab'` và thỏa mãn

$$t_{\text{req}} < t_{\text{lab\_inst}} \quad \lor \quad (t_{\text{now}} - t_{\text{lab\_inst}} < \text{LAB\_PROTECT\_S} = 12.0\text{ s})$$

thì mọi chỉ thị `CODE:` của Coach (trừ `CODE: keep`) đều bị bỏ qua và ghi nhận vào `lab_ctl_protected`. Tương tự, nếu $t_{\text{req}} < t_{\text{lab\_looks}}$, dòng `OBJECTS:` cũ từ Coach không được ghi đè lên hộp đối tượng mà Lab vừa kiểm định (`lab_looks_protected`).
2. **Bảo vệ controller mới của Coach khỏi Lab**: Nếu trong lúc Lab đang chạy mà Coach đã cài đặt controller mới (`c.src != src0`), kết quả của Lab được giữ trong `lab_hold` tối đa $30.0$ giây và nhường ít nhất $\text{LAB\_SETTLE\_S} = 12.0$ giây; nếu controller của Coach ghi được điểm trong cửa sổ này, Lab tự hủy ứng viên (`lab_scoring`).

### 2.5. Ngưỡng bảo vệ lệnh nhấn sắp thực thi `_pending_press` ở v6.1

Trong vòng lặp $5$ Hz của controller, nếu `control(s)` phát ra một chuỗi `sequence` gồm nhiều bước (ví dụ `hold d 300; tap Space`), lượt gọi kế tiếp sau $0.2$ giây có thể ghi đè chuỗi trước khi bước nhấn thứ hai kịp kích hoạt. Ở `v6.1`, hàm `_pending_press(obs, t)` kiểm tra chương trình đang chạy $\mathcal{P} = \text{obs.program}$ khi nó thuộc đúng lượt phát cuối cùng của controller (`run_entry['t'] == ctl.last_t`), còn thời lượng thực thi (`program_left_s > 0`), và không bị đánh rơi. Với thời điểm bắt đầu $t_0 = t_{\text{commit\_until}} - \Delta t_{\text{commit}}$, tốc độ khung hình $\text{fps}$ (mặc định $20$), và chỉ số khung hình hiện tại $f$, chân trời bảo vệ $0.6$ giây quy đổi sang số khung hình là:

$$R = \text{round}\!\left((t_0 + 0.6 - t)\cdot \text{fps}\right)$$

Nếu $R > 0$ và tồn tại bước kế tiếp $s_j \in \mathcal{P}[1:]$ có $s_j.\text{start\_frame} \le f + R$ chứa ít nhất một phím hoặc nút chuột mới chưa nằm trong tập đang giữ $H$ (tức $(K(s_j) \setminus K(H)) \cup (B(s_j) \setminus B(H)) \neq \emptyset$), `_ctl_step` lập tức trả về `Action('skip')` để chuỗi hoàn tất cú nhấn mà không làm mất khả năng ngắt tức thời đối với các lệnh giữ đơn thuần hoặc lệnh thả phím.

## 3. Chi tiết triển khai và các tinh chỉnh của v6.1

### 3.1. Bảng tổng hợp các cờ tính năng và tham số chủ chốt

Toàn bộ cơ chế trong `gga-v6-hybrid-looks-lab.ipynb` được đóng gói sau các cờ boolean độc lập và dựng lặp lại xác định thông qua [build_v6_notebook.py](file:///home/danglong/projects/gga-agent/notebooks/v6-hybrid-looks-lab/build_v6_notebook.py) từ nền B20 đã ghim:

| Cờ / Tham số | Giá trị mặc định | Phiên bản | Vai trò kỹ thuật và hành vi thực thi |
|---|---:|---|---|
| `USE_SOLVERS` | `True` | v6 | Định tuyến $4$ trò chơi mẫu sang bộ giải pixel qua `solvers/dispatch.py`; $100\%$ trò chơi ẩn đi qua `StartStepAgent(QwenAgent)`. |
| `OURS_FIELDS` | `True` | v6 (B2) | Cứu các trường phản hồi của Coach không phân biệt hoa thường hoặc bọc in đậm Markdown (`**mode**:`). |
| `OURS_DIGIT_KEYS` | `True` | v6 (B2) | Phân giải đúng phím chữ số sau `tap`/`hold` (ví dụ `tap 4 2` thành nhấn `Digit4` hai lần thay vì nuốt số `4` làm số lần lặp). |
| `OURS_CTL_RESUME` | `True` | v6 (B2) | Lưu ảnh nhỏ trước khi dừng do `delta > BIG_CHANGE` ($0.22$); tự khôi phục controller nếu khung hình quay lại trạng thái cũ sau chớp hiệu ứng. |
| `OURS_CTL_QUIET` | `True` | v6 (B2) | Nâng ngưỡng im lặng khi controller trả về `''` (giữ nguyên thao tác) từ $5.0$ giây lên $15.0$ giây. |
| `OURS_REFLECT` | `True` | v6 (B2) | Lưu tối đa $3$ ghi chép `REFLECT: cause; change` gần nhất sau mỗi lần kết thúc lượt chơi để truyền qua các lần thử lại. |
| `OURS_START_CAP` | `True` | v6 (B2) | Giới hạn thời gian dò menu của `StartStepAgent` ($0.8$ giây / $2$ lần thử nếu đã có phím hiệu quả, hoặc $2.2$ giây / $5$ lần thử, tối đa $6.0$ giây). |
| `OURS_STALL_FRAME` | `True` | v6 (B2) | Đính kèm khung hình phụ khi màn hình đóng băng (`frozen >= 2`) hoặc kẹt vòng lặp để Actor quan sát nguyên nhân. |
| `OURS_LOOKS` | `True` | v6 (B19) | Bật mô hình theo dõi ngoại hình `Looks` (`MAX = 8` đối tượng, cung cấp `s.see` và `s.all` cho controller). |
| `LAB_ON` / `LAB_LOOKS` | `True` / `True` | v6 (B20) | Bật luồng `LabWorker` (tối đa `LAB_STEPS = 5` lượt/vòng, `LAB_THINK = 800`, `LAB_OUT = 1600`, cắt hội thoại ở `LAB_TRIM_AT = 26000` token) kèm kiểm định hộp `Looks`. |
| `LAB_PROTECT_S` | `12.0` s | v6 | Cửa sổ bảo vệ controller do Lab cài đặt khỏi lệnh ghi đè hoặc `CODE: none` của Coach. |
| `OURS_SAFE_CTL_SWAP` | `True` | v6 | Chạy thử `ctl_trial` (dừng ngay ở lỗi đầu tiên) và gọi trực tiếp trên `ctl_vnow` trước khi thay thế controller đang chạy; lỗi thử giữ nguyên controller cũ. |
| `OURS_TURN_RACE` | `True` | v6 | Chặn cú nhấp bật/tắt trễ của Coach sau khi Actor đã nhấp cùng vị trí (bán kính $\le 14$, mảnh $5\times 5$ thỏa ngưỡng cường độ). |
| `OURS_MENU_RECOVERY` | `True` | v6 | Xóa `notes` menu cũ khi rời menu (`BIG_CHANGE`), phát hiện vòng lặp `A-B-A-B` khi `frozen >= 3` và biến thiên dưới `FROZEN_EPS = 0.004`, thử phím thay thế sau $3$ lần thất bại (`tap Enter`, `tap Space`, `tap ArrowDown; tap Enter`). |
| `OURS_CTL_PENDING_PRESS` | `True` | **v6.1** | Bảo vệ các bước nhấn phím/chuột sắp kích hoạt trong vòng $\le 0.6$ giây của chuỗi `sequence` đang chạy từ controller. |
| `OURS_TURN_SCENE_GUARD` | `True` | **v6.1** | Hủy ngay hàng đợi `turn_ops` (`turn_ops = None`, `turn_until = el`) khi xảy ra `delta > BIG_CHANGE`, tránh nhấp tọa độ cũ lên màn hình mới. |
| `TURN_SETTLE_MAX_S` | `2.5` s | **v6.1** | Siết thời gian chờ ổn định tối đa sau bước đi theo lượt từ $3.0$ giây xuống $2.5$ giây (giữ `TURN_SETTLE_S = 0.8` giây). |
| `Lab._round` rollback | Exception-only | **v6.1** | Chỉ cắt bỏ tin nhắn nối thêm từ `msg_len` trong khối `finally` khi `completed == False` (lỗi hoặc đổi game epoch), giữ nguyên phản hồi phát lại cuối vòng trong trường hợp hoàn tất bình thường. |

Ngoài ra, lớp `LabWorker` trong `v6` được bổ sung khóa `threading.Lock` cùng phương thức `stop_if_idle()` không chặn luồng chính, kết hợp cơ chế hủy theo `epoch` (`cancel_for_new_game`) và bọc `try/except` quanh `fut.result()` để đặt lại `lab_convo` khi máy chủ suy luận phát sinh ngoại lệ.

### 3.2. Cấu hình phục vụ SGLang (`MAXREQ = 4`)

Nhằm phục vụ đồng thời ba luồng suy luận (Fast Actor, Async Coach và LabWorker) kèm một khe dự phòng mà không tạo tắc hàng đợi, cấu hình `CFG` trong [gga-v6-hybrid-looks-lab.ipynb](file:///home/danglong/projects/gga-agent/notebooks/v6-hybrid-looks-lab/gga-v6-hybrid-looks-lab.ipynb) và siêu dữ liệu [kernel-metadata.json](file:///home/danglong/projects/gga-agent/notebooks/v6-hybrid-looks-lab/kernel-metadata.json) được thiết lập như sau:

- **Mô hình và tăng tốc giải mã**: `intel-qwen3.8-flash-next-w4a16-autoround` kết hợp bộ đoán trước MTP `albucino-qwen3-8-flash-next-drafter` (`SPEC = True`, `SPEC_STEPS = 3`, `FRSPEC = True`), nạp sẵn bộ đệm nhị phân SM120 từ `ozertuu/gga-0-414-sglang-cache-builder` và gói phụ thuộc từ `dfranzen/pennyroyal-v253`.
- **Tham số bộ nhớ và đồng thời**: `CTX = 65536`, `MEMFRAC = 0.94`, `MAXREQ = 4`, `CUDAGRAPH_MAXBS = 4`, `MAMBA_CACHE = 32` ($8$ khe Mamba cho mỗi yêu cầu $\times$ $4$ yêu cầu), `CHUNK = 8192`, `MAX_PREFILL = 16384`, `KVDTYPE = "fp8_e4m3"`, `SSM_DTYPE = "bfloat16"`, `MAMBA_RADIX = "extra_buffer"`, `GDN_MTP_CACHE_MODE = "none"`.
- **Ngân sách khởi động**: `SERVE_AT_S = 13.5 * 60` ($810$ giây, nằm trong giới hạn cứng $15$ phút của Kaggle). Sau khi cấu hình `MAXREQ = 4` đã được xác minh trực tiếp trên GPU ở lượt commit đầu tiên của `v6` (`FULL_COMMIT = True`), phiên bản `v6.1` chuyển sang `FULL_COMMIT = False` để rút ngắn thời gian commit trong khi vẫn luôn khởi chạy đầy đủ SGLang khi `RERUN = True`.

### 3.3. Bộ kiểm thử đơn vị ngoại tuyến

Hệ thống duy trì hai lớp kiểm thử tự động:

1. **8 bài kiểm thử nhúng trực tiếp trong notebook (`_run_v6_unit_tests`)**, tự chạy khi `not RERUN`: (1) phân giải phím số `OURS_DIGIT_KEYS`; (2) cứu trường định dạng và lưu `REFLECT`; (3) học hộp và bám mục tiêu di chuyển của `Looks`; (4) chạy tiến trình phụ `lab_worker.py` thực thụ với `analyze`, `replay` và kiểm chứng bắt `TimeoutError` thực sự (`np.linalg.svd` với timeout $0.05$ giây) rồi hồi sinh trên PID mới; (5) hoán đổi controller an toàn, khóa sở hữu `LAB_PROTECT_S = 12.0`, cho phép `CODE: keep`, và thời gian chờ thích ứng trên game `SCORE: ?`; (6) `Turn-Race` bao gồm tọa độ cắt khung, `source = 'act'`, `reset_game`; (7) phát hiện vòng lặp đóng băng `A-B-A-B` và `menu_alternative`; (8) định tuyến `Dispatch` kết hợp kiểm thử `_pending_press` của `v6.1`.
2. **Kiểm thử mở rộng tại [test_v6_offline.py](file:///home/danglong/projects/gga-agent/notebooks/v6-hybrid-looks-lab/test_v6_offline.py)**: Xác minh bật/tắt cờ (red-green) cho `OURS_SAFE_CTL_SWAP`, `OURS_DIGIT_KEYS`, `OURS_MENU_RECOVERY`, `OURS_TURN_RACE`, `OURS_CTL_PENDING_PRESS` và `OURS_TURN_SCENE_GUARD`, kiểm tra bước tăng thời gian chờ `20.0` giây lên `30.0` giây, dọn `lab_convo` khi `fut.result()` ném ngoại lệ, và luồng chuyển cảnh giữa game mẫu sang game ẩn qua `Agent.step()`.

## 4. Kết quả thực nghiệm, phân tích phương sai và giới hạn

### 4.1. Tổng hợp kết quả đo đạc

| Phiên bản | Cấu hình cốt lõi | Xác minh trên Kaggle (`NvidiaRtxPro6000`) | Public LB |
|---|---|---|---:|
| `v5` | Pure Generalist Qwen3.8 (`ozertuu` stack, không dùng bộ giải mẫu) | Commit nhanh $29$ giây (`FULL_COMMIT = False`) | `0.189` |
| `v6` | Hybrid B20+: 4 Solvers + B2 + `Looks` + `LabWorker` (`MAXREQ = 4`, `MAMBA_CACHE = 32`) + khóa đồng bộ | Khởi động SGLang $363$ giây (`FULL_COMMIT = True`), $8/8$ kiểm thử đạt, Actor + Coach sống ổn định, đỉnh giải mã **$229$ tok/s** | `0.389` |
| `v6.1` | `v6` + `OURS_CTL_PENDING_PRESS` + `OURS_TURN_SCENE_GUARD` + `Lab._round` rollback ngoại lệ + `TURN_SETTLE_MAX_S = 2.5` | Commit nhanh $29$ giây (`FULL_COMMIT = False`), $8/8$ kiểm thử v6.1 đạt trên Kaggle | **`0.410`** |

### 4.2. Diễn giải bước nhảy `0.389` lên `0.410` và đánh giá phương sai trung thực

So với mốc trung vị cộng đồng B2 (`0.362`), cả `v6` (`0.389`, khoảng $+1.4\sigma$) và `v6.1` (`0.410`, khoảng $+2.4\sigma$) đều vượt lên vùng trên phân phối, đạt mục tiêu thiết kế $\ge 0.40$ ở `v6.1`. Về mặt cơ chế, mức cải thiện $+0.021$ từ `v6` lên `v6.1` nhất quán với các bản sửa lỗi có cơ sở vật lý rõ ràng: `OURS_CTL_PENDING_PRESS` ngăn controller tự hủy chuỗi phím/chuột của chính mình ở nhịp $5$ Hz, `OURS_TURN_SCENE_GUARD` loại bỏ cú nhấp mồ côi khi chuyển cảnh, và `TURN_SETTLE_MAX_S = 2.5` tăng số nước đi thực tế trong trò chơi theo lượt có hoạt ảnh nhẹ.

Tuy nhiên, trên tinh thần nghiêm ngặt về thống kê thực nghiệm, **không thể khẳng định toàn bộ chênh lệch $+0.021$ đến từ hiệu ứng thuần túy của bốn bản vá `v6.1`**. Với độ lệch chuẩn thực nghiệm $\sigma \approx 0.020$ trên tập $16$ trò chơi Public LB, độ lệch chuẩn của hiệu hai lần chạy đơn lẻ là $\sqrt{2}\,\sigma \approx 0.028$. Do đó, khoảng chênh $+0.021$ chỉ tương đương $0.74\times \sqrt{2}\,\sigma$ (hay khoảng $1.05\sigma$ so với một lần đo) và hoàn toàn nằm trong vùng giao thoa của nhiễu ngẫu nhiên giữa các lượt đánh giá. Điểm số `0.410` nên được diễn giải là bằng chứng thực nghiệm tích cực kết hợp cùng kiểm chứng đơn vị đầy đủ, chứ chưa phải bằng chứng có ý nghĩa thống kê độc lập nếu không chạy lặp nhiều lần.

### 4.3. Giới hạn của kiến trúc `LabWorker` với `MAXREQ = 4` và động lực cho v7.0

Mặc dù `v6.1` đạt `0.410` Public LB và chạy ổn định về mặt kỹ thuật, thực nghiệm sâu hơn chỉ ra hai đánh đổi cấu trúc của việc duy trì `LabWorker` trên cấu hình `MAXREQ = 4`, `MAMBA_CACHE = 32`:

1. **Tranh chấp tài nguyên GPU và thu hẹp khoảng trống KV-cache**: Việc nhân đôi số yêu cầu đồng thời từ `MAXREQ = 2` (`MAMBA_CACHE = 16`) lên `MAXREQ = 4` (`MAMBA_CACHE = 32`) buộc SGLang cấp phát thêm bộ đệm trạng thái Mamba và chia sẻ băng thông prefill/decode khi vòng `Lab` (tối đa $5$ lượt, mở đầu đa phương thức $2$ ảnh, ngân sách $800 + 1600$ token mỗi lượt) chạy song song với Fast Actor và Coach trên các trò chơi thời gian thực đang chững điểm. Sự tranh chấp này làm tăng độ trễ đuôi của Fast Actor đúng vào những giai đoạn cần phản xạ nhạy nhất.
2. **Chi phí cơ hội so với nhánh `Looks`-thuần (`B19`)**: Dữ liệu đối chứng nhiều lượt trên cộng đồng và $10$ trò chơi mở cho thấy nhánh `B19` (chỉ giữ `Looks`, loại bỏ `LabWorker`, dùng `MAXREQ = 2` và `MAMBA_CACHE = 16`) đạt trung bình $0.380$ trên $12$ lượt đọc LB và thắng $7/0/3$ trên bộ game mở so với tỷ lệ $3/0/7$ của nhánh `B20` có `Lab`.

Chính giới hạn tranh chấp GPU và hiệu quả biên âm của luồng suy luận thứ ba dưới `MAXREQ = 4` là động lực trực tiếp dẫn đến thiết kế **v7.0 (`notebooks/v7-b19-plus/`)**: gỡ bỏ `LabWorker`, đưa SGLang trở về nền gọn nhẹ `MAXREQ = 2`, `MAMBA_CACHE = 16` với đầy đủ khoảng trống KV-cache, giữ lại `Looks` cùng các cơ chế bảo vệ đã kiểm chứng từ `v6.1`, và tập trung vào sáu bản sửa lỗi bám sát quỹ đạo trò chơi.
