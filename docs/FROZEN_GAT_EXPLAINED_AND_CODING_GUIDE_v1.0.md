# Frozen GAT trong GAT–DSAC–ALNS: cách hoạt động và hướng dẫn chuẩn bị coding

**Ngày:** 04/12/2026 · **Phiên bản:** 1.0 · **Ngôn ngữ:** tiếng Việt, giữ tên kỹ thuật/code bằng tiếng Anh.  
**Mục đích:** giải thích cơ chế Frozen GAT và chuyển thiết kế thành các giao diện, tensor, bước triển khai và test cụ thể.  
**Trạng thái:** tài liệu thiết kế để coding; các đoạn Python là mã khung, chưa phải module đã tích hợp/chạy trong repository. Không có GAT checkpoint mới hoặc kết quả training được tạo trong lượt này.

Tài liệu bám theo [bản tổng hợp mô hình ngày 02/12](MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md), [Chapter IV Prototype Spec v0.3](../../../note/Source%20of%20Trust/Chapter_IV_GAT_DSAC_ALNS_Prototype_Spec_v0.3.md) và [kế hoạch triển khai v0.3](IMPLEMENTATION_CHANGE_PLAN_v0.3.md). Bản Chapter IV đầy đủ v0.4 được handoff nhắc đến vẫn chưa có để đối chiếu. Phần dùng API được tham khảo từ tài liệu chính thức PyTorch/PyG và có liên kết tại nơi sử dụng.

**Quy ước trong tài liệu:**

- **Contract của dự án:** frozen encoder, một actor, một joint action/vòng, feasibility/SA do môi trường quản lý.
- **Đề xuất coding v1:** schema 15 node features, 6 edge features, embedding 128 chiều và cấu hình mạng dưới đây. Đây là lựa chọn cụ thể để bắt đầu, không phải hyperparameter đã được chứng minh tốt nhất hoặc cấu hình từ bản v0.4.
- **Cần kiểm chứng:** hiệu quả pretraining, chất lượng downstream, tính đủ thông tin của state, runtime và khả năng tổng quát hóa.

## 1. Frozen GAT thực chất làm gì?

GAT là một mạng học cách tổng hợp thông tin giữa các node có liên hệ trong graph. Trong bài toán này, node là depot hoặc order; graph chứa cả thông tin bài toán lẫn cấu trúc nghiệm routing hiện tại.

Frozen GAT nhận graph của nghiệm hiện tại và trả về một vector biểu diễn cố định kích thước:

\[
z_t=f_{\psi^*}(G(I,S_t)).
\]

- `I`: dữ liệu instance, như tọa độ, demand, time windows, matrices.
- `S_t`: nghiệm hoàn chỉnh hợp lệ trước vòng ALNS thứ t.
- `G(I,S_t)`: graph dựng từ instance và nghiệm đó.
- `psi*`: trọng số encoder đã học ở giai đoạn pretraining.
- `z_t`: embedding mô tả graph, ví dụ vector 128 chiều theo đề xuất v1.

DSAC dùng embedding này cùng search features để chọn operators:

\[
s_t=[z_t\Vert\phi_t],\qquad a_t=(d_t,r_t,k_t)\sim\pi_\theta(\cdot\mid s_t).
\]

**Frozen nghĩa là cố định `psi*` trong lúc train DSAC. Không có nghĩa là graph, attention coefficients hoặc embedding bị cố định.**

### 1.1. Cái gì thay đổi, cái gì giữ nguyên?

| Thành phần | Khi ALNS chuyển sang nghiệm khác | Khi DSAC optimizer cập nhật |
|---|---|---|
| Dữ liệu instance tĩnh | Giữ nguyên trong một episode | Giữ nguyên |
| Route sequence `S_t` | Có thể thay đổi sau SA | Không bị optimizer trực tiếp sửa |
| Dynamic node/edge features | Tính lại từ nghiệm hiện tại | Không phải trainable parameters |
| Attention coefficients của GAT | Tính lại theo graph và features | Không được update trực tiếp như tham số |
| GAT weights `psi*` | Giữ nguyên | Giữ nguyên |
| Graph embedding `z_t` | Có thể thay đổi khi graph thay đổi | Không có gradient từ SAC về encoder |
| Search features `phi_t` | Thay đổi theo tiến độ, nhiệt độ, kết quả search | Quy tắc tính giữ nguyên |
| DSAC actor/critics | Được dùng để chọn/đánh giá action | Được học và cập nhật |

Nếu hai lần đưa vào cùng một graph/features, cùng normalizer và encoder ở eval deterministic trong cùng điều kiện thực thi, ta kỳ vọng cùng embedding trong sai số số học cho phép. Nếu graph khác nhau, embedding có thể khác; không có bảo đảm mọi graph khác nhau đều cho vector khác nhau.

### 1.2. Frozen GAT không làm những việc nào?

- Không tự tạo route cuối cùng.
- Không chọn destroy/repair thay cho DSAC.
- Không quyết định SA accept/reject hoặc stopping budget.
- Không đảm bảo capacity/TW/order integrity/LIFO bằng một attention score.
- Không chứng minh một liên kết có attention cao là nguyên nhân tạo nghiệm tốt.
- Không đồng nghĩa random GAT được khởi tạo rồi freeze là một **pretrained** GAT.

## 2. Hai giai đoạn học phải tách riêng

```mermaid
flowchart TD
    A[Train instances và baseline ALNS đúng] --> B[Thu complete-state/action/outcome records]
    B --> C[Train GAT và auxiliary heads]
    C --> D[Chọn checkpoint bằng validation instances]
    D --> E[Khóa encoder và normalizer]
    E --> F[Encoder frozen: G_t thành z_t]
    F --> G[Ghép z_t với phi_t]
    G --> H[Train một DSAC actor và hai critics]
    H --> I[Joint action: destroy, repair, degree]
    I --> J[ALNS, validator và SA]
    J --> F
```

### 2.1. Giai đoạn A: học representation

Encoder còn trainable. Nó học từ các bài toán phụ có nhãn lấy từ baseline ALNS. Trong phương án của spec v0.3, nhãn liên quan tới khả năng repair thành công và mức cải thiện candidate của một action đã chọn.

Auxiliary heads chỉ giúp tạo training signal. Chúng không phải DSAC actor và không được dùng như validator quyết định bỏ qua ràng buộc.

### 2.2. Giai đoạn B: học search policy

Load encoder đã chọn, freeze nó và dùng làm bộ biến đổi đầu vào. DSAC học cách dùng representation này để chọn action có lợi cho chuỗi search dài hạn.

Encoder không được cập nhật khi critic loss hoặc actor loss backward. GAT pretraining optimizer không được mang sang tiếp tục update trong giai đoạn này.

### 2.3. Vì sao chọn cách tách này cho dự án?

Lợi ích thiết kế dự kiến: representation ổn định trong replay, tách lỗi graph-learning khỏi lỗi SAC, có thể kiểm tra encoder độc lập và cache embedding khi toàn bộ đầu vào phù hợp không đổi.

Đánh đổi: representation học từ baseline có thể không phù hợp những nghiệm DSAC khám phá sau này; encoder không tự thích nghi theo SAC reward. Auxiliary task tốt chưa chắc giúp downstream policy tốt hơn. Đây là lý do cần so sánh DSAC không GAT, thay vì mặc nhiên coi frozen GAT là một cải tiến hiệu năng.

## 3. Ví dụ nhỏ: weights không đổi nhưng đầu vào vẫn thay đổi

Sử dụng fixture manual riêng của spec v0.3, không trộn với generator Euclidean/30 km/h:

| Node | Tọa độ trừu tượng | Demand CBM | Service-start window |
|---|---|---:|---|
| Depot | (0,0) | 0 | Dùng departure policy của fixture |
| A | (1,0) | 4 | 08:00–12:00 |
| B | (2,0) | 5 | 08:00–12:00 |
| C | (0,1) | 3 | 08:00–12:00 |
| D | (0,2) | 6 | 08:00–12:00 |

Capacity 12 CBM; xuất phát 08:00; service 20 phút/order; travel time bằng 15 phút nhân Manhattan distance.

Hai nghiệm ví dụ:

```text
S0: [0,A,B,0], [0,C,D,0]
S1: [0,B,A,0], [0,C,D,0]
```

| Thuộc tính | S0 | S1 |
|---|---|---|
| Load hai routes | 9 / 9 | 9 / 9 |
| Total distance | 8 đơn vị | 8 đơn vị |
| Service start A | 08:15 | 09:05 |
| Service start B | 08:50 | 08:30 |
| Return hai routes | 09:40 / 09:40 | 09:40 / 09:40 |
| Route arcs đầu | 0→A→B→0 | 0→B→A→0 |

Hai nghiệm có cùng distance và số xe, nhưng vị trí node trong route, slack, cumulative load và route arcs khác nhau. GAT nhận các khác biệt đó qua features. Đây là động cơ dùng representation có cấu trúc, không chỉ một giá trị tổng cost.

Không điền một vector `z0`, `z1` giả làm output model: chưa có checkpoint để tính. Ví dụ chỉ minh họa graph input phải thay đổi như thế nào.

## 4. Những điều phải đúng trước khi dựng graph

### 4.1. GraphBuilder cần một nghiệm hoàn chỉnh hợp lệ

Input phải đáp ứng:

1. Mọi order có đúng một lần trong routes.
2. Không có order chưa gán, duplicate hoặc unknown ID.
3. Route/depot/vehicle assignment tuân scope đang chọn.
4. Có lịch trình được validator tính: arrival, start, waiting, departure, return.
5. Capacity và hard time windows hợp lệ; các hard constraints khác của profile cũng đã kiểm tra.

Không dựng graph decision từ `P_t` rồi gọi DSAC lần thứ hai để chọn repair. Repair operator phải được chọn cùng destroy/degree từ `S_t` trước khi destroy.

**Điểm chặn của repository hiện tại:** bản audit ngày 02/12 đã chứng minh `CvrptwState.is_feasible` legacy bỏ lọt empty/missing/duplicate order. Cần validator complete độc lập đúng contract trước khi dùng nó để sinh training labels. GAT không sửa được nhãn sinh từ một validator sai.

### 4.2. Đơn vị và phạm vi coding v1

Đề xuất schema đầu tiên dùng:

- Orders không split; một depot.
- Fleet đồng nhất, capacity `Q` cố định trong instance.
- Departure chung `D0`; service-start windows đo bằng phút cùng mốc.
- Một trip/xe; routing instance static trong một episode.
- Distance và travel time tách riêng.

Heterogeneous capacity, departure khác nhau theo xe, multi-trip hoặc loading/LIFO state cần mở rộng schema có version. Không ép các dữ liệu đó vào schema homogeneous rồi gọi là hỗ trợ đầy đủ.

## 5. Hợp đồng dữ liệu tối thiểu

Đề xuất signatures; các type dưới đây là type cần định nghĩa, không phải import đang tồn tại:

```python
class GraphBuilder:
    def build(self, instance, solution, schedule, graph_config):
        """Return raw graph features and metadata for a complete solution."""
        ...

class FeatureNormalizer:
    def fit(self, training_graphs):
        """Fit continuous-feature statistics on TRAIN graphs only."""
        ...

    def transform(self, raw_graph):
        """Use fixed statistics; never update them during transform."""
        ...

class GraphEncoder:
    def forward(self, graph_batch):
        """Return z: float32 [num_graphs, embedding_dim]."""
        ...

class StateBuilder:
    def build(self, z, search_context):
        """Return state [B, d_z+d_phi]; build action mask separately."""
        ...
```

Instance cần có immutable IDs, node mapping, coordinates trong hệ đơn vị đã chọn, demand, windows, service, matrices, fleet và departure policy. `schedule` phải thuộc chính nghiệm đang encode, không được tái dùng timetable cũ sau khi route thay đổi.

Graph metadata lưu `instance_id`, solution signature, graph schema ID và normalization ID để audit. Không đưa raw `order_id`, `vehicle_id`, timestamp file hoặc seed thành numeric node feature có ý nghĩa học tùy tiện.

## 6. Đề xuất node features: 15 chiều

Đây là **schema đề xuất `routing_graph_v1`**, không phải cấu hình đã được khóa trong bản luận văn thiếu. Một row cho depot và mỗi order; `N=n+1`.

Ký hiệu scaling:

- `L_ref > 0`: distance scale có đơn vị rõ, chọn trong config hoặc fit từ train rồi freeze.
- `H_ref > 0`: time scale cố định của profile, ví dụ 720 phút nếu profile dùng mốc đó.
- `Q`: capacity homogeneous.
- `D0`: departure time.
- `p_i`: vị trí 1-based trong route dài `L_r` order.
- `B_i`, `W_i`, `load_prefix_i`, `H_r`: lấy từ schedule của incumbent hiện tại.

| Index | Tên | Giá trị cho order i | Tĩnh/động |
|---:|---|---|---|
| 0 | `is_depot` | 0 | Tĩnh |
| 1 | `dx_scaled` | `(x_i-x_depot)/L_ref` | Tĩnh |
| 2 | `dy_scaled` | `(y_i-y_depot)/L_ref` | Tĩnh |
| 3 | `demand_fraction` | `q_i/Q` | Tĩnh |
| 4 | `window_start_rel` | `(e_i-D0)/H_ref` | Tĩnh trong episode |
| 5 | `window_width` | `(l_i-e_i)/H_ref` | Tĩnh |
| 6 | `service_duration` | `service_i/H_ref` | Tĩnh |
| 7 | `service_start_rel` | `(B_i-D0)/H_ref` | Động |
| 8 | `waiting` | `W_i/H_ref` | Động |
| 9 | `start_slack` | `(l_i-B_i)/H_ref` | Động |
| 10 | `route_position` | `p_i/(L_r+1)` | Động |
| 11 | `route_size_fraction` | `L_r/n` | Động |
| 12 | `route_load_fraction` | `sum(q_j for j in route_i)/Q` | Động |
| 13 | `prefix_load_fraction` | `sum(q_j through i in route order)/Q` | Động |
| 14 | `route_duration` | `H_r/H_ref` | Động |

`prefix_load_fraction` là tổng demand theo prefix thứ tự route, không tự gọi là lượng hàng đang trên xe sau phục vụ. Với delivery-only, remaining load là một đại lượng khác cần định nghĩa riêng nếu sử dụng.

Depot có `is_depot=1`, tất cả 14 giá trị còn lại bằng 0 ở bước feature scaling; depot không được gán ngẫu nhiên slack/route statistics của một route. Mỗi graph đúng một depot.

Không đưa route ID dạng số vào feature vector. Sắp xếp lại danh sách routes nhưng giữ nguyên từng sequence phải giữ nguyên graph semantics.

Đây là feature set tối thiểu có chủ đích, không bao quát mọi ràng buộc nghiệp vụ. LIFO/loading arrangement chưa nằm trong 15 trường này.

## 7. Edge topology và 6 edge features

### 7.1. Bắt đầu bằng complete directed graph cho n nhỏ

Đề xuất coding v1 dùng đầy đủ mọi cặp node có hướng, kể cả self-loop, cho smoke sizes n=4/10/20. Cách này giúp kiểm tra graph/feature mapping trước khi thêm kNN sparsification.

Với `N=n+1`, số cạnh là `E=N²`. Các route arcs đã nằm trong topology đầy đủ, nhưng được nhận diện bằng edge features; graph vẫn động vì features thay đổi theo `S_t`.

Khi mở rộng, có thể dùng:

```text
E = spatial edges ∪ actual directed route arcs
    ∪ reverse-information edges ∪ depot links ∪ self-loops
```

Thay complete graph bằng kNN là thay cấu hình graph có thể ảnh hưởng distribution; phải version và đánh giá lại, không lén đổi lúc inference của checkpoint cũ.

### 7.2. Quy ước chiều

Trong schema này:

```python
src = edge_index[0]
dst = edge_index[1]
```

Mỗi cột `(j,i)` là thông tin truyền từ node j sang node i. Edge travel feature dùng đúng `distance[j,i]`, `travel_time[j,i]`. Nếu matrices bất đối xứng, không sao chép giá trị của chiều ngược lại.

| Index | Feature | Định nghĩa cho cạnh j→i |
|---:|---|---|
| 0 | `distance_scaled` | `distance[j,i]/L_ref` |
| 1 | `travel_time_scaled` | `travel_time[j,i]/H_ref` |
| 2 | `is_static_neighbor` | 1 nếu là static connectivity edge; complete mode: 1 cho j≠i |
| 3 | `is_route_forward` | 1 nếu j→i là actual successor arc của incumbent |
| 4 | `is_route_reverse` | 1 nếu i→j là actual successor arc; dùng truyền thông tin chiều ngược |
| 5 | `is_self_loop` | 1 khi j=i |

Một cạnh có thể vừa forward vừa reverse, ví dụ route singleton có cả 0→i và i→0. Đây không phải lỗi; hai cờ có ý nghĩa riêng.

Self-loop chỉ có feature số 5 bằng 1; năm feature đầu bằng 0 trước chuẩn hóa. Node identity đã có trong chính tensor, không cần biến “order ID” để phân biệt self-loop.

### 7.3. Vì sao xử lý self-loop tường minh?

GraphBuilder tạo đúng một self-loop/node và deduplicate edges. Coding proposal dùng `GATv2Conv(add_self_loops=False)` để layer không tự thêm edge attributes theo một fill rule khác với schema. `edge_dim` cho biết số chiều edge attributes; `heads` và `concat` quyết định cách ghép multi-head outputs. Xem [API GATv2Conv chính thức](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.conv.GATv2Conv.html).

Nếu dùng kNN sau này, cần test tie handling và node permutation. Lấy top-k theo tensor storage order có thể đổi graph khi các khoảng cách bằng nhau. Một lựa chọn là giữ tất cả ties ở cutoff; phải chấp nhận số neighbors có thể vượt k và ghi đúng quy tắc trong config.

## 8. Chuẩn hóa: phải khóa cả cách hiểu features

### 8.1. Hai bước khác nhau

1. **Physical scaling:** chia theo Q, L_ref, H_ref như bảng schema; đây là quy tắc đơn vị.
2. **Train-fitted standardization, nếu dùng:** `(x-mu_train)/max(std_train,eps)` trên continuous channels.

Đề xuất v1 hỗ trợ bật/tắt standardization bằng config. Nếu bật, fit trên graphs từ train split; boolean channels giữ nguyên. Trong node tensor, `is_depot` không standardize và 14 kênh depot giữ bằng 0 theo mask. Trong edge tensor, chỉ hai kênh continuous được standardize; self-loop continuous channels được đưa lại về 0 theo self-loop mask. Những xử lý này phải được ghi trong schema/normalizer metadata và dùng y hệt train/eval.

Không cập nhật running statistics khi tạo observation cho DSAC. Không fit lại normalizer trên validation/test. Không tự clip hết features về [0,1]: dữ liệu vượt scale có thể mang thông tin; nếu muốn clipping phải ghi rõ giới hạn, lý do và test.

### 8.2. Lỗi thường gặp

Một GAT giữ nguyên weights nhưng normalizer thay đổi vẫn tạo representation khác. Replay chứa embeddings theo cách chuẩn hóa cũ có thể không còn cùng ý nghĩa với embeddings mới.

Vì vậy đối tượng cần khóa là:

```text
encoder weights + architecture + feature order + topology rules
+ normalization parameters + unit/profile definitions
```

Không sử dụng normalized distance “30 km =1” cho một graph mà raw coordinates lại đang là latitude/longitude degree. Đổi coordinate system cần adapter rõ và kiểm tra matrices; không chỉ thay scale.

## 9. Bên trong một attention layer

### 9.1. Cách đọc cơ chế

Với một node nhận i, layer xét các node j có edge j→i. Nó tính score từ representation của i, j và edge attributes, chuẩn hóa score trong tập neighbors của i, rồi cộng các thông điệp theo trọng số.

Một cách viết ký hiệu GATv2 có edge features:

\[
u_{j\to i}=a^\top\operatorname{LeakyReLU}
(W_{dst}h_i+W_{src}h_j+W_e e_{j\to i}),
\]

\[
\alpha_{j\to i}=\frac{\exp(u_{j\to i})}
{\sum_{k\in\mathcal N_{in}(i)}\exp(u_{k\to i})},
\qquad
\widetilde h_i=\sum_{j\in\mathcal N_{in}(i)}\alpha_{j\to i}W_{src}h_j.
\]

Ký hiệu src/dst ở đây theo chiều truyền tin đã định nghĩa; khi đọc implementation phải đối chiếu đúng argument mapping. Công thức có edge terms được mô tả trong [GATv2Conv](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.conv.GATv2Conv.html).

Trong dự án, `W`, `a` là parameters học ở pretraining. Khi frozen, các parameters này không đổi, nhưng `h_i`, `h_j`, `e` có thể đổi nên `alpha` vẫn có thể đổi.

### 9.2. Ví dụ attention số học, không phải kết quả model

Giả sử ba incoming scores tại một node bằng `[1,2,0]`. Softmax cho xấp xỉ `[0.2447,0.6652,0.0900]`. Node thứ hai đóng góp mạnh hơn trong phép tổng hợp của head đó.

Đây chỉ là minh họa softmax. Không diễn giải `0.6652` là xác suất route khả thi hoặc xác suất DSAC phải chọn một operator. Tổng các attention weights theo incoming neighborhood bằng 1 trước attention dropout; không đòi tổng mỗi hàng return-attention sau dropout trong train mode vẫn đúng bằng 1.

### 9.3. Multi-head và nhiều layer

Nhiều heads cho các phép tổng hợp song song; không gán sẵn head 1 “học capacity”, head 2 “học TW” khi chưa phân tích thực nghiệm. Nhiều layers truyền và biến đổi thông tin qua graph; thêm layer không tự bảo đảm biểu diễn tốt hơn.

Trong complete graph, một layer đã có thể nhận thông tin trực tiếp từ mọi node; layer thứ hai vẫn có vai trò biến đổi representation, không chỉ mở rộng khoảng cách hàng xóm.

## 10. Pooling: từ số node thay đổi sang vector cố định

Sau GAT có `H_t` shape `[N, d_h]`. DSAC cần một state vector cho cả instance, nên dùng graph readout.

Đề xuất v1:

\[
z_t=MLP_{readout}([mean(H_{orders})\Vert max(H_{orders})\Vert h_{depot}]).
\]

Mean và max chỉ lấy các order, không gộp depot vào tập đó; depot có embedding riêng. Cùng một encoder xử lý n khác nhau, nhưng điều này không bảo đảm chất lượng generalization sang quy mô chưa train.

Trong PyG, [global_mean_pool](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.pool.global_mean_pool.html) lấy trung bình theo graph dựa trên batch vector; [global_max_pool](https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.nn.pool.global_max_pool.html) lấy max từng channel theo graph. Việc loại depot và nối depot embedding là lựa chọn riêng của proposal này.

Mean/max không chứa thông tin order count một cách đầy đủ; vì vậy `phi_t` phía DSAC có feature kích thước instance. Không nối thẳng toàn bộ node embeddings theo storage order: cách đó làm state dimension phụ thuộc n và phá tính bất biến theo thứ tự lưu node.

## 11. Đề xuất cấu hình bắt đầu và bảng tensor shapes

### 11.1. Cấu hình đề xuất, chưa tune

```yaml
graph:
  schema_id: routing_graph_v1_proposed
  topology: complete_directed_with_explicit_self_loops
  node_dim: 15
  edge_dim: 6
  one_depot_per_graph: true
  fleet_scope: homogeneous_single_trip_common_departure

encoder:
  operator: GATv2Conv
  input_projection_dim: 64
  num_layers: 2
  heads: 4
  channels_per_head: 16
  concat_heads: true
  attention_dropout: 0.1
  explicit_residual: true
  normalization: LayerNorm
  readout: order_mean_order_max_depot
  embedding_dim: 128
  add_self_loops_in_layer: false

state:
  phi_dim: 12
  state_dim: 140
```

Hai lớp ×4 heads ×16 channels là cấu hình **đề xuất mới để dễ code/debug**. Không gọi đó là thông số từ spec v0.4 hoặc mô hình đã chạy trước đây.

### 11.2. Một graph n=10

| Tensor/bước | Shape | Ghi chú |
|---|---|---|
| Raw/normalized node features `x` | `[11,15]` | 10 orders +depot |
| `edge_index` | `[2,121]` | 11×11 directed edges, gồm self-loops |
| `edge_attr` | `[121,6]` | Có cả static và dynamic flags |
| `depot_mask` | `[11]`, bool | Đúng một True |
| Input projection | `[11,64]` | Linear 15→64 |
| GAT layer 1/2 | `[11,64]` | 4×16 concatenated |
| Order mean/max và depot | Mỗi thành phần `[1,64]` | Pool theo graph |
| Readout input | `[1,192]` | 3×64 |
| `z` | `[1,128]` | Encoder output |
| `phi` | `[1,12]` | Search context |
| `s` | `[1,140]` | Concatenation |
| Actor logits | `[1,A]` | A=45 nếu dùng portfolio handoff |
| Mỗi critic output | `[1,A]` | Q cho mọi joint action |

### 11.3. Batch khác kích thước

Batch gồm n=4,10,20 có tổng `N=5+11+21=37`, tổng `E=25+121+441=587`; `x:[37,15]`, `edge_index:[2,587]`, `edge_attr:[587,6]`, `z:[3,128]`.

PyG batch ghép các graph thành các thành phần rời nhau và offset node indices trong `edge_index`; không thêm cạnh giữa các instance. Cần dùng batch-aware pooling, không lấy mean trên toàn 37 nodes. Xem [Advanced Mini-Batching](https://pytorch-geometric.readthedocs.io/en/stable/advanced/batching.html).

## 12. Mã khung encoder để bắt đầu implementation

Đoạn dưới là template Python cho môi trường Torch/PyG phù hợp, **chưa được chạy như test integration**. `g` phải là `torch_geometric.data.Batch`, kể cả khi chỉ có một graph. GraphBuilder đã tạo self-loops; normalizer đã transform `x`/`edge_attr`; n≥1 ở mọi graph.

```python
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import (
    GATv2Conv, global_mean_pool, global_max_pool,
)


class RoutingGATEncoder(nn.Module):
    def __init__(self, node_dim=15, edge_dim=6, embedding_dim=128):
        super().__init__()
        hidden = 64
        self.input_proj = nn.Linear(node_dim, hidden)
        self.layers = nn.ModuleList([
            GATv2Conv(
                in_channels=hidden,
                out_channels=16,
                heads=4,
                concat=True,
                dropout=0.1,
                edge_dim=edge_dim,
                add_self_loops=False,
            )
            for _ in range(2)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.readout = nn.Sequential(
            nn.Linear(3 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, g):
        num_graphs = int(g.num_graphs)
        depot_mask = g.depot_mask.bool()
        order_mask = ~depot_mask
        depot_count = torch.bincount(g.batch[depot_mask], minlength=num_graphs)
        order_count = torch.bincount(g.batch[order_mask], minlength=num_graphs)
        if not torch.all(depot_count == 1).item():
            raise ValueError('Each graph must have exactly one depot')
        if not torch.all(order_count >= 1).item():
            raise ValueError('This schema requires at least one order per graph')

        h = F.relu(self.input_proj(g.x))
        for conv, norm in zip(self.layers, self.norms):
            message = conv(h, g.edge_index, g.edge_attr)
            h = norm(h + F.elu(message))

        mean_h = global_mean_pool(
            h[order_mask], g.batch[order_mask], size=num_graphs,
        )
        max_h = global_max_pool(
            h[order_mask], g.batch[order_mask], size=num_graphs,
        )

        depot_nodes = torch.nonzero(depot_mask, as_tuple=False).flatten()
        depot_nodes = depot_nodes[torch.argsort(g.batch[depot_nodes])]
        depot_h = h[depot_nodes]
        pooled = torch.cat([mean_h, max_h, depot_h], dim=-1)
        return self.readout(pooled)
```

Đây là **GATv2-based realization** của nhãn GAT trong proposal. Nếu yêu cầu luận văn chốt original GAT thay vì GATv2, phải đổi rõ operator, cập nhật mô tả phương pháp và train lại checkpoint tương ứng. Không load weights khác kiến trúc chỉ vì tensor cuối đều có 128 chiều.

LayerNorm và residual trong template là đề xuất của file này. API tensor/head/edge handling cần được đối chiếu với [mã nguồn GATv2Conv chính thức](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/nn/conv/gatv2_conv.py) tại version được pin khi triển khai. Source upstream có thể thay đổi; URL tài liệu stable không phải environment lockfile.

## 13. Pretraining: lấy nhãn ở đâu?

### 13.1. Record training không cần nghiệm tối ưu

Protocol này học dự đoán **outcome của operators cụ thể**, không học từ chứng nhận nghiệm tối ưu toàn cục. Một record chứa:

```text
instance_id, split_id, solution_snapshot, solution_signature
action_id, operator_registry_id, operator_version, repair_attempt_limit
operator_rng_seed
feasible_label: 0 hoặc 1
delta_label: F(S_t)-F(S'_t) nếu feasible, null nếu failure
objective_profile_id, graph_schema_id
```

Đồ thị được dựng từ `S_t` trước action. `S'_t` chỉ dùng tạo label, tuyệt đối không lọt features như “candidate cost”, “candidate feasibility” hoặc “best action nhìn trước”.

### 13.2. Lấy nhãn trước SA

Auxiliary task trong spec dự đoán repair result:

- `feasible=1`: operators tạo complete candidate vượt validator trong `R_max` đã cấu hình.
- `feasible=0`: thất bại theo đúng failure contract/budget.
- `delta=F(S_t)-F(S'_t)`: improvement của candidate, chưa qua SA.

Điều này khác RL reward sau SA. Một worse candidate có delta âm vẫn là record regression hợp lệ. Không bỏ nó chỉ vì SA có thể reject.

Không gộp lỗi chương trình, thiếu file hoặc exception schema thành nhãn “repair infeasible”. Lỗi implementation cần được sửa hoặc log riêng; nếu biến chúng thành nhãn, GAT sẽ học lỗi phần mềm.

### 13.3. Tại sao auxiliary head phải nhận action?

Từ cùng một `S_t`, random removal và tight-window removal có thể dẫn tới candidate khác. Nếu chỉ cho graph rồi yêu cầu đoán outcome của một action không được cung cấp, target trở nên mơ hồ không cần thiết.

Đề xuất head:

```text
z = encoder(graph)                         [B,128]
u = action_embedding(action_id)            [B,32]
aux_input = concat(z,u)                    [B,160]
aux_mlp(aux_input) -> feasibility_logit     [B]
                  -> predicted_delta      [B]
```

Action embedding thuộc auxiliary head; không cần giữ nó trong encoder downstream. GAT không nhận action làm node feature ở protocol này, vì DSAC phải lấy `z_t` trước khi chọn action.

### 13.4. Outcome có tính ngẫu nhiên

Cùng graph/action nhưng operator RNG khác có thể cho kết quả khác. Vì vậy feasibility head học một xác suất có điều kiện theo distribution của operator/retry policy, không phải kết luận toán học route chắc chắn repair được.

Nên lấy nhiều RNG seeds cho một số state/action và lưu seed. Khi đánh giá classification/regression, không tách các bản sao cùng instance sang train/test khác nhau. Việc đổi repair implementation hoặc `R_max` làm thay đổi ý nghĩa label; phải ghi version.

### 13.5. Một bẫy đặc biệt của bộ synthetic hiện có

Nếu m=n và mỗi order luôn có một singleton route khả thi, repair được phép mở singleton mới thì feasibility labels có thể gần như toàn 1. Khi ấy head luôn đoán thành công cũng đạt accuracy cao.

Cách xử lý:

- Kiểm tra class balance và baseline constant predictor trước khi train.
- Thu diverse states/actions; nếu nghiên cứu cần failures, định nghĩa dataset profile khác với giới hạn fleet/window hợp lý mà vẫn có reference feasible.
- Không làm sai validator hoặc giả lập nhãn 0 chỉ để cân bằng dữ liệu.
- Nếu tập thật chỉ có một class, ghi classification task chưa cung cấp tín hiệu hữu ích; không báo AUC hai class như thể xác định được.
- Việc dùng profile khó hơn để pretrain phải được ghi rõ và đánh giá transfer sang downstream profile.

Fixture 4 đơn phục vụ correctness, không đủ để train GAT có ý nghĩa.

## 14. Loss pretraining và trường hợp không có sample feasible

Gọi `y_b∈{0,1}` là feasibility label; `delta_b` chỉ tồn tại nếu `y_b=1`. Đề xuất:

\[
L=L_{feas}+\lambda_\Delta L_{delta},
\]

\[
L_{feas}=\frac1B\sum_b BCEWithLogits(logit_b,y_b),
\qquad
L_{delta}=\frac{1}{|\mathcal F_B|}\sum_{b\in\mathcal F_B}
Huber(\widehat\delta_b,\delta_b/c_\Delta).
\]

`c_delta>0` là target scale chọn theo profile hoặc fit từ feasible training records rồi freeze. Head dự đoán scaled delta; khi báo metric cost units phải nhân lại. `lambda_delta` và Huber threshold là hyperparameters riêng, chưa được tune.

Nếu minibatch không có feasible record, đặt regression loss bằng 0 có kiểm soát; không tạo target fictitious cho failed repairs.

```python
import torch
from torch.nn import functional as F


def pretrain_loss(logits, predicted_delta, feasible, delta_targets,
                  target_scale, lambda_delta=1.0):
    if target_scale <= 0:
        raise ValueError('target_scale must be positive')
    labels = feasible.float()
    feasibility_loss = F.binary_cross_entropy_with_logits(logits, labels)
    valid = feasible.bool()
    if valid.any().item():
        target = delta_targets[valid] / target_scale
        if not torch.isfinite(target).all().item():
            raise ValueError('Feasible samples must have finite delta labels')
        regression_loss = F.huber_loss(predicted_delta[valid], target)
    else:
        regression_loss = predicted_delta.sum() * 0.0
    total = feasibility_loss + lambda_delta * regression_loss
    return total, feasibility_loss, regression_loss
```

Collator có thể dùng NaN sentinel cho `delta_targets` của failure để dễ phát hiện misuse; không được đưa các phần tử đó qua regression loss rồi nhân mask 0 vì `NaN*0` vẫn là NaN. Chọn subset hợp lệ **trước** loss như template.

Pretraining optimizer sở hữu encoder và auxiliary heads. DSAC actor/critic chưa tham gia bước này.

## 15. Split, validation và chọn checkpoint

### 15.1. Split trước khi thu trajectories

Đề xuất quy trình:

1. Lập danh sách instance/day IDs và cố định split manifest.
2. Sinh train trajectories chỉ trên train split.
3. Fit feature/target normalization trên train records.
4. Sinh validation records độc lập; transform bằng train normalizer.
5. Chọn checkpoint từ validation theo tiêu chí định trước.
6. Test split giữ riêng cho đánh giá cuối; không dùng sửa features/operator selection.

Nếu lấy hàng nghìn snapshots từ cùng một instance rồi chia ngẫu nhiên từng row, validation có thể quá dễ vì gặp lại cùng geometry/windows. Cần instance/day-level separation.

### 15.2. Metric đề xuất

- Feasibility: validation BCE, class balance, precision/recall theo threshold định trước; PR-AUC/ROC-AUC chỉ khi đủ hai class và có cách tính rõ.
- Delta: MAE/Huber trên feasible subset, cả scaled và original cost units; báo số record được dùng.
- So với baseline head đơn giản hoặc constant predictor để biết task có thông tin.
- Tách metric theo size/tightness/fleet profile nếu có nhiều nhóm.
- Checkpoint selection rule định trước, ví dụ tổng validation loss đã chuẩn hóa theo cùng formula; không đổi trọng số sau khi xem test.

Một checkpoint thắng validation auxiliary loss chỉ chứng minh điều đó trên auxiliary task. Đóng góp cho ALNS phải được kiểm tra bằng downstream DSAC/no-GAT ablation.

## 16. Checkpoint phải chứa gì?

Đề xuất save weights tách khỏi metadata machine-readable:

```text
gat_checkpoint/
  encoder_state_dict.pt
  encoder_config.json
  graph_schema.json
  feature_normalizer.json
  target_normalizer.json
  action_registry.json
  objective_profile.json
  split_manifest.json
  pretraining_metrics.json
  manifest.json
```

Manifest cần encoder file hash, source/config hashes, dependency versions, training seeds, dataset identity, checkpoint selection rule, thời điểm lưu và status `PRETRAINED_AUXILIARY_ENCODER`.

Loader phải reject mismatch có ý nghĩa, không chỉ kiểm tra `embedding_dim`:

- Node/edge feature order hoặc dimension khác.
- Topology/self-loop/direction convention khác.
- Normalizer/unit/profile khác.
- Architecture hoặc state_dict không khớp.
- Operator registry/objective/retry contract không khớp với intended downstream use; muốn transfer khác profile phải có một compatibility policy rõ và evaluation riêng.
- Thiếu provenance khiến không phân biệt được random weights với pretrained checkpoint.

`strict=True` khi load state_dict chỉ bắt shape/key mismatch; cùng shape nhưng đảo feature order vẫn sai. Do đó cần schema checks độc lập.

## 17. Đóng băng đúng cách trong PyTorch

### 17.1. Ba cơ chế khác nhau

`requires_grad_(False)` ngăn gradient cho parameters; `eval()` đặt hành vi eval cho các layer phụ thuộc train/eval; `no_grad()` tắt ghi autograd cho khối forward. `eval()` không tự tắt gradients. Xem [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).

Contract dự án còn yêu cầu loại encoder khỏi các optimizer SAC, khóa normalizer và kiểm tra toàn bộ state_dict không đổi, gồm buffers nếu có.

### 17.2. Wrapper đề xuất

```python
import torch
from torch import nn


class FrozenGraphEncoder(nn.Module):
    def __init__(self, pretrained_encoder):
        super().__init__()
        self.encoder = pretrained_encoder
        self.encoder.requires_grad_(False)
        for parameter in self.encoder.parameters():
            parameter.grad = None
        self.train(False)

    def train(self, mode=True):
        # A parent module calling train() must not reactivate this encoder.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, graph_batch):
        self.encoder.eval()
        return self.encoder(graph_batch)
```

Wrapper chỉ được tạo sau khi loader xác nhận checkpoint pretrained hợp lệ. Nó không tự chứng minh trọng số đã được train. Toàn bộ readout MLP trong encoder cũng phải freeze; không chỉ freeze các attention layers.

### 17.3. Vì sao đề xuất `no_grad()` ở ranh giới encoder→actor?

Output tạo trong `no_grad()` có thể được dùng tiếp làm input cho computation có gradient. Nhờ vậy actor/critics vẫn học từ embedding cố định. Xem [torch.no_grad](https://docs.pytorch.org/docs/stable/generated/torch.no_grad).

`inference_mode()` hạn chế hơn với tensors sẽ đi vào autograd-tracked computations. Vì `z` có thể được đưa trực tiếp vào actor training, bản khung chọn `no_grad()` cho ranh giới này. Nếu đổi sang inference mode để tối ưu, cần kiểm tra/copy sang tensor phù hợp ngoài context trước vùng học; không giả định việc đổi decorator luôn tương đương. Xem [torch.inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).

Không bọc toàn bộ actor/critic update trong `no_grad()` chỉ vì encoder frozen.

### 17.4. Kiểm tra optimizer ownership và weights

```python
def assert_encoder_excluded(frozen_encoder, optimizers):
    encoder_param_ids = {id(p) for p in frozen_encoder.parameters()}
    optimizer_param_ids = {
        id(p)
        for optimizer in optimizers
        for group in optimizer.param_groups
        for p in group['params']
    }
    assert encoder_param_ids.isdisjoint(optimizer_param_ids)


def snapshot_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def assert_same_state(before, module):
    after = module.state_dict()
    assert before.keys() == after.keys()
    for name, previous in before.items():
        assert torch.equal(previous, after[name].detach().cpu()), name
```

Test phải thực hiện vài actor/critic updates thật rồi mới so before/after. Chỉ freeze mà không có backward/optimizer step trong test là chưa kiểm tra đường tích hợp.

## 18. Ghép với DSAC: search features và một vòng ALNS

### 18.1. Đề xuất `phi_t` 12 chiều

Tất cả mẫu số có epsilon bảo vệ; các scale `T0`, `F0`, `n_ref` được xác định trong run/profile. Đề xuất v1 giả định costs không âm và `F0>0`.

| Index | Feature | Quy tắc đề xuất |
|---:|---|---|
| 0 | Progress | `t/M` |
| 1 | SA temperature | `T_t/max(T0,eps)` |
| 2 | Current cost | `F(S_t)/max(F0,eps)` |
| 3 | Best cost | `F(S_best)/max(F0,eps)` |
| 4 | Current–best gap | `(F(S_t)-F(S_best))/max(abs(F(S_best)),eps)` |
| 5 | Fleet use | `N_veh(S_t)/max(m,1)` |
| 6 | Stagnation | `min(no_improve_count,M)/M` |
| 7 | Recent acceptance rate | Accepted/observed trong rolling window W |
| 8 | Recent repair failure rate | Failures/observed trong cùng window |
| 9 | Last realized cost improvement | `(F_previous-F_current)/max(F0,eps)` |
| 10 | Instance size | `n/n_ref` với n_ref cố định theo profile |
| 11 | Has history | 0 ở reset, 1 sau một complete iteration |

Ở reset, rates và last improvement bằng 0, `has_history=0`. Sau đó rates chia số observations thực có trong window, không chia cố định W khi chưa đủ W bước.

Đây là state tối thiểu đề xuất, không khẳng định đủ tính Markov. Có thể bổ sung previous action/usage history ở phiên bản sau, nhưng phải đổi `phi_schema_id`, dimension và actor checkpoint tương ứng. Structural action mask được truyền riêng, không nằm trong 12 features này.

### 18.2. Luồng một vòng đúng

```text
At start of iteration t:
  validate complete S_t
  schedule_t = evaluate_schedule(I, S_t)
  G_t = GraphBuilder(I, S_t, schedule_t)
  z_t = FrozenEncoder(Normalizer(G_t))
  phi_t = SearchFeatures(current, best, T_t, t, history)
  s_t = concat(z_t, phi_t)
  mask_t = structural_joint_action_mask(I, S_t)
  action = DSAC_actor(s_t, mask_t)               # exactly once

Environment executes:
  destroy -> partial + pool
  bounded repair with the preselected repair operator
  full feasibility validation
  if failure: keep current, skip SA
  else: SA decides accept/reject
  compute realized reward with old-best comparison
  update best/context and cool once

At end of iteration:
  build G_next from accepted incumbent S_next
  compute z_next and phi_next
  store one transition, including failure/rejection outcomes
```

Nếu candidate bị reject, routes có thể giữ nguyên nên `G_next=G_t` và có thể dùng lại `z_t` khi encoder input hoàn toàn không đổi. Nhưng `phi_next` thay đổi vì t, temperature hoặc history; không reuse toàn bộ `s_t` làm `s_next`.

Nếu candidate được accept, phải dùng accepted incumbent để dựng `G_next`, không luôn dùng best-so-far. Search có thể nhận worse candidate theo SA; current graph và best-cost summary đóng vai trò khác nhau.

### 18.3. Gradient paths

```text
G_t -- frozen encoder --> z_t ----+
                                 +--> actor loss --> actor parameters
phi_t --------------------------+
                                 +--> critic loss --> critic parameters

No SAC gradient/update path back into encoder weights or normalizer.
```

Frozen encoder không cần một bản target-GAT cập nhật Polyak. Target networks thuộc critics. Nếu dùng end-to-end encoder với target embedding khác, đó là architecture khác phải đặc tả lại.

## 19. Replay và cache trong thiết kế frozen

### 19.1. Phương án replay khởi đầu

Vì encoder và normalizer cố định, có thể lưu float32 states:

```text
state[140], action_id, reward, next_state[140]
mask[A], next_mask[A]
terminated, truncated, bootstrap_flag
instance_id, encoder_artifact_id, state_schema_id, action_registry_id
```

Replay entry cần đúng một complete iteration, không thêm entry riêng cho destroy rồi repair. Lưu trace/snapshot routes ở audit log bên ngoài buffer nếu cần tái tính features; không bắt buộc giữ full graph trên GPU trong replay v1.

Không dùng replay ảnh `uint8` và `/255` hiện có trong SAC Atari cho các features này.

### 19.2. Khi đổi encoder

Không trộn embeddings của hai checkpoint trong cùng replay rồi xem chúng là cùng state coordinates. Khởi động experiment mới hoặc rebuild states từ raw snapshots với compatibility policy được kiểm thử. Đổi encoder cũng có thể làm actor cũ không còn phù hợp dù `d_z` giữ nguyên.

### 19.3. Cache key

Một cache key an toàn cần nhận diện đủ encoder inputs:

```text
instance_content_hash
+ semantic_solution_signature (routes/vehicle/departure data needed by schema)
+ graph_schema_and_topology_id
+ normalizer_id
+ encoder_checkpoint_hash
```

Không cache duy nhất theo `instance_id`; graph còn phụ thuộc routing solution. Không dùng rounded total cost làm key; hai nghiệm ở ví dụ mục 3 có cùng cost nhưng graph khác.

Coding v1 nên dựng lại graph đầy đủ, đúng trước. Chỉ thêm incremental updates/caching sau khi có test so sánh với full rebuild.

## 20. Phân chia module và trách nhiệm khi bắt đầu code

Các đường dẫn dưới đây là **đề xuất tạo trong tương lai**, chưa được tạo bởi tài liệu này.

| Module dự kiến | Trách nhiệm | Điều cần từ module khác |
|---|---|---|
| `SAC-ALNS/gat/schema.py` | Feature order, units, dimensions, schema IDs | Profile đã chốt |
| `SAC-ALNS/gat/graph_builder.py` | Static/dynamic graph, index mapping, explicit self-loops | Complete validator và schedule đúng |
| `SAC-ALNS/gat/normalization.py` | Fit train-only, transform không mutate, save/load | Split manifest và raw features |
| `SAC-ALNS/gat/model.py` | GAT encoder và graph readout | Tensor contract |
| `SAC-ALNS/gat/heads.py` | Action-conditioned auxiliary prediction | Joint registry |
| `SAC-ALNS/gat/dataset.py` | Records, collator, feasible-label mask | Correct baseline operator engine |
| `SAC-ALNS/gat/collect.py` | Thu snapshots/outcomes có seed/provenance | ALNS step hoặc probe interface không mutate incumbent |
| `SAC-ALNS/gat/pretrain.py` | Training/validation/checkpoint selection | Encoder, heads, dataset |
| `SAC-ALNS/gat/checkpoint.py` | Validate schema, load strict, freeze wrapper | Weights và metadata |
| `SAC-ALNS/sacd/state.py` | `phi` và concat, action mask riêng | Environment search context |
| `SAC-ALNS/tests/test_graph_builder.py` | Node/edge/schedule mapping | Fixture hợp lệ |
| `SAC-ALNS/tests/test_gat_encoder.py` | Shapes, pooling, permutation, batch | Backend Torch/PyG đã pin |
| `SAC-ALNS/tests/test_frozen_gat.py` | Weights/buffers/optimizer/grad integration | DSAC vector networks |

Không thay `sacd/model.py` CNN bằng GAT rồi giữ nguyên image environment/replay. Routing environment, vector state, actor/critic input và buffer phải được migrate đồng bộ.

## 21. Checklist kiểm thử và tiêu chí hoàn thành

### 21.1. Graph correctness

- [ ] Node count =n+1, đúng một depot, mapping IDs chính xác.
- [ ] Complete validator chặn thiếu/trùng order trước graph build.
- [ ] Schedule features khớp timeline tính độc lập; fixture mục 3 đổi A/B cho các giá trị đã nêu.
- [ ] Route forward/reverse flags khớp sequence, gồm depot arcs và singleton routes.
- [ ] Distance/time edge attributes đúng chiều với asymmetric fixture.
- [ ] Mỗi node đúng một self-loop; không duplicate edge entries.
- [ ] Đổi thứ tự danh sách routes không đổi graph semantics.
- [ ] Đổi storage order node và remap mọi edges/features giữ equivalent graph.

### 21.2. Encoder correctness

- [ ] n=4/10/20 và batch hỗn hợp cho shapes như bảng.
- [ ] Batch-vs-single embeddings khớp trong eval mode với tolerance đã định.
- [ ] Permutation của node storage order không đổi graph embedding trong tolerance, ví dụ atol/rtol 1e-5 cho môi trường test cụ thể.
- [ ] Không so raw node output rows mà quên undo permutation khi test node embeddings.
- [ ] Pretraining backward tạo gradient hữu hạn ở encoder và heads trên nondegenerate test batch.
- [ ] Không bắt buộc mọi phần tử gradient đều khác 0 ở mọi batch; đó không phải invariant hợp lý.
- [ ] Không NaN/Inf cho zero-distance nodes, tight windows, singleton routes.

### 21.3. Dataset và loss

- [ ] Instance/day IDs không giao nhau giữa splits.
- [ ] Normalizer fit chỉ trên train và state không đổi khi transform validation/test.
- [ ] Labels tạo từ trước SA; regression chỉ dùng feasible candidates.
- [ ] All-failure minibatch có loss finite và regression branch đúng bằng 0.
- [ ] Có log class balance; không nhầm 100% accuracy trên tập toàn successful với model hữu ích.
- [ ] Operator/config/hash/seed đủ để tái tạo label.

### 21.4. Frozen integration

- [ ] Loader reject checkpoint thiếu hoặc schema mismatch.
- [ ] Encoder params `requires_grad=False`, `.grad is None` trong SAC training.
- [ ] Optimizer SAC không chứa encoder params.
- [ ] Parent `.train()` không bật lại train mode của frozen encoder.
- [ ] Encoder state_dict gồm parameters/buffers không đổi sau nhiều SAC updates.
- [ ] Actor/critics vẫn có gradients và ít nhất parameters phù hợp thay đổi trong một controlled optimizer test.
- [ ] Rejected/failure iteration giữ z khi graph không đổi nhưng cập nhật phi đúng.
- [ ] Replay lưu đúng một record/complete iteration và không trộn encoder IDs.

### 21.5. Empirical readiness khác với correctness

Đạt các test trên cho phép nói implementation đáp ứng contract đã kiểm tra. Để nói GAT có lợi, còn cần actor checkpoints thật, held-out repeated evaluation, cùng ALNS budget/initialization/operators và so sánh với DSAC không GAT. Không dùng kết quả mock 4.2.3 làm thay thế cho bước đó.

## 22. Các lỗi dễ mắc khi coding

| Hiện tượng/lỗi | Nguyên nhân cần kiểm tra | Cách sửa theo contract |
|---|---|---|
| Embedding không đổi dù route đổi | Chỉ dùng static features hoặc cache theo instance | Bổ sung đúng route/timetable features, sửa cache key |
| GAT weights đổi khi train SAC | Optimizer chứa encoder, wrapper không thật sự freeze | Ownership assertion và before/after state_dict test |
| Weights không đổi nhưng embedding nhiễu | Encoder còn train mode/dropout hoạt động | Giữ eval cả khi parent `.train()` |
| Actor không học | Bọc toàn bộ update trong no-grad hoặc detach sai actor output | No-grad chỉ ở encoder; giữ graph actor/critic |
| Autograd báo inference tensor error | Output inference-mode đi vào vùng gradient không phù hợp | Dùng no_grad ở encoder boundary hoặc chuyển tensor có kiểm thử |
| Graph batching sai | Dùng depot index 0 cho mọi graph hoặc pool toàn batch | Depot mask/batch vector; per-graph pooling |
| Invariance test fail | Numeric route IDs, tie-breaking theo storage order, mapping sai | Feature invariant, graph remap và tie policy rõ |
| Validation loss đẹp nhưng search không tốt | Task proxy yếu hoặc distribution mismatch | Kiểm tra baseline predictor và downstream ablation |
| Feasibility accuracy luôn gần 100% | Corpus gần như toàn label 1 | Báo class balance; thu task đa dạng có chủ đích |
| Regression NaN | Failed label NaN bị tính loss trước masking | Index feasible subset trước loss |
| Embedding cùng dimension nhưng policy hỏng | Feature order/schema/normalizer/checkpoint khác | Compatibility validation theo metadata, không chỉ shape |
| Overtime/TW features vô nghĩa | Nhầm minute-of-day với route duration hoặc service-start | Dùng schedule contract và unit tests |
| Attention bị diễn giải như feasibility | Nhầm learned aggregation với constraint validator | Feasibility luôn do deterministic engine kiểm tra |

## 23. Trình tự coding đề xuất

1. **Sửa routing validator/schedule contract trước.** Dùng fixture nhỏ chứng minh order coverage, waiting, capacity, time windows và duration đúng.
2. **Graph schema và GraphBuilder thuần dữ liệu.** In node/edge tables của một instance, so với route/timetable bằng tay; chưa cần GPU.
3. **Normalizer và graph tests.** Kiểm tra freeze statistics, remapping, self-loop và asymmetric arcs.
4. **Encoder nhỏ với random weights chỉ để shape/gradient tests.** Nhãn lúc này phải là random/untrained encoder, chưa phải pretrained Frozen GAT.
5. **Dataset collector và labels.** Thu nhỏ, kiểm tra class balance, failure semantics, split isolation và seed replay trước khi thu lớn.
6. **Pretraining thật và validation.** Tạo checkpoint có metrics, config và provenance; không đặt kết quả giả để mở bước tiếp.
7. **Freeze loader + vector DSAC integration.** Chạy controlled updates để chứng minh GAT không đổi và actor/critics có học.
8. **Held-out empirical comparison.** Cùng engine/objective/budget; đo cả quality lẫn graph/encoder overhead.

`SAC-ALNS/requirements.txt` hiện chứa Torch 1.7.0 và NumPy 1.17.3. Các mã khung ở đây không được tuyên bố tương thích nguyên trạng với môi trường cũ. Trước khi code chạy, chọn một cặp Torch/PyG được hỗ trợ trên máy, pin versions và xác nhận imports/CPU smoke test; chỉ thêm CUDA sau khi đường CPU đúng. Lượt viết tài liệu này không cài hoặc nâng dependency.

## 24. Câu mô tả ngắn dùng khi giải thích mô hình

> GAT được tiền huấn luyện riêng trên các trạng thái nghiệm hoàn chỉnh và outcome của thao tác ALNS, sau đó đóng băng trọng số cùng bộ chuẩn hóa. Trong mỗi vòng tìm kiếm, đồ thị của incumbent hiện tại vẫn được dựng và mã hóa lại để tạo embedding. DSAC kết hợp embedding này với search context rồi chọn một joint action gồm destroy, repair và mức phá hủy. ALNS thực hiện hành động; validator và simulated annealing quyết định nghiệm kế tiếp. SAC cập nhật actor và critics, nhưng không cập nhật GAT.

Đây là mô tả **kiến trúc dự kiến**. Chỉ chuyển sang cách viết “đã tiền huấn luyện/đã đánh giá” khi có checkpoint, logs và kiểm tra tương ứng. Các kích thước/schema trong file là proposal coding v1 và cần được đồng bộ với bản đặc tả chính thức khi tài liệu còn thiếu được khôi phục.
