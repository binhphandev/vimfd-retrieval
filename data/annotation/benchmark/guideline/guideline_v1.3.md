# Hướng dẫn gán nhãn benchmark ViMFR, phiên bản v1.3 (bản nháp, chưa khóa)

Trạng thái: nháp. Khóa sau vòng thử (xem `analysis_plan.md`). Sau khi khóa, chỉ sửa theo quy trình lô (G9).
Bảng đi kèm: `type_hierarchy.csv`, `color_table.csv`. Số điều khoản ghi vào cột `clause_id` của sheet.

## 1. Việc cần làm cho mỗi cặp

Mỗi dòng là một cặp (truy vấn, sản phẩm). Bạn thấy: truy vấn, các thuộc tính cần xét (`ask_1..ask_4`), tên, màu, mô tả, ảnh.
Bạn không thấy shop, hạng, điểm, hệ thống, nhãn của người khác.

Điền các cột:
- `v_loai`: giá trị cho **loại sản phẩm** (danh từ chính của truy vấn).
- `v_1..v_n`: giá trị cho thuộc tính thứ i trong `ask_i`.
- `evidence`: nguồn đã dùng (`name`, `colors`, `desc`, `image`), có thể nhiều nguồn.
- `clause_id`: điều khoản quyết định (ví dụ `L1`, `C3`). Nhiều thuộc tính thì ghi cách nhau dấu `;`.
- `flags`: `variant_only`, `near_color`, `conflict`, `gap` (có thể nhiều cờ, cách nhau `;`).
- `note`: ghi chú tự do, bắt buộc khi gán cờ `gap`.

Mỗi giá trị là một trong ba chữ:
- **K** (khớp): có bằng chứng sản phẩm đáp ứng.
- **M** (mâu thuẫn): có bằng chứng rõ ràng sản phẩm không đáp ứng.
- **X** (không xác minh được): không đủ bằng chứng để nói K hay M.

Nhãn 0/1/2 do script tính, bạn không chọn (xem mục 8).

## 2. Nguyên tắc chung

- **G1. Thứ tự bằng chứng:** tên sản phẩm, rồi trường màu, rồi ảnh, rồi mô tả. Nguồn trên thắng nguồn dưới khi chúng khác nhau, trừ khi điều khoản riêng nói khác.
- **G2. Không đoán.** Không dùng hiểu biết ngoài thẻ sản phẩm (ví dụ "hãng này thường làm cotton"). Không có bằng chứng thì X.
- **G3. Chỉ xét thuộc tính trong `ask_i`.** Chữ khác trong truy vấn đã được kiểm định trước, không xét thêm.
- **G4. Mô tả rỗng:** chỉ dùng tên, trường màu và ảnh. Phần lớn thuộc tính chất liệu, kiểu dáng, phong cách sẽ là X, đó là kết quả đúng.
- **G5. Hai nguồn xung đột mà không có điều khoản phân xử:** gán X, cờ `conflict`, ghi `note`.
- **G6. Tình huống chưa có điều khoản:** gán X, cờ `gap`, mô tả trong `note`. Không tự đặt quy tắc.
- **G7. Mù hệ thống:** không tìm cách biết cặp đến từ hệ thống nào hay là hạt giống. Không nhìn thư mục `_private`.
- **G8. Không gán dựa trên nhãn của người kia.** Không trao đổi về cặp cụ thể trong lúc gán lô.
- **G9. Không sửa hướng dẫn giữa vòng chính.** Điều khoản mới chỉ thêm sau lô, kèm tăng phiên bản và gán lại các cặp cùng loại tình huống.

## 3. Loại sản phẩm (L)

Quan hệ lấy từ `type_hierarchy.csv`. Xác định loại truy vấn từ danh từ chính của truy vấn, loại sản phẩm từ tên (rồi ảnh nếu tên không rõ).

- **L1. K** nếu loại sản phẩm trùng loại truy vấn, hoặc là loại con (hậu duệ) của nó, hoặc là bí danh (`alias_of`). Ví dụ: truy vấn "áo khoác", sản phẩm "áo khoác bomber" là K; "vớ" và "tất" là một.
- **L2. X** chỉ khi (a) loại truy vấn là loại con của loại sản phẩm (sản phẩm tổng quát hơn truy vấn, cùng nhánh), hoặc (b) tên và ảnh không cho biết loại sản phẩm. Nhận ra được sản phẩm là loại khác thì KHÔNG dùng L2. Ví dụ: truy vấn "áo khoác bomber", sản phẩm chỉ ghi "áo khoác".
- **L3. M** trong mọi trường hợp còn lại, kể cả hai loại anh em cùng cha (áo thun với áo polo, quần jean với quần kaki) và loại khác nhánh. v1.1: quần jean với quần short là M; ba lô với túi đeo chéo là M; kính, đèn, guốc, nón với áo/quần là M, kể cả khi loại sản phẩm không có trong bảng, miễn nhận ra rõ đó là hàng khác loại.
- **L4. Bộ nhiều món** (vest, suit, set): loại là loại của bộ. Truy vấn "quần âu" với sản phẩm là bộ vest gồm áo và quần là M, trừ khi tên nêu rõ bán riêng quần.
- **L5. Loại ngoài bảng:** chỉ dùng khi loại của TRUY VẤN không có trong bảng (lỗi bảng; ghi `gap` và báo người quản lý để thêm bảng, gán X). Sản phẩm thuộc loại ngoài bảng nhưng rõ ràng khác loại truy vấn thì theo L3 (M), không phải L5.
- **L7. (v1.3) Tên nêu nhiều loại** ("áo thun polo", "áo khoác blazer", "quần lót boxer"): K nếu BẤT KỲ loại nào trong tên khớp loại truy vấn (L1). Không gán M chỉ vì tên có thêm một loại khác. Ngoại lệ: bộ nhiều món (L4).
- **L6. Chính tả và bí danh (v1.1):** "ba lô" = balo; "nón" = mũ; "blazer" = áo vest; "jeans" = jean; "sơ mi" = áo sơ mi. Xem `type_hierarchy_v1.1.csv`.

## 4. Màu (C)

Chuẩn hóa màu truy vấn và các giá trị trường màu theo `color_table.csv` (cột `raw_variants`; bỏ "màu", mã số, đuôi `solid`/`wash` như bảng đã làm).

- **C1. K** nếu màu truy vấn trùng màu chuẩn của ít nhất một giá trị trong trường màu. Nếu sản phẩm có từ hai màu chuẩn khác nhau trở lên, vẫn K nhưng cờ `variant_only`.
- **C2. M** nếu trường màu có ít nhất một giá trị quy được về màu chuẩn, mọi giá trị đó thuộc **họ màu khác** với màu truy vấn, và không có giá trị lạ chưa quy được.
- **C6. (v1.3) Truy vấn màu "xanh" chung:** K nếu trường màu (hoặc tên) có bất kỳ màu họ xanh (xanh dương, xanh navy, xanh lá, xanh rêu, "xanh", green, blue, navy). Nếu nhiều màu xanh khác nhau, cờ `variant_only`. Không gán X.
- **C3. X, cờ `near_color`** nếu cùng họ màu nhưng khác màu chuẩn (xanh navy với xanh dương, kem với trắng).
- **C4. Trường màu rỗng hoặc không quy được:** dùng tên sản phẩm theo C1 đến C3. Tên không nêu màu thì dùng ảnh đại diện **chỉ khi** sản phẩm đơn sắc và màu rõ ràng (K nếu đúng màu truy vấn, M nếu khác họ). Còn lại X.
- **C5. Ảnh đại diện rõ ràng khác họ với trường màu/tên:** X, cờ `conflict`.

## 5. Chất liệu (V)

- **V1. K** nếu tên nêu chất liệu truy vấn (hoặc đồng nghĩa trong sheet `synonyms` của `attr_dictionary.xlsx`), hoặc mô tả nêu đó là chất liệu chính (đứng sau "chất liệu", "chất vải", "làm từ", "vải").
- **V2. M** nếu tên hoặc mô tả (cùng ngữ cảnh như V1) nêu rõ chất liệu chính khác (truy vấn cotton, sản phẩm polyester).
- **V3. Chất liệu pha:** chất liệu đứng đầu hoặc có tỉ lệ cao nhất là chất liệu chính (K nếu trùng truy vấn). Truy vấn nêu chất liệu phụ: X. Không rõ tỉ lệ: X.
- **V4. Da:** truy vấn "da" tổng quát, sản phẩm da thật hoặc da bò: K; da PU: X; truy vấn "da thật" hoặc "da bò", sản phẩm da PU: M.
- **V4b. (v1.3)** Truy vấn "da" chung: tên hoặc mô tả nêu "da"/"da bò"/"da thật" của sản phẩm là K (không đợi từ "chất liệu"). Chỉ "da PU" là X.
- **V6. (v1.2) Chữ "da" trong "poly 2 da", "2 da", "4 chiều" là lớp vải/độ co giãn, KHÔNG phải chất liệu da.** "Poly", "chất poly" = polyester (xem `synonyms`).
- **V7. (v1.2) Chất liệu ở tên là chất chính.** Tên nêu "Vải Kaki", "Vải Lyocell", "100% Wool" khi truy vấn là chất liệu khác → M (V2), không để X. Truy vấn chỉ là chất liệu phụ trong thành phần (ví dụ linen 7%) → X (V3), không K.
- **V8. (v1.2) Cùng một sản phẩm có nhiều chất liệu liệt kê (nhiều lựa chọn)** → K nếu truy vấn nằm trong danh sách, ghi cờ `variant_only`.
- **V5. Ảnh không dùng** để xác nhận hay bác chất liệu. Chỉ có ảnh: X.

## 6. Kiểu dáng (D)

Nhóm giá trị: **ôm** (slim fit, skinny), **vừa** (regular fit, comfort fit, straight fit, tapered), **rộng** (oversize, loose fit, relaxed fit, baggy, wide leg).

- **D1. K** nếu chữ trong tên hoặc mô tả nêu đúng kiểu dáng truy vấn hoặc đồng nghĩa trong `synonyms`.
- **D2. M** nếu chữ nêu rõ kiểu dáng thuộc nhóm đối lập (ôm với rộng).
- **D1b. (v1.2)** "ôm body", "form ôm", "body fit", "ôm dáng" = slim fit (xem `synonyms`): K. "Form rộng", "dáng thụng" = oversize.
- **D3. X** nếu chữ nêu kiểu dáng khác nhưng không đối lập (cùng nhóm, hoặc vừa với ôm/rộng), hoặc không có chữ nào về kiểu dáng.
- **D4. Ảnh không dùng ở v1** (chưa có thư viện ảnh minh họa). Vòng thử quyết định có thêm hay không.

## 7. Phong cách (P)

- **P1. K** nếu tên nêu đúng phong cách truy vấn hoặc đồng nghĩa; hoặc mô tả nêu sau "phong cách", "style" của chính sản phẩm. v1.1: phong cách trong đoạn "gợi ý phối đồ", "phối cùng", "kết hợp với" KHÔNG tính (là phong cách của outfit, không phải của sản phẩm) → X.
- **P1b. (v1.2)** K cũng nếu mô tả nêu sản phẩm DÀNH CHO / THIẾT KẾ THEO / MANG phong cách truy vấn hoặc đồng nghĩa ("dành cho nam giới yêu thích phong cách thanh lịch"), hoặc nêu dịp sử dụng đồng nghĩa với phong cách (công sở ↔ "đi làm", "gặp đối tác", "lịch lãm"). Đoạn "phối cùng", "gợi ý phối đồ", "kết hợp với … tạo phong cách …" vẫn KHÔNG tính (phong cách của outfit). Cần nhóm xác nhận trước khi khóa.
- **P1c. (v1.3)** Mở rộng P1b: động từ/cụm chỉ định phong cách gồm "phong cách", "tinh thần", "hơi hướng", "đậm chất", "thiết kế" + phong cách (ví dụ "được thiết kế trẻ trung", "mang tinh thần thể thao"). Câu có "phối", "kết hợp" vẫn không tính.
- **P2. M** chỉ khi chữ nêu phong cách đối lập đã liệt kê: công sở với thể thao hoặc streetwear; thể thao với smart casual.
- **P3. X** mọi trường hợp còn lại. Ảnh không dùng.

## 8. Nhãn chung (script tính, không do người chọn)

| Điều kiện | Nhãn |
|---|---|
| loại là M, hoặc có thuộc tính M | 0 |
| loại K và mọi thuộc tính K | 2 |
| còn lại (không có M, có ít nhất một X) | 1 |

Nhãn 1 nghĩa là "không sai nhưng chưa xác nhận đủ". Cờ không đổi nhãn, chỉ để phân tích sau.

## 9. Ví dụ

Truy vấn "áo thun cotton oversize đen" (`ask`: chất liệu = cotton, kiểu dáng = oversize, màu = đen).

| Sản phẩm | v_loai | chất liệu | kiểu dáng | màu | Nhãn |
|---|---|---|---|---|---|
| "Áo thun nam cotton form rộng", màu Đen | K (L1) | K (V1) | K (D1, "form rộng" ≡ oversize) | K (C1) | 2 |
| "Áo thun nam", màu Đen, mô tả rỗng | K (L1) | X (V5) | X (D3) | K (C1) | 1 |
| "Áo thun polyester slim fit đen" | K (L1) | M (V2) | M (D2) | K (C1) | 0 |
| "Áo sơ mi cotton oversize đen" | M (L3) | không cần xét | | | 0 |
| "Áo thun cotton oversize", màu Xanh dương | K (L1) | K (V1) | K (D1) | M (C2) | 0 |

## 10. Nhật ký phiên bản
- v1.1: thêm bí danh (nón, ba lô, blazer, jeans); siết L2, mở rộng L3, giới hạn L5, thêm L6; làm rõ P1 về đoạn gợi ý phối đồ. Gán lại các cặp có loại X do L2 hoặc L5 ở 4 lô B bị lỗi (G9).
- v1.2: thêm V6 đến V8, D1b, P1b và đồng nghĩa trong `attr_dictionary_v1.2.xlsx`. Gán lại các cặp CHAT_LIEU và PHONG_CACH bất đồng (xem `adjudicate_queue.csv`).
- v1.3: thêm L7, C6, V4b, P1c; bí danh áo phông, boxer, brief. Gán lại hạt giống trượt theo `seed_triage.csv`.
- v1.3 (bổ sung): L7 cho phép xen 1 từ giữa các từ của loại ("quần dài kaki" = quần kaki, "túi da đeo chéo" = túi đeo chéo); C7: trường màu chứa nguyên cụm màu truy vấn ("xanh tím than zigzag") là K; P4: nếu có chữ khớp phong cách truy vấn thì K, P2 chỉ áp dụng khi không có chữ khớp ("sporty smart casual" với truy vấn thể thao là K). Hạt giống không thỏa điều khoản (linen 7%, bamboo 35%, "basic" khác "tối giản") là lỗi hạt giống, thay hoặc bỏ.
