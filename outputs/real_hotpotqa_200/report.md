# Lab 16 — Reflexion Agent: Detailed Benchmark Report

**Dataset:** HotpotQA (Hugging Face distractor split) — 200 câu hỏi  
**Date:** 2026-04-23  
**Mode:** real (OpenAI `gpt-4o-mini`, temperature=0)  
**Agents:** ReAct (single-attempt) vs Reflexion (max 3 attempts)  
**Total records:** 400 (200 per agent)

---

## 1. Kết quả tổng quan

| Metric | ReAct | Reflexion | Delta (Reflexion − ReAct) |
|---|---:|---:|---:|
| Exact Match (EM) | 0.805 | **0.840** | **+0.035** |
| Số câu đúng / 200 | 161 | **168** | +7 câu |
| Avg attempts | 1.00 | 1.39 | +0.39 |
| Avg tokens / câu | 1,678.78 | 2,443.65 | +764.87 |
| Avg latency (ms) | 2,359.69 | 3,720.80 | +1,361.11 |

**Kết luận nhanh:** Reflexion cải thiện EM thêm **3.5 điểm phần trăm** (80.5% → 84.0%) với chi phí tăng thêm ~765 tokens và ~1.36 giây mỗi câu.

---

## 2. Phân tích chi tiết theo Agent

### 2.1 ReAct (single-attempt)

| Chỉ số | Giá trị |
|---|---|
| Tổng mẫu | 200 |
| Đúng | 161 (80.5%) |
| Sai | 39 (19.5%) |
| Token — min / median / max | 659 / 1,652 / 2,555 |
| Token — stdev | 309 |
| Latency — min / median / max (ms) | 1,638 / 2,236 / 8,637 |
| Latency — stdev (ms) | 657 |
| Tổng tokens tiêu thụ | 335,756 |

ReAct có **phân phối token rất ổn định** (stdev nhỏ = 309) vì mỗi câu chỉ gọi LLM đúng 1 lần. Latency outlier cao nhất là 8,637ms — nhiều khả năng do mạng hoặc context dài.

### 2.2 Reflexion (max 3 attempts)

| Chỉ số | Giá trị |
|---|---|
| Tổng mẫu | 200 |
| Đúng | 168 (84.0%) |
| Sai | 32 (16.0%) |
| Token — min / median / max | 655 / 1,801 / 7,598 |
| Token — stdev | 1,542 |
| Latency — min / median / max (ms) | 1,478 / 2,120 / 19,571 |
| Latency — stdev (ms) | 3,291 |
| Tổng tokens tiêu thụ | 488,730 |

**Phân phối số lần thử:**

| Attempts | Số câu | Tỷ lệ |
|---:|---:|---:|
| 1 (đúng ngay) | 156 | 78.0% |
| 2 | 10 | 5.0% |
| 3 | 34 | 17.0% |

Reflexion có **stdev token rất cao (1,542)** vì các câu cần 3 lần thử tiêu thụ gấp 3–4× token so với câu đúng ngay. Latency outlier 19,571ms tương ứng với những câu cần đủ 3 vòng reflection.

---

## 3. Phân tích Recovery (Khả năng phục hồi)

Trong 200 câu của Reflexion:

```
Cần retry (attempts > 1):    44 câu  (22.0%)
├── Phục hồi thành công:     12 câu  (27.3% của 44)
└── Vẫn sai sau reflection:  32 câu  (72.7% của 44)
```

**Recovery rate: 27.3%** — tức là cứ ~4 câu Reflexion cần retry thì 1 câu được sửa đúng nhờ reflection memory.

### Token overhead vs EM gain

| Chỉ số | Giá trị |
|---|---|
| Tổng token overhead (Reflexion − ReAct) | +152,974 tokens |
| Overhead trung bình / câu | +765 tokens |
| EM tuyệt đối cải thiện | +0.035 (3.5%) |
| EM gain / 1,000 token overhead | **0.046** |

Mỗi 1,000 token thêm vào đổi lấy ~0.046 điểm EM — đây là mức hiệu quả hợp lý cho HotpotQA multi-hop.

---

## 4. Phân tích Failure Modes

| Failure Mode | ReAct | Reflexion | Ghi chú |
|---|---:|---:|---|
| `none` (đúng) | 161 | 168 | |
| `wrong_final_answer` | 39 | 32 | Reflexion giảm được 7 câu |
| Tổng sai | 39 | 32 | −17.9% |

Tất cả lỗi đều thuộc loại `wrong_final_answer`. Không quan sát thấy các pattern lỗi phức tạp hơn (`entity_drift`, `incomplete_multi_hop`, `looping`, `reflection_overfit`) do HotpotQA distractor validation chỉ chứa câu hỏi dạng `hard` — evaluator ghi nhận lỗi chung là sai đáp án cuối.

---

## 5. Ví dụ minh họa

### 5.1 ReAct sai — Reflexion sửa đúng (attempt 2)

> **Q:** What class of instrument does Apatim Majumdar play?  
> **Gold:** `strings`  
> **ReAct:** *(sai)*  
> **Reflexion attempt 2:** `String instrument` → ✅ (evaluator chấp nhận)

Reflection giúp agent chú ý đến từ khóa "class of instrument" thay vì trả lời tên cụ thể.

---

> **Q:** The Prussian General Carl von Clausewitz is associated with what type of realism?  
> **Gold:** `Modern thinkers associated with classical realism are Carl von Clausewitz`  
> **Reflexion attempt 2:** `Classical realism` → ✅

---

### 5.2 ReAct sai — Reflexion vẫn sai (attempt 3)

> **Q:** Did John Updike and Tom Clancy both publish more than 15 bestselling novels?  
> **Gold:** `yes`  
> **ReAct:** `No`  
> **Reflexion:** Vẫn `No` sau 3 lần — do evaluator không tìm được bằng chứng ngược lại trong context.

---

> **Q:** The facility where Robert Croft worked as a navy instructor was also known as?  
> **Gold:** `"Home of the Submarine Force"`  
> **ReAct:** `US Naval Submarine Base New London`  
> **Reflexion:** Vẫn sai — câu trả lời đúng về mặt thực tế nhưng không khớp exact match với gold answer.

---

### 5.3 ReAct sai do entity drift

> **Q:** In what city is the company that Fastjet Tanzania was originally founded as a part of?  
> **Gold:** `Nairobi, Kenya`  
> **ReAct:** `Dar es Salaam` *(dừng ở hop 1 — tìm thấy city của Tanzania, không hop sang công ty gốc)*

---

## 6. Nhận xét và Phân tích

### Khi nào Reflexion hiệu quả?
- Câu hỏi cần **2 reasoning hops** mà Agent dừng quá sớm ở hop 1 (entity drift, incomplete multi-hop)
- Câu hỏi về **classification** (loại nhạc cụ, loại chủ nghĩa, loại species) — reflection giúp agent focus vào "class" thay vì tên cụ thể
- Câu hỏi **so sánh** (who has more X) — cần đọc đủ cả 2 đoạn context

### Khi nào Reflexion không hiệu quả?
- **Exact match quá nghiêm ngặt**: Agent trả lời đúng về nghĩa nhưng sai format (ví dụ: `"Home of the Submarine Force"` vs `US Naval Submarine Base New London`)
- **Context không đủ**: Gold answer cần thông tin nằm ngoài context passages được cung cấp
- **Evaluator bias**: Evaluator tự đưa ra nhận xét sai dẫn đến reflection sai hướng
- **Yes/No questions**: Mô hình có xu hướng bảo thủ, reflection không thay đổi được prior

### Trade-off thực tế

Với ngữ cảnh production:
- Nếu ưu tiên **độ chính xác**: Reflexion (+3.5% EM) xứng đáng với chi phí thêm
- Nếu ưu tiên **chi phí/latency**: ReAct đủ tốt (80.5%), nhanh hơn ~1.4× và rẻ hơn ~31%
- **Ngưỡng tối ưu**: 2 attempts thay vì 3 — câu `attempts=3` thường vẫn sai (34/44 multi-attempt câu dùng 3 attempts, recovery rate thấp)

---

## 7. Extensions đã triển khai

| Extension | Mô tả |
|---|---|
| `structured_evaluator` | Evaluator trả về JSON `{score, reason, missing_evidence, spurious_claims}` |
| `reflection_memory` | Reflection notes được tích lũy và truyền vào Actor mỗi attempt |
| `benchmark_report_json` | Report xuất đủ `report.json` + `report.md` + JSONL theo đúng schema |

---

## 8. Kết luận

Thực nghiệm trên 200 mẫu HotpotQA (distractor, hard level) xác nhận rằng cơ chế Reflexion cải thiện có ý nghĩa so với baseline ReAct đơn giản:

- **EM tăng từ 80.5% lên 84.0%** (+3.5 điểm tuyệt đối)
- **Recovery rate 27.3%** — cứ 4 câu cần retry có 1 câu được sửa đúng
- **Chi phí tăng ~46%** về token và ~58% về latency

Kết quả cho thấy reflection memory có giá trị thực sự trong các tác vụ multi-hop reasoning, nhưng hiệu quả bị giới hạn bởi chất lượng evaluator và khả năng exact-match của gold answers. Các câu hỏi yes/no và các câu cần bằng chứng ngoài context vẫn là điểm yếu chính của cả hai agent.
