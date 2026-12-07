# So sánh trước/sau pha 2

Baseline: `reports/baseline_metrics.json` (một lần chia, chọn mô hình và ngưỡng trên validation 1.600 dòng).
Pha 2: `artifacts/metrics.json` (CV 5×3, tune nhẹ, hiệu chỉnh isotonic, ngưỡng out-of-fold với precision ≥ 0,5).

| Chỉ số trên test (2.000 dòng, 68 ca hỏng) | Baseline | Pha 2 | Khoảng tin cậy 95% (pha 2) |
| --- | ---: | ---: | --- |
| Mô hình | XGBoost | XGBoost (hiệu chỉnh) | |
| Ngưỡng | 0,15 | 0,20 | |
| PR-AUC | 0,819 | 0,841 | 0,759 – 0,909 |
| Precision | 0,581 | 0,688 | 0,581 – 0,788 |
| Recall | 0,794 | 0,809 | 0,700 – 0,898 |
| Bỏ sót / cảnh báo nhầm | 14 / 39 | 13 / 25 | |

Đọc kết quả cẩn thận:
- Khoảng tin cậy rộng (PR-AUC rộng ±0,07). Chênh lệch 0,819 → 0,841 **nằm trong nhiễu** của một tập test chỉ có 68 ca hỏng; không kết luận pha 2 "tốt hơn" về mô hình, chỉ có thể nói đánh giá giờ trung thực hơn.
- Phần cải thiện rõ nhất là độ tin cậy của quy trình: ngưỡng không còn bị tối ưu trên một validation nhỏ, và có số đo bất định.
- Brier out-of-fold giảm 0,0151 → 0,0130 nhờ hiệu chỉnh, nên `failure_probability` của API gần xác suất thật hơn.
- Baseline README cũ ghi PR-AUC 0,825 và 34 cảnh báo nhầm; chạy lại trên máy này cho 0,819 và 39 (khác phiên bản thư viện), nên bảng trên dùng số chạy lại.
