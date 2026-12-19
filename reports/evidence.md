# Bằng chứng cho báo cáo project

Tệp này được tạo bằng `python -m predictive_maintenance.report` (stage `report` của `dvc repro`) từ dữ liệu, mô hình và báo cáo giám sát của project. Không sửa tay; chạy lại pipeline để cập nhật.

## Bài toán và dữ liệu

- Bài toán: **phân loại trạng thái hỏng máy** thành 5 lớp: `No Failure`, `TWF`, `HDF`, `PWF`, `OSF`.
- Dataset: [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i), DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), dữ liệu mô phỏng, giấy phép CC BY 4.0.
- SHA-256 của CSV gốc: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
- Chỉ dùng sáu đặc trưng đầu vào; `UDI`, `Product ID` và các cờ chế độ hỏng không bao giờ là đầu vào. Các cờ TWF/HDF/PWF/OSF chỉ dùng để tạo nhãn.

### Quy tắc gán nhãn

- Bản ghi có nhiều chế độ hỏng giữ chế độ đầu tiên theo thứ tự TWF > HDF > PWF > OSF: **23** bản ghi.
- Bản ghi chỉ có RNF (hỏng ngẫu nhiên, `Machine failure` = 0) được xếp vào `No Failure`: **18** bản ghi.
- Bản ghi `Machine failure` = 1 nhưng không có chế độ hỏng bị loại: **9** bản ghi (UDI 1438, 2750, 4045, 4685, 5537, 5942, 6479, 8507, 9016).
- Còn lại **9,991** / 10,000 bản ghi.

| Trạng thái | Số bản ghi |
| --- | ---: |
| No Failure | 9,661 |
| TWF | 46 |
| HDF | 115 |
| PWF | 91 |
| OSF | 78 |

Chia stratified theo trạng thái, seed **42**: train **6,393**, validation **1,599**, test **1,999**.

## Quy tắc quyết định và lựa chọn mô hình

Mô hình trả xác suất cho năm trạng thái. Hệ thống cảnh báo khi P(hỏng) = 1 − P(No Failure) ≥ ngưỡng; khi cảnh báo, trạng thái dự đoán là chế độ hỏng có xác suất lớn nhất, ngược lại là `No Failure`. Ngưỡng được chọn trên validation để tối đa F2 của cảnh báo (ưu tiên recall). Mô hình được chọn theo **macro_f1** trên validation; test chỉ dùng một lần cho mô hình đã chọn. Các lớp được cân bằng bằng `class_weight` (LR, RF) hoặc `sample_weight` (XGBoost).

| Mô hình | Macro-F1 | Macro PR-AUC | Balanced acc. | Recall cảnh báo | Precision cảnh báo | Ngưỡng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.625 | 0.653 | 0.816 | 0.830 | 0.423 | 0.94 |
| Random Forest | 0.644 | 0.718 | 0.840 | 0.925 | 0.495 | 0.26 |
| XGBoost | 0.793 | 0.785 | 0.793 | 0.849 | 0.849 | 0.87 |

## Kết quả mô hình được chọn trên test

Mô hình: **XGBoost** (`predictive-maintenance-failure-state/4` trong MLflow Model Registry), ngưỡng **0.87**. Macro-F1 **0.732**, macro-F1 của bốn chế độ hỏng **0.667**, balanced accuracy **0.733**, macro PR-AUC **0.749**.

| Trạng thái | Số mẫu test | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Failure (No failure) | 1933 | 0.992 | 0.993 | 0.993 | 0.999 |
| TWF (Tool wear failure) | 9 | 0.167 | 0.111 | 0.133 | 0.095 |
| HDF (Heat dissipation failure) | 23 | 0.778 | 0.913 | 0.840 | 0.913 |
| PWF (Power failure) | 18 | 0.882 | 0.833 | 0.857 | 0.819 |
| OSF (Overstrain failure) | 16 | 0.867 | 0.812 | 0.839 | 0.919 |

Ma trận nhầm lẫn (hàng: thực tế, cột: dự đoán):

| Thực tế \ Dự đoán | No Failure | TWF | HDF | PWF | OSF |
| --- | ---: | ---: | ---: | ---: | ---: |
| **No Failure** | 1919 | 5 | 5 | 2 | 2 |
| **TWF** | 8 | 1 | 0 | 0 | 0 |
| **HDF** | 2 | 0 | 21 | 0 | 0 |
| **PWF** | 3 | 0 | 0 | 15 | 0 |
| **OSF** | 2 | 0 | 1 | 0 | 13 |

Cảnh báo hỏng (gộp mọi chế độ): precision **0.785**, recall **0.773**, F2 **0.775**, PR-AUC **0.822**, ROC-AUC **0.984**; phát hiện 51 lỗi, bỏ sót 15, cảnh báo nhầm 14.

![Ma trận nhầm lẫn và điểm theo trạng thái](figures/model_evaluation.png)

## Demo giám sát dữ liệu đầu vào

Mốc tham chiếu gồm **6,393** bản ghi train. Mỗi lô demo có **500** bản ghi từ tập test. Lô dịch chuyển được tạo bằng cách cộng 5 K vào nhiệt độ không khí, cộng 10 Nm vào mô-men xoắn và đặt 60% bản ghi thành loại H.

| Đặc trưng | Lô bình thường | Lô dịch chuyển | Ngưỡng | Cảnh báo lô dịch chuyển |
| --- | ---: | ---: | ---: | --- |
| Type | 0.020 | 0.530 | 0.10 | Có |
| Air temp | 0.037 | 0.779 | 0.20 | Có |
| Process temp | 0.039 | 0.039 | 0.20 | Không |
| Rotation | 0.038 | 0.038 | 0.20 | Không |
| Torque | 0.042 | 0.399 | 0.20 | Có |
| Tool wear | 0.036 | 0.036 | 0.20 | Không |

Lô bình thường: **ok**. Lô dịch chuyển: **alert** với các đặc trưng: **Type, Air temperature [K], Torque [Nm]**. Giá trị là khoảng cách total variation cho `Type` và thống kê KS cho đặc trưng số; đặc trưng số còn phải có p-value < 0.01 mới cảnh báo.

![So sánh mức dịch chuyển đầu vào](figures/drift_scores.png)

## Môi trường và giới hạn

Python 3.12.10; scikit-learn 1.9.1; XGBoost 3.4.1; MLflow 3.18.0.

AI4I là dữ liệu mô phỏng; nhãn mô tả trạng thái hỏng **tại bản ghi hiện tại**, không phải thời gian còn lại trước khi hỏng. Lớp TWF có rất ít mẫu và theo mô tả của bộ dữ liệu xảy ra ngẫu nhiên trong khoảng hao mòn 200–240 phút, nên khó phân biệt với `No Failure` từ sáu đặc trưng. Ngưỡng drift là ngưỡng demo; drift đầu vào không tự chứng minh hiệu năng đã giảm.
