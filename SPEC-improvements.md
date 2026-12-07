# SPEC: Cải thiện toàn diện dự án Predictive Maintenance MLOps

Trạng thái: đề xuất (chưa triển khai). Phạm vi: `src/predictive_maintenance/`, `dvc.yaml`, `Dockerfile`, CI, tests.
Mọi điểm "Hiện trạng" dưới đây đã đối chiếu với code ở commit `f5dff06`.

## 0. Mục tiêu và không-mục-tiêu

**Mục tiêu**
1. Kết quả đánh giá đáng tin hơn (hiện chỉ có 1 lần chia, ~68 ca hỏng trong test).
2. Pipeline tái lập được từ máy lạ: một lệnh duy nhất, cấu hình tách khỏi code, DVC có params/metrics/remote.
3. Model được đóng gói, có phiên bản, truy vết ngược về dữ liệu + commit.
4. API an toàn và quan sát được (version, log, metrics, batch).
5. CI kiểm chứng toàn bộ chuỗi (lint, test, dvc repro bản nhỏ, docker build + smoke test).

**Không-mục-tiêu**: GPU, cloud, huấn luyện lại tự động, dữ liệu thật, đổi bài toán sang dự báo RUL.

## 1. Hiện trạng và vấn đề (xếp theo mức ảnh hưởng)

| # | Vấn đề | Vị trí | Hậu quả |
|---|--------|--------|---------|
| P1 | Một lần chia train/val/test, không CV; chọn mô hình **và** chọn ngưỡng trên cùng tập validation (1.600 dòng, ~54 ca hỏng) | `splits.py`, `train.py:choose_threshold` | Chênh lệch XGBoost/RF có thể là nhiễu; ngưỡng 0,15 bị overfit validation; test không có khoảng tin cậy |
| P2 | Không tune siêu tham số, không hiệu chỉnh xác suất | `train.py:candidates` | `failure_probability` của API không phải xác suất đúng nghĩa (XGBoost và LR `balanced` bị lệch) |
| P3 | Cấu hình hard-code (seed, ngưỡng KS, siêu tham số, đường dẫn) | khắp `src/` | Không thể chạy thí nghiệm bằng `dvc exp`, DVC không phát hiện đổi tham số |
| P4 | `dvc.yaml` không khai báo `params:` và `metrics:`; không có remote; `download` không kiểm tra hash | `dvc.yaml`, `.dvc/config`, `data.py` | Không `dvc metrics diff`, không `dvc pull`; dữ liệu tải về có thể đổi mà không bị phát hiện |
| P5 | MLflow chỉ log file joblib thô; không `log_model` có signature, không tag git SHA / data hash, không registry | `train.py` | Không truy vết model → dữ liệu/commit; không nạp được bằng `mlflow.pyfunc` |
| P6 | Giám sát chỉ so sánh đặc trưng đầu vào; không theo dõi phân phối điểm dự đoán; reference lưu CSV không kèm phiên bản | `monitor.py` | Không phát hiện prediction drift; không biết reference thuộc model nào |
| P7 | API: không có version model/commit trong phản hồi, không batch, không log có cấu trúc, không `/metrics`, ràng buộc đầu vào lỏng (nhiệt độ > 0 K bất kỳ) | `api.py` | Khó debug sản xuất; giá trị phi vật lý vẫn được dự đoán |
| P8 | Docker chạy root, không `HEALTHCHECK`, base `python:3.13` trong khi CI/venv dùng 3.12, `joblib.load` file từ volume | `Dockerfile` | Lệch môi trường; rủi ro an toàn khi nạp pickle không tin cậy |
| P9 | CI chỉ chạy `pytest`; không lint, không train, không docker build | `.github/workflows/ci.yml` | Lỗi ở train/Docker chỉ phát hiện thủ công |
| P10 | Không có test cho `train.py`, `splits.py`, `data.py`; API test dùng FakeModel nên không bắt lỗi contract thật | `tests/` | Hồi quy khó bị bắt |
| P11 | Hướng dẫn chạy chỉ PowerShell; không Makefile/task runner; không lockfile | `README.md` | Người dùng Linux/WSL phải tự dịch lệnh |

## 2. Thiết kế đích

```
params.yaml ──► dvc.yaml: download → validate → split → train → evaluate → package
                                         │          │         │          │
                                 data/ (hash)   models/   metrics.json  MLflow (git_sha, data_md5)
                                                                           │
                                       artifacts/bundle (model + threshold + calibrator + schema + version)
                                                                           │
                       FastAPI /predict /predict/batch /health /metrics ◄──┘
                                                                           │
          monitor: drift đặc trưng + drift điểm dự đoán, reference gắn model_version
```

## 3. Hạng mục và code đề xuất

### 3.1 `params.yaml` + cấu hình có kiểu (P3, P4)

`params.yaml`:
```yaml
seed: 42
split: {test_size: 0.2, cv_folds: 5}
threshold: {beta: 2, min_precision: 0.5}
models:
  logistic_regression: {C: 1.0, max_iter: 1000}
  random_forest: {n_estimators: 300, min_samples_leaf: 2, max_depth: null}
  xgboost: {n_estimators: 300, max_depth: 4, learning_rate: 0.05, subsample: 0.9, colsample_bytree: 0.9}
calibration: {method: isotonic}   # hoặc sigmoid / none
monitor: {ks_threshold: 0.20, p_value: 0.01, tv_threshold: 0.10, min_rows: 100, psi_threshold: 0.2}
```

`src/predictive_maintenance/config.py`:
```python
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class Params:
    seed: int
    raw: dict

def load_params(path: Path = Path("params.yaml")) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))
```
Thêm `pyyaml` vào dependencies. Mọi module đọc từ `load_params()` thay vì hằng số.

### 3.2 Đánh giá đáng tin hơn (P1)

- Giữ test 20 % **chưa chạm tới** đến bước `evaluate`.
- Trên 80 % còn lại dùng `StratifiedKFold(5)` lặp 3 lần để: (a) so sánh mô hình bằng PR-AUC trung bình ± độ lệch chuẩn, (b) chọn ngưỡng từ **dự đoán out-of-fold** (không phải một validation nhỏ).
- Chọn mô hình theo trung bình CV; nếu chênh lệch < 1 độ lệch chuẩn thì ưu tiên mô hình đơn giản hơn (quy tắc 1-SE).
- Báo cáo test kèm khoảng tin cậy bootstrap 95 %.

```python
# evaluate.py (trích)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict

def oof_scores(pipeline, x, y, seed, folds=5, repeats=3):
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    per_repeat = []
    for train_idx, valid_idx in cv.split(x, y):
        m = clone(pipeline).fit(x.iloc[train_idx], y.iloc[train_idx])
        p = m.predict_proba(x.iloc[valid_idx])[:, 1]
        per_repeat.append((valid_idx, p, average_precision_score(y.iloc[valid_idx], p)))
    return per_repeat

def bootstrap_ci(y_true, proba, threshold, metric, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true)); stats = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if y_true[s].sum() == 0:
            continue
        stats.append(metric(y_true[s], proba[s] >= threshold))
    return tuple(np.percentile(stats, [2.5, 97.5]))
```

Ngưỡng: tối đa F2 **với ràng buộc** `precision >= min_precision` (tham số) để tránh ngưỡng cực thấp.

### 3.3 Tune và hiệu chỉnh xác suất (P2)

- `optuna` (hoặc `RandomizedSearchCV` để ít phụ thuộc) tối đa 30 lần thử cho XGBoost/RF, tối ưu PR-AUC CV. Khoảng tìm kiếm khai báo trong `params.yaml`.
- Với XGBoost dùng `scale_pos_weight = n_neg / n_pos` để nhất quán với hai mô hình còn lại (`class_weight`), thay vì không cân bằng như hiện tại.
- Hiệu chỉnh bằng `CalibratedClassifierCV(cv=5, method=params.calibration.method)` bao quanh pipeline thắng; lưu Brier score và đường calibration vào metrics.

### 3.4 DVC đầy đủ (P4)

```yaml
# dvc.yaml
stages:
  download:
    cmd: python -m predictive_maintenance.data
    deps: [src/predictive_maintenance/data.py]
    outs: [data/raw/ai4i2020.csv]
  validate:
    cmd: python -m predictive_maintenance.validate
    deps: [data/raw/ai4i2020.csv, src/predictive_maintenance/validate.py]
    outs: [reports/data_validation.json]
  train:
    cmd: python -m predictive_maintenance.train
    deps: [data/raw/ai4i2020.csv, src/predictive_maintenance]
    params: [seed, split, models, calibration, threshold]
    outs: [artifacts/model.joblib, artifacts/reference.csv]
    metrics: [artifacts/metrics.json: {cache: false}]
    plots:
      - artifacts/pr_curve.csv: {x: recall, y: precision}
```

- `data.py`: kiểm tra SHA-256 của file tải về so với giá trị ghi trong `params.yaml` (`data.sha256`), lỗi rõ ràng nếu khác; thêm retry 3 lần với backoff.
- Cấu hình remote: `dvc remote add -d local-storage ../dvc-store` (hoặc DagsHub/S3 nếu muốn); ghi cách dùng vào README.
- Thay `README` bằng `dvc exp run -S models.xgboost.max_depth=6` làm ví dụ so sánh thí nghiệm.

### 3.5 MLflow có truy vết (P5)

```python
import subprocess, hashlib
git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
data_md5 = hashlib.md5(Path(data_path).read_bytes()).hexdigest()
mlflow.set_tags({"git_sha": git_sha, "data_md5": data_md5, "dvc_stage": "train"})
signature = mlflow.models.infer_signature(x_train, best_pipeline.predict_proba(x_train)[:, 1])
mlflow.sklearn.log_model(best_pipeline, "model", signature=signature, input_example=x_train.head(3),
                         registered_model_name="predictive-maintenance")
mlflow.log_params(flatten(params))
mlflow.log_dict(comparison, "cv_comparison.json")
```
Tùy chọn: dùng alias `champion` trong registry; API đọc `models:/predictive-maintenance@champion` khi `MODEL_URI` được đặt, mặc định vẫn là file bundle để chạy offline.

### 3.6 Bundle model có schema và phiên bản (P5, P7)

`package.py` ghi `artifacts/model.joblib` + `artifacts/model_card.json`:
```json
{"model_version": "<git_sha[:8]>-<data_md5[:8]>", "trained_at": "...", "threshold": 0.15,
 "features": [...], "metrics": {...}, "sklearn": "1.9.1", "xgboost": "3.4.1"}
```
Khi nạp model, API kiểm tra `features` khớp `FEATURES` và phiên bản sklearn khớp môi trường; lệch thì `/health` trả 503 kèm lý do.

### 3.7 API (P7)

- Phản hồi thêm `model_version`; thêm `POST /predict/batch` (tối đa 1.000 dòng, giới hạn bằng pydantic `conlist`).
- Ràng buộc vật lý lấy từ phạm vi dữ liệu huấn luyện (lưu trong model card): từ chối hoặc gắn cờ `out_of_range` thay vì dự đoán im lặng.
- Log có cấu trúc JSON (request id, độ trễ, xác suất, quyết định) bằng `logging` + middleware; **không** log dữ liệu nhạy cảm nếu sau này có.
- `GET /metrics` định dạng Prometheus (`prometheus-client`): đếm request, histogram độ trễ, đếm theo `predicted_failure`.
- Nạp model lúc khởi động bằng `lifespan` thay vì `lru_cache` lazy; `/health` = liveness, `/ready` = model đã nạp và hợp lệ.
- Thêm lớp cắt `ModelBundle` để tách hạ tầng khỏi route, dễ test.

```python
@asynccontextmanager
async def lifespan(app):
    app.state.bundle = ModelBundle.load(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
    yield

class PredictionResponse(BaseModel):
    failure_probability: float
    predicted_failure: bool
    threshold: float
    model_version: str
    out_of_range: list[str] = []
```

### 3.8 Giám sát (P6)

- Thêm **PSI** (population stability index) bên cạnh KS: PSI ≥ 0,2 = cảnh báo; ít nhạy với cỡ mẫu hơn KS.
- Lưu `reference_scores.csv` (điểm dự đoán trên train/OOF); so sánh phân phối điểm lô mới bằng KS + tỷ lệ cảnh báo (alert rate). Lệch lớn trong alert rate là tín hiệu sớm khi chưa có nhãn.
- `reference.csv` thêm file `reference_meta.json` ghi `model_version`; monitor từ chối so sánh nếu `model_version` khác model đang chạy.
- Ghi báo cáo vào MLflow (experiment `monitoring`) để có lịch sử theo thời gian.

### 3.9 Docker (P8)

```dockerfile
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY requirements-api.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "predictive_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]
```
- Thống nhất **Python 3.12** ở Dockerfile, CI và README (hiện 3.13 / 3.12 / "3.11–3.13").
- Thêm `docker-compose.yml` chạy API + MLflow UI, mount `artifacts/` read-only.
- Sinh `requirements-api.txt` từ `pyproject.toml` bằng `pip-compile`/`uv pip compile` để tránh lệch pin thủ công.

### 3.10 CI/CD (P9)

```yaml
jobs:
  lint-test:
    steps:
      - run: python -m pip install -e '.[dev,train]'
      - run: ruff check . && ruff format --check .
      - run: python -m pytest --cov=predictive_maintenance --cov-fail-under=80
  pipeline-smoke:
    needs: lint-test
    steps:
      - run: python -m predictive_maintenance.simulate_dataset --rows 2000 --out data/raw/ai4i2020.csv  # dữ liệu tổng hợp, không cần mạng
      - run: dvc repro --no-download || python -m predictive_maintenance.train
      - run: python -m predictive_maintenance.report
  docker:
    needs: pipeline-smoke
    steps:
      - run: docker build -t pm-api .
      - run: |
          docker run -d -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" --name api pm-api
          sleep 5 && curl -fsS localhost:8000/health
          curl -fsS -X POST localhost:8000/predict -H 'content-type: application/json' \
            -d '{"type":"L","air_temperature":298.1,"process_temperature":308.6,"rotational_speed":1551,"torque":42.8,"tool_wear":0}'
```
- Thêm `pre-commit` (ruff, trailing-whitespace, check-yaml) và `dependabot.yml` cho pip + actions.
- Job lịch hằng tuần chạy `dvc repro` với dữ liệu UCI thật để phát hiện nguồn dữ liệu đổi.

### 3.11 Tests (P10)

Thêm:
- `test_splits.py`: không rò rỉ chỉ số giữa train/val/test; stratify giữ tỷ lệ hỏng sai số < 0,5 điểm phần trăm; tái lập với cùng seed.
- `test_train.py`: huấn luyện trên dữ liệu tổng hợp 500 dòng, kiểm tra các artifact tồn tại, `metrics.json` đúng schema, ngưỡng nằm trong [0,05; 0,95], tái lập (hai lần chạy cho cùng metric).
- `test_data.py`: `urlopen` được mock; hash sai → lỗi; zip thiếu file → lỗi.
- `test_api_integration.py`: nạp model **thật** từ fixture (train nhanh trong `conftest.py`, scope session), kiểm tra batch, out-of-range, model_version, 503 khi thiếu artifact.
- `test_monitor_psi.py`: PSI = 0 với cùng phân phối, > 0,2 với lệch rõ ràng.
- Property test (hypothesis) cho `MachineReading`: mọi đầu vào hợp lệ không gây 500.

### 3.12 Tiện ích và tài liệu (P11)

- `Makefile` (và `tasks.ps1` tương đương cho Windows): `make setup | data | train | test | api | docker | report | clean`.
- README: tách "Chạy trên Linux/macOS/WSL" và "Windows PowerShell"; thêm sơ đồ DVC DAG (`dvc dag --md`).
- Thêm `LICENSE`, `CONTRIBUTING.md` ngắn, `MODEL_CARD.md` sinh từ `model_card.json`.

## 4. Lộ trình và tiêu chí chấp nhận

| Pha | Nội dung | Tiêu chí chấp nhận |
|-----|----------|--------------------|
| 1 (nền tảng) | 3.1, 3.4, 3.9 (Python 3.12), 3.12 Makefile | `dvc repro` chạy 1 lệnh trên máy sạch; đổi `params.yaml` làm DVC chạy lại đúng stage; `dvc metrics show` hoạt động |
| 2 (độ tin cậy) | 3.2, 3.3, 3.11 (splits/train/data) | Báo cáo có CV mean ± std và CI bootstrap; Brier score trước/sau hiệu chỉnh được ghi; coverage ≥ 80 % |
| 3 (truy vết) | 3.5, 3.6 | Từ `model_version` truy ra được commit + hash dữ liệu + MLflow run; API từ chối model lệch schema |
| 4 (vận hành) | 3.7, 3.8, 3.10 | Smoke test CI qua Docker xanh; `/metrics` có số liệu; monitor báo drift cả điểm dự đoán |

Thứ tự này giữ dự án luôn chạy được sau mỗi pha. Pha 2 có thể làm thay đổi con số trong báo cáo LaTeX; sau pha 2 cần chạy lại `python -m predictive_maintenance.report` và `latex-report/generate_assets.py`.

## 5. Rủi ro và quyết định cần xác nhận

1. **Con số báo cáo sẽ đổi** (PR-AUC 0,825, recall 0,794...) khi chuyển sang CV + hiệu chỉnh; báo cáo LaTeX 50 trang phải cập nhật. Có chấp nhận không?
2. **Thêm phụ thuộc**: `pyyaml`, `prometheus-client`, `ruff`, `pytest-cov`, tùy chọn `optuna`. Có muốn giữ mức tối thiểu (bỏ optuna, dùng `RandomizedSearchCV`) không?
3. **DVC remote**: thư mục cục bộ, DagsHub hay S3? Mặc định đề xuất thư mục cục bộ để không cần tài khoản.
4. **MLflow registry**: dùng SQLite hiện tại (đủ cho học tập) hay dựng server riêng trong docker-compose?
5. **Dữ liệu tổng hợp cho CI**: chấp nhận sinh dữ liệu giả có cùng schema để CI không phụ thuộc mạng UCI.
