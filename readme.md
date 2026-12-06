# 의류 공장 팀별 생산성 예측 (Garment Worker Productivity Prediction)

2026-2학기 **기계학습실습** 기말 개별 프로젝트 저장소입니다.  
실제 의류 제조 공정 데이터(Tabular Data)를 바탕으로 팀별 실제 생산성(`actual_productivity`)을 예측하는 회귀 문제를 정의하고, 데이터 전처리·피처 엔지니어링·다양한 머신러닝 모델 및 앙상블을 비교하여 성능을 개선했습니다.

---

## 1. 파일 구성

```text
garment-productivity-ml/
├── data/
│   └── garments_worker_productivity.csv   # 원본 데이터셋 (1,197행 × 15열, 약 91.5 KB)
├── garment_productivity_ml.ipynb          # 전체 분석·전처리·모델링·시각화 Colab 노트북
└── README.md                              # 프로젝트 개요 및 Colab 실행 안내
```

---

## 2. 데이터셋 소개

- **출처**: [UCI Machine Learning Repository - Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees)
- **크기**: 1,197개 샘플, 15개 변수 (타겟: `actual_productivity`)
- **주요 특징 및 전처리 포인트**:
  - `department` 열의 공백 및 오타 노이즈 (`'finishing '` vs `'finishing'`, `'sweing'`) 정제
  - `wip`(미완성 재공품 수량) 결측치 506건이 100% `finishing` 부서에서만 발생하는 구조적 결측치임을 EDA로 확인하고 도메인 근거에 따라 `0`으로 대치
  - `date`에서 월/일 추출 및 작업자 수 기반 파생변수(`over_time_per_worker`, `incentive_per_worker` 등) 생성

---

## 3. Colab 기준 실행 방법

이 프로젝트는 **Google Colab** 환경에서 별도의 파일 수동 업로드 없이 바로 실행되도록 구성되어 있습니다.

1. [Google Colab](https://colab.research.google.com/)에 접속합니다.
2. 상단 메뉴에서 **`파일` → `노트 열기` → `GitHub` 탭**을 선택합니다.
3. GitHub URL 입력란에 아래 저장소 주소를 입력하고 `garment_productivity_ml.ipynb`를 엽니다.
   ```text
   https://github.com/kimdaehui123-code/garment-productivity-ml
   ```
4. 상단 메뉴에서 **`런타임` → `모두 실행`**을 클릭합니다.
   - 첫 번째 코드 셀이 자동으로 본 GitHub 저장소를 `/content/garment-productivity-ml` 경로에 `git clone`하고, `data/garments_worker_productivity.csv` 파일을 불러와 전처리·모델 학습·시각화까지 순서대로 실행합니다.
   - 별도의 구글 드라이브 마운트나 로컬 데이터 업로드가 필요하지 않습니다.

---

## 4. 평가 지표 및 주요 모델

- **데이터 분할**: 전체 데이터를 `Train (80%, 957건)`과 `Test (20%, 240건)`으로 분할하여 `Test` 정답을 분리한 뒤 예측 성능 평가
- **평가 지표**: `MAE` (Mean Absolute Error), `RMSE`, `R² Score`
- **비교 모델**: `KNeighborsRegressor`, `LinearRegression`, `Ridge`, `Lasso`, `DecisionTreeRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `XGBRegressor`, `LGBMRegressor`, `VotingRegressor`, `StackingRegressor`
