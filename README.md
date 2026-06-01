# 🎨 Color Commerce — 발주 최적화 ML 시스템

> **H&M 3,178만 건 거래 데이터 기반 다중 앙상블 ML 시스템**  
> "컬러와 날씨가 의류 판매량에 영향을 준다" — 현업 MD 출신 팀원의 가설을  
> 분할 정복(Divide & Conquer) 아키텍처로 ML 검증한 프로젝트


---

## 📌 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 기간 | 2026.03 (2~3주) |
| 팀 구성 | 5명 |
| 본인 역할 | **Technical Architect (TA)** |
| 데이터 규모 | H&M 거래 데이터 3,178만 건 |
| 추가 데이터 | NASA 기후 데이터 + Naver DataLab |

---

## 🎯 해결한 문제

> "의류 판매량 예측 시 컬러·날씨·가격 효과를 단일 모델로 잡을 수 없다"

### 문제 발견 과정

```
단일 시계열 모델 시도
    → 날씨 피처 중요도 매우 낮게 나옴
    → "모델 구조 자체가 문제 아닌가?"

본인의 질문:
"특성별로 모델을 분리해야 진짜 효과가 보이지 않을까?"
    → 분할 정복(Divide & Conquer) 아키텍처 전환 제안
```

---

## 🏗️ ML 아키텍처 (본인 설계)

### 전체 구조

```
M0 (베이스라인) ─────────────────────────────► 절대 수요 예측 (91.43%)
    │
    ├── M1 (컬러-환경) ──► Color-Weather Multiplier (1.24%)
    ├── M2 (SKU 점유율) ──► Weather-Share (3.19%)
    ├── M3 (상품 모멘텀) ─► Product Momentum (4.07%)
    └── M4 (가격 탄력성) ─► LightGBM · 기여도 ~0% · Meta 피처로 포함
              │
              ▼
       META MODEL
       잔차 학습(Residual Learning) + Gamma 최적화
       pred = max(ŷ_m0 + γ × residual_pred, 0)
       γ Grid Search: 0.80 ~ 1.00
```

### 모델별 역할

| 모델 | 역할 | 기여도 | 알고리즘 |
|------|------|--------|----------|
| M0 | 절대 수요 예측 (베이스라인) | 91.43% | AutoGluon (LightGBM + XGBoost + CatBoost 앙상블) |
| M1 | 컬러 × 날씨 효과 | 1.24% | LightGBM |
| M2 | SKU 내부 배분 | 3.19% | LightGBM |
| M3 | 상품 판매력 변화 | 4.07% | LightGBM |
| M4 | 가격 탄력성 | ~0% | LightGBM (Meta 피처로 포함 유지) |
| Meta | 잔차 보정 + 결합 | — | LightGBM + Gamma 최적화 |

---

## 👤 본인 기여 영역

### 1. 시스템 아키텍처 설계
- 단일 모델 → **분할 정복 아키텍처** 전환 아이디어 제안
- Model 0~4 + Meta Model 5단 구조 설계
- 잔차 학습 + Gamma 최적화 결합 방식 설계

### 2. Model 0 구현 (베이스라인)
```python
# AutoGluon 시계열 앙상블
predictor = TabularPredictor(
    label='sales',
    eval_metric='mean_absolute_error'
)
predictor.fit(
    train_data,
    presets='best_quality',
    time_limit=3600
)
# LightGBM + XGBoost + CatBoost + 양수 제약 Ridge 결합
# WMAPE 손실 함수 적용
```

### 3. 검증 체계 설계
- **Walk-Forward CV** — 시계열 누수 방지
- Holdout / Future 세트 분리
- OOF(Out-of-Fold) 예측으로 Meta 모델 학습 데이터 생성

### 4. 협업 기반 분담
- 2주 시한 내 Model 0 완성 → 팀원에 튜닝 위임 (Time-box 전략)
- 본인은 Model 1~4 + Meta Model 구조 설계 병행

---

## 📐 Meta Model 핵심 수식

```python
# 잔차 학습
y_meta = y_true - pred_m0  # M0 예측 잔차를 타깃으로

# Gamma 최적화 (Grid Search)
gamma_candidates = np.arange(0.80, 1.01, 0.01)
best_gamma = optimize_gamma(gamma_candidates, y_true, pred_m0, pred_residual)

# 최종 예측
pred_final = np.maximum(pred_m0 + best_gamma * pred_residual, 0)
```

---

## 🔧 Tech Stack

`Python 3.10` `AutoGluon` `LightGBM` `XGBoost` `CatBoost`  
`Walk-Forward CV` `WMAPE` `pandas` `numpy` `scikit-learn`
