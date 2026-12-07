# Evaluation & XAI# Evaluation & XAI

에이전틱 RAG + 강화학습 로보어드바이저의 **평가·설명 가능성(XAI) 모듈**입니다.
강화학습(PPO) 투자 전략을 단순 전략과 **같은 조건**에서 백테스트해 통계적으로 검증하고,
PPO의 자산 비중 결정을 **SHAP**으로 설명해 API로 제공합니다.

> 교육용이며 실제 투자 조언에 사용할 수 없습니다. 백테스트 성과는 미래 수익을 보장하지 않습니다.
> 모든 실제 결과는 **잠정(provisional)** 상태입니다. 환율·무위험수익률(RF) 등이 확정되지 않아 과제 최종 판정은 `incomplete`입니다.

## 한눈에 보기

| 영역 | 하는 일 |
| --- | --- |
| 백테스트 | PPO 60개 모델과 동일가중·최소분산(MVO)을 같은 비용(수수료 0.015%, 슬리피지 0.05%)·같은 체결 방식으로 재실행 |
| 성과 지표 | 누적수익률·CAGR·변동성·VaR·CVaR·MDD·Sharpe·Sortino·Calmar·Alpha·Beta·IR. 계산할 수 없는 값은 0이 아니라 `null`과 사유 |
| 통계 검증 | 과제 ANOVA 3종(보상 함수·전략·전략×국면), 조건부 Tukey, Holm 보정, 같은 달끼리 짝지은 블록 부트스트랩 |
| 재현 검증 | 재실행 결과를 팀 공개 CSV와 엄격한 허용오차로 대조. 입력·코드·모델 SHA-256과 실행 환경 기록 |
| XAI | 288차원 관측을 49개 그룹으로 묶은 Permutation SHAP, Summary·Force Plot. 입력이 비트 단위로 같은 결정에만 설명 연결 |
| API | FastAPI `/health`, `/backtest`, `/explain`, 설명 그림 조회. 모델을 직접 로드하지 않고 계산된 결과만 제공 |

```mermaid
flowchart LR
    DP[Data Pipeline<br/>피처·로그수익률] --> E
    RL[RL Engine<br/>PPO 모델 60개·환경] --> E
    AR[Agentic Research<br/>리스크 태그] -.-> P
    E[Evaluation & XAI<br/>재실행·통계·SHAP] -->|evaluation.json| API[Evaluation API]
    API --> P[Platform Gateway·Streamlit]
```

## 현재 결과 요약

2022~2025년 4개 테스트 구간(Walk-Forward), 48개월 월수익률 기준입니다.
2026-11-23 Mac(arm64) 실행 결과이며, 상세 조건은 [실행 기록](docs/rl_comparison_20261115.md)과 [리뷰 기록](docs/review_20261115.md)에 있습니다.

| 검증 | 결과 | 해석 |
| --- | --- | --- |
| 1. 보상 함수 3종 (One-way ANOVA) | F=0.197, p=0.822 | 보상 함수에 따른 차이 근거 없음 |
| 2. PPO vs MVO vs 동일가중 (One-way) | F=0.545, p=0.581 | 전략 간 차이 근거 없음 |
| 3. 전략 × 시장 국면 (Two-way) | 국면 p=0.0028 (Holm 0.0139), 전략 p=0.437, 상호작용 p=0.904 | 국면 효과만 유의. Tukey 36쌍 중 유의 0 |
| 블록 부트스트랩 (3개월 블록) | PPO−동일가중 −0.36%p [−0.54, −0.16], PPO−MVO +0.62%p [−0.15, +1.37] | PPO가 동일가중보다 월평균 낮을 가능성 |
| 원본 CSV 대조 | 64개 중 63개 엄격 허용오차 통과 (PPO 59/60, 일간 동일가중 4/4) | 1개(`w3/simple/s44`)는 float32 수준 차이로 추정, 원인 미확정 |
| SHAP | 연도별 대표 결정 4건, 검증 후 결과 묶음에 연결 | 기여도는 모델의 반응이지 인과관계가 아님 |

같은 달이 반복되고 시계열 의존성이 있어 ANOVA 결과는 **탐색적**입니다. 비유의 결과도 그대로 보고합니다.
PPO 재실행은 어느 플랫폼에서도 팀 CSV와 비트 단위로 같지 않으며(목표 비중 차이 약 1e-7), 허용오차 통과 여부가 실행 환경에 따라 달라집니다.
허용오차는 바꾸지 않고 불일치로 표시합니다.

## 빠른 시작 (합성 데이터 데모)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
python -m evaluation_xai demo --output artifacts/demo --with-shap
EVALUATION_ARTIFACT_DIR=artifacts/demo python -m uvicorn evaluation_xai.api:app --port 8000
```

Swagger: <http://127.0.0.1:8000/docs>. 데모는 가상 가격과 예시 정책(`toy_policy`, PPO 아님)을 사용하며 투자 성과가 아닙니다.
Matplotlib 캐시 경고가 나면 `MPLCONFIGDIR=/tmp/evaluation-mpl`을 지정합니다.

## 실제 데이터로 실행

PPO 재실행에는 `requirements-rl.txt`(Stable-Baselines3·PyTorch·gymnasium)와 팀 저장소가 필요합니다.
아래 경로는 `evaluation-xai` 옆에 `models/`, `data/processed/`, `rl-engine/`이 있는 구성을 가정합니다.

```bash
python -m pip install -r requirements-rl.txt

# 1) 입력 검사 (가격 파일 없이 피처·수익률만 검사)
python -m evaluation_xai check-data --processed-dir ../data/processed --window 1 --replay-only

# 2) PPO 60개 + 월간 MVO·동일가중 재실행, 통계, 기존 SHAP 연결
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m evaluation_xai compare-rl \
  --models-dir ../models --processed-dir ../data/processed --rl-source-dir ../rl-engine/src \
  --all-variants \
  --link-explanation artifacts/real-20261112-w1 --link-explanation artifacts/real-20261112-w2 \
  --link-explanation artifacts/real-20261112-w3 --link-explanation artifacts/real-20261112-w4 \
  --output artifacts/<새-폴더>
# 중간에 실패·중단되면 같은 명령에 --resume

# 3) 결정 1건의 SHAP 설명 (팀 CSV와 대조 후 게시)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m evaluation_xai explain-ppo \
  --model ../models/ppo_test_w1_mdd_l1.0_s42.zip \
  --processed-dir ../data/processed --rl-source-dir ../rl-engine/src \
  --target-asset SPY --decision-date 2022-06-15 \
  --reference-daily ../models/eval_test_daily.csv --output artifacts/<새-폴더>
```

| 명령 | 용도 |
| --- | --- |
| `demo` | 합성 데이터 데모 (지표·통계·SHAP 예시) |
| `check-data` | Data Pipeline 산출물 형식·해시·정규화 일치 검사 |
| `import-rl` | RL 팀 공개 CSV를 재실행 없이 분석 (잠정) |
| `compare-rl` | PPO·비교 전략 재실행, ANOVA 3종·부트스트랩, SHAP 연결. `--all-variants`, `--resume`, `--link-explanation` |
| `explain-ppo` | 실제 PPO 결정 1건 SHAP. `--reference-daily` 지정 시 대조 불일치면 중단 |
| `anova` | 월별 표본 파일로 ANOVA 3종만 실행 |

**실행 원칙**

- 출력 폴더는 항상 새로 만듭니다. 기존 결과를 덮어쓰지 않습니다.
- `--resume`은 입력·코드·실행 환경이 하나라도 다르면 거부합니다. 완료된 실행은 파일 해시를 확인한 뒤 재사용합니다.
- ANOVA 대표 집합(`simple`, `sharpe`, `mdd_l1.0`)은 결과를 보기 전에 정했습니다. λ=0.5·5.0은 보조 표본으로만 저장합니다.
- 미래 정보 차단: MVO는 결정일까지의 252개 관측, 시장 국면은 해당 월 시작 전 60개 관측만 사용합니다.

## 산출물

```text
artifacts/<compare-rl 출력>/
├── evaluation.json                # 실행별 지표·대조 결과·통계·SHAP·한계·실행 환경
├── mission-anova.json             # ANOVA 3종 (검정별 상태, F·p·η², Tukey, Holm)
├── stat_samples.parquet           # 월별 표본 (run_id, 첫·마지막 decision_id 포함)
├── supplementary_samples.parquet  # λ=0.5·5.0 보조 표본 (ANOVA 제외)
├── regimes.csv                    # 월별 사전 국면과 계산 근거
├── run_manifest.json              # 입력·코드·환경 지문, 시도 기록
├── explanations/                  # 연결된 SHAP 그림
└── <run_id>/                      # 예: ppo_test_w1_mdd_l1p0_s42, MVO_monthly_w1
    ├── ledger.parquet  daily.parquet  weights.parquet
    ├── target_weights.parquet  held_weights.parquet
    └── decisions.json  optimization.json  run.json
```

실패하면 `failure.json`이 남고 `evaluation.json`은 만들어지지 않습니다. 생성 결과·모델·데이터는 Git에 올리지 않습니다.

## API

```bash
EVALUATION_ARTIFACT_DIR=artifacts/<결과-폴더> python -m uvicorn evaluation_xai.api:app --port 8000
```

| 엔드포인트 | 내용 |
| --- | --- |
| `GET /health` | 상태, 결과 파일 존재 여부 |
| `GET /backtest` (`?run_id=`) | 전체 결과 또는 실행 1개의 지표 |
| `POST /explain` | `{"run_id", "decision_id", "target_asset"}` → 기준 비중·그룹별 기여도·예측 비중 |
| `GET /explanations/{run_id}/{decision_id}/{asset}/plots/{summary\|force}` | Summary PNG, Force HTML |

응답 코드: 설명이 없는 결정은 `409`, 없는 ID는 `404`, 결과 파일이 없으면 `503`. 합성 데모 설명은 `allow_synthetic=true`일 때만 반환합니다.
예: `{"run_id":"ppo_test_w1_mdd_l1p0_s42","decision_id":"d20220615","target_asset":"SPY"}`

**플랫폼 연동**: 생성 결과는 Git 대신 압축본(`evaluation-xai-rl-comparison-20261123-mac-all60.tar.gz`, SHAP 원본 `evaluation-xai-shap-real-20261112.tar.gz`)과 SHA-256으로 전달합니다.
`mission_anova` 형식은 `import-rl`과 `compare-rl`이 같고, 실행 폴더마다 게이트웨이 시계열용 `weights.parquet`가 있습니다.

## 개발·검증

```bash
python -m black --check src tests
python -m flake8 src tests
python -m pytest --cov=evaluation_xai
```

- pytest 160개. 실제 rl-engine 환경 테스트 3개는 팀 저장소와 gymnasium이 있을 때만 실행되고 CI에서는 skip됩니다.
  경로는 `CODYSSEY_RL_SOURCE`, `CODYSSEY_PROCESSED`, `CODYSSEY_MODELS`로 바꿀 수 있습니다.
- 주요 테스트: 수익률·자산가치 일치, 거래비용, 미래 데이터 차단, 보유일 비용 0, seed·비교 전략 집계, 대조 불일치 표시,
  중단 후 재개·파일 변조 감지, SHAP 가산성과 연결 검증, API 응답 코드.
- GitHub Actions: Python 3.12/3.13에서 Black·flake8·pytest·데모 실행.
- `requirements.txt`는 검증 환경의 고정 버전, `pyproject.toml`은 호환 범위입니다.
- Docker(평가 API만): `docker compose build && docker compose up`. 전체 서비스 Compose는 `robo-advisor-platform`에 있습니다.

## 한계와 남은 일

- 환율·RF·원본 가격 미확정: 한·미 자산 혼합이라 공통 통화 평가가 검증되지 않았고, Sharpe·Sortino·Alpha·Beta는 `null`입니다.
- 원본 CSV를 비트 단위로 재현하지 못했습니다(원 실행 환경 미상). 불일치 1개의 원인은 가설 단계입니다.
- 비교 조건 차이: PPO는 매일, MVO·동일가중은 월 1회 리밸런싱합니다. MVO 보유 비중은 상한(40%)을 넘어 드리프트할 수 있습니다(최대 약 42%).
- SHAP은 대표 결정 4건만 있고, 비교 기준 데이터·seed에 따른 설명 안정성은 아직 검증하지 않았습니다. 신규 결정 5초 이내 설명도 미측정입니다.
- 남은 과제: 성능 목표 최종 판정, 설명 범위 확대와 안정성 검사, 리스크 태그 Safe-Guard 효과 검증, 20페이지 보고서.

## 문서

| 문서 | 내용 |
| --- | --- |
| [평가 기준 요약](docs/evaluation_criteria.md) | 과제 필수조건(E01~E12), 기본값, 성능 목표 판정 방법 |
| [상세 기준서](docs/evaluation_specification.md) | 12개 지표 계산식, Walk-Forward, 거래·통계·SHAP 기준 |
| [구현 상태와 차이](docs/implementation_status.md) | 기준서 대비 구현·미구현 |
| [리뷰 기록 (2026-11-15)](docs/review_20261115.md) | 독립 리뷰 발견 사항, 불일치 조사(사실/가설), 재개·SHAP 연결, 플랫폼 형식 |
| [월간 비교·ANOVA 실행 기록 (2026-11-15)](docs/rl_comparison_20261115.md) | `compare-rl` 실행 조건과 결과 |
| [실제 PPO·SHAP 결과 (2026-11-12)](docs/real_replay_20261112.md) | 대표 4건 재현, SHAP 읽는 방법 |
| [팀 전달 자료](docs/team_handoff.md) · [로드맵](docs/roadmap.md) · [전체 문서 안내](docs/README.md) | 연동 계약, 남은 순서, 변경 기록 |

참고: [SHAP](https://shap.readthedocs.io/) · [statsmodels](https://www.statsmodels.org/) · [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
