# Smartpot — 합성 페르소나 기반 식물 추천

사용자의 성향·생활 환경을 가상의 **합성 페르소나**로 만들고, 그 페르소나가 어떤 식물을 선호할지 LLM으로 라벨링한 뒤, 이 데이터로 **식물 추천 모델**을 학습하는 연구 프로젝트입니다. 라즈베리파이 기반 스마트 화분(토양수분·조도·온도·습도 센서)에서 얻은 사용자 행동 데이터를 추천에 활용하는 것을 최종 목표로 설계했습니다.

> **현재 상태:** 모든 결과는 LLM이 만든 라벨을 기준으로 한 내적 검증입니다. 실제 사람의 식물 선호와 일치하는지는 아직 확인하지 못했습니다(스마트 화분 센서 데이터 수집과 참가자 검증 미완료). 자세한 내용은 [한계](#한계) 참고.

## 파이프라인

```
아키타입 8종 ──▶ 인스턴스 1,000개 ──▶ 환경 확장(반려견 × 광도 3단계) 6,000개
                                          │
                       LLM(gpt-4o-mini): 서사형 페르소나 + 후보 식물 10종 점수·순위
                                          │
                      최종 데이터셋 5,989건 ──▶ 학습/검증/테스트 분할
                                          │
          RandomForest: 구조화 변수 + persona_text 임베딩 ──▶ 식물 선호 순위 예측
```

1. **아키타입·인스턴스** — 식물 관리 역량, 성격(성실성·개방성 등), 동기 유형, 인구통계 조합으로 정의한 8개 아키타입에서 1,000개 인스턴스를 샘플링합니다 (`build_archetype_config.py`).
2. **환경 확장** — 인스턴스마다 반려견 유무(2) × 실내 광도(3)를 조합해 6,000개로 늘립니다 (`expand_environments.py`).
3. **선호 라벨 생성** — LLM이 서사형 페르소나를 쓰고, 후보 식물 10종에 1~10점을 매겨 상위 5개 순위를 냅니다. 후보 제시 순서를 매번 섞어 위치 편향을 줄였습니다 (`generate_plant_preferences.py`, `build_final_dataset.py`).
4. **모델 학습** — 구조화 변수, 페르소나 텍스트 임베딩, 둘의 결합을 입력으로 비교합니다 (`train_*.py`, `test_final_model.py`).

별도로 `generate_synthetic.py`와 `prompts/`에는 센서 데이터 유무에 따라 조건을 나눠(A: 자기보고만, B: 센서 포함, C: 위약) 페르소나를 생성하는 프롬프트 템플릿과 스크립트가 있습니다.

## 결과

학습·검증에 쓰지 않은 테스트셋(약 900건)에서 1회 평가한 최종 성능입니다 (`test_final_model.py`).

| 지표 | 값 |
|---|---|
| 행별 Spearman 순위 상관 | **0.907** |
| MAE (식물별 점수) | **0.817** |

- 입력 비교(검증셋): 구조화 변수 0.897 · 임베딩 0.891 · 결합 **0.900**
- 페르소나를 무시하고 학습셋 평균 점수만 내놓는 베이스라인(0.886) 대비 개선폭은 +0.02이며, Wilcoxon 부호순위 검정과 부트스트랩 95% 신뢰구간으로 유의함을 확인했습니다. 베이스라인 자체가 높은 것은 아래의 라벨 쏠림 때문이라, 절대 성능보다 이 개선폭이 모델의 실제 기여에 가깝습니다.

## 한계

- **라벨이 LLM 출력입니다.** 실제 사용자 응답과 대조하지 못했습니다.
- **라벨 쏠림.** 후보 10종 중 5종은 1순위로 뽑힌 사례가 0~1건뿐이고, 특정 식물이 평균적으로 계속 높게 나옵니다. 그래서 1순위 정확도 대신 순위 상관(Spearman)을 주요 지표로 삼았습니다.
- **예측 다양성.** 임베딩을 결합하면 집계 성능은 근소하게 오르지만, 서로 다른 예측 수는 줄어듭니다(구조화 단독 59가지 → 결합 29가지).
- **점수와 순위의 불일치.** 응답의 26%는 순위에 점수만으로는 설명되지 않는 식물이 섞여 있습니다.
- **센서 프로필은 모의 값.** 아키타입 A7·A8의 센서 값은 원예 역량 변수로 선형 보간한 단순화입니다.

## 실행 방법

```powershell
pip install -r requirements.txt
copy .env.example .env    # .env에 OPENAI_API_KEY 입력
```

데이터 구축 → 학습 순서는 다음과 같습니다. 생성 단계는 OpenAI API를 호출하므로 비용이 듭니다.

```powershell
python build_archetype_config.py
python expand_environments.py
python generate_plant_preferences.py
python build_final_dataset.py
python split_dataset.py
python generate_persona_embeddings.py
python train_baseline_structured.py
python test_final_model.py
```

`generate_plant_preferences.py`는 식물 카탈로그 217종(광도·난이도·독성 등) 정보를 바탕으로 만들어졌는데, 원본 CSV는 저장소에 포함하지 않았습니다. 그래서 라벨 생성 단계는 그대로 재현할 수 없습니다. 저장소의 `data/outputs/plant_preferences/persona_plant_preferences_final.csv`에는 학습/검증/테스트 분할(`split` 열)까지 들어 있어, 이 파일로 학습 단계부터 실행할 수 있습니다. 용량이 큰 임베딩 파일(`persona_embeddings.csv`, 약 170MB)은 포함하지 않았고, 임베딩을 쓰는 `train_baseline_embedding.py`와 `test_final_model.py`는 `generate_persona_embeddings.py`로 먼저 만들어야 합니다(OpenAI API 호출).

> 위 실행 순서는 스크립트의 입출력 경로를 보고 정리한 것이며, 전체를 처음부터 다시 돌려 확인하지는 않았습니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `data/` | 아키타입·센서 프로필·스키마, 생성한 인스턴스와 최종 데이터셋 |
| `prompts/` | 페르소나 생성 프롬프트 템플릿 |
| `figures/` | 파이프라인, 라벨 편향, 모델 비교 그림 |
| `tests/` | 프롬프트 빌더 테스트 |
