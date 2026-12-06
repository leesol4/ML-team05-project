# RF 330D S1 공동 채점 전달 문서

이 패키지는 **공식 S1 분할**에서 고정한 Random Forest 세 모델을 같은 330D 피처 배열로 다시 학습하고 채점한다. `replay.py`는 원본 pickle을 재가공하지 않으며, 동봉한 피처 배열의 SHA-256과 레코드 순서를 먼저 확인한다. 기존 실험에서 Test를 이미 본 이력이 있으므로 아래 Test 점수는 **탐색적 결과**다.

## 조건별 동결 모델

| 조건 | 학습 원본 기록 | 학습용 증강 기록 | Test 기록 | 클래스 | RF 설정 |
| --- | ---: | ---: | ---: | --- | --- |
| Closed95 S1 | monitored 11,400 | 같은 11,400개의 시간 변형 복사본 | monitored 3,800 | 사이트 0–94 | 800 trees, Gini, `max_features=16`, `min_samples_leaf=1`, bootstrap, class weight 없음 |
| Binary S1 | monitored 11,400 + unmonitored 6,000 | 같은 17,400개의 시간 변형 복사본 | monitored 3,800 + unmonitored 2,000 | monitored=1, unmonitored=0 | 위와 동일, `class_weight={0:0.5,1:1}` |
| Open96 S1 | monitored 11,400 + unmonitored 6,000 | 같은 17,400개의 시간 변형 복사본 | monitored 3,800 + unmonitored 2,000 | 사이트 0–94, background=95 | 위와 동일, background weight 0.5 / 나머지 1 |

세 조건 모두 `random_state=20261022, 20261023, 20261024`로 각각 학습한다. `n_jobs=4`이며, `predict`의 기본 argmax를 사용한다. threshold 조정이나 Test에 따른 모델 선택은 없다. **Validation 5,800개는 학습에 합치지 않았다.** Binary와 Open96의 background weight 0.5는 후보 0.5/1/2 중 공식 Validation Macro-F1만으로 고정했다. Closed95 330D는 Train 내부 URL-group CV와 Validation을 통해 선택했다.

## 데이터 정제와 피처

- 원본 trace에서 절대시각 55.5초 이하만 남기고, **원본 첫 50개 패킷을 제거**한 다음 시간을 0으로 재기준화하고 상대시각 50초 이하만 사용했다.
- 330D 열 순서: 정제된 266D → 전체 burst timing 32D → 부호별 burst 지속시간·후속 gap 32D. 정확한 수치가 동봉된 `train_validation_features.npz`와 `test_features.npz`에 들어 있다. Train에만 정제 후 timestamp를 trace별 결정적 배율 `Uniform(0.90, 1.10)`로 조정한 복사본을 추가했다. Validation/Test는 원본 정제 trace만 사용했다.
- 266D는 cleaned100 + k-FP 형식 통계 58D + burst 68D + segment 40D 순서다. **k-Fingerprinting의 RF-leaf + kNN 재현 모델은 아니며, 분류기는 단일 RF다.** 패킷 부호는 그대로 사용하되 송신/수신 의미를 임의 추론하지 않았다.
- 조교 공지의 원본 첫 14개 패킷 방향 규칙이나 특정 원본 인덱스 방향 피처는 추가하지 않았다. 간접 수집 아티팩트가 완전히 제거됐다는 보장은 없으므로 Binary 점수의 외부 일반화를 주장하지 않는다.

## 레코드 목록과 누출 검사

`record_manifest.csv`의 각 행은 공식 `trace_metadata.csv`와 S1 `split_manifest.csv`에서 같은 순서로 가져온 원본 데이터 한 건이다. `dataset_row`, `trace_id`, `source`, `url_id`, 라벨, `s1_split`, 두 학습 조건 플래그가 들어 있다. 플래그가 1이면 **그 trace의 원본 정제 피처 1건과 시간 변형 복사 피처 1건을 모두 학습에 사용**한다. Closed95는 monitored Train만, Binary/Open96은 전체 Train을 사용한다. 따라서 학습 배열의 앞 절반은 원본, 뒷 절반은 동일 ID의 증강 복사본이다.

Monitored의 URL_ID는 Train/Validation/Test 사이에 겹치지 않도록 검증한다. Unmonitored는 URL_ID 자체가 제공되지 않아 URL 단위 독립성을 증명할 수 없고, 공식 trace 분할만 유지한다. S0 모델/레코드는 이 동결 330D 패키지에 포함하지 않는다.

## 실행

패키지 폴더 안에서 Python 3 환경을 만들고 의존성을 설치한 뒤 다음을 실행하면 된다. Mac에 이미 있는 `.venv_sklearn161`을 사용해도 된다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py --dry-run
.venv/bin/python replay.py --task all --output-dir rerun_01
```

마지막 명령은 세 조건 × 세 seed를 학습하고 `rerun_01/metrics.csv`, 조건·seed별 Test 예측 CSV를 저장한다. 처음에는 `--task closed95 --seed 20261022 --output-dir check_01`처럼 한 모델만 확인할 수 있다. `--output-dir`에는 **새 폴더 이름**을 사용해야 하며 기존 결과를 덮어쓰지 않는다. `prepare_handoff.py`는 동봉된 레코드 목록을 다시 만드는 감사용 코드이고, 실행하려면 `/Users/nalin/Downloads/Model_Team_Data`의 원본 메타데이터와 분할 파일이 필요하다. 일반적인 재채점에는 필요 없다.

`evidence/`에는 Test 이전 선택 기록과 기존 Test 요약·프로토콜 JSON을 넣었다. 재채점 코드는 이 JSON에서 파라미터를 읽어 바꾸지 않고, 위에 적은 동결 설정만 사용한다.

## 기존 탐색적 S1 Test 결과, 세 seed 평균

| 조건 | 주지표 | 보조 지표 |
| --- | ---: | --- |
| Closed95 | Macro-F1 **0.57842** | Accuracy 60.47% |
| Binary | monitored F1 **0.86522** | TPR 88.55%, FPR 30.67%, Precision 84.58% |
| Open96 | Macro-F1 **0.46477** | 정확 사이트 TPR 37.33%, background FPR 0.68%, 정확 사이트 Precision 94.91% |

Open96의 정확 사이트 TPR은 **실제 monitored 중 정확한 사이트로 예측한 비율**이며, monitored 여부만 맞힌 비율과 다르다. 위 Precision도 정확 사이트 예측 수 / monitored로 예측한 전체 수다. Binary FPR은 여전히 높고, Open96은 낮은 FPR 대신 정확 사이트 TPR이 낮다. **세 지표 모두 높아졌다고 표현하면 안 된다.**

## 다른 RF 전달 문서와 혼동하지 않을 점

`RF_전달문서.md`는 별도의 **원본 첫 32개 제거, G3/G4 116D/123D, seed 12345, 로컬 격리 holdout** 실험이다. 이 패키지는 **원본 첫 50개 제거, 330D, 공식 S1 manifest, 세 seed** 실험이다. 한 표에 직접 같은 조건의 모델 우열로 놓으면 안 된다. 팀에서 공통 피처·분할·학습/Validation 사용 규칙·seed를 완전히 맞추려면 모두 같은 재채점 코드에서 다시 돌려야 한다.

## 원본 추출 코드와 파일 근거

이 패키지의 점수 재현은 동봉 피처로 가능하다. **원본 pickle부터 피처를 다시 만들려면** 프로젝트의 `rf_team_cleaned.py`, `rf_cleaned_266_augmentation.py`, `rf_cleaned_burst_timing.py`, `rf_cleaned_directional_burst_timing.py`, `rf_cleaned_330_open_tasks.py`, `rf_cleaned_330_open_tasks_frozen_test.py`, `rf_cleaned_directional_burst_frozen_test.py` 및 해당 중간 캐시가 추가로 필요하다. 원본 입력은 `mon_standard.pkl`, `unmon_standard10.pkl`이며, `unmon_standard10_3000.pkl`은 사용하지 않았다. 피처 캐시를 새 데이터셋에서 작동하는 독립 추출기로 오해하지 말 것.

입력 SHA-256: 공식 `split_manifest.csv` `69a4380ffaa75197c1a211b52eaa08c80fc65f64ec0df8dd42e81dcf9b8a7891`; 동봉 Train/Validation NPZ `3b5b6e5bbe6680145c3c07a0dd3c03e38534cf29c2795bb4bcb8ffde0bdf2767`; 동봉 Test NPZ `2203b711f3210bb5f67a18d8afaf48801059523faeaaac7edb0fe186b9785c88`. 점수 재현에는 `record_manifest.csv`를 그대로 사용한다.

## 팀에 바로 보낼 문장

> 제 RF 동결 모델은 공식 S1의 Closed95/Binary/Open96 세 조건입니다. 각 조건의 RF 설정, 실제 학습 trace ID·URL_ID가 포함된 `record_manifest.csv`, 동일 피처 배열과 재채점 코드가 ZIP 안에 있습니다. 330D/원본 첫 50개 제거/Train-only 시간 증강이며 Test는 학습·선정에 사용하지 않았습니다. 다만 과거 Test 확인 이력 때문에 결과는 exploratory로 표기해 주세요. 공통 코드로 비교할 때는 같은 S1 Test 행과 지표를 쓰되, 피처·정제 조건이 다른 모델은 pipeline 비교로 구분해 주시면 됩니다. S0 330D 동결 결과는 이 패키지에 없습니다.
