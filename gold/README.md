# Gold labels

이 폴더에 정답 파일을 올리면 채점(`scripts.evaluate`, `run_experiment --evaluate`)이 자동으로 그 파일을 씁니다.
GitHub에 push하면 Actions(`.github/workflows/checks.yml`)가 형식을 검사합니다.

## 파일

| 파일 | 내용 | 상태 |
|---|---|---|
| `q1_gold.csv` | **Q1 확정 정답** (채점에 자동 사용) | 아직 없음 |
| `q2_gold.csv` | **Q2 확정 정답** (채점에 자동 사용) | 아직 없음 |
| `annotators/q1_<이름>.csv`, `annotators/q2_<이름>.csv` | 라벨러별 원본 (일치도 계산용) | 아직 없음 |
| `q1_gold_draft.csv` | Q1 초안. `q1_gold.csv`가 없을 때만 대신 쓰임(경고 출력) | 검수 전 |

## 형식

필수 컬럼만 맞으면 되고, 다른 컬럼(`note`, `annotator`, 라벨링 시트의 본문 컬럼 등)은 무시됩니다.

**Q1** `q1_gold.csv`: 2026 리콜 한 건당 한 줄

| 컬럼 | 값 | 비고 |
|---|---|---|
| `Recall Number` | 예: `26-123` | 2026 리콜이어야 함 |
| `is_child` | `TRUE` / `FALSE` | 비워 두면 "아직 라벨링 안 함"으로 보고 채점에서 제외 |
| `hazard_type` | 아래 13개 중 하나 | `is_child`가 TRUE일 때만 필요 |
| `harm_reported` | `yes` / `no` | `is_child`가 TRUE일 때만 필요 |

**Q2** `q2_gold.csv`: 2026 리콜 한 건당 한 줄

| 컬럼 | 값 | 비고 |
|---|---|---|
| `Recall Number` | 예: `26-123` | 2026 리콜이어야 함 |
| `repeated` | `TRUE` / `FALSE` | 2016–2025에 같은 종류·같은 위험 방식의 리콜이 있었으면 TRUE. 비우면 제외 |
| `hazard_type` | 아래 13개 중 하나 | 최다 반복 위험 비교에 사용 |
| `matched_recall` (선택) | 예: `19-045; 22-110` | `repeated`의 근거가 된 2016–2025 리콜 번호. 없으면 경고만 |

위험 유형 라벨(13개, `pipelines/recalls.py`의 `HAZARD_LABELS`):
`magnet ingestion`, `battery ingestion`, `water bead ingestion`, `drowning`, `suffocation`, `burn/fire`, `crash`,
`head injury`, `entrapment/strangulation`, `fall/tip-over`, `choking (small parts)`, `hazardous substance`, `other`

읽을 때 다음은 자동으로 맞춰 줍니다.
- 참/거짓 표기: `TRUE/FALSE`, `True/False`, `1/0`, `yes/no`, `y/n`, `O/X` 모두 허용
- 라벨: 대소문자와 앞뒤 공백 차이는 무시. 철자가 다르면(`choking` 등) 오류
- Excel의 UTF-8 BOM

## 라벨링 기준

- **어린이 제품**: 만 12세 이하 아동용으로 설계·의도된 제품(CPSIA 정의). 장난감 기준 위반 자석·전지 제품은 포함하고, 일반 소비자 제품 기준을 인용한 제품은 제외. 어른이 쓰는 육아 용품(베이비 모니터, 젖병 소독기)도 제외.
- **위험 유형**: 리콜 제목(Recall Heading)에서 가장 먼저 언급된 위험.
- **피해 보고**: 신체 손상이나 의료 처치가 적힌 경우만 `yes`. 부상 없는 사고(질식할 뻔함 등)는 `no`.
- **반복 리콜(Q2)**: 제품의 일반 종류(브랜드·모델 제외)가 같고, 위해를 일으키는 방식이 같은 2016–2025 리콜이 하나라도 있으면 TRUE.

## 작업 순서

```bash
# 1. 라벨링 시트 만들기: 2026 리콜 525건 + 판단에 필요한 본문 + 빈 라벨 컬럼 (Excel로 열 수 있음)
python -m scripts.gold_tools sheet q1 --out gold/annotators/q1_<이름>.csv --prefill gold/q1_gold_draft.csv   # 초안에서 시작
python -m scripts.gold_tools sheet q2 --out gold/annotators/q2_<이름>.csv
#    (선택) 모델이 찾은 후보 쌍을 참고 컬럼으로: 먼저 python -m scripts.build_gold q2 --runs <Q2+O1 run>
python -m scripts.gold_tools sheet q2 --out gold/annotators/q2_<이름>.csv --candidates gold/q2_pairs_model.csv
#    두 사람이 같이 볼 일치도용 부분집합 (같은 --seed면 같은 행)
python -m scripts.gold_tools sheet q1 --out gold/annotators/q1_overlap_<이름>.csv --sample 30

# 2. 채우는 중간에도 검사 가능 (빈 행은 "아직"으로 보고 넘어감)
python -m scripts.gold_tools check q1 gold/annotators/q1_<이름>.csv

# 3. 두 사람의 일치도 (일치율 + Cohen's kappa + 불일치 건 번호)
python -m scripts.gold_tools agree q1 gold/annotators/q1_overlap_A.csv gold/annotators/q1_overlap_B.csv

# 4. 불일치를 합의해 확정본을 gold/q1_gold.csv, gold/q2_gold.csv로 저장 → 검사 → commit & push
python -m scripts.gold_tools check

# 5. 채점: 이미 돌려 둔 run을 다시 돌릴 필요 없이 정답만 바꿔 다시 평가 (runs/는 git에 없으므로 실험을 돌린 PC에서)
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

- 일부만 라벨링한 상태에서도 채점됩니다. 라벨이 있는 리콜만 비교하고, 예측 쪽 최종 답(건수·비율)도 같은 리콜만으로 다시 계산합니다. 리포트 머리에 "몇 건 중 몇 건 라벨링"이 표시됩니다.
- `check`는 오류가 있으면 종료 코드 1을 냅니다(GitHub Actions 실패). 오류: 필수 컬럼 없음, 중복 번호, 데이터에 없는 번호, 2026이 아닌 번호, 읽을 수 없는 참/거짓, 허용 밖 라벨. 경고: 빈 행, 어린이 제품인데 위험 유형/피해 보고가 빈 행, 근거 없는 반복.

## 모델 보조 라벨 (선택)

`scripts/build_gold.py`는 더 강한 모델(기본 Sonnet 5.5)로 2차 라벨을 만들어 검토 대상을 줄여 줍니다.
- `python -m scripts.build_gold q1 --budget 3` → `q1_gold_model.csv`, 초안과 다른 행만 `q1_review.csv`
- `python -m scripts.build_gold q2 --runs <Q2+O1 run> --topk 10 --budget 15` → 후보 쌍 풀(실험이 매칭한 쌍 + TF-IDF 상위 k)을 판정해 `q2_pairs_model.csv`, `q2_gold_model.csv`

Q2는 후보 풀 밖의 진짜 반복 사례를 놓칠 수 있으므로(pooling), 그 한계를 보고서에 적어 주세요.

## 초안에 대한 주의

`q1_gold_draft.csv`는 대화 중 Claude가 525건을 직접 읽고 판정한 결과입니다. 어린이 제품 판정은 건별로 읽었지만, 위험 유형은 제목 키워드 규칙으로 1차 분류한 뒤 일부만 손으로 고쳤습니다. 그래서 B2(키워드 규칙)의 위험 유형 점수가 실제보다 높게 나올 수 있습니다.
