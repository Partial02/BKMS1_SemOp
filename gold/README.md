# Gold labels

팀이 합의한 정답 파일입니다. 채점(`scripts.evaluate`, `run_experiment --evaluate`)이 자동으로 이 파일들을 씁니다.
GitHub에 push하면 Actions(`.github/workflows/checks.yml`)가 테스트와 형식 검사를 돌립니다.

| 파일 | 내용 |
|---|---|
| `q1_gold.csv` | Q1 정답: 2026 리콜 중 어린이 제품 177건 |
| `q2_gold.csv` | Q2 정답: 2026 리콜 100건의 반복 여부 |

다른 컬럼(`note` 등)이 있어도 무시됩니다.

## Q1 `q1_gold.csv`

**어린이 제품인 2026 리콜만** 한 줄씩 적습니다. 파일에 없는 2026 리콜은 어린이 제품이 아닌 것(음성)으로 채점합니다.

| 컬럼 | 값 |
|---|---|
| `Recall Number` | 예: `26-123` (2026 리콜) |
| `hazard_type` | 아래 13개 라벨 중 하나 이상, `;`로 구분 (예: `fall/tip-over; entrapment/strangulation`) |
| `harm_reported` | `yes` / `no` |

- 라벨링 때 어린이 제품 여부가 NA(어린이·어른 겸용)였던 4건(26-319, 26-289, 26-287, 26-265, 자석 체스 게임)은 파일에서 뺐으므로 어린이 제품이 아닌 것으로 채점됩니다.

## Q2 `q2_gold.csv`

라벨링한 2026 리콜 한 건당 한 줄. 파일에 없는 리콜은 채점하지 않습니다.

| 컬럼 | 값 |
|---|---|
| `Recall Number` | 예: `26-123` (2026 리콜) |
| `repeated` | `TRUE` / `FALSE`: 2016–2025에 같은 종류·같은 위험 방식의 리콜이 있었는가 |
| `hazard_type` | 13개 라벨 중 하나 이상, `;`로 구분 |
| `matched_recall` (선택) | `repeated`의 근거가 된 2016–2025 리콜 번호, `;`로 구분. 없거나 범위 밖이면 경고만 |

## 위험 유형 (multi-label)

라벨 13개(`pipelines/recalls.py`의 `HAZARD_LABELS`):
`magnet ingestion`, `battery ingestion`, `water bead ingestion`, `drowning`, `suffocation`, `burn/fire`, `crash`,
`head injury`, `entrapment/strangulation`, `fall/tip-over`, `choking (small parts)`, `hazardous substance`, `other`

여러 개를 적을 때는 **순서가 의미 있습니다**. 첫 번째가 주 위험(primary)입니다. 시스템은 행마다 라벨 하나를 예측하므로 다음 두 가지로 채점합니다(`semop/eval/metrics.py`).

- **@1**: 예측이 첫 번째 정답 라벨과 같을 때만 정답
- **@K**: 예측이 앞의 K개 정답 라벨 중 하나면 정답 (기본 K=3, `--k`로 변경. 현재 정답은 최대 3개라 @3 = "어느 하나라도")

정확도, Macro-F1, Q1 유형별 건수 MAE, Q2 최다 반복 위험 일치 모두 @1과 @K를 같이 냅니다. @K에서는 행마다 "예측이 앞의 K개 안에 있으면 그 라벨, 아니면 첫 번째 라벨"을 정답으로 삼아 계산합니다.
리포트의 최종 답 표(`q1_answers.csv`, `q2_answers.csv`)의 정답 열은 주 위험 기준으로 셉니다.

## 검사

```bash
python -m scripts.gold_tools check              # 두 파일 모두
python -m scripts.gold_tools check q1 gold/q1_gold.csv
```

오류가 있으면 종료 코드 1(GitHub Actions 실패). 오류: 필수 컬럼 없음, 중복 번호, 데이터에 없거나 2026이 아닌 번호,
허용 밖 라벨이나 빈 라벨, `TRUE/FALSE`로 읽을 수 없는 `repeated`. 경고: 근거(`matched_recall`) 없는 반복.

읽을 때 자동으로 맞춰 주는 것: 대소문자·앞뒤 공백, 참/거짓 표기(`TRUE/FALSE`, `1/0`, `yes/no`, `O/X` 등), Excel의 UTF-8 BOM.

## 정답이 바뀌면

이미 돌려 둔 run은 다시 돌릴 필요 없이 다시 채점만 하면 됩니다(`runs/`는 git에 없으므로 실험을 돌린 PC에서).

```bash
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

## 모델 보조 검토 (선택)

`scripts/build_gold.py`는 더 강한 모델(기본 Sonnet 5.5)로 2차 라벨을 만들어 정답과 비교합니다.
- `python -m scripts.build_gold q1 --budget 3` → `q1_gold_model.csv`, 정답과 다른 건만 `q1_review.csv`
- `python -m scripts.build_gold q2 --runs <Q2+O1 run> --topk 10 --budget 15` → 후보 쌍(실험이 매칭한 쌍 + TF-IDF 상위 k)을 판정해 `q2_pairs_model.csv`, `q2_gold_model.csv`
