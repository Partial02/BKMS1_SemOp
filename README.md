# BKMS1_SemOp

CPSC 리콜 데이터(`data/recalls_recall_listing.csv`)에 대해 Q1·Q2를 실행하는 작은 semantic operator 엔진입니다.
연산자 API와 설계는 [LOTUS](https://github.com/lotus-data/lotus)를 참고했지만 LOTUS를 import하거나 코드를 복사하지 않았습니다(LOTUS는 B3 베이스라인에서만 사용).

## 전체 절차

설치부터 최종 리포트까지의 순서입니다. 명령의 세부 옵션은 각 단계의 링크를 보세요.

| 단계 | 누가 / 어디서 | 할 일 | 명령 | 결과 |
|---|---|---|---|---|
| 1. 설치 | 실험 PC | 가상환경, 패키지, 오프라인 테스트 | `pip install -r requirements.txt` → `python -m pytest -q tests` | 테스트 통과 ([설치](#설치)) |
| 2. 비용 추정 | 실험 PC | 모의 LLM으로 계획 확인과 비용 추정 (API 호출 없음) | `python -m scripts.run_experiment --plans all --dry-run` | `runs/dry_run/` ([실행 계획](#실행-계획)) |
| 3. API 키 | 실험 PC | `ANTHROPIC_API_KEY` 환경 변수 설정 | PowerShell: `$env:ANTHROPIC_API_KEY = "..."` | ([API 키](#1-api-키)) |
| 4. 시험 실행 | 실험 PC | 작은 표본으로 실제 API 확인, 토큰·파싱 실패율 점검 | `... --sample 20 0 0 --budget 0.05 --out runs_smoke` | `runs_smoke/` ([순서](#2-순서)) |
| 5. 본 실험 | 실험 PC | Q1 네 계획, Q2 표본 비교, Q2+O1 전체 (+ B2, B3) | `python -m scripts.run_experiment --plans ... --budget ... --evaluate` | `runs/<run>/`, 임시 리포트 `reports/<시각>/` ([순서](#2-순서)) |
| 6. 정답 라벨링 | 팀원 각자 | 라벨링 시트 생성 → 채우기 → 검사 → 일치도 → 확정본 | `python -m scripts.gold_tools sheet/check/agree ...` | `gold/annotators/`, `gold/q1_gold.csv`, `gold/q2_gold.csv` ([gold/README.md](gold/README.md)) |
| 7. 정답 올리기 | 팀원 | 확정본 commit & push | `git push` | GitHub Actions가 테스트와 정답 형식 검사 |
| 8. 최종 채점 | 실험 PC (`runs/`가 있는 곳) | `git pull` 후 저장된 run 전체를 정답으로 다시 채점 (API 재호출 없음) | `python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final` | `reports/final/report.md`, `summary.csv` 등 ([지표 계산](#5-지표-계산과-통계-정리)) |

- 5단계의 `--evaluate`는 그 시점의 정답(확정본이 없으면 Q1 초안)으로 바로 채점합니다. 정답이 바뀌면 8단계만 다시 하면 됩니다.
- 정답은 일부만 라벨링된 상태로 올려도 됩니다. 채점은 라벨이 있는 리콜만으로 하고, 리포트 머리에 라벨링 진행률이 나옵니다.
- `runs/`와 `reports/`는 git에 올라가지 않습니다(용량). 보고서에 쓸 결과는 `reports/final/`의 표를 옮기거나 따로 공유하세요.

## 구성

```
semop/
  ops/semantic.py     SemFilter, SemExtract, SemJoin (inner/left, extra_condition)
  ops/relational.py   filter, assign, groupby(count/sum/mean/size), count, sum
  plan.py             지연 실행 계획(LazyFrame), 계획 출력, 실행기(공유 노드는 한 번만 실행)
  optimizer.py        O1 predicate pushdown, O2 SemFilter/SemExtract 순서 변경
  executor.py         동시 요청, 재시도(모든 시도 로그), 예산 상한
  runlog.py           호출 로그, 연산자 요약, 행 단위 출력 저장
  llm.py              Anthropic / OpenAI / Mock 클라이언트 (캐시 없음)
  prompts.py, parsing.py, predicates.py, schema.py, data.py, pricing.py, mock.py
  eval/metrics.py     F1, Macro-F1, 최종 답 오차, 계획 간 일치율, 비용 요약
  eval/gold.py        정답 파일 형식·정규화·검증, 라벨러 간 일치도(Cohen's kappa)
pipelines/recalls.py  Q1·Q2 지시문, 라벨, 6개 실행 계획
scripts/
  run_experiment.py   계획 실행(실제 API 또는 --dry-run)
  evaluate.py         지표 계산과 답 정리 → reports/<…>/report.md, summary.csv, operators.csv, q1/q2_answers.csv
  build_gold.py       정답 초안 생성(다른 모델로 2차 라벨링, 검수 대상 추출)
  gold_tools.py       라벨링 시트 생성(sheet), 정답 파일 검사(check), 라벨러 간 일치도(agree)
baselines/
  b2_postgres.sql, run_b2.py   B2: 비LLM SQL
  b3_lotus.py                  B3: LOTUS (미검증, 아래 참고)
gold/                   정답 파일: q1_gold.csv, q2_gold.csv(확정본, 채점에 자동 사용), annotators/(라벨러별),
                        q1_gold_draft.csv(초안). 형식과 작업 순서는 gold/README.md
.github/workflows/      push마다 오프라인 테스트 + 정답 파일 검사
tests/                  모의 LLM으로 돌리는 테스트
```

## 설치

```bash
python -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests         # API 호출 없음
```

API 키 설정은 아래 [실제 API로 실행하기](#실제-api로-실행하기)를 보세요.

## 실행 계획

| 이름 | 실행되는 순서 |
|---|---|
| Q1 | SemExtract → SemFilter → filter(2026) → groupby |
| Q1+O1 | filter(2026) → SemExtract → SemFilter → groupby |
| Q1+O2 | SemFilter → SemExtract → filter(2026) → groupby |
| Q1+O1+O2 | filter(2026) → SemFilter → SemExtract → groupby |
| Q2 | SemExtract(전체 1회, 양쪽 공유) → SemJoin[left](… AND 오른쪽 2016–25) → filter(왼쪽 2026) → 2026 리콜별 매칭 수 → groupby |
| Q2+O1 | filter(2026) / filter(2016–25) → SemExtract(양쪽) → SemJoin[left] → 2026 리콜별 매칭 수 → groupby |

`Q1`, `Q2`는 직접 쓴 계획이고, 나머지는 최적화기가 재작성한 결과입니다(`tests/`에서 순서를 확인).
실행할 때마다 재작성 전후 계획이 `meta.json`에 함께 저장됩니다.

```bash
# 계획 트리 출력 + 비용 추정 (API 호출 없음, Haiku 5.5 가격으로 환산, 결과는 runs/dry_run/)
python -m scripts.run_experiment --plans all --dry-run

# B2 (PostgreSQL 15+, psql이 PATH에 있어야 함)
python -m baselines.run_b2 --dsn postgresql://postgres@localhost/postgres --theta 0.3
```

출력되는 계획 트리는 아래(`Source`)에서 위로 읽으면 실행 순서입니다. 실제 API 실행은 아래 절을 보세요.

모델은 기본 `claude-haiku-5-5`, effort `low`입니다(`--provider openai --model gpt-6-luna`로 교체 가능).
Claude Haiku 5.5는 temperature를 받지 않으므로 보내지 않습니다. 캐시는 구현하지 않았고, 배치 API는 latency 측정과 섞이지 않도록 쓰지 않습니다.

### dry run 결과 (전체 데이터, Haiku 5.5 표준가 환산, 모의 응답 기준)

| 계획 | LLM 호출 | 입력 토큰 | 예상 비용 |
|---|---|---|---|
| Q1 | 20,228 | 6.9M | $0.77 |
| Q1+O1 | 1,050 | 0.32M | $0.04 |
| Q1+O2 | 13,022 | 4.7M | $0.49 |
| Q1+O1+O2 | 673 | 0.19M | $0.02 |
| Q2 (표본 10/300/100) | 168,510 | 23.3M | $2.50 |
| Q2+O1 (전체) | 1,540,653 | 212M | $22.80 |

필터 통과율은 모의 응답의 키워드 규칙에서 나온 값이라 실제와 다를 수 있습니다. 실제 출력 토큰(추론 포함)은 첫 실행에서 꼭 확인하세요.

## 실제 API로 실행하기

### 1. API 키

코드는 환경 변수만 읽습니다(`anthropic` / `openai` SDK 기본 동작). `.env` 파일은 자동으로 읽지 않습니다.

```powershell
# Windows PowerShell: 현재 창에서만 유효
$env:ANTHROPIC_API_KEY = "sk-ant-..."
# 영구 설정(새 터미널부터 적용): setx ANTHROPIC_API_KEY "sk-ant-..."
```

```bash
export ANTHROPIC_API_KEY=sk-ant-...     # macOS / Linux
```

OpenAI를 쓰려면 `OPENAI_API_KEY`를 설정하고 `--provider openai`(기본 모델 `gpt-6-luna`)를 붙입니다. 키는 커밋하지 마세요.

### 2. 순서

`--dry-run`만 빼면 실제 API를 호출합니다. 비용이 작은 것부터 단계적으로 돌리세요.

```bash
# (1) 시험 실행: 2026 리콜 20건만, $0.05에서 중단. 평가에 섞이지 않게 runs_smoke/에 저장
python -m scripts.run_experiment --plans Q1+O1+O2 --sample 20 0 0 --budget 0.05 --out runs_smoke
python -m scripts.run_experiment --plans Q2+O1 --sample 5 50 0 --budget 0.1 --out runs_smoke   # 5 x 50 = 250쌍
#     → 해당 run의 operators.csv에서 파싱 실패율과 호출당 출력 토큰을 확인하고,
#       dry run 추정치와 크게 다르면 아래 예산을 조정

# (2) Q1 네 계획 (전체 데이터)
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5

# (3) Q2 베이스라인과 Q2+O1을 같은 층화 표본에서 (판정 일치율 비교용)
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10

# (4) Q2+O1 전체 (약 154만 쌍): 프롬프트 로그를 빼서 용량을 줄임
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 40
```

최적화 전 Q2는 표본 없이 실행하면 약 1억 쌍이라 기본적으로 건너뜁니다(`--force-full-q2`로 강제).
전체 비용은 (3)의 결과로 `scripts.evaluate --n-all 10114`가 외삽합니다.

### 3. 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--provider` / `--model` | `anthropic` / `claude-haiku-5-5` | `openai`면 `gpt-6-luna` |
| `--effort` | `low` | Anthropic `output_config.effort`, OpenAI `reasoning_effort` |
| `--budget` | 없음 | 누적 비용(USD, 표준가)이 넘으면 그 계획을 중단. `meta.json`의 `status`에 `budget_exceeded`로 기록 |
| `--concurrency` | 16 | 동시 요청 수. latency 비교를 위해 계획 간에 같은 값을 쓰고, 429(rate limit)가 잦으면 낮춤 |
| `--max-retries` | 3 | 실패 시 재시도. 모든 시도가 로그에 남음 |
| `--sample N2026 N2016_2025 NOTHER` | 전체 | 연도 층화 표본. `--seed`(기본 0)로 고정 |
| `--no-log-prompts` | 꺼짐 | `calls.jsonl.gz`에 프롬프트를 저장하지 않음 |
| `--out` | `runs` | 결과 폴더 |

### 4. 결과 확인

실행하면 콘솔에 실행 계획, 호출 수·토큰·비용·시간, 최종 표가 나옵니다.
파일은 `runs/<날짜-시각>_<계획>/`에 저장됩니다(예: `runs/20261202-132844_Q1_O1_O2/final.csv`). 구성은 아래 [로그와 출력](#로그와-출력)을 보세요.

### 5. 지표 계산과 통계 정리

**방법 A: 실행 직후 자동.** `run_experiment`에 `--evaluate`를 붙이면 방금 만든 run들을 바로 평가해 `reports/<날짜-시각>/`에 리포트를 씁니다.

```bash
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5 --evaluate
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10 --evaluate
```

- 정답 파일은 지정하지 않으면 `gold/q1_gold.csv`, 없으면 `gold/q1_gold_draft.csv`(초안이라고 경고 출력), Q2는 `gold/q2_gold.csv`가 있을 때만 씁니다. `--gold-q1`, `--gold-q2`에 경로나 `none`을 주어 바꿀 수 있고, 리포트 위치는 `--report-out`입니다.
- 정답 파일은 읽을 때 검사·정규화합니다(`TRUE`/`yes`/`1` 같은 표기, 대소문자 차이 허용). 형식 오류가 있으면 채점을 멈추고 이유를 출력합니다. 일부만 라벨링된 파일은 라벨이 있는 리콜만으로 채점합니다.
- 최적화 효과와 계획 간 일치율은 **같은 명령에서 최적화 전 계획(Q1 또는 Q2)도 함께 돌렸을 때만** 계산됩니다.

**방법 B: 여러 번에 나눠 돌린 run을 한꺼번에.** 실험이 다 끝난 뒤 최종 표를 만들 때 씁니다(B2·B3 run도 같은 폴더에 있으면 함께 평가).

```bash
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

**방법 C: 정답을 나중에 올렸을 때.** 팀원이 `gold/q1_gold.csv`, `gold/q2_gold.csv`를 push하면 `git pull` 후 방법 B를 그대로 다시 실행합니다. API를 다시 호출하지 않고 이미 저장된 run의 행 단위 출력으로 채점합니다. 단 `runs/`는 git에 올라가지 않으므로 실험을 돌린 PC에서 실행하거나, run 폴더를 따로 공유해야 합니다. 정답 파일 만들기·검사·일치도는 [gold/README.md](gold/README.md)를 보세요.

- `--runs`에는 run 폴더, 상위 폴더(`runs`: 바로 아래 run 폴더 전부), 글롭(`runs/2026*_Q1*`)을 줄 수 있습니다. 글롭은 스크립트가 직접 펼치므로 PowerShell에서도 그대로 됩니다.
- `runs/dry_run/`은 `runs`의 바로 아래 run 폴더가 아니라서 포함되지 않습니다. 시험 실행은 `runs_smoke/`에 따로 두었으므로 섞이지 않습니다.
- 표본 run은 그 표본의 2026 리콜만 정답과 비교합니다(평가 대상 건수가 표에 나옴).

**출력** (`reports/<…>/`):

| 파일 | 내용 |
|---|---|
| `report.md` | 아래 표 전부 (콘솔에도 출력) |
| `summary.csv` | run당 한 줄: 비용·시간·파싱 실패율, 품질 지표(P/R/F1 등), 일치율, 최적화 전 대비 비율 |
| `operators.csv` | 모든 run의 연산자별 행: 입출력 행 수, LLM 호출·실패 호출, 토큰, 비용, 시간, 파싱 실패율 |
| `q1_answers.csv` | Q1 최종 답: 위험 유형 × run별 (건수, 피해 보고 비율), 정답 열 포함 |
| `q2_answers.csv` | Q2 최종 답: 위험 유형 × run별 (반복, 신규 건수), 정답 열 포함 |
| `metrics.json` | 위 내용 전부 + 불일치 건의 `Recall Number`(최대 50개), 위험 유형별 F1 |

`report.md`에 포함되는 표:
1. **Cost**: run별 LLM 호출 수, 입출력 토큰, 금액, 실행 시간, 파싱 실패율
2. **Optimisation effect**: 최적화 전 계획 대비 호출 수·금액·시간 (예: `920 -> 78 (-91.5%)`)
3. **Cost per LLM operator**: 연산자별 행 수 변화와 호출 수 (O1·O2가 어느 연산자에서 호출을 줄였는지)
4. **Q1 quality**: 어린이 제품 판정 F1(P/R), 위험 유형 Macro-F1(정확도), 피해 보고 F1, 건수 MAE, 피해 보고 비율 예측/정답(오차 %p)
5. **Q2 quality**: 반복 여부 F1(P/R), 반복 비율 예측/정답(오차 %p), 최다 반복 위험 예측/정답
6. **Agreement**: 최적화 전 계획과의 판정 일치율과 불일치 건수
7. **Q1 answer / Q2 answer**: 질의의 최종 답을 run별로 나란히, 마지막 열은 정답, 마지막 행은 합계
8. 표본으로 돌린 최적화 전 Q2의 전체 데이터 비용 외삽치

## 연산자

```python
import semop
from semop import Pred
semop.configure(lm=semop.AnthropicClient("claude-haiku-5-5", effort="low"), concurrency=16, budget_usd=5)

kids = semop.sem_filter(df, "{Name of product} described as {Description} is a children's product")
ext  = semop.sem_extract(kids, ["Recall Heading"], {"hazard_type": "primary hazard"},
                         allowed_values={"hazard_type": ["burn/fire", "other"]})
pairs = semop.sem_join(left, right, "{product_type:left} and {product_type:right} are the same kind of product",
                       how="left", extra_condition=Pred("year:right", "between", (2016, 2025)))
```

- 공통 옵션은 LOTUS의 기본 옵션만: `return_all`(SemFilter), `examples`(few-shot, `Answer` 컬럼, CoT면 `Reasoning`), `strategy`(`None` 또는 `"cot"`), `progress_bar`.
- 파싱 실패 기본값: SemFilter·SemJoin은 False, SemExtract는 `"other"`. 허용 라벨 밖의 값도 `"other"`로 바꾸고 파싱 실패로 기록합니다(대소문자·공백 차이는 허용).
- SemJoin `how="left"`는 매칭 없는 왼쪽 행을 오른쪽 컬럼이 빈 채로 남깁니다. `extra_condition`은 join 조건의 일부라서, left join에서도 조건을 만족하지 않는 쌍은 "매칭 없음"이 될 뿐 왼쪽 행을 지우지 않습니다.
- 양쪽에 같은 이름의 컬럼은 LOTUS처럼 `col:left` / `col:right`가 됩니다.
- 구현하지 않은 것: cascade, 임베딩·인덱스, 캐시, safe_mode, 멀티모달, sem_map/agg/topk.

## 최적화 규칙

- **O1**: Filter를 SemFilter/SemExtract/Assign 아래로 내림(그 연산자가 만든 컬럼을 쓰지 않을 때). join 위의 Filter는 conjunct별로 한쪽 컬럼만 쓰면 그쪽 입력으로 내림. 단 left join에서 오른쪽만 쓰는 WHERE 조건은 내리지 않음(매칭 없는 행이 사라지므로). SemJoin의 `extra_condition` 중 오른쪽만 쓰는 조건은 오른쪽 입력으로 내림.
- **O2**: `SemFilter(SemExtract(x))` → `SemExtract(SemFilter(x))`, SemFilter 지시문이 추출 컬럼을 참조하지 않을 때.

## 로그와 출력

`runs/<run_id>/`
- `calls.jsonl.gz`: 호출(재시도 포함) 하나당 한 줄. run_id, plan, op_id, row_id 또는 left_id/right_id, 프롬프트, raw 응답, 파싱 값, parse_ok, 입출력 토큰, 비용, latency, 시각, stop_reason, 에러.
- `operators.csv`: 연산자별 입출력 행 수, 호출 수, 토큰, 비용, 파싱 실패율, 실행 시간.
- `outputs/<op_id>_<tag>.csv`: 행 단위 출력(정답·다른 계획과 `Recall Number`로 조인).
- `final.csv`, `meta.json`(모델, 설정, 재작성 전후 계획, 합계).

## 지표 (`scripts/evaluate.py`)

| 구분 | 지표 |
|---|---|
| Q1 | 어린이 제품 판정 F1(P/R), 위험 유형 Macro-F1(두 쪽 모두 어린이 제품으로 본 행), 피해 보고 F1(같은 행), 유형별 건수 MAE, 전체 피해 보고 비율 오차(%p) |
| Q2 | 2026 리콜별 반복 여부 F1(P/R), 반복 비율 오차(%p), 최다 반복 위험 일치 |
| 비용 | LLM 호출 수, 입출력 토큰, 금액, 실행 시간, 파싱 실패율, 연산자별 분해, 최적화 전 대비 비율 |
| 계획 간 | 같은 데이터에서 돌린 최적화 전 계획과의 판정 일치율과 불일치 건수 |

표본으로 돌린 Q2 베이스라인은 `--n-all`을 주면 호출당 비용으로 전체 비용을 외삽합니다.
실행·출력 방법은 [지표 계산과 통계 정리](#5-지표-계산과-통계-정리)를 보세요.

## 주의

- 확정 정답(`gold/q1_gold.csv`, `gold/q2_gold.csv`)은 아직 없습니다. 그전까지 Q1은 검수 전 초안 `gold/q1_gold_draft.csv`로 채점되고, Q2 품질 지표는 나오지 않습니다(비용·일치율·답 표는 나옴).
- `gold/q1_gold_draft.csv`는 검수 전 초안입니다(`gold/README.md` 참고). 특히 위험 유형 라벨은 키워드 규칙으로 1차 분류한 뒤 손으로 고친 것이라 B2(키워드 규칙)에 유리하게 편향돼 있을 수 있습니다.
- `baselines/b3_lotus.py`는 LOTUS를 설치한 환경에서 아직 실행해 보지 않았습니다. 파일 머리말의 확인 사항을 먼저 보세요.
- 데이터 로딩 시 `Recall Number`가 비었거나 중복된 27행을 제외해 10,114행을 씁니다.
