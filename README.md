# BKMS1_SemOp

CPSC 리콜 데이터(`data/recalls_recall_listing.csv`)에 대해 Q1·Q2를 실행하는 작은 semantic operator 엔진입니다.
연산자 API와 설계는 [LOTUS](https://github.com/lotus-data/lotus)를 참고했지만 LOTUS를 import하거나 코드를 복사하지 않았습니다(LOTUS는 B3 베이스라인에서만 사용).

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
pipelines/recalls.py  Q1·Q2 지시문, 라벨, 6개 실행 계획
scripts/
  run_experiment.py   계획 실행(실제 API 또는 --dry-run)
  evaluate.py         지표 계산 → reports/metrics.json, report.md
  build_gold.py       정답 초안 생성(다른 모델로 2차 라벨링, 검수 대상 추출)
baselines/
  b2_postgres.sql, run_b2.py   B2: 비LLM SQL
  b3_lotus.py                  B3: LOTUS (미검증, 아래 참고)
gold/q1_gold_draft.csv  Q1 정답 초안 (검수 전)
tests/                  모의 LLM으로 돌리는 테스트
```

## 설치

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...      # 또는 OPENAI_API_KEY
python -m pytest -q tests         # API 호출 없음
```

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
# 비용 추정 (API 호출 없음, Haiku 5.5 가격으로 환산)
python -m scripts.run_experiment --plans all --dry-run

# Q1 네 가지
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5

# Q2 베이스라인과 Q2+O1을 같은 층화 표본에서 (동일성 확인)
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10

# Q2+O1 전체 (약 154만 쌍): 프롬프트 로그를 빼서 용량을 줄임
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 40

# B2 (PostgreSQL 15+)
python -m baselines.run_b2 --dsn postgresql://postgres@localhost/postgres --theta 0.3

# 평가
python -m scripts.evaluate --runs runs/* --gold-q1 gold/q1_gold.csv --gold-q2 gold/q2_gold.csv --n-all 10114
```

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
| Q1 | 어린이 제품 판정 F1(P/R), 위험 유형 Macro-F1(두 쪽 모두 어린이 제품으로 본 행), 유형별 건수 MAE, 전체 피해 보고 비율 오차(%p) |
| Q2 | 2026 리콜별 반복 여부 F1(P/R), 반복 비율 오차(%p), 최다 반복 위험 일치 |
| 비용 | LLM 호출 수, 입출력 토큰, 금액, 실행 시간, 파싱 실패율, 연산자별 분해 |
| 계획 간 | 같은 데이터에서 돌린 최적화 전 계획과의 판정 일치율과 불일치 건수 |

표본으로 돌린 Q2 베이스라인은 `--n-all`을 주면 호출당 비용으로 전체 비용을 외삽합니다.

## 주의

- `gold/q1_gold_draft.csv`는 검수 전 초안입니다(`gold/README.md` 참고). 특히 위험 유형 라벨은 키워드 규칙으로 1차 분류한 뒤 손으로 고친 것이라 B2(키워드 규칙)에 유리하게 편향돼 있을 수 있습니다.
- `baselines/b3_lotus.py`는 LOTUS를 설치한 환경에서 아직 실행해 보지 않았습니다. 파일 머리말의 확인 사항을 먼저 보세요.
- 데이터 로딩 시 `Recall Number`가 비었거나 중복된 27행을 제외해 10,114행을 씁니다.
