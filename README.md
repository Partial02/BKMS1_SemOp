# BKMS1_SemOp

CPSC 리콜 데이터(`data/recalls_recall_listing.csv`)에 대해 Q1·Q2를 실행하는 작은 semantic operator 엔진입니다.
연산자 API와 설계는 [LOTUS](https://github.com/lotus-data/lotus)를 참고했지만 LOTUS를 import하거나 코드를 복사하지 않았습니다(LOTUS는 B3 베이스라인에서만 사용).

## 빠른 시작: 돌려야 하는 명령만

아래를 위에서부터 순서대로 실행하면 됩니다(Windows PowerShell 기준). 설명, Linux·macOS 명령, 문제 해결은 [처음부터 실행하기](#처음부터-실행하기-팀원용)를 보세요.

**미리 준비:** Python 3.12, Anthropic API 키, PostgreSQL 15 이상(B2용, `winget install -e --id PostgreSQL.PostgreSQL.17`. 설치 때 정한 비밀번호를 기억).

```powershell
# 1. 레포 받기와 설치
git clone https://github.com/Partial02/BKMS1_SemOp.git
cd BKMS1_SemOp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests                      # 모두 passed

# 2. 키 설정: .env를 열어 ANTHROPIC_API_KEY와 B2_PG_DSN의 비밀번호를 채움
Copy-Item .env.example .env
python -m baselines.run_b2 --check             # "PostgreSQL 17.x, pg_trgm available." 이면 성공

# 3. 실험 (기본 설정: --thinking off --effort low --concurrency 70 --rpm 3200. 바꾸지 말 것)
python -m scripts.run_experiment --plans Q1+O1+O2 --sample 20 0 0 --budget 0.05 --out runs_smoke   # 시험 실행 (1분 미만)
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5                       # B0·B1 Q1 (약 15분)
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10                 # B0·B1 Q2 표본 (약 1시간)
python -m baselines.run_b2 --theta 0.3 --repeat 3                                                    # B2 (수 초)
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 10                       # Q2+O1: 정답 100건 x 2016-25 전체 (약 1.5시간)

# 4. B3 (LOTUS, 별도 가상환경)
deactivate
python -m venv .venv-b3
.\.venv-b3\Scripts\Activate.ps1
pip install -r requirements-b3.txt
python -m baselines.b3_lotus --query q1 --budget 2
python -m baselines.b3_lotus --query q2 --budget 10
deactivate

# 5. 채점 (API 호출 없음)
.\.venv\Scripts\Activate.ps1
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final   # 결과: reports/final/report.md
```

- 결과는 `runs/<B0~B3>/<Q1~Q2>/<시각>_<계획>/`에 쌓이고 덮어쓰지 않습니다. 중간에 끊기면 그 줄부터 다시 실행하세요.
- 시험 실행 뒤 `runs_smoke/B1/Q1/<run>/operators.csv`의 `parse_failure_rate`가 0에 가까운지 확인하고 넘어가세요.
- 계획 간 실행 시간 비교는 같은 PC에서 돌린 run끼리만 하세요([소요 시간](#서버-없이-돌릴-수-있나-소요-시간과-비용)).

## 전체 절차

설치부터 최종 리포트까지의 순서입니다. 명령의 세부 옵션은 각 단계의 링크를 보세요.

| 단계 | 누가 / 어디서 | 할 일 | 명령 | 결과 |
|---|---|---|---|---|
| 1. 설치 | 실험 PC | 레포 받기, 가상환경, 패키지, 오프라인 테스트, (B2) PostgreSQL | `pip install -r requirements.txt` → `python -m pytest -q tests` | 테스트 통과 ([처음부터 실행하기](#처음부터-실행하기-팀원용)) |
| 2. 비용 추정 | 실험 PC | 모의 LLM으로 계획 확인과 비용 추정 (API 호출 없음) | `python -m scripts.run_experiment --plans all --dry-run` | `runs/dry_run/` ([실행 계획](#실행-계획)) |
| 3. API 키 | 실험 PC | `.env.example`을 `.env`로 복사해 키(와 B2용 `B2_PG_DSN`) 입력 | `Copy-Item .env.example .env` | ([API 키](#1-api-키)) |
| 4. 시험 실행 | 실험 PC | 작은 표본으로 실제 API 확인, 토큰·파싱 실패율 점검 | `... --sample 20 0 0 --budget 0.05 --out runs_smoke` | `runs_smoke/` ([순서](#2-순서)) |
| 5. 본 실험 | 실험 PC | Q1 네 계획, Q2 표본 비교, Q2+O1 전체 (+ B2, B3) | `python -m scripts.run_experiment --plans ... --budget ... --evaluate` | `runs/<B0~B3>/<Q1~Q2>/<run>/`, 임시 리포트 `reports/<시각>/` ([순서](#2-순서)) |
| 6. 정답 | 팀 (완료) | 합의한 정답 `gold/q1_gold.csv`, `gold/q2_gold.csv` 형식 검사 | `python -m scripts.gold_tools check` | `gold/q1_gold.csv`, `gold/q2_gold.csv` ([gold/README.md](gold/README.md)) |
| 7. 정답 수정 시 | 팀원 | 고친 정답 commit & push | `git push` | GitHub Actions가 테스트와 정답 형식 검사 |
| 8. 최종 채점 | 실험 PC (`runs/`가 있는 곳) | `git pull` 후 저장된 run 전체를 정답으로 다시 채점 (API 재호출 없음) | `python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final` | `reports/final/report.md`, `summary.csv` 등 ([지표 계산](#5-지표-계산과-통계-정리)) |

- 5단계의 `--evaluate`는 그 시점의 정답으로 바로 채점합니다. 정답이 바뀌면 8단계만 다시 하면 됩니다.
- 위험 유형 정답은 여러 개일 수 있어(multi-label) 위험 유형 지표를 @1(첫 번째 정답과 일치)과 @K(앞의 K개 중 하나와 일치, 기본 K=3, `--k`로 변경)로 함께 냅니다.
- `runs/`와 `reports/`는 git에 올라가지 않습니다(용량). 보고서에 쓸 결과는 `reports/final/`의 표를 옮기거나 따로 공유하세요.

## 처음부터 실행하기 (팀원용)

자기 PC나 서버에서 처음 돌리는 팀원을 위한 순서입니다. 위에서부터 그대로 따라 하면 됩니다.
명령은 저장소 루트(`BKMS1_SemOp/`)에서 실행합니다. Windows는 PowerShell, Linux·macOS는 bash 기준입니다.

### 0. 준비물

| 항목 | 필요한 곳 | 비고 |
|---|---|---|
| Python 3.12 | 전부 | CI와 개발 PC에서 쓰는 버전 |
| Git | 레포 받기 | VS Code만 써도 됨(아래 1번) |
| Anthropic API 키 | Q1·Q2, B3 | `.env`에 넣음. 계정의 분당 요청 한도는 [소요 시간](#서버-없이-돌릴-수-있나-소요-시간과-비용) 참고 |
| PostgreSQL 15 이상 + `pg_trgm` | B2만 | 아래 3번. B2를 안 돌리면 건너뜀 |

### 1. 레포 받기

```bash
git clone https://github.com/Partial02/BKMS1_SemOp.git
cd BKMS1_SemOp
```

- **VS Code에서:** `Ctrl+Shift+P` → `Git: Clone` → 위 주소 입력 → 폴더 열기. 터미널은 `` Ctrl+` ``.
- **원격 서버에서:** VS Code 확장 **Remote - SSH**로 서버에 접속한 뒤 같은 방법으로 clone 하면, 아래 명령이 모두 서버에서 실행됩니다.
- 이미 받아 두었다면 `git pull`로 최신 상태를 맞춥니다.

### 2. 가상환경, 패키지, 오프라인 테스트

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # 실행 정책 오류가 나면: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m pytest -q tests              # API 호출 없음. 모두 passed가 나와야 함
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

VS Code에서는 `Ctrl+Shift+P` → `Python: Select Interpreter` → `.venv`를 고르면 새 터미널이 자동으로 가상환경을 켭니다.

### 3. PostgreSQL 설치 (B2만 필요)

B2는 PostgreSQL **서버**가 있어야 합니다. 클라이언트 `psql`은 필요 없습니다(파이썬 드라이버 `psycopg`가 `requirements.txt`에 포함). 설치 때 정한 `postgres` 사용자 비밀번호를 기억해 두세요.

| 환경 | 설치 방법 |
|---|---|
| Windows | `winget install -e --id PostgreSQL.PostgreSQL.17` (관리자 권한 창 승인). 또는 [EDB 설치 프로그램](https://www.postgresql.org/download/windows/)에서 받아 기본값으로 설치. `pg_trgm` 포함. **이 방법으로 실제 확인함** |
| macOS | `brew install postgresql@17` → `brew services start postgresql@17`. 기본 사용자는 macOS 계정 이름이고 비밀번호가 없으므로 DSN은 `postgresql://<계정>@localhost:5432/postgres` |
| Ubuntu 24.04 | `sudo apt install postgresql postgresql-contrib` (16 버전) → `sudo -u postgres psql -c "ALTER USER postgres PASSWORD '비밀번호';"` |
| Ubuntu 22.04 이하 | 기본 패키지가 14라 부족합니다. [PostgreSQL 공식 apt 저장소](https://www.postgresql.org/download/linux/ubuntu/)를 추가한 뒤 `sudo apt install postgresql-17` |
| sudo 없는 서버 | Docker가 있으면 `docker run -d --name semop-pg -e POSTGRES_PASSWORD=비밀번호 -p 5432:5432 postgres:17`. 없으면 conda: `conda install -c conda-forge postgresql` → `initdb -D ~/pgdata -U postgres -W` → `pg_ctl -D ~/pgdata -l ~/pg.log start` |

- **VS Code 확장(Microsoft의 `PostgreSQL`, `SQLTools` 등)은 DB를 들여다보는 클라이언트일 뿐 서버가 아닙니다.** 위 방법으로 서버를 설치한 뒤, 원하면 확장으로 접속해 `b2` 스키마 테이블을 볼 수 있습니다(호스트 `localhost`, 포트 5432, 사용자 `postgres`).
- 이미 다른 PostgreSQL이 5432 포트를 쓰고 있으면 그 서버를 그대로 써도 됩니다(15 이상이면). B2는 실행할 때마다 `b2` 스키마만 지우고 다시 만듭니다.

### 4. `.env` 작성

```powershell
Copy-Item .env.example .env     # Linux/macOS: cp .env.example .env
```

`.env`를 열어 두 줄을 채웁니다(`.env`는 커밋되지 않음).

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
B2_PG_DSN=postgresql://postgres:<3번에서 정한 비밀번호>@localhost:5432/postgres
```

### 5. 연결 확인

```bash
python -m baselines.run_b2 --check
# PostgreSQL 17.x, pg_trgm available.   ← 이렇게 나오면 성공
```

`Cannot connect`가 나오면 서버가 켜져 있는지(Windows: `Get-Service postgresql*`), `.env`의 비밀번호가 맞는지 확인하세요.

### 6. 실험 실행 (한 번에)

모든 실행이 **`--thinking off --effort low --concurrency 70 --rpm 3200`** 으로 돌아갑니다(모두 기본값이라 따로 줄 필요 없음). 계획 간, 팀원 간 비용과 시간을 비교하려면 설정이 같아야 하므로 바꾸지 마세요.
API는 항상 실시간으로 호출하고 Batch API는 쓰지 않습니다(따로 끌 옵션 없음. latency 측정이 섞이지 않게 하려는 것).
결과는 `runs/<B0~B3>/<Q1~Q2>/<시각>_<계획>/`에 쌓이고 이전 결과를 덮어쓰지 않으므로, 아래 블록을 한꺼번에 붙여 넣어도 되고 중간에 끊겼다면 그 줄부터 다시 실행하면 됩니다.

```powershell
# PowerShell (bash도 명령은 같음)
# (1) 시험 실행: 수 초, 수 센트. runs_smoke/에 따로 저장
python -m scripts.run_experiment --plans Q1+O1+O2 --sample 20 0 0 --budget 0.05 --out runs_smoke
python -m scripts.run_experiment --plans Q2+O1 --sample 5 50 0 --budget 0.1 --out runs_smoke

# (2) B0·B1, Q1: 네 계획, 전체 데이터
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5

# (3) B0·B1, Q2: 최적화 전후를 같은 층화 표본에서
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10

# (4) B2: SQL (LLM 없음)
python -m baselines.run_b2 --theta 0.3 --repeat 3

# (5) B1, Q2+O1: 왼쪽 = gold/q2_gold.csv의 2026 리콜 100건, 오른쪽 = 2016-2025 전체 2,928건 (29만 쌍)
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 10

# (6) 채점: runs/ 아래 전부
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

```bash
# 같은 내용 (bash)
python -m scripts.run_experiment --plans Q1+O1+O2 --sample 20 0 0 --budget 0.05 --out runs_smoke
python -m scripts.run_experiment --plans Q2+O1 --sample 5 50 0 --budget 0.1 --out runs_smoke
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10
python -m baselines.run_b2 --theta 0.3 --repeat 3
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 10
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

- (1) 뒤에는 `runs_smoke/B1/Q1/<run>/operators.csv`에서 파싱 실패율(`parse_failure_rate`)이 0에 가까운지 확인하고 넘어가세요.
- 서버에서 오래 돌릴 때는 SSH가 끊겨도 계속 돌도록 `tmux`(또는 `nohup ... &`) 안에서 실행하세요.
- B3(LOTUS)는 별도 가상환경이 필요합니다. [B3](#b3-lotus) 절을 보고, 설정 기본값은 같습니다.

### 7. 결과 공유

`runs/`와 `reports/`는 git에 올라가지 않습니다. 실험한 사람이 `runs/` 폴더를 압축해 공유하고, 받은 사람은 자기 `runs/` 아래에 풀면 됩니다(폴더 이름에 시각이 있어 겹치지 않음). 그다음 6번의 (6)으로 다시 채점합니다. 채점은 API를 호출하지 않습니다.

### 서버 없이 돌릴 수 있나: 소요 시간과 비용

계산은 전부 Anthropic 서버에서 하고, 로컬은 요청을 보내고 결과를 받아 적기만 합니다. 그래서 **CPU, GPU, 메모리는 노트북으로 충분합니다.** 걸리는 것은 **시간**(얼마나 오래 켜 두어야 하나)과 **API 계정의 분당 요청 한도**입니다.

아래 시간은 실측치로 계산했습니다. 시험 실행(`--thinking off`)에서 호출당 지연 중앙값이 1.3초였고, 동시 70개면 약 54 호출/초인데 `--rpm 3200`(분당 4,000회 한도의 80%)으로 분당 3,200회(약 53 호출/초)에 묶입니다. 비용은 dry run 추정치(Haiku 5.5 표준가)입니다.

| 단계 | LLM 호출 | 예상 시간 | 예상 비용 | 노트북 |
|---|---|---|---|---|
| (1) 시험 실행 | 수십 | 1분 미만 | < $0.01 | 가능 |
| (2) Q1 네 계획 | 약 3.5만 | 약 15분 | 약 $1.3 | 가능 |
| (3) Q2, Q2+O1 표본 | 약 17만 | 약 1시간 | 약 $2.5 | 가능 (전원 연결, 절전 끔) |
| (4) B2 | 0 | 1분 미만 (실측 약 10초) | $0 | 가능 |
| (5) Q2+O1 (정답 100건 x 2,928) | 약 29.6만 | 약 1.5시간 | 약 $4.5 | 가능 (전원 연결, 절전 끔) |
| (참고) Q2+O1, `--q2-left all` | 약 154만 | 약 8시간 | 약 $23 | 항상 켜진 PC에서만 (기본 실험에는 불필요) |
| B3 Q1·Q2 | 측정 전 | Q1은 (2)와 비슷한 규모로 예상 | 측정 전 | Q1 가능. Q2 cascade는 첫 실행 때 임베딩 모델을 받고 CPU로 계산해 조금 더 걸림 |

- **(1)~(5)와 B3는 서버 없이 노트북으로 충분히 돌릴 수 있습니다.** 다 합쳐 서너 시간 정도입니다. 다만 실행 중에는 절전 모드를 끄고 네트워크를 유지해야 합니다.
- **(5)는 Q2의 왼쪽을 정답 파일의 2026 리콜 100건으로 고정합니다(`--q2-left`, 기본 `gold`).** 각 리콜은 여전히 2016-2025 전체와 비교되므로 판정은 전체 실행과 같고, 왼쪽 개수만 줄어듭니다. `scripts.evaluate`가 2026 전체 525건 기준 비용·시간을 `n_left_all / n_left` 배로 외삽합니다. B2, B3 Q2도 같은 100건 기준으로 맞춥니다.
- **분당 요청 한도:** 기본값은 분당 4,000회 계정을 기준으로 80%인 3,200회(`--rpm`, 재시도 포함)로 제한합니다. 한도가 더 낮은 계정이면 429 오류와 재시도로 훨씬 느려지므로, 실행 전에 Anthropic Console의 Limits 페이지에서 확인하고 `--rpm`을 한도의 80%로 낮추세요(이때도 팀 전체가 같은 값을 써야 시간 비교가 맞습니다).
- **시간 비교는 한 컴퓨터에서:** `runtime_s`는 컴퓨터와 네트워크에 따라 달라집니다. 보고서에서 계획끼리 시간을 비교할 run들은 같은 컴퓨터, 같은 설정으로 돌린 것만 쓰세요. 다른 팀원 PC의 run은 비용과 품질 지표(호출 수, 토큰, F1 등)를 확인하거나 재현하는 데 씁니다.

## 구성

```
semop/
  ops/semantic.py     SemFilter, SemExtract, SemJoin (inner/left, extra_condition)
  ops/relational.py   filter, assign, groupby(count/sum/mean/size), count, sum
  plan.py             지연 실행 계획(LazyFrame), 계획 출력, 실행기(공유 노드는 한 번만 실행)
  optimizer.py        O1 predicate pushdown, O2 SemFilter/SemExtract 순서 변경
  executor.py         동시 요청, 재시도(모든 시도 로그), 예산 상한
  runlog.py           호출 로그, 연산자 요약, 행 단위 출력 저장
  llm.py              Anthropic / OpenAI / Gemini(OpenAI 호환) / Mock 클라이언트 (캐시 없음)
  env.py              .env에서 API 키와 B2 DSN 읽기
  prompts.py, parsing.py, predicates.py, schema.py, data.py, pricing.py, mock.py
  eval/metrics.py     F1, 위험 유형 accuracy/Macro-F1 @1·@K, 최종 답 오차, 계획 간 일치율, 비용 요약
  eval/gold.py        정답 파일 형식·정규화·검증 (multi-label 위험 유형)
pipelines/recalls.py  Q1·Q2 지시문, 라벨, 6개 실행 계획
scripts/
  run_experiment.py   계획 실행(실제 API 또는 --dry-run)
  evaluate.py         지표 계산과 답 정리 → reports/<…>/report.md, summary.csv, operators.csv, q1/q2_answers.csv
  build_gold.py       다른 모델로 2차 라벨링해 정답과 다른 건 추출(선택)
  gold_tools.py       정답 파일 검사(check)
baselines/
  b2_postgres.sql, run_b2.py   B2: 비LLM SQL
  b3_lotus.py                  B3: LOTUS (별도 환경 requirements-b3.txt)
gold/                   정답 파일: q1_gold.csv, q2_gold.csv(채점에 자동 사용). 형식은 gold/README.md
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

# B2 (PostgreSQL 15+ + pg_trgm, psycopg 드라이버; psql 불필요). 자세한 내용은 아래 "베이스라인 B2, B3"
python -m baselines.run_b2 --check            # 연결·버전·pg_trgm 확인
python -m baselines.run_b2 --theta 0.3        # DSN은 .env의 B2_PG_DSN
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

**키를 넣는 곳: 저장소 루트의 `.env` 파일**(`.env.example`을 복사해서 채움). `.env`는 `.gitignore`에 있어 커밋되지 않습니다.

```powershell
Copy-Item .env.example .env     # 그다음 .env를 열어 값 입력
```

```dotenv
ANTHROPIC_API_KEY=sk-ant-...     # --provider anthropic (기본). `ant auth login`으로 로그인했다면 비워도 됨
OPENAI_API_KEY=sk-...            # --provider openai
GEMINI_API_KEY=...               # --provider gemini
B2_PG_DSN=postgresql://postgres:비밀번호@localhost:5432/postgres   # B2
```

- `scripts/run_experiment.py`, `scripts/build_gold.py`, `baselines/run_b2.py`, `baselines/b3_lotus.py`가 시작할 때 `.env`를 읽습니다(`semop/env.py`). `run_experiment`는 `--env-file`로 다른 파일을 지정할 수 있습니다.
- 셸에 이미 설정된 환경 변수가 `.env`보다 우선합니다(`$env:ANTHROPIC_API_KEY = "..."`도 그대로 동작).
- 공급자·모델 선택: `--provider anthropic|openai|gemini`, `--model ...`. 기본 모델은 `claude-haiku-5-5` / `gpt-6-luna` / `gemini-2.5-flash-lite`. Gemini는 Google의 OpenAI 호환 엔드포인트로 호출합니다.
- `semop/pricing.py`에 가격이 없는 모델은 비용이 $0으로 기록돼 `--budget`이 동작하지 않으므로 실행을 거부합니다. 표에 추가하거나 `--price 입력가 출력가`(USD/1M 토큰)를 주세요.
- `--thinking`(Anthropic): 기본값 `off`로 사고(thinking)를 끕니다. Haiku 5.5는 아무것도 보내지 않으면 적응형 사고를 하고 사고 토큰이 출력 토큰으로 과금되는데, 단순 분류·추출에는 필요 없어 꺼 둡니다. 켜서 비교하려면 `--thinking default`(모델에 맡김) 또는 `adaptive`.
- Gemini는 `--effort none`이면 추론 파라미터를 보내지 않습니다(`low` 등을 주면 사고가 켜짐).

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

# (4) Q2+O1: 정답 100건 x 2016-2025 전체 (29만 쌍). 프롬프트 로그를 빼서 용량을 줄임
#     2026 전체(525건, 약 154만 쌍)는 --q2-left all. 기본값이면 evaluate가 525건 기준 비용·시간을 외삽
python -m scripts.run_experiment --plans Q2+O1 --no-log-prompts --budget 10
```

최적화 전 Q2는 표본 없이 실행하면 약 1억 쌍이라 기본적으로 건너뜁니다(`--force-full-q2`로 강제).
전체 비용은 (3)의 결과로 `scripts.evaluate --n-all 10114`가 외삽합니다.

### 3. 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--provider` / `--model` | `anthropic` / `claude-haiku-5-5` | `openai`면 `gpt-6-luna`, `gemini`면 `gemini-2.5-flash-lite` |
| `--thinking` | `off` | (Anthropic) `off`: 사고 끔, `default`: 아무것도 안 보냄(모델이 적응형 사고), `adaptive`: 명시적으로 켬 |
| `--price IN OUT` | 없음 | `semop/pricing.py`에 없는 모델의 USD/1M 토큰 가격 |
| `--effort` | `low` | Anthropic `output_config.effort`, OpenAI `reasoning_effort` |
| `--budget` | 없음 | 누적 비용(USD, 표준가)이 넘으면 그 계획을 중단. `meta.json`의 `status`에 `budget_exceeded`로 기록 |
| `--concurrency` | 70 | 동시 요청 수(호출당 1.3초 기준 분당 4,000회의 80%). latency 비교를 위해 계획 간에 같은 값을 씀 |
| `--rpm` | 3200 | 분당 요청 시작 수 상한(재시도 포함). `0`이면 제한 없음. `--dry-run`에는 적용 안 됨 |
| `--q2-left` | `gold` | 표본 없는 Q2 계획의 왼쪽: `gold` = `gold/q2_gold.csv`의 100건, CSV 경로(`Recall Number` 열), `all` = 2026 전체 |
| `--max-retries` | 3 | 실패 시 재시도. 모든 시도가 로그에 남음 |
| `--sample N2026 N2016_2025 NOTHER` | 전체 | 연도 층화 표본. `--seed`(기본 0)로 고정 |
| `--no-log-prompts` | 꺼짐 | `calls.jsonl.gz`에 프롬프트를 저장하지 않음 |
| `--out` | `runs` | 결과 폴더 |

### 4. 결과 확인

실행하면 콘솔에 실행 계획, 호출 수·토큰·비용·시간, 최종 표가 나옵니다.
파일은 `runs/<베이스라인>/<질의>/<날짜-시각>_<계획>/`에 저장됩니다(예: `runs/B1/Q1/20261202-132844_Q1_O1_O2/final.csv`). 베이스라인은 B0 = 최적화 없는 `Q1`·`Q2`, B1 = `+O1`/`+O2` 계획, B2 = SQL, B3 = LOTUS입니다. 같은 이름의 폴더가 이미 있으면(같은 초에 다시 실행 등) `_v2`, `_v3`…을 붙여 새로 만들므로 이전 결과를 덮어쓰지 않습니다. 구성은 아래 [로그와 출력](#로그와-출력)을 보세요.

### 5. 지표 계산과 통계 정리

**방법 A: 실행 직후 자동.** `run_experiment`에 `--evaluate`를 붙이면 방금 만든 run들을 바로 평가해 `reports/<날짜-시각>/`에 리포트를 씁니다.

```bash
python -m scripts.run_experiment --plans Q1 Q1+O1 Q1+O2 Q1+O1+O2 --budget 5 --evaluate
python -m scripts.run_experiment --plans Q2 Q2+O1 --sample 10 300 100 --budget 10 --evaluate
```

- 정답 파일은 지정하지 않으면 `gold/q1_gold.csv`, `gold/q2_gold.csv`를 씁니다. `--gold-q1`, `--gold-q2`에 경로나 `none`을 주어 바꿀 수 있고, 리포트 위치는 `--report-out`입니다.
- 정답 파일은 읽을 때 검사·정규화합니다(`TRUE`/`yes`/`1` 같은 표기, 대소문자 차이 허용). 형식 오류가 있으면 채점을 멈추고 이유를 출력합니다. Q1은 2026 리콜 전체(정답 파일에 없으면 어린이 제품 아님)로, Q2는 정답 파일에 있는 리콜로 채점합니다. 위험 유형 @K의 K는 `--k`(기본 3).
- 최적화 효과와 계획 간 일치율은 **같은 명령에서 최적화 전 계획(Q1 또는 Q2)도 함께 돌렸을 때만** 계산됩니다.

**방법 B: 여러 번에 나눠 돌린 run을 한꺼번에.** 실험이 다 끝난 뒤 최종 표를 만들 때 씁니다(B2·B3 run도 같은 폴더에 있으면 함께 평가).

```bash
python -m scripts.evaluate --runs runs --n-all 10114 --out reports/final
```

**방법 C: 정답을 나중에 올렸을 때.** 팀원이 `gold/q1_gold.csv`, `gold/q2_gold.csv`를 push하면 `git pull` 후 방법 B를 그대로 다시 실행합니다. API를 다시 호출하지 않고 이미 저장된 run의 행 단위 출력으로 채점합니다. 단 `runs/`는 git에 올라가지 않으므로 실험을 돌린 PC에서 실행하거나, run 폴더를 따로 공유해야 합니다. 정답 파일 형식과 검사는 [gold/README.md](gold/README.md)를 보세요.

- `--runs`에는 run 폴더, 상위 폴더(`runs`: 하위 폴더를 재귀로 찾아 run 폴더 전부, `runs/B1`처럼 일부만도 가능), 글롭(`runs/B*/Q1/2026*`)을 줄 수 있습니다. 글롭은 스크립트가 직접 펼치므로 PowerShell에서도 그대로 됩니다.
- 상위 폴더를 재귀로 찾을 때 `dry_run/`, `gold/` 폴더는 건너뜁니다(직접 지정하면 포함). 시험 실행은 `runs_smoke/`에 따로 두었으므로 섞이지 않습니다.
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
4. **Q1 quality**: 어린이 제품 판정 F1(P/R), 위험 유형 정확도(Macro-F1) @1 / @K, 피해 보고 F1, 건수 MAE @1 / @K, 피해 보고 비율 예측/정답(오차 %p)
5. **Q2 quality**: 반복 여부 F1(P/R), 반복 비율 예측/정답(오차 %p), 위험 유형 정확도(Macro-F1) @1 / @K, 최다 반복 위험 예측/정답 @1 / @K
6. **Agreement**: 최적화 전 계획과의 판정 일치율과 불일치 건수
7. **Q1 answer / Q2 answer**: 질의의 최종 답을 run별로 나란히, 마지막 열은 정답, 마지막 행은 합계
8. 표본으로 돌린 최적화 전 Q2의 전체 데이터 비용 외삽치

## 베이스라인 B2, B3

결과는 LLM 계획과 같은 형식의 run 폴더(`runs/B2/Q1/<시각>_B2-Q1` 등)로 저장되므로 `scripts.evaluate --runs runs`가 함께 채점합니다.

### B2: PostgreSQL (LLM 없음)

1. PostgreSQL 15 이상 설치(Windows는 EDB 설치 프로그램, `pg_trgm`이 기본 포함). 설치 때 정한 비밀번호를 `.env`의 `B2_PG_DSN`에 넣습니다.
2. 드라이버는 `requirements.txt`의 `psycopg[binary]`입니다. `psql`은 필요 없고, CSV는 `COPY FROM STDIN`으로 보내므로 서버가 한글 경로를 읽을 일도 없습니다.

```powershell
python -m baselines.run_b2 --check                  # 연결, 버전(15+), pg_trgm 확인만
python -m baselines.run_b2 --theta 0.3 --repeat 3   # 시간은 3회 중앙값
python -m baselines.run_b2 --dsn postgresql://postgres:PW@localhost:5432/postgres   # .env 대신 직접 지정
```

- `baselines/b2_postgres.sql`의 `-- @section`(setup / prepare / q1 / q2)별로 시간을 따로 잽니다(`meta.json`의 `section_runtime_s`). B2-Q1의 `runtime_s`는 prepare + q1, B2-Q2는 prepare + q2이고 CSV 적재 시간은 빠집니다.
- 실행할 때마다 `b2` 스키마를 지우고 다시 만듭니다. `psql -f baselines/b2_postgres.sql`로 직접 돌려도 됩니다(파일 머리말 참고).
- `--theta`: Q2 조인의 상품명 trigram 유사도 기준.

### B3: LOTUS

LOTUS(`lotus-ai`)는 pandas<3, numpy<2를 요구해 본 환경과 충돌하므로 **별도 가상환경**을 씁니다. 키는 같은 `.env`에서 읽습니다.

```powershell
python -m venv .venv-b3
.\.venv-b3\Scripts\Activate.ps1
pip install -r requirements-b3.txt

python -m baselines.b3_lotus --query q1 --sample 20 0 0 --budget 0.05 --out runs_smoke   # 시험 실행
python -m baselines.b3_lotus --query q1 --budget 2
python -m baselines.b3_lotus --query q2 --budget 10                 # 정답 100건 x 2016-25 전체, 조인 cascade(임베딩 프록시) 사용
python -m baselines.b3_lotus --query q2 --no-cascade --sample 10 300 0 --budget 2
```

- 모델은 LiteLLM 이름으로 줍니다: 기본 `anthropic/claude-haiku-5-5`, 그 외 `openai/gpt-6-luna`, `gemini/gemini-2.5-flash-lite` 등. `--effort`(기본 `low`), `--thinking`(기본 `off`)은 본 실험과 같은 뜻입니다.
- 공정한 비교를 위해 본 엔진과 맞춘 설정: 캐시 끔, 동시 요청 수(`--concurrency`, 기본 70), 분당 요청 상한(`--rpm`, 기본 3200, LOTUS `rate_limit`), Q2 왼쪽(`--q2-left`, 기본 정답 100건), `max_tokens` 1024, 파싱 실패 시 False(LOTUS 기본값은 True), 허용 라벨 밖의 위험 유형은 `other`, temperature 미전송.
- 연산자별 호출 수·토큰·비용·시간이 `operators.csv`에 남습니다. 비용은 `semop/pricing.py` 가격으로 계산하고 LiteLLM 계산값도 `litellm_cost_usd`로 함께 저장합니다.
- 추출 응답의 JSON은 본 엔진과 같은 규칙(`semop.parsing`)으로 읽습니다. Haiku 5.5가 JSON을 ```json 코드 블록으로 감싸 답하는데, LOTUS 기본 파서(`json.loads`)는 이를 전부 파싱 실패로 처리해 Q2가 "모든 리콜이 반복됨"이라는 틀린 결과를 냈기 때문입니다.
- 실제 API로 작은 표본에서 확인했습니다(2026-12-06): Q1 30행, Q2 5×5행(cascade 있음/없음) 모두 파싱 실패 0. cascade는 첫 실행 때 임베딩 모델 `intfloat/e5-base-v2`를 내려받고, 표본이 작으면 전부 LLM으로 판정합니다.
- LOTUS의 필터 프롬프트는 답 앞에 근거를 쓰게 해서 호출당 출력 토큰이 본 엔진(약 10개)보다 많습니다(약 80개). LOTUS 기본 동작이라 그대로 둡니다.

## 연산자

```python
import semop
from semop import Pred
semop.configure(lm=semop.AnthropicClient("claude-haiku-5-5", effort="low"), concurrency=70, rpm_limit=3200, budget_usd=5)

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

`runs/<B0~B3>/<Q1|Q2>/<run_id>/`
- `calls.jsonl.gz`: 호출(재시도 포함) 하나당 한 줄. run_id, plan, op_id, row_id 또는 left_id/right_id, 프롬프트, raw 응답, 파싱 값, parse_ok, 입출력 토큰, 비용, latency, 시각, stop_reason, 에러.
- `operators.csv`: 연산자별 입출력 행 수, 호출 수, 토큰, 비용, 파싱 실패율, 실행 시간.
- `outputs/<op_id>_<tag>.csv`: 행 단위 출력(정답·다른 계획과 `Recall Number`로 조인).
- `final.csv`, `meta.json`(모델, 설정, 재작성 전후 계획, 합계).

## 지표 (`scripts/evaluate.py`)

| 구분 | 지표 |
|---|---|
| Q1 | 어린이 제품 판정 F1(P/R), 위험 유형 accuracy·Macro-F1 @1/@K(두 쪽 모두 어린이 제품으로 본 행), 피해 보고 F1(같은 행), 유형별 건수 MAE @1/@K, 전체 피해 보고 비율 오차(%p) |
| Q2 | 2026 리콜별 반복 여부 F1(P/R), 반복 비율 오차(%p), 위험 유형 accuracy·Macro-F1 @1/@K, 최다 반복 위험 일치 @1/@K |
| @K | 위험 유형 정답은 순서 있는 목록(첫 번째 = 주 위험). @1은 첫 번째와 같아야 정답, @K는 앞의 K개 중 하나면 정답. 건수 MAE·최다 위험도 같은 규칙으로 행마다 정답 라벨을 정한 뒤 계산 |
| 비용 | LLM 호출 수, 입출력 토큰, 금액, 실행 시간, 파싱 실패율, 연산자별 분해, 최적화 전 대비 비율 |
| 계획 간 | 같은 데이터에서 돌린 최적화 전 계획과의 판정 일치율과 불일치 건수 |

표본으로 돌린 Q2 베이스라인은 `--n-all`을 주면 호출당 비용으로 전체 비용을 외삽합니다.
실행·출력 방법은 [지표 계산과 통계 정리](#5-지표-계산과-통계-정리)를 보세요.

## 주의

- Q2 정답은 2026 리콜 중 100건만 라벨링돼 있어, Q2 품질 지표는 그 100건(표본 run이면 표본과 겹치는 건)으로만 계산됩니다.
- `baselines/b3_lotus.py`는 작은 표본으로만 실제 API를 확인했고 전체 데이터로는 아직 돌리지 않았습니다([B3](#b3-lotus) 참고).
- 데이터 로딩 시 `Recall Number`가 비었거나 중복된 27행을 제외해 10,114행을 씁니다.
