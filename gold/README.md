# Gold labels

| 파일 | 내용 | 상태 |
|---|---|---|
| `q1_gold_draft.csv` | 2026 리콜 525건: `is_child`, 어린이 제품이면 `hazard_type`, `harm_reported` | 초안, 검수 전 |

`q1_gold_draft.csv`는 대화 중 Claude가 525건을 직접 읽고 판정한 결과입니다.
어린이 제품 판정은 건별로 읽었지만, 위험 유형은 제목 키워드 규칙으로 1차 분류한 뒤 일부만 손으로 고쳤습니다.
그래서 B2(키워드 규칙)의 위험 유형 점수가 실제보다 높게 나올 수 있습니다.

판정 기준(라벨링 지침):
- 어린이 제품: 만 12세 이하 아동용으로 설계된 제품. 장난감 기준 위반 자석·전지 제품은 포함, 일반 소비자 제품 기준을 인용한 제품은 제외. 어른이 쓰는 육아 용품(베이비 모니터, 젖병 소독기)은 제외.
- 위험 유형: 리콜 제목에서 가장 먼저 언급된 위험.
- 피해 보고: 신체 손상이나 의료 처치가 적힌 경우만 `yes`. 부상 없는 사고(질식할 뻔함 등)는 `no`.

검수 절차(제안):
1. `python -m scripts.build_gold q1` → 다른 모델(기본 Sonnet 5.5)의 라벨과 비교해 불일치 행을 `q1_review.csv`로 저장.
2. 불일치 행을 사람이 판정하고, 30건 정도는 두 사람이 독립적으로 라벨링해 일치도 확인.
3. 확정본을 `q1_gold.csv`로 저장(컬럼: `Recall Number, is_child, hazard_type, harm_reported`).

Q2: `python -m scripts.build_gold q2 --runs <Q2+O1 run>`으로 후보 쌍 풀(실험이 매칭한 쌍 + TF-IDF 상위 k)을 만들어 판정하고,
일부를 검수한 뒤 `q2_gold.csv`(컬럼: `Recall Number, repeated, hazard_type`)로 저장합니다.
풀 밖의 진짜 반복 사례는 놓칠 수 있다는 한계를 보고서에 적어 주세요.
