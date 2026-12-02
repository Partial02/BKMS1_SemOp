# Annotator files

라벨러별 원본 라벨 파일을 둡니다. 이름은 `q1_<이름>.csv`, `q2_<이름>.csv` 형식이어야
`python -m scripts.gold_tools check`(와 GitHub Actions)가 자동으로 검사합니다.

일치도: `python -m scripts.gold_tools agree q1 gold/annotators/q1_A.csv gold/annotators/q1_B.csv`
