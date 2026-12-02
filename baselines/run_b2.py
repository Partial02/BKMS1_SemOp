"""Run the B2 SQL baseline and write run directories that scripts/evaluate.py can read.

python -m baselines.run_b2 --dsn "postgresql://postgres@localhost/postgres" --theta 0.3

Writes runs/<id>_B2-Q1 and runs/<id>_B2-Q2 with the same tags as the LLM plans
(child_filter, q1_extract, q1_final, q2_per_left, q2_final). Runtime is the psql wall time
for the whole script; LLM calls and cost are zero.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def query(dsn: str, sql: str) -> pd.DataFrame:
    out = subprocess.run(["psql", dsn, "-X", "-q", "-c", f"COPY ({sql}) TO STDOUT WITH CSV HEADER"],
                         check=True, capture_output=True, text=True).stdout
    return pd.read_csv(io.StringIO(out))


def write_run(out: Path, run_id: str, plan: str, outputs: dict[str, pd.DataFrame], final: pd.DataFrame,
              runtime: float, theta: float) -> None:
    d = out / run_id
    (d / "outputs").mkdir(parents=True, exist_ok=True)
    tags = {}
    for i, (tag, df) in enumerate(outputs.items(), 1):
        op_id = f"{i:02d}_SQL"
        tags[op_id] = tag
        df.to_csv(d / "outputs" / f"{op_id}_{tag}.csv", index=False)
    final.to_csv(d / "final.csv", index=False)
    pd.DataFrame([{"op_id": "00_SQL", "op_type": "SQL", "tag": None, "label": "b2_postgres.sql",
                   "rows_in": None, "rows_out": len(final), "llm_calls": 0, "input_tokens": 0,
                   "output_tokens": 0, "cost_usd": 0.0, "runtime_s": runtime}]).to_csv(d / "operators.csv", index=False)
    meta = {"run_id": run_id, "plan": plan, "status": "ok", "runtime_s": runtime, "llm_calls": 0,
            "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "op_tags": tags,
            "model": {"client": "postgres"}, "theta": theta,
            "note": "runtime covers the whole SQL script (load, Q1 and Q2)"}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default="postgresql://postgres@localhost/postgres")
    ap.add_argument("--csv", default=str(ROOT / "data" / "recalls_recall_listing.csv"))
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    subprocess.run(["psql", args.dsn, "-X", "-v", f"csv={Path(args.csv).resolve()}", "-v", f"theta={args.theta}",
                    "-f", str(ROOT / "baselines" / "b2_postgres.sql")], check=True)
    runtime = round(time.perf_counter() - t0, 3)

    rows = query(args.dsn, 'SELECT recall_number AS "Recall Number", is_child AS decision, hazard_type, '
                           'harm_reported FROM b2.q1_rows')
    rows["decision"] = rows["decision"].map({"t": True, "f": False, True: True, False: False})
    child = rows[["Recall Number", "decision"]]
    extract = rows[rows["decision"]][["Recall Number", "hazard_type", "harm_reported"]]
    q1_final = query(args.dsn, "SELECT * FROM b2.q1_final")
    per_left = query(args.dsn, "SELECT * FROM b2.q2_per_left")
    q2_final = query(args.dsn, "SELECT * FROM b2.q2_final")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out)
    write_run(out, f"{stamp}_B2-Q1", "B2-Q1", {"child_filter": child, "q1_extract": extract, "q1_final": q1_final},
              q1_final, runtime, args.theta)
    write_run(out, f"{stamp}_B2-Q2", "B2-Q2", {"q2_per_left": per_left, "q2_final": q2_final},
              q2_final, runtime, args.theta)
    print(q1_final.to_string(index=False))
    print(f"Q2 repeated rate: {(per_left['n_matches'] > 0).mean():.1%}")


if __name__ == "__main__":
    main()
