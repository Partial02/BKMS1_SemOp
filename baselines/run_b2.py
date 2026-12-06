"""Run the B2 SQL baseline on PostgreSQL and write run directories that scripts/evaluate.py can read.

    python -m baselines.run_b2                                   # DSN from B2_PG_DSN in .env
    python -m baselines.run_b2 --dsn postgresql://postgres:PW@localhost:5432/postgres --theta 0.3
    python -m baselines.run_b2 --check                           # only test the connection and pg_trgm

Needs PostgreSQL 15+ (regexp_instr) with the pg_trgm extension (bundled with the standard
installers) and the psycopg driver (`pip install "psycopg[binary]"`); psql is not needed.
The CSV is streamed with COPY FROM STDIN, so the server never has to read a local path.

Writes runs/B2/Q1/<id>_B2-Q1 and runs/B2/Q2/<id>_B2-Q2 (never overwritten: _v2, ... on a clash) with the same tags as the LLM plans
(child_filter, q1_extract, q1_final, q2_per_left, q2_final). Each "-- @section" of
b2_postgres.sql is timed separately (meta.json: section_runtime_s). runtime_s of B2-Q1 is
prepare + q1 and of B2-Q2 is prepare + q2 (prepare = date parsing and the hazard dictionary,
which both queries need); CSV loading is reported but not counted, as in the LLM runs.
--repeat N runs the queries N times and keeps the median time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semop.env import load_env  # noqa: E402
from semop.data import Q2_LEFT_GOLD  # noqa: E402
from semop.runlog import new_run_dir  # noqa: E402

SQL_FILE = ROOT / "baselines" / "b2_postgres.sql"
DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/postgres"


def split_sections(sql: str, theta: float) -> dict[str, str]:
    """Split b2_postgres.sql on '-- @section <name>' and drop psql-only lines (\\set, :copy_cmd ...)."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in sql.splitlines():
        m = re.match(r"--\s*@section\s+(\w+)", line)
        if m:
            current = m.group(1)
            sections[current] = []
            continue
        if current is None or line.lstrip().startswith(("\\", ":")):
            continue
        sections[current].append(line)
    out = {k: "\n".join(v).replace(":'theta'", f"'{float(theta)}'") for k, v in sections.items()}
    missing = {"setup", "prepare", "q1", "q2"} - set(out)
    if missing:
        raise ValueError(f"{SQL_FILE.name} is missing sections: {sorted(missing)}")
    return out


def connect(dsn: str):
    try:
        import psycopg
    except ImportError:
        raise SystemExit('psycopg is not installed: pip install "psycopg[binary]"') from None
    try:
        return psycopg.connect(dsn, autocommit=True)
    except psycopg.OperationalError as e:
        raise SystemExit(f"Cannot connect to PostgreSQL ({redact(dsn)}): {e}\n"
                         "Is the server running? Set --dsn or B2_PG_DSN in .env.") from None


def redact(dsn: str) -> str:
    return re.sub(r"(//[^:/@]+:)[^@]*@", r"\1***@", dsn)


def check(conn) -> None:
    version = conn.execute("SHOW server_version_num").fetchone()[0]
    if int(version) < 150000:
        raise SystemExit(f"PostgreSQL 15+ is required (regexp_instr); server is {version}.")
    avail = conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'pg_trgm'").fetchone()
    if not avail:
        raise SystemExit("The pg_trgm extension is not available on this server (install postgresql-contrib).")
    print(f"PostgreSQL {conn.execute('SHOW server_version').fetchone()[0]}, pg_trgm available.")


def timed(conn, sql: str) -> float:
    t0 = time.perf_counter()
    conn.execute(sql)  # several statements, no parameters: allowed by psycopg
    return time.perf_counter() - t0


def load_csv(conn, csv_path: Path) -> float:
    t0 = time.perf_counter()
    with conn.cursor() as cur, open(csv_path, "rb") as f:
        with cur.copy("COPY b2.recalls_raw FROM STDIN WITH (FORMAT csv, HEADER true)") as cp:
            while chunk := f.read(1 << 20):
                cp.write(chunk)
    return time.perf_counter() - t0


def query(conn, sql: str) -> pd.DataFrame:
    cur = conn.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def write_run(out: Path, stamp: str, plan: str, outputs: dict[str, pd.DataFrame], final: pd.DataFrame,
              runtime: float, extra: dict) -> Path:
    run_id, d = new_run_dir(out, plan, stamp)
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
            "model": {"client": "postgres"}, **extra}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dsn", default=None, help=f"default: B2_PG_DSN from .env, else {DEFAULT_DSN}")
    ap.add_argument("--csv", default=str(ROOT / "data" / "recalls_recall_listing.csv"))
    ap.add_argument("--theta", type=float, default=0.3, help="pg_trgm similarity threshold for the Q2 join")
    ap.add_argument("--repeat", type=int, default=1, help="run prepare/q1/q2 N times, report the median")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--q2-left", default="gold",
                    help="keep only these 2026 recalls in the Q2 output, like the LLM runs: 'gold' (default) = "
                         "gold/q2_gold.csv, a CSV path with a 'Recall Number' column, or 'all'. The SQL still runs "
                         "on every 2026 recall (it takes seconds), so runtime_s is for the full query")
    ap.add_argument("--check", action="store_true", help="only check the connection, version and pg_trgm")
    args = ap.parse_args(argv)

    load_env()
    dsn = args.dsn or os.environ.get("B2_PG_DSN") or DEFAULT_DSN
    sections = split_sections(SQL_FILE.read_text(encoding="utf-8"), args.theta)

    with connect(dsn) as conn:
        check(conn)
        if args.check:
            return
        times: dict[str, list[float]] = {"setup": [], "load": [], "prepare": [], "q1": [], "q2": []}
        for i in range(max(1, args.repeat)):
            times["setup"].append(timed(conn, sections["setup"]))  # drops and recreates schema b2
            times["load"].append(load_csv(conn, Path(args.csv)))
            for name in ("prepare", "q1", "q2"):
                times[name].append(timed(conn, sections[name]))
            print(f"run {i + 1}: " + ", ".join(f"{k}={v[-1]:.3f}s" for k, v in times.items()))
        sec = {k: round(statistics.median(v), 3) for k, v in times.items()}

        rows = query(conn, 'SELECT recall_number AS "Recall Number", is_child AS decision, hazard_type, '
                           "harm_reported FROM b2.q1_rows")
        q1_final = query(conn, "SELECT * FROM b2.q1_final")
        per_left = query(conn, "SELECT * FROM b2.q2_per_left")
        q2_final = query(conn, "SELECT * FROM b2.q2_final")
        server = conn.execute("SHOW server_version").fetchone()[0]

    rows["decision"] = rows["decision"].astype(bool)
    child = rows[["Recall Number", "decision"]]
    extract = rows[rows["decision"]][["Recall Number", "hazard_type", "harm_reported"]]

    extra = {"theta": args.theta, "postgres": server, "dsn": redact(dsn), "repeat": args.repeat,
             "section_runtime_s": sec,
             "note": "runtime_s = prepare + this query (median over --repeat); CSV load excluded"}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out)
    d1 = write_run(out, stamp, "B2-Q1", {"child_filter": child, "q1_extract": extract, "q1_final": q1_final},
              q1_final, round(sec["prepare"] + sec["q1"], 3), extra)
    extra2 = dict(extra)
    if args.q2_left != "all":
        path = Q2_LEFT_GOLD if args.q2_left == "gold" else Path(args.q2_left)
        ids = set(pd.read_csv(path, dtype=str)["Recall Number"].str.strip())
        n_all = len(per_left)
        per_left = per_left[per_left["Recall Number:left"].isin(ids)].reset_index(drop=True)
        q2_final = (per_left.assign(repeated=per_left["n_matches"] > 0)
                    .groupby(["repeated", "hazard_type:left"]).size().rename("n").reset_index()
                    .sort_values(["repeated", "n"], ascending=[True, False]).reset_index(drop=True))
        extra2["q2_left_filter"] = {"ids": str(path.name if path == Q2_LEFT_GOLD else path), "n_left": len(per_left),
                                    "n_left_all": n_all}
    d2 = write_run(out, stamp, "B2-Q2", {"q2_per_left": per_left, "q2_final": q2_final},
              q2_final, round(sec["prepare"] + sec["q2"], 3), extra2)
    print(q1_final.to_string(index=False))
    print(f"Q2 repeated rate: {(per_left['n_matches'] > 0).mean():.1%}")
    print(f"-> {d1}, {d2}  sections: {sec}")


if __name__ == "__main__":
    main()
