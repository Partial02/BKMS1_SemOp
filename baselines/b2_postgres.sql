-- B2: non-LLM baseline in PostgreSQL (15+; uses regexp_instr and pg_trgm).
-- Q1 and Q2 in their best (already pushed-down) order, with keyword/regex rules in place
-- of SemFilter and SemExtract and trigram similarity in place of SemJoin.
--
-- Normally run through baselines/run_b2.py (psycopg; no psql needed), which loads the CSV itself,
-- times each "-- @section" separately and writes run directories that scripts/evaluate.py reads.
-- Lines starting with a backslash or a colon are psql-only and are skipped by run_b2.py.
-- Plain psql also works:
-- psql -v csv="$(pwd)/data/recalls_recall_listing.csv" -v theta=0.3 -f baselines/b2_postgres.sql

-- @section setup
\set ON_ERROR_STOP on
\timing on
CREATE EXTENSION IF NOT EXISTS pg_trgm;
DROP SCHEMA IF EXISTS b2 CASCADE;
CREATE SCHEMA b2;
SET search_path = b2, public;

CREATE TABLE recalls_raw (
  recall_number text, psw_number text, date text, psw_date text, recall_heading text, product_name text,
  description text, hazard_description text, consumer_action text, original_psw text, remedy_type text,
  units text, incidents text, remedy text, sold_at_label text, sold_at text, importers text,
  manufacturers text, distributors text, manufactured_in text, custom_label text, custom_field text
);
-- \copy does not expand :'csv' directly, so build the command first
\set copy_cmd '\\copy recalls_raw FROM ' :'csv' ' WITH (FORMAT csv, HEADER true)'
:copy_cmd

-- @section prepare
CREATE TABLE recalls AS
SELECT DISTINCT ON (recall_number)
       recall_number,
       to_date(date, 'FMMonth DD, YYYY') AS recall_date,
       coalesce(recall_heading, '') AS heading,
       coalesce(product_name, '') AS product_name,
       regexp_replace(coalesce(description, ''), '<[^>]+>', ' ', 'g') AS description,
       regexp_replace(coalesce(hazard_description, ''), '<[^>]+>', ' ', 'g') AS hazard,
       coalesce(incidents, '') AS incidents
FROM recalls_raw
WHERE recall_number IS NOT NULL;
CREATE INDEX ON recalls (recall_date);

-- Hazard dictionary: same labels as the LLM pipeline (pipelines/recalls.py).
CREATE TABLE hazard_dict (label text, pattern text);
INSERT INTO hazard_dict VALUES
  ('magnet ingestion',         'magnet'),
  ('battery ingestion',        'button cell|coin batter|battery ingestion'),
  ('water bead ingestion',     'water bead'),
  ('drowning',                 'drown'),
  ('suffocation',              'suffocat|asphyx'),
  ('burn/fire',                'burn|fire|flammab'),
  ('crash',                    'crash'),
  ('head injury',              'head injur'),
  ('entrapment/strangulation', 'entrap|strangul'),
  ('fall/tip-over',            'fall|tip-over|tip over'),
  ('choking (small parts)',    'chok|small part|small ball'),
  ('hazardous substance',      'lead|phthalate|asbestos|poison');

-- Primary hazard = the dictionary entry matched earliest in the heading.
CREATE TABLE recall_hazard AS
SELECT r.*, coalesce(h.label, 'other') AS hazard_type
FROM recalls r
LEFT JOIN LATERAL (
  SELECT d.label FROM hazard_dict d
  WHERE regexp_instr(lower(r.heading), d.pattern) > 0
  ORDER BY regexp_instr(lower(r.heading), d.pattern)
  LIMIT 1
) h ON true;

-- @section q1
-- filter(2026) -> keyword "children's product" -> hazard dictionary + harm regex -> groupby
CREATE TABLE q1_rows AS
WITH base AS (
  SELECT * FROM recall_hazard WHERE recall_date >= '2026-01-01' AND recall_date < '2027-01-01'
)
SELECT recall_number,
       ((product_name || ' ' || heading || ' ' || description || ' ' || hazard)
          ~* '\m(child|children|kids?|toddlers?|infants?|bab(y|ies)|youth|toys?|teeth(er|ing)|crib|bassinet|pajamas?|sleepwear)\M'
        AND (product_name || ' ' || heading) !~* '\madults?\M') AS is_child,
       hazard_type,
       CASE WHEN incidents ~* '\m(injur|death|died|hospitali|bruis|fractur|concussion|scrape|laceration|irritation)'
             AND incidents !~* 'no injur' THEN 'yes' ELSE 'no' END AS harm_reported
FROM base;

CREATE TABLE q1_final AS
SELECT hazard_type, count(*) AS n, avg((harm_reported = 'yes')::int)::float AS harm_rate
FROM q1_rows WHERE is_child
GROUP BY hazard_type ORDER BY n DESC;

-- @section q2
-- filter(2026) / filter(2016-2025) -> hazard dictionary -> left join on
-- (same hazard type AND product-name trigram similarity >= theta) -> per-recall flag -> groupby
SELECT set_config('pg_trgm.similarity_threshold', :'theta', false);
CREATE INDEX ON recall_hazard USING gin (product_name gin_trgm_ops);

CREATE TABLE q2_per_left AS
WITH l AS (SELECT * FROM recall_hazard WHERE recall_date >= '2026-01-01' AND recall_date < '2027-01-01'),
     r AS (SELECT * FROM recall_hazard WHERE recall_date >= '2016-01-01' AND recall_date < '2026-01-01')
SELECT l.recall_number AS "Recall Number:left", l.hazard_type AS "hazard_type:left",
       count(r.recall_number) AS n_matches
FROM l LEFT JOIN r
  ON r.hazard_type = l.hazard_type AND l.hazard_type <> 'other' AND r.product_name % l.product_name
GROUP BY l.recall_number, l.hazard_type;

CREATE TABLE q2_final AS
SELECT n_matches > 0 AS repeated, "hazard_type:left", count(*) AS n
FROM q2_per_left GROUP BY 1, 2 ORDER BY 1, 3 DESC;

-- @section report
SELECT * FROM q1_final;
SELECT repeated, count(*) AS n, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
FROM q2_per_left, LATERAL (SELECT n_matches > 0 AS repeated) x GROUP BY repeated;
