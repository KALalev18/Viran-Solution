"""Phase 1: parquet -> DuckDB tables with normalised dates, CPV, buyer keys.

Run:  python -m src.load
Builds data/radar.duckdb with tables:
  notices      one row per real notice (link-only stubs removed), + buyer_key, cpv lists
  link_stubs   platform mirror rows (no content, only a URL) - kept for reference
  notice_cpv   exploded CPV codes (cpv8, cpv2, cpv3, cpv5)
  lots         unnested lots with derived end date
  awards       unnested awards
  ted          parsed ted_fields (price weight, renewals, framework, duration end)
  buyer_merge  log of how buyer keys were formed
"""
import os
import re
import sys
import json
import unicodedata

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "data")
DB = os.path.join(ROOT, "data", "radar.duckdb")
NOTICES = os.path.join(RAW, "notices.parquet").replace("\\", "/")
DOCUMENTS = os.path.join(RAW, "documents.parquet").replace("\\", "/")

# Legal-form / generic suffixes stripped from buyer names before comparison.
LEGAL_SUFFIXES = [
    "oy", "oyj", "ab", "abp", "as", "asa", "aps", "a/s", "gmbh", "ag", "kg", "ggmbh", "ev", "e.v.",
    "sa", "s.a.", "sl", "s.l.", "srl", "s.r.l.", "spa", "s.p.a.", "bv", "nv", "ltd", "limited",
    "plc", "sas", "sarl", "kft", "zrt", "sp. z o.o.", "sp z oo", "doo", "d.o.o.", "ky", "kunta",
    "kommun", "kaupunki", "stad", "kuntayhtymä", "kommune", "kommunen", "gemeente", "ry", "rf",
]
# Buyer ids that are placeholders, not real identifiers (checked against data: ORG-0001 maps to 209 names).
BAD_ID_RE = re.compile(r"^(ORG-\d+|COM|N/?A|-|0+|\d{1,3})$", re.I)
MAX_NAMES_PER_ID = 8  # an id shared by more distinct normalised names than this is treated as a placeholder


def norm_name(name: str | None) -> str | None:
    if not name:
        return None
    s = unicodedata.normalize("NFKC", name).lower()
    s = re.sub(r"[\"'`´’“”()\[\],.;:]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = s.split(" ")
    while toks and toks[-1] in LEGAL_SUFFIXES:
        toks.pop()
    while toks and toks[0] in LEGAL_SUFFIXES:
        toks.pop(0)
    s = " ".join(toks)
    return s or None


def parse_ted(t: str | None):
    """Return (price_weight, quality_weight, renewal_max, framework, dps, duration_end, eu_funds)."""
    if not t:
        return (None,) * 7
    try:
        d = json.loads(t)
    except Exception:
        return (None,) * 7
    price = quality = None
    crit = d.get("award_criteria") or []
    if isinstance(crit, list) and crit:
        p = q = 0.0
        seen = False
        for c in crit:
            if not isinstance(c, dict):
                continue
            try:
                w = float(str(c.get("weight", "")).replace(",", ".").replace("%", ""))
            except ValueError:
                continue
            seen = True
            if c.get("type") == "price":
                p += w
            else:
                q += w
        if seen and p + q > 0:
            price = round(100 * p / (p + q), 1)
            quality = round(100 - price, 1)
    ren = None
    rm = d.get("renewal_max")
    if isinstance(rm, list) and rm:
        try:
            ren = max(int(float(x)) for x in rm if str(x).strip() not in ("", "None"))
        except ValueError:
            ren = None
    fw = d.get("framework")
    framework = None if not fw else any(str(x) not in ("none", "") for x in fw)
    dp = d.get("dps")
    dps = None if not dp else any(str(x) not in ("none", "") for x in dp)
    dend = None
    de = d.get("duration_end")
    if isinstance(de, list) and de:
        dates = sorted(str(x)[:10] for x in de if re.match(r"^\d{4}-\d{2}-\d{2}", str(x)))
        dend = dates[-1] if dates else None
    ef = d.get("eu_funds")
    eu = None if not ef else any(str(x) not in ("no-eu-funds", "") for x in ef)
    return (price, quality, ren, framework, dps, dend, eu)


TED_HIST = os.path.join(ROOT, "data", "ted_hist.parquet")
TED_TYPE_MAP = {  # TED eForms notice-type -> our notice_type (same convention as the starter set)
    "cn-standard": "competition", "cn-social": "competition", "cn-desg": "competition", "subco": "competition",
    "pin-cfc-standard": "competition", "pin-cfc-social": "competition",
    "can-standard": "award", "can-social": "award", "can-desg": "award", "can-tran": "award",
    "can-modif": "modification",
    "pin-only": "prior_info", "pin-rtl": "prior_info", "pin-buyer": "prior_info", "pin-tran": "prior_info",
    "veat": "prior_info",  # the starter set files direct-award announcements under prior_info too
}


def add_ted_history(c: duckdb.DuckDBPyConnection):
    """Append the optional TED history pull (src/ted_client.py) as extra rows of raw_notices."""
    if not os.path.exists(TED_HIST):
        return 0
    import pandas as pd
    h = pd.read_parquet(TED_HIST)
    idmap = dict(c.execute("SELECT DISTINCT buyer_id, country FROM raw_notices WHERE source='ted' AND buyer_id IS NOT NULL").fetchall())
    existing = {r[0].split(":")[-1] for r in c.execute("SELECT notice_ref FROM raw_notices WHERE source='ted'").fetchall()}
    pick = []
    for ids in h.buyer_ids:
        hit = next(((i, idmap[i]) for i in (list(ids) if ids is not None else []) if i in idmap), (None, None))
        pick.append(hit)
    h["buyer_id"] = [p[0] for p in pick]
    h["country"] = [p[1] for p in pick]
    h["notice_type"] = h.ted_type.map(TED_TYPE_MAP)
    h = h[h.buyer_id.notna() & h.notice_type.notna() & ~h.publication_number.isin(existing)].copy()
    h["renewal_max"] = h.renewal_max.astype("Int64")
    h["duration_days"] = h.duration_days.astype("Int64")
    h["tenders_received"] = h.tenders_received.astype("Int64")
    c.register("hist_df", h)
    c.execute("""
    INSERT INTO raw_notices BY NAME
    SELECT coalesce(try_cast(h.procedure_id AS UUID), CAST(md5(h.publication_number) AS UUID)) AS tender_id,
           'ted:' || h.country || ':' || h.publication_number AS notice_ref, h.notice_type,
           CAST(h.published AS TIMESTAMPTZ) AS published_at, 'ted' AS source, h.country, h.title,
           NULL::VARCHAR AS description, h.buyer_name, h.buyer_id, h.cpv AS cpv_codes, h.nuts AS nuts_codes, h.url,
           [struct_pack(lot_ref := 'LOT-0000', title := h.title, description := NULL::VARCHAR, cpv_codes := h.cpv,
                        "value" := NULL::DOUBLE, currency := NULL::VARCHAR,
                        contract_start := try_cast(h.contract_start AS DATE), contract_end := try_cast(h.contract_end AS DATE),
                        contract_duration_days := CAST(h.duration_days AS BIGINT))] AS lots,
           CASE WHEN h.notice_type = 'award' THEN
             [struct_pack(lot_ref := 'LOT-0000', company := array_to_string(h.winners, '; '), company_id := NULL::VARCHAR,
                          company_country := NULL::VARCHAR, "value" := NULL::DOUBLE, currency := NULL::VARCHAR,
                          awarded_at := try_cast(h.conclusion_date AS DATE), tenders_received := CAST(h.tenders_received AS BIGINT))]
           END AS awards,
           json_object('renewal_max', CASE WHEN h.renewal_max IS NOT NULL THEN [CAST(h.renewal_max AS VARCHAR)] END,
                       'ted_hist', true) AS ted_fields,
           json_object('ted_type', h.ted_type, 'publication_number', h.publication_number, 'ted_hist', true) AS raw
    FROM hist_df h
    """)
    c.unregister("hist_df")
    return len(h)


def build(db_path: str = DB) -> duckdb.DuckDBPyConnection:
    if os.path.exists(db_path):
        os.remove(db_path)
    c = duckdb.connect(db_path)
    c.execute("SET TimeZone='Europe/Helsinki'")
    c.create_function("norm_name", norm_name, ["VARCHAR"], "VARCHAR", null_handling="special")

    c.execute(f"CREATE TABLE raw_notices AS SELECT * FROM read_parquet('{NOTICES}')")
    add_ted_history(c)
    c.execute("CREATE TABLE link_stubs AS SELECT tender_id, notice_ref, source, url FROM raw_notices WHERE notice_type IS NULL")

    # --- buyer key -----------------------------------------------------------
    c.execute("""
    CREATE TEMP TABLE b0 AS
    SELECT notice_ref, tender_id, country, buyer_id, buyer_name, norm_name(buyer_name) AS nname
    FROM raw_notices WHERE notice_type IS NOT NULL
    """)
    ids = c.execute("""
        SELECT buyer_id, country, count(DISTINCT nname) n FROM b0 WHERE buyer_id IS NOT NULL GROUP BY 1,2
    """).fetchall()
    bad = {(i, ctry) for i, ctry, n in ids if BAD_ID_RE.match(i.strip()) or n > MAX_NAMES_PER_ID}
    c.execute("CREATE TEMP TABLE bad_ids(buyer_id VARCHAR, country VARCHAR)")
    if bad:
        c.executemany("INSERT INTO bad_ids VALUES (?, ?)", list(bad))
    # name -> valid id (most frequent), so name-only notices of the same buyer join the id key
    c.execute("""
    CREATE TEMP TABLE name2id AS
    SELECT country, nname, arg_max(buyer_id, n) AS buyer_id FROM (
      SELECT b.country, b.nname, b.buyer_id, count(*) n FROM b0 b
      WHERE b.buyer_id IS NOT NULL AND b.nname IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM bad_ids x WHERE x.buyer_id=b.buyer_id AND x.country IS NOT DISTINCT FROM b.country)
      GROUP BY 1,2,3) GROUP BY 1,2
    """)
    c.execute("""
    CREATE TEMP TABLE b1 AS
    SELECT b.*,
      CASE
        WHEN b.buyer_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM bad_ids x WHERE x.buyer_id=b.buyer_id AND x.country IS NOT DISTINCT FROM b.country)
          THEN coalesce(b.country,'??') || '|id:' || upper(replace(b.buyer_id,' ',''))
        WHEN m.buyer_id IS NOT NULL THEN coalesce(b.country,'??') || '|id:' || upper(replace(m.buyer_id,' ',''))
        WHEN b.nname IS NOT NULL THEN coalesce(b.country,'??') || '|nm:' || b.nname
      END AS bk
    FROM b0 b LEFT JOIN name2id m ON m.country IS NOT DISTINCT FROM b.country AND m.nname=b.nname
    """)
    # notices with no buyer at all inherit the buyer of their procedure
    c.execute("""
    CREATE TEMP TABLE b2 AS
    SELECT b.notice_ref, coalesce(b.bk, t.bk) AS buyer_key,
           CASE WHEN b.bk IS NULL AND t.bk IS NOT NULL THEN 'inherited_from_tender' END AS buyer_key_note
    FROM b1 b LEFT JOIN (SELECT tender_id, mode(bk) bk FROM b1 WHERE bk IS NOT NULL GROUP BY 1) t USING (tender_id)
    """)
    c.execute("""
    CREATE TABLE buyer_merge AS
    SELECT b1.bk AS buyer_key, count(DISTINCT b1.nname) n_names, count(DISTINCT b1.buyer_id) n_ids,
           list(DISTINCT b1.buyer_name)[:5] AS example_names, count(*) n_notices
    FROM b1 WHERE bk IS NOT NULL GROUP BY 1
    """)

    # --- notices -------------------------------------------------------------
    c.execute("""
    CREATE TABLE notices AS
    SELECT r.tender_id, r.notice_ref, r.notice_type, r.published_at,
           CAST(r.published_at AS DATE) AS pub_date,
           r.source, r.country, r.title, r.description, r.buyer_name, r.buyer_id, b2.buyer_key, b2.buyer_key_note,
           r.procedure_type, r.contracting_system,
           list_distinct(list_filter(r.cpv_codes, lambda x: regexp_matches(x, '^[0-9]{8}'))) AS cpv_codes,
           r.nuts_codes, r.value, r.currency, r.deadline, r.url, r.documents_url, r.lots, r.awards,
           r.ted_fields, r.raw, (r.raw LIKE '{"ted_type"%') AS from_ted_hist
    FROM raw_notices r JOIN b2 USING (notice_ref)
    WHERE r.notice_type IS NOT NULL
    """)
    # notice-level CPV plus lot-level CPV, exploded
    c.execute("""
    CREATE TABLE notice_cpv AS
    WITH codes AS (
      SELECT notice_ref, unnest(cpv_codes) cpv FROM notices
      UNION
      SELECT notice_ref, unnest(l.cpv_codes) FROM (SELECT notice_ref, unnest(lots) l FROM notices)
    )
    SELECT DISTINCT notice_ref, left(cpv, 8) cpv8, left(cpv,2) cpv2, left(cpv,3) cpv3, left(cpv,5) cpv5
    FROM codes WHERE regexp_matches(cpv, '^[0-9]{8}')
    """)
    # --- ted_fields ------------------------------------------------------------
    rows = c.execute("SELECT notice_ref, ted_fields FROM notices WHERE ted_fields IS NOT NULL").fetchall()
    c.execute("""CREATE TABLE ted(notice_ref VARCHAR, price_weight DOUBLE, quality_weight DOUBLE,
                 renewal_max INTEGER, framework BOOLEAN, dps BOOLEAN, duration_end DATE, eu_funds BOOLEAN)""")
    c.executemany("INSERT INTO ted VALUES (?,?,?,?,?,?,?,?)", [(r, *parse_ted(t)) for r, t in rows])

    # --- lots & awards -----------------------------------------------------------
    c.execute("""
    CREATE TABLE lots AS
    SELECT n.notice_ref, n.tender_id, n.notice_type, n.pub_date, n.buyer_key, n.country,
           l.lot_ref, l.title, l.description, l.cpv_codes, l.value, l.currency,
           l.contract_start, l.contract_end, l.contract_duration_days
    FROM (SELECT *, unnest(lots) l FROM notices) n
    """)
    c.execute("""
    CREATE TABLE awards AS
    SELECT n.notice_ref, n.tender_id, n.pub_date, n.buyer_key, n.country,
           a.lot_ref, a.company, a.company_id, a.company_country, a.value, a.currency, a.awarded_at, a.tenders_received
    FROM (SELECT *, unnest(awards) a FROM notices) n
    """)
    return c


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    con = build()
    for t in ["notices", "link_stubs", "notice_cpv", "lots", "awards", "ted", "buyer_merge"]:
        print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
    con.close()
