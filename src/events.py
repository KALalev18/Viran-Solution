"""Collapse cross-source duplicate notices into one *event*.

The same call/award is often published on TED and on 1-3 national portals. Counting those
separately would inflate hit rates and miner support, so every rule works on events.

Two explicit merge rules (union-find):
  A. same tender_id + same notice_type + published within 14 days of each other
  B. different tender_id, same buyer_key + same notice_type + within 14 days
     + cleaned-title similarity >= 90 (rapidfuzz token_set_ratio) and title >= 12 chars

Run: python -m src.events   (needs data/radar.duckdb from src.load)
Tables: events, event_notices, event_cpv
"""
import os
import sys
import hashlib
from collections import defaultdict

import duckdb
import pandas as pd
from rapidfuzz import fuzz

from .textnorm import clean_title, sim_text
from .load import DB

WINDOW_DAYS = 14
TITLE_DUP_SIM = 90
SOURCE_PRIORITY = {"ted": 0}  # TED url preferred as the canonical link (stable, multilingual)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def build(con: duckdb.DuckDBPyConnection):
    df = con.execute("""
        SELECT notice_ref, tender_id::VARCHAR tender_id, notice_type, pub_date, buyer_key, buyer_name, country,
               source, title, description, url, value, currency, nuts_codes
        FROM notices WHERE buyer_key IS NOT NULL ORDER BY buyer_key, notice_type, pub_date
    """).df()
    df["pub_date"] = pd.to_datetime(df["pub_date"])
    df["sim"] = [sim_text(t, s) for t, s in zip(df.title, df.source)]
    uf = UF(len(df))
    n_a = n_b = 0

    # rule A
    for _, g in df.groupby(["tender_id", "notice_type"], sort=False):
        idx = g.sort_values("pub_date").index.tolist()
        for i, j in zip(idx, idx[1:]):
            if (df.at[j, "pub_date"] - df.at[i, "pub_date"]).days <= WINDOW_DAYS:
                if uf.find(i) != uf.find(j):
                    n_a += 1
                uf.union(i, j)
    # rule B
    for _, g in df.groupby(["buyer_key", "notice_type"], sort=False):
        if len(g) < 2:
            continue
        rows = g.sort_values("pub_date")
        idx = rows.index.tolist()
        for a_pos, i in enumerate(idx):
            for j in idx[a_pos + 1:]:
                if (df.at[j, "pub_date"] - df.at[i, "pub_date"]).days > WINDOW_DAYS:
                    break
                if df.at[i, "tender_id"] == df.at[j, "tender_id"]:
                    continue
                si, sj = df.at[i, "sim"], df.at[j, "sim"]
                if min(len(si), len(sj)) >= 12 and fuzz.token_set_ratio(si, sj) >= TITLE_DUP_SIM:
                    if uf.find(i) != uf.find(j):
                        n_b += 1
                    uf.union(i, j)

    df["root"] = [uf.find(i) for i in range(len(df))]
    groups = defaultdict(list)
    for i, r in enumerate(df.root):
        groups[r].append(i)

    ev_rows, map_rows = [], []
    for r, members in groups.items():
        g = df.iloc[members].copy()
        g["prio"] = g.source.map(lambda s: SOURCE_PRIORITY.get(s, 1))
        g = g.sort_values(["prio", "pub_date"])
        refs = sorted(g.notice_ref)
        eid = "E" + hashlib.sha1("|".join(refs).encode()).hexdigest()[:10]
        first = g.iloc[0]
        # readable title: prefer the national (original language, no TED prefix) title if present
        nat = g[g.source != "ted"]
        title_src = nat.iloc[0] if len(nat) else first
        desc = max((d for d in g.description if isinstance(d, str)), key=len, default=None)
        vals = [v for v in g.value if pd.notna(v)]
        nuts = sorted({x for lst in g.nuts_codes if lst is not None for x in lst})
        ev_rows.append(dict(
            event_id=eid, notice_type=first.notice_type, buyer_key=first.buyer_key,
            buyer_name=next((b for b in g.buyer_name if isinstance(b, str)), None), country=first.country,
            pub_date=g.pub_date.min().date(), last_date=g.pub_date.max().date(),
            title=clean_title(title_src.title, title_src.source), sim_title=title_src.sim or first.sim,
            description=desc, url=first.url, urls=list(g.url.dropna()), sources=sorted(set(g.source)),
            tender_ids=sorted(set(g.tender_id)), n_notices=len(g),
            value=float(pd.Series(vals).median()) if vals else None,
            currency=next((x for x in g.currency if isinstance(x, str)), None), nuts_codes=nuts,
        ))
        map_rows += [(eid, nr) for nr in refs]

    ev = pd.DataFrame(ev_rows)
    mp = pd.DataFrame(map_rows, columns=["event_id", "notice_ref"])
    con.execute("DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS event_notices; DROP TABLE IF EXISTS event_cpv")
    con.register("ev_df", ev)
    con.register("mp_df", mp)
    con.execute("CREATE TABLE events AS SELECT * FROM ev_df")
    con.execute("CREATE TABLE event_notices AS SELECT * FROM mp_df")
    con.execute("""CREATE TABLE event_cpv AS SELECT DISTINCT m.event_id, c.cpv8, c.cpv2, c.cpv3, c.cpv5
                   FROM event_notices m JOIN notice_cpv c USING (notice_ref)""")
    return dict(notices=len(df), events=len(ev), merged_rule_A=n_a, merged_rule_B=n_b)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = duckdb.connect(DB)
    print(build(c))
    print(c.execute("SELECT notice_type, count(*) events, sum(n_notices) notices FROM events GROUP BY 1 ORDER BY 2 DESC").df())
    c.close()
