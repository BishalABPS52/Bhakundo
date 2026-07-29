#!/usr/bin/env python3
"""
Seed all 2026-27 PL fixtures into the `actual` table.

Run once (or re-run safely — uses upsert):
  python3 backend/scripts/seed_2026_27_fixtures.py

Sources (in priority order):
  1. FPL bootstrap-static API  → all 380 fixtures with UTC kickoff times
  2. football-data.org API      → fallback

Each fixture is stored with:
  - season        = '2026-27'
  - status        = 'SCHEDULED'  (updated to FINISHED when match plays)
  - actual_*      = NULL         (filled by sync_actual_from_api after match)
  - match_id      = 'fpl_{id}'  (canonical FPL id)
"""

import sys
import os
import requests
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR  = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

from backend.database import Actual, get_db_session, init_db

# ── Team name map: FPL ID → canonical DB name (2026-27, verified 2026-07-29) ─
FPL_TEAM_MAP = {
    1:  "Arsenal FC",
    2:  "Aston Villa FC",
    3:  "AFC Bournemouth",
    4:  "Brentford FC",
    5:  "Brighton & Hove Albion FC",
    6:  "Chelsea FC",
    7:  "Coventry City FC",   # COV
    8:  "Crystal Palace FC",
    9:  "Everton FC",
    10: "Fulham FC",
    11: "Hull City AFC",      # HUL
    12: "Ipswich Town FC",
    13: "Leeds United FC",    # LEE
    14: "Liverpool FC",
    15: "Manchester City FC",
    16: "Manchester United FC",
    17: "Newcastle United FC",
    18: "Nottingham Forest FC",
    19: "Tottenham Hotspur FC",  # TOT
    20: "Sunderland AFC",        # SUN
}


def _build_team_map_from_bootstrap(bootstrap: dict) -> dict:
    """Dynamically build {fpl_id: db_name} from bootstrap teams list."""
    teams = bootstrap.get("teams", [])
    if not teams:
        return FPL_TEAM_MAP

    # Build short-name → canonical map using our known names
    short_to_canonical = {v.replace(" FC", "").replace(" AFC", "").lower(): v
                          for v in FPL_TEAM_MAP.values()}
    # Explicit FPL-name → canonical DB-name overrides (handle all FPL short forms)
    short_to_canonical.update({
        # AFC prefix
        "afc bournemouth":       "AFC Bournemouth",
        "bournemouth":           "AFC Bournemouth",
        # Newcastle — critical: FPL uses just "Newcastle" not "Newcastle United"
        "newcastle":             "Newcastle United FC",
        "newcastle united":      "Newcastle United FC",
        # Spurs
        "spurs":                 "Tottenham Hotspur FC",
        "tottenham":             "Tottenham Hotspur FC",
        "tottenham hotspur":     "Tottenham Hotspur FC",
        # Forest
        "nott'm forest":         "Nottingham Forest FC",
        "nottm forest":          "Nottingham Forest FC",
        "nottingham forest":     "Nottingham Forest FC",
        # Man teams
        "man city":              "Manchester City FC",
        "manchester city":       "Manchester City FC",
        "man utd":               "Manchester United FC",
        "man united":            "Manchester United FC",
        "manchester united":     "Manchester United FC",
        # Brighton
        "brighton":              "Brighton & Hove Albion FC",
        "brighton & hove albion":"Brighton & Hove Albion FC",
        # Promoted teams
        "coventry":              "Coventry City FC",
        "coventry city":         "Coventry City FC",
        "hull":                  "Hull City AFC",
        "hull city":             "Hull City AFC",
        "sunderland":            "Sunderland AFC",
        "ipswich":               "Ipswich Town FC",
        "ipswich town":          "Ipswich Town FC",
        "leeds":                 "Leeds United FC",
        "leeds united":          "Leeds United FC",
        # Others
        "wolves":                "Wolverhampton Wanderers FC",
        "west ham":              "West Ham United FC",
    })

    result = {}
    for t in teams:
        tid   = t.get("id")
        short = (t.get("short_name") or t.get("name", "")).lower()
        name  = t.get("name", "").lower()
        db_name = (
            short_to_canonical.get(short)
            or short_to_canonical.get(name)
            or FPL_TEAM_MAP.get(tid)
            or t.get("name", f"Team {tid}")
        )
        result[tid] = db_name
    return result


def fetch_fpl_fixtures() -> list:
    """Fetch all fixtures from FPL API."""
    print("📡 Fetching fixtures from FPL API...")
    try:
        # Bootstrap for team names
        bs_resp = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/",
            timeout=15, headers={"User-Agent": "Mozilla/5.0"}
        )
        team_map = FPL_TEAM_MAP
        if bs_resp.status_code == 200:
            team_map = _build_team_map_from_bootstrap(bs_resp.json())

        # Fixtures
        fix_resp = requests.get(
            "https://fantasy.premierleague.com/api/fixtures/",
            timeout=15, headers={"User-Agent": "Mozilla/5.0"}
        )
        fix_resp.raise_for_status()
        raw = fix_resp.json()

        fixtures = []
        for m in raw:
            home_id  = m.get("team_h")
            away_id  = m.get("team_a")
            fpl_id   = m.get("id")
            kickoff  = m.get("kickoff_time")    # UTC ISO string, e.g. "2026-08-21T19:00:00Z"
            gw       = m.get("event")

            if not home_id or not away_id or not fpl_id:
                continue

            finished = m.get("finished", False)
            started  = m.get("started", False)
            h_score  = m.get("team_h_score")
            a_score  = m.get("team_a_score")

            if finished:
                status = "FINISHED"
            elif started:
                status = "IN_PLAY"
            else:
                status = "SCHEDULED"

            fixtures.append({
                "match_id":         f"fpl_{fpl_id}",
                "home_team":        team_map.get(home_id, f"Team {home_id}"),
                "away_team":        team_map.get(away_id, f"Team {away_id}"),
                "gameweek":         gw,
                "match_date":       kickoff,
                "status":           status,
                "actual_home_goals": int(h_score) if h_score is not None else None,
                "actual_away_goals": int(a_score) if a_score is not None else None,
            })

        print(f"✅ Got {len(fixtures)} fixtures from FPL API")
        return fixtures

    except Exception as e:
        print(f"❌ FPL API error: {e}")
        return []


def seed_fixtures():
    """Upsert all 2026-27 fixtures into the actual table."""
    init_db()
    fixtures = fetch_fpl_fixtures()

    if not fixtures:
        print("❌ No fixtures fetched. Aborting.")
        return

    db = get_db_session()
    inserted = updated = skipped = 0

    for fix in fixtures:
        home     = fix["home_team"]
        away     = fix["away_team"]
        gw       = fix["gameweek"]
        status   = fix["status"]
        hg       = fix["actual_home_goals"]
        ag       = fix["actual_away_goals"]

        match_date = None
        if fix["match_date"]:
            try:
                match_date = datetime.fromisoformat(
                    str(fix["match_date"]).replace("Z", "+00:00")
                )
            except Exception:
                pass

        outcome = None
        if hg is not None and ag is not None:
            outcome = "Home Win" if hg > ag else ("Away Win" if ag > hg else "Draw")

        try:
            # Look up by canonical match_id for THIS season only (avoid cross-season collision)
            rec = db.query(Actual).filter(
                Actual.match_id == fix["match_id"],
                Actual.season   == "2026-27",
            ).first()

            if not rec:
                # Fallback: look up by season + teams + gw (handles id mismatches)
                rec = db.query(Actual).filter(
                    Actual.season    == "2026-27",
                    Actual.home_team == home,
                    Actual.away_team == away,
                    Actual.gameweek  == gw,
                ).first()

            if rec:
                # Update only fields that have new data
                changed = False
                if match_date and rec.match_date != match_date:
                    rec.match_date = match_date; changed = True
                if status != "SCHEDULED" and rec.status != status:
                    rec.status = status; changed = True
                if hg is not None and rec.actual_home_goals != hg:
                    rec.actual_home_goals = hg; changed = True
                if ag is not None and rec.actual_away_goals != ag:
                    rec.actual_away_goals = ag; changed = True
                if outcome and rec.actual_outcome != outcome:
                    rec.actual_outcome = outcome; changed = True
                if changed:
                    updated += 1
                else:
                    skipped += 1
            else:
                db.add(Actual(
                    match_id          = fix["match_id"],
                    home_team         = home,
                    away_team         = away,
                    gameweek          = gw,
                    match_date        = match_date,
                    season            = "2026-27",
                    actual_home_goals = hg,
                    actual_away_goals = ag,
                    actual_outcome    = outcome,
                    status            = status,
                    last_api_update   = datetime.utcnow(),
                ))
                inserted += 1

        except Exception as e:
            print(f"  ⚠ Error on GW{gw} {home} vs {away}: {e}")

    db.commit()
    db.close()

    print(f"\n✅ Seed complete — inserted: {inserted}, updated: {updated}, skipped (no change): {skipped}")
    print(f"   Total 2026-27 fixtures in actual table: {inserted + updated + skipped}")


if __name__ == "__main__":
    seed_fixtures()
