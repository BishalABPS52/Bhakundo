#!/usr/bin/env python3
"""
Fetch 2026-27 PL player data from FPL bootstrap-static API.

Outputs three files in required/data/raw/pl/player_data/:
  fpl_players_current.csv          — all 563 squad players with stats
  player_availability_current.csv  — players with injury/doubt flags
  team_availability_impact.csv     — per-team top-11 availability score

Run:
  python3 backend/scripts/fetch_player_data_2026_27.py
"""

import sys
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR   = PROJECT_ROOT / "required" / "data" / "raw" / "pl" / "player_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FPL_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"

# 2026-27 canonical team names (DB format)
FPL_TEAM_NAME_MAP = {
    "Arsenal":        "Arsenal FC",
    "Aston Villa":    "Aston Villa FC",
    "Bournemouth":    "AFC Bournemouth",
    "Brentford":      "Brentford FC",
    "Brighton":       "Brighton & Hove Albion FC",
    "Chelsea":        "Chelsea FC",
    "Coventry City":  "Coventry City FC",
    "Crystal Palace": "Crystal Palace FC",
    "Everton":        "Everton FC",
    "Fulham":         "Fulham FC",
    "Hull City":      "Hull City AFC",
    "Ipswich Town":   "Ipswich Town FC",
    "Leeds":          "Leeds United FC",
    "Liverpool":      "Liverpool FC",
    "Man City":       "Manchester City FC",
    "Man Utd":        "Manchester United FC",
    "Newcastle":      "Newcastle United FC",
    "Nott'm Forest":  "Nottingham Forest FC",
    "Spurs":          "Tottenham Hotspur FC",
    "Sunderland":     "Sunderland AFC",
}

POSITION_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# Players are classified "available" if status is 'a' (available)
# 'd' = doubt, 'i' = injured, 's' = suspended, 'u' = unavailable
UNAVAILABLE_STATUSES = {'i', 's', 'u'}
DOUBT_STATUSES = {'d'}


def fetch_bootstrap() -> dict:
    print(f"📡 Fetching FPL bootstrap-static ({FPL_URL})...")
    resp = requests.get(FPL_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    data = resp.json()
    print(f"✅ Fetched — players: {len(data.get('elements', []))}, teams: {len(data.get('teams', []))}")
    return data


def build_players_df(data: dict, team_map: dict) -> pd.DataFrame:
    """Build the full player dataframe from FPL elements."""
    players = []
    for p in data.get("elements", []):
        tid  = p.get("team")
        fpl_full  = team_map.get(tid, {}).get("full_name", "")   # "Arsenal", "Man City" etc.
        fpl_short = team_map.get(tid, {}).get("short_name", "")  # "ARS", "MCI" etc.
        team_name = FPL_TEAM_NAME_MAP.get(fpl_full, fpl_full)

        players.append({
            # Identity
            "fpl_id":            p.get("id"),
            "player_name":       p.get("web_name"),
            "first_name":        p.get("first_name"),
            "second_name":       p.get("second_name"),
            "full_name":         f"{p.get('first_name','')} {p.get('second_name','')}".strip(),
            "position":          POSITION_MAP.get(p.get("element_type"), "UNK"),
            "team_fpl_id":       tid,
            "team_short":        fpl_short,
            "team_name":         team_name,
            "squad_number":      p.get("squad_number"),

            # Pricing / ownership
            "price":             (p.get("now_cost") or 0) / 10,
            "selected_by_pct":   p.get("selected_by_percent"),

            # Season stats (will be 0 pre-season, filled after GW1)
            "total_points":      p.get("total_points", 0),
            "minutes":           p.get("minutes", 0),
            "starts":            p.get("starts", 0),
            "goals_scored":      p.get("goals_scored", 0),
            "assists":           p.get("assists", 0),
            "clean_sheets":      p.get("clean_sheets", 0),
            "goals_conceded":    p.get("goals_conceded", 0),
            "yellow_cards":      p.get("yellow_cards", 0),
            "red_cards":         p.get("red_cards", 0),
            "saves":             p.get("saves", 0),
            "bonus":             p.get("bonus", 0),

            # xG / xA (Opta-based)
            "xG":                float(p.get("expected_goals") or 0),
            "xA":                float(p.get("expected_assists") or 0),
            "xGI":               float(p.get("expected_goal_involvements") or 0),
            "xGC":               float(p.get("expected_goals_conceded") or 0),

            # Per-90 metrics
            "xG_per_90":         float(p.get("expected_goals_per_90") or 0),
            "xA_per_90":         float(p.get("expected_assists_per_90") or 0),
            "xGI_per_90":        float(p.get("expected_goal_involvements_per_90") or 0),
            "xGC_per_90":        float(p.get("expected_goals_conceded_per_90") or 0),
            "goals_conceded_per_90": float(p.get("goals_conceded_per_90") or 0),
            "saves_per_90":      float(p.get("saves_per_90") or 0),
            "starts_per_90":     float(p.get("starts_per_90") or 0),
            "clean_sheets_per_90": float(p.get("clean_sheets_per_90") or 0),

            # Defensive
            "tackles":           p.get("tackles", 0),
            "clearances_blocks_interceptions": p.get("clearances_blocks_interceptions", 0),
            "recoveries":        p.get("recoveries", 0),
            "defensive_contribution": float(p.get("defensive_contribution") or 0),
            "defensive_contribution_per_90": float(p.get("defensive_contribution_per_90") or 0),

            # FPL index scores
            "influence":         float(p.get("influence") or 0),
            "creativity":        float(p.get("creativity") or 0),
            "threat":            float(p.get("threat") or 0),
            "ict_index":         float(p.get("ict_index") or 0),
            "form":              float(p.get("form") or 0),
            "points_per_game":   float(p.get("points_per_game") or 0),

            # Availability
            "status":            p.get("status", "a"),
            "news":              p.get("news", ""),
            "chance_next_round": p.get("chance_of_playing_next_round"),
        })

    df = pd.DataFrame(players)
    return df


def build_availability_df(players_df: pd.DataFrame) -> pd.DataFrame:
    """Filter players who are not fully available."""
    avail = players_df[
        (players_df["status"] != "a") |
        (players_df["chance_next_round"].notna() & (players_df["chance_next_round"] < 100))
    ].copy()
    return avail[[
        "fpl_id", "player_name", "full_name", "team_name", "position",
        "status", "news", "chance_next_round"
    ]].reset_index(drop=True)


def build_team_impact_df(players_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each team, compute:
    - total_squad_size
    - top_11_availability_rate  (% of top-11 by minutes who are available)
    - players_with_issues
    - key_players_out           (unavailable players who played 70%+ of minutes if season data exists)
    - squad_depth_score         (1-10)
    """
    rows = []

    for team_name, grp in players_df.groupby("team_name"):
        total = len(grp)
        unavailable = grp["status"].isin(UNAVAILABLE_STATUSES).sum()
        doubted = grp["status"].isin(DOUBT_STATUSES).sum()
        issues = int(unavailable + doubted)

        # If season has started, use minutes to identify top 11; else use price as proxy
        if grp["minutes"].sum() > 0:
            top11 = grp.nlargest(11, "minutes")
        else:
            top11 = grp.nlargest(11, "price")

        top11_available = top11[~top11["status"].isin(UNAVAILABLE_STATUSES)]["status"]
        avail_rate = len(top11_available) / 11 * 100

        # Key players out = top-11 who are injured/suspended (not just doubted)
        key_out = int(top11["status"].isin(UNAVAILABLE_STATUSES).sum())

        # Squad depth: ratio of players available / total, scaled 1-10
        available_pct = (total - unavailable) / max(total, 1)
        depth = max(1, min(10, round(available_pct * 10)))

        rows.append({
            "team_name":                team_name,
            "total_squad_size":         total,
            "top_11_availability_rate": round(avail_rate, 2),
            "players_with_issues":      issues,
            "key_players_out":          key_out,
            "squad_depth_score":        depth,
            "fetched_at":               datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        })

    df = pd.DataFrame(rows).sort_values("top_11_availability_rate").reset_index(drop=True)
    return df


def main():
    print("\n" + "="*70)
    print("  FETCHING 2026-27 PL PLAYER DATA")
    print("="*70)

    data = fetch_bootstrap()

    # Build team lookup {fpl_id: {short_name, full_name}}
    team_map = {
        t["id"]: {"short_name": t.get("short_name", t.get("name", "")), "full_name": t.get("name", "")}
        for t in data.get("teams", [])
    }

    print(f"\n📊 2026-27 teams:")
    for tid, info in team_map.items():
        db_name = FPL_TEAM_NAME_MAP.get(info["short_name"], info["full_name"])
        print(f"   {tid:2d}. {info['short_name']:15s} → {db_name}")

    # Build players dataframe
    players_df = build_players_df(data, team_map)

    # Availability subsets
    avail_df    = build_availability_df(players_df)
    team_imp_df = build_team_impact_df(players_df)

    # ── Save files ────────────────────────────────────────────────────────────
    players_path = OUTPUT_DIR / "fpl_players_current.csv"
    avail_path   = OUTPUT_DIR / "player_availability_current.csv"
    impact_path  = OUTPUT_DIR / "team_availability_impact.csv"

    players_df.to_csv(players_path, index=False)
    avail_df.to_csv(avail_path, index=False)
    team_imp_df.to_csv(impact_path, index=False)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n✅ Saved {len(players_df)} players → {players_path.name}")
    print(f"✅ Saved {len(avail_df)} players with issues → {avail_path.name}")
    print(f"✅ Saved {len(team_imp_df)} teams → {impact_path.name}")

    print(f"\n📋 Team availability summary (2026-27):")
    print(f"   {'Team':<35} {'Avail%':>7} {'Issues':>7} {'KeyOut':>7} {'Depth':>6}")
    print(f"   {'-'*35} {'-'*7} {'-'*7} {'-'*7} {'-'*6}")
    for _, row in team_imp_df.iterrows():
        print(f"   {row['team_name']:<35} {row['top_11_availability_rate']:>6.1f}%"
              f" {row['players_with_issues']:>7} {row['key_players_out']:>7} {row['squad_depth_score']:>6}")

    print(f"\n📋 Injured / doubted players (2026-27 pre-season):")
    for _, p in avail_df.iterrows():
        news = (p.get("news") or "")[:60]
        print(f"   [{p['status'].upper()}] {p['player_name']:<20} ({p['team_name']}) — {news}")

    print("\n" + "="*70)
    print("  DONE — player data updated for 2026-27")
    print("="*70)


if __name__ == "__main__":
    main()
