#!/usr/bin/env python3
"""
Fetch Championship / historical data for 2026-27 PL promoted teams.

Promoted teams for 2026-27 (new to PL):
  - Coventry City
  - Hull City
  - Sunderland
  - Leeds United

These teams have limited or no recent PL data, so we fetch their
Championship matches from football-data.co.uk (E1 dataset) and
older PL stints to give the model meaningful historical features.

Output: required/data/raw/pl/promoted_teams_history.csv
Schema identical to the main training CSV so it can be appended directly.
"""

import requests
import pandas as pd
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "required" / "data" / "raw" / "pl"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Promoted teams for 2026-27 season ──────────────────────────────────────
# Coventry City, Hull City, Ipswich Town were promoted from Championship
# Sunderland and Leeds were already in the PL (not promoted)
PROMOTED_TEAMS = {
    "Coventry City FC",
    "Hull City AFC",
    "Ipswich Town FC",
}

# ── Name normalisations for football-data.co.uk ──────────────────────────────
PL_MAP = {
    "Arsenal":          "Arsenal FC",
    "Aston Villa":      "Aston Villa FC",
    "Bournemouth":      "AFC Bournemouth",
    "Brentford":        "Brentford FC",
    "Brighton":         "Brighton & Hove Albion FC",
    "Burnley":          "Burnley FC",
    "Chelsea":          "Chelsea FC",
    "Coventry":         "Coventry City FC",
    "Crystal Palace":   "Crystal Palace FC",
    "Everton":          "Everton FC",
    "Fulham":           "Fulham FC",
    "Huddersfield":     "Huddersfield Town AFC",
    "Hull":             "Hull City AFC",
    "Ipswich":          "Ipswich Town FC",
    "Leeds":            "Leeds United FC",
    "Leicester":        "Leicester City FC",
    "Liverpool":        "Liverpool FC",
    "Luton":            "Luton Town FC",
    "Man City":         "Manchester City FC",
    "Man United":       "Manchester United FC",
    "Middlesbrough":    "Middlesbrough FC",
    "Newcastle":        "Newcastle United FC",
    "Norwich":          "Norwich City FC",
    "Nott'm Forest":    "Nottingham Forest FC",
    "QPR":              "Queens Park Rangers FC",
    "Reading":          "Reading FC",
    "Sheff Utd":        "Sheffield United FC",
    "Sheffield United": "Sheffield United FC",
    "Southampton":      "Southampton FC",
    "Stoke":            "Stoke City FC",
    "Sunderland":       "Sunderland AFC",
    "Swansea":          "Swansea City AFC",
    "Tottenham":        "Tottenham Hotspur FC",
    "Watford":          "Watford FC",
    "West Brom":        "West Bromwich Albion FC",
    "West Ham":         "West Ham United FC",
    "Wigan":            "Wigan Athletic FC",
    "Wolves":           "Wolverhampton Wanderers FC",
    # Championship extras
    "Birmingham":       "Birmingham City FC",
    "Blackburn":        "Blackburn Rovers FC",
    "Blackpool":        "Blackpool FC",
    "Bolton":           "Bolton Wanderers FC",
    "Bristol City":     "Bristol City FC",
    "Cardiff":          "Cardiff City FC",
    "Charlton":         "Charlton Athletic FC",
    "Derby":            "Derby County FC",
    "Barnsley":         "Barnsley FC",
    "Millwall":         "Millwall FC",
    "Preston":          "Preston North End FC",
    "Rotherham":        "Rotherham United FC",
    "Sheffield Weds":   "Sheffield Wednesday FC",
    "Swansea City":     "Swansea City AFC",
    "West Brom":        "West Bromwich Albion FC",
    "Wigan":            "Wigan Athletic FC",
    "Wrexham":          "Wrexham AFC",
    "QPR":              "Queens Park Rangers FC",
    "Norwich City":     "Norwich City FC",
}

def normalize(name: str) -> str:
    return PL_MAP.get(name, name)


def fetch_season_csv(competition: str, yr: int) -> pd.DataFrame | None:
    """Download a single season CSV from football-data.co.uk.
    competition: 'E0' (PL) or 'E1' (Championship)
    yr: season start year
    """
    yy1 = str(yr)[-2:]
    yy2 = str(yr + 1)[-2:]
    url = f"https://www.football-data.co.uk/mmz4281/{yy1}{yy2}/{competition}.csv"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return None
        df = pd.read_csv(io.StringIO(r.text), on_bad_lines='skip', low_memory=False)
        return df
    except Exception as e:
        print(f"  ⚠ Error fetching {url}: {e}")
        return None


def process_csv(df: pd.DataFrame, season_label: str, competition: str) -> pd.DataFrame:
    """Convert raw football-data CSV to our training schema."""
    needed = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return pd.DataFrame()
    df = df[needed].dropna(subset=['FTHG', 'FTAG', 'HomeTeam', 'AwayTeam']).copy()
    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)

    rows = []
    for _, row in df.iterrows():
        ht = normalize(str(row['HomeTeam']).strip())
        at = normalize(str(row['AwayTeam']).strip())
        hg, ag = int(row['FTHG']), int(row['FTAG'])
        result = 'H' if hg > ag else ('A' if ag > hg else 'D')
        rows.append({
            'match_id':   f"{season_label}_{competition}_{ht[:3]}_{at[:3]}_{row['Date']}",
            'season':     season_label,
            'gameweek':   None,
            'match_date': row['Date'],
            'home_team':  ht,
            'away_team':  at,
            'home_score': hg,
            'away_score': ag,
            'home_goals': hg,
            'away_goals': ag,
            'status':     'FINISHED',
            'result':     result,
            'competition': competition,
        })
    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("FETCHING PROMOTED TEAMS HISTORICAL DATA")
    print(f"Promoted teams: {', '.join(sorted(PROMOTED_TEAMS))}")
    print("=" * 70)

    all_frames = []

    # ── 1. PL historical seasons where these teams appeared (2010-2025) ──────
    print("\n📦 Scanning PL seasons 2010-2025 for promoted teams...")
    for yr in range(2010, 2026):
        season_label = f"{yr}-{str(yr+1)[-2:]}"
        df_raw = fetch_season_csv('E0', yr)
        if df_raw is None:
            print(f"  ⚠ Skipping PL {season_label}")
            continue
        df = process_csv(df_raw, season_label, 'PL')
        if df.empty:
            continue
        # Keep only matches involving at least one promoted team
        mask = df['home_team'].isin(PROMOTED_TEAMS) | df['away_team'].isin(PROMOTED_TEAMS)
        filtered = df[mask]
        if not filtered.empty:
            all_frames.append(filtered)
            teams_found = set(filtered['home_team'].unique()) | set(filtered['away_team'].unique())
            promoted_found = teams_found & PROMOTED_TEAMS
            print(f"  ✅ PL {season_label}: {len(filtered)} matches — {promoted_found}")

    # ── 2. Championship seasons (last 5 years) ────────────────────────────────
    print("\n📦 Scanning Championship 2020-2025 for promoted teams...")
    for yr in range(2020, 2026):
        season_label = f"{yr}-{str(yr+1)[-2:]}"
        df_raw = fetch_season_csv('E1', yr)
        if df_raw is None:
            print(f"  ⚠ Skipping Championship {season_label}")
            continue
        df = process_csv(df_raw, season_label, 'Championship')
        if df.empty:
            continue
        mask = df['home_team'].isin(PROMOTED_TEAMS) | df['away_team'].isin(PROMOTED_TEAMS)
        filtered = df[mask]
        if not filtered.empty:
            all_frames.append(filtered)
            teams_found = set(filtered['home_team'].unique()) | set(filtered['away_team'].unique())
            promoted_found = teams_found & PROMOTED_TEAMS
            print(f"  ✅ Championship {season_label}: {len(filtered)} matches — {promoted_found}")

    if not all_frames:
        print("\n❌ No data found for promoted teams.")
        sys.exit(1)

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=['match_id'])
    combined = combined.sort_values('match_date').reset_index(drop=True)

    output_file = OUTPUT_DIR / "promoted_teams_history.csv"
    combined.to_csv(output_file, index=False)

    print(f"\n{'='*70}")
    print(f"✅ Saved {len(combined)} matches to {output_file}")
    print(f"   Competition breakdown:")
    for comp, grp in combined.groupby('competition'):
        print(f"   - {comp}: {len(grp)} matches")
    print(f"   Team match counts:")
    team_counts = {}
    for team in PROMOTED_TEAMS:
        cnt = ((combined['home_team'] == team) | (combined['away_team'] == team)).sum()
        team_counts[team] = cnt
        print(f"   - {team}: {cnt} matches")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
