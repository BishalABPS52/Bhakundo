#!/usr/bin/env python3
"""
Populate the standings table in the database with current season data
Fetches from football-data.org API and stores in DB
"""
import sys
import os
from pathlib import Path

# Add parent directory to path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from backend.database import Standing, PLStandingsHistory, get_db_session, init_db
from backend.football_api import FootballAPI
from datetime import datetime

def populate_standings():
    """Fetch standings from API and populate database"""
    
    # Initialize database
    print("📊 Initializing database...")
    init_db()
    
    # Get standings from API
    print("🔄 Fetching standings from football-data.org API...")
    api = FootballAPI()
    standings_data = api.get_standings()
    
    if not standings_data:
        print("❌ Failed to fetch standings from API")
        return False
    
    print(f"✅ Retrieved {len(standings_data)} teams")
    
    # Get current gameweek
    current_gw = api.get_current_gameweek()
    print(f"📍 Current Gameweek: {current_gw}")
    
    # Get database session
    db = get_db_session()
    
    try:
        # Upsert: for each team, update existing row for this (season, GW) or insert new one.
        # We do NOT delete other gameweek rows — that preserves the full GW-by-GW history.
        print(f"💾 Upserting {len(standings_data)} teams for GW{current_gw}...")
        upserted = 0
        for team_data in standings_data:
            existing = db.query(Standing).filter(
                Standing.season == '2026-27',
                Standing.gameweek == current_gw,
                Standing.team == team_data.get('team'),
            ).first()

            form_val = team_data.get('form', '')
            if isinstance(form_val, list):
                form_val = ','.join(str(x) for x in form_val)

            if existing:
                existing.position      = team_data.get('position')
                existing.played        = team_data.get('played', 0)
                existing.won           = team_data.get('won', 0)
                existing.drawn         = team_data.get('drawn', 0)
                existing.lost          = team_data.get('lost', 0)
                existing.goals_for     = team_data.get('goals_for', team_data.get('gf', 0))
                existing.goals_against = team_data.get('goals_against', team_data.get('ga', 0))
                existing.goal_difference = team_data.get('goal_difference', team_data.get('gd', 0))
                existing.points        = team_data.get('points', 0)
                existing.form          = form_val
                existing.updated_at    = datetime.utcnow()
                existing.source        = 'api'
            else:
                db.add(Standing(
                    season='2026-27',
                    gameweek=current_gw,
                    team=team_data.get('team'),
                    position=team_data.get('position'),
                    played=team_data.get('played', 0),
                    won=team_data.get('won', 0),
                    drawn=team_data.get('drawn', 0),
                    lost=team_data.get('lost', 0),
                    goals_for=team_data.get('goals_for', team_data.get('gf', 0)),
                    goals_against=team_data.get('goals_against', team_data.get('ga', 0)),
                    goal_difference=team_data.get('goal_difference', team_data.get('gd', 0)),
                    points=team_data.get('points', 0),
                    form=form_val,
                    updated_at=datetime.utcnow(),
                    source='api',
                ))
            upserted += 1

        db.commit()
        print(f"✅ Upserted {upserted} teams for GW{current_gw} (previous GW rows untouched)")
        
        # Show summary
        print(f"\n{'='*80}")
        print(f"STANDINGS SUMMARY (GW{current_gw})".center(80))
        print(f"{'='*80}")
        
        stats = db.query(Standing).filter(
            Standing.season == '2026-27',
            Standing.gameweek == current_gw
        ).order_by(Standing.position).all()
        
        print(f"{'Pos':<4} {'Team':<30} {'P':<3} {'W':<3} {'D':<3} {'L':<3} {'GD':<4} {'Pts':<4} {'Form':<20}")
        print("-" * 80)
        
        for s in stats:
            print(f"{s.position:<4} {s.team:<30} {s.played:<3} {s.won:<3} {s.drawn:<3} {s.lost:<3} "
                  f"{s.goal_difference:<4} {s.points:<4} {s.form:<20}")
        
        print(f"{'='*80}")
        print(f"\n✅ Database updated successfully!")
        print(f"   - Standings table: {len(stats)} teams")
        print(f"   - Season: 2026-27")
        print(f"   - Gameweek: {current_gw}")
        print(f"   - Timestamp: {datetime.utcnow().isoformat()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error populating standings: {e}")
        db.rollback()
        import traceback
        traceback.print_exc()
        return False
    finally:
        db.close()

if __name__ == '__main__':
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Load environment variables
    env_path = Path(__file__).parent / '.env'
    load_dotenv(env_path)
    
    success = populate_standings()
    sys.exit(0 if success else 1)


def populate_historical_standings(season_years: list = None):
    """
    Fetch and store FINAL standings for historical PL seasons (2010-11 → 2025-26).
    Source: football-data.co.uk CSV files (free, no auth, all seasons).
    season_years: list of start-year ints e.g. [2020, 2021]. Defaults to 2010-2025.
    """
    import requests
    import io

    target_years = season_years or list(range(2010, 2026))

    # football-data.co.uk short name → canonical full name used in our DB/model
    TEAM_MAP = {
        "Arsenal":             "Arsenal FC",
        "Aston Villa":         "Aston Villa FC",
        "Bournemouth":         "AFC Bournemouth",
        "Brentford":           "Brentford FC",
        "Brighton":            "Brighton & Hove Albion FC",
        "Burnley":             "Burnley FC",
        "Chelsea":             "Chelsea FC",
        "Coventry":            "Coventry City FC",
        "Crystal Palace":      "Crystal Palace FC",
        "Everton":             "Everton FC",
        "Fulham":              "Fulham FC",
        "Huddersfield":        "Huddersfield Town AFC",
        "Hull":                "Hull City AFC",
        "Ipswich":             "Ipswich Town FC",
        "Leeds":               "Leeds United FC",
        "Leicester":           "Leicester City FC",
        "Liverpool":           "Liverpool FC",
        "Luton":               "Luton Town FC",
        "Man City":            "Manchester City FC",
        "Man United":          "Manchester United FC",
        "Middlesbrough":       "Middlesbrough FC",
        "Newcastle":           "Newcastle United FC",
        "Norwich":             "Norwich City FC",
        "Nott'm Forest":       "Nottingham Forest FC",
        "QPR":                 "Queens Park Rangers FC",
        "Reading":             "Reading FC",
        "Sheffield United":    "Sheffield United FC",
        "Southampton":         "Southampton FC",
        "Stoke":               "Stoke City FC",
        "Sunderland":          "Sunderland AFC",
        "Swansea":             "Swansea City AFC",
        "Tottenham":           "Tottenham Hotspur FC",
        "Watford":             "Watford FC",
        "West Brom":           "West Bromwich Albion FC",
        "West Ham":            "West Ham United FC",
        "Wigan":               "Wigan Athletic FC",
        "Wolves":              "Wolverhampton Wanderers FC",
        "Brighton & Hove Albion": "Brighton & Hove Albion FC",
        "Manchester City":        "Manchester City FC",
        "Manchester United":      "Manchester United FC",
        "Newcastle United":       "Newcastle United FC",
        "Nottingham Forest":      "Nottingham Forest FC",
        "Tottenham Hotspur":      "Tottenham Hotspur FC",
    }

    def normalize(name):
        return TEAM_MAP.get(name, name)

    def compute_table_from_csv(df):
        """Derive final standings from raw match CSV (HomeTeam, AwayTeam, FTHG, FTAG)."""
        import pandas as pd
        teams = {}
        for col in ['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']:
            if col not in df.columns:
                return []
        df = df.dropna(subset=['FTHG', 'FTAG'])
        df['FTHG'] = df['FTHG'].astype(int)
        df['FTAG'] = df['FTAG'].astype(int)
        for _, row in df.iterrows():
            ht = normalize(row['HomeTeam'])
            at = normalize(row['AwayTeam'])
            hg, ag = row['FTHG'], row['FTAG']
            for t in [ht, at]:
                if t not in teams:
                    teams[t] = dict(played=0, won=0, drawn=0, lost=0,
                                    goals_for=0, goals_against=0, points=0)
            teams[ht]['played'] += 1;  teams[at]['played'] += 1
            teams[ht]['goals_for']     += hg; teams[ht]['goals_against'] += ag
            teams[at]['goals_for']     += ag; teams[at]['goals_against'] += hg
            if hg > ag:
                teams[ht]['won']   += 1; teams[ht]['points'] += 3
                teams[at]['lost']  += 1
            elif hg < ag:
                teams[at]['won']   += 1; teams[at]['points'] += 3
                teams[ht]['lost']  += 1
            else:
                teams[ht]['drawn'] += 1; teams[ht]['points'] += 1
                teams[at]['drawn'] += 1; teams[at]['points'] += 1
        # Sort: points desc, gd desc, gf desc
        def sort_key(item):
            s = item[1]
            return (s['points'], s['goals_for'] - s['goals_against'], s['goals_for'])
        sorted_teams = sorted(teams.items(), key=sort_key, reverse=True)
        table = []
        for pos, (team, s) in enumerate(sorted_teams, 1):
            table.append({
                'team': team, 'position': pos,
                'played': s['played'], 'won': s['won'],
                'drawn': s['drawn'], 'lost': s['lost'],
                'goals_for': s['goals_for'], 'goals_against': s['goals_against'],
                'goal_difference': s['goals_for'] - s['goals_against'],
                'points': s['points'],
            })
        return table

    print("📊 Initializing database...")
    init_db()
    db = get_db_session()

    fetched = skipped = errors = 0
    try:
        for yr in target_years:
            yy1 = str(yr)[-2:]
            yy2 = str(yr + 1)[-2:]
            season_label = f"{yr}-{yy2}"
            url = f"https://www.football-data.co.uk/mmz4281/{yy1}{yy2}/E0.csv"
            print(f"\n🔄 Fetching {season_label} from {url} ...")
            try:
                import pandas as pd
                resp = requests.get(url, timeout=15)
                if resp.status_code != 200:
                    print(f"  ⚠ HTTP {resp.status_code} — skipping")
                    skipped += 1
                    continue
                df = pd.read_csv(io.StringIO(resp.text), on_bad_lines='skip', low_memory=False)
                table = compute_table_from_csv(df)
                if not table:
                    print(f"  ⚠ Could not derive standings from CSV — skipping")
                    skipped += 1
                    continue

                # Delete existing rows for this season, re-insert
                deleted = db.query(PLStandingsHistory).filter(
                    PLStandingsHistory.season == season_label
                ).delete()
                if deleted:
                    print(f"  🗑  Removed {deleted} old rows")

                for row in table:
                    db.add(PLStandingsHistory(
                        season=season_label,
                        season_year=yr,
                        team=row['team'],
                        position=row['position'],
                        played=row['played'],
                        won=row['won'],
                        drawn=row['drawn'],
                        lost=row['lost'],
                        goals_for=row['goals_for'],
                        goals_against=row['goals_against'],
                        goal_difference=row['goal_difference'],
                        points=row['points'],
                        source="football-data.co.uk",
                        fetched_at=datetime.utcnow(),
                    ))
                db.commit()
                fetched += 1
                print(f"  ✅ Saved {len(table)} teams — {season_label} (1st: {table[0]['team']} {table[0]['points']}pts)")
            except Exception as e:
                db.rollback()
                print(f"  ❌ Error for {season_label}: {e}")
                errors += 1
    finally:
        db.close()

    print(f"\n{'='*60}")
    print(f"Historical Populate Done")
    print(f"  Fetched : {fetched} seasons")
    print(f"  Skipped : {skipped}")
    print(f"  Errors  : {errors}")
    print(f"{'='*60}")
    return fetched > 0


if __name__ == '__main__':
    import argparse
    env_path = Path(__file__).parent / '.env'
    load_dotenv(env_path)

    parser = argparse.ArgumentParser(description='Populate PL standings in database')
    parser.add_argument('--historical', action='store_true',
                        help='Fetch all historical seasons (2011-12 → 2025-26)')
    parser.add_argument('--seasons', nargs='+', type=int, metavar='YEAR',
                        help='Specific start-years to fetch, e.g. --seasons 2020 2021')
    args = parser.parse_args()

    if args.historical or args.seasons:
        ok = populate_historical_standings(args.seasons)
    else:
        ok = populate_standings()

    sys.exit(0 if ok else 1)
