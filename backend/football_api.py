"""
Football API Integration for Real-time Premier League Data
Uses Football-Data.org API (free tier available)
"""

import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# FPL team ID → DB-format team name (2026-27 season)
# FPL 2026-27 team IDs — verified against bootstrap-static API 2026-07-29
FPL_TEAM_ID_TO_NAME = {
    1:  'Arsenal FC',
    2:  'Aston Villa FC',
    3:  'AFC Bournemouth',
    4:  'Brentford FC',
    5:  'Brighton & Hove Albion FC',
    6:  'Chelsea FC',
    7:  'Coventry City FC',   # COV (promoted)
    8:  'Crystal Palace FC',
    9:  'Everton FC',
    10: 'Fulham FC',
    11: 'Hull City AFC',      # HUL (promoted)
    12: 'Ipswich Town FC',
    13: 'Leeds United FC',    # LEE (promoted)
    14: 'Liverpool FC',
    15: 'Manchester City FC',
    16: 'Manchester United FC',
    17: 'Newcastle United FC',
    18: 'Nottingham Forest FC',
    19: 'Tottenham Hotspur FC',  # TOT
    20: 'Sunderland AFC',        # SUN (promoted)
}


class FootballAPI:
    def __init__(self):
        self.api_key = os.getenv('FOOTBALL_API_KEY', '')
        self.base_url = "https://api.football-data.org/v4"
        self.fpl_base_url = "https://fantasy.premierleague.com/api"
        self.headers = {
            'X-Auth-Token': self.api_key
        } if self.api_key else {}
        # Premier League competition ID
        self.competition_id = 2021  # PL
        # Current season 2026-27
        self.season = 2026

        # FPL bootstrap cache (team map + current GW)
        self._fpl_bootstrap_cache: Optional[Dict] = None
        self._fpl_bootstrap_fetched_at: Optional[datetime] = None

        # In-memory cache for other-league standings (competition_code -> {data, fetched_at})
        self._standings_cache: Dict[str, Dict] = {}

        # Load real 2026-27 season data
        self.real_matches_data = self._load_real_season_data()
                # Stadium mapping for Premier League teams
        self.stadiums = {
            'Arsenal FC': 'Emirates Stadium',
            'Aston Villa FC': 'Villa Park',
            'AFC Bournemouth': 'Vitality Stadium',
            'Brentford FC': 'Gtech Community Stadium',
            'Brighton & Hove Albion FC': 'American Express Stadium',
            'Chelsea FC': 'Stamford Bridge',
            'Coventry City FC': 'Coventry Building Society Arena',
            'Crystal Palace FC': 'Selhurst Park',
            'Everton FC': 'Hill Dickinson Stadium',
            'Fulham FC': 'Craven Cottage',
            'Hull City AFC': 'MKM Stadium',
            'Ipswich Town FC': 'Portman Road',
            'Leeds United FC': 'Elland Road',
            'Liverpool FC': 'Anfield',
            'Manchester City FC': 'Etihad Stadium',
            'Manchester United FC': 'Old Trafford',
            'Newcastle United FC': 'St James\' Park',
            'Nottingham Forest FC': 'The City Ground',
            'Sunderland AFC': 'Stadium of Light',
            'Tottenham Hotspur FC': 'Tottenham Hotspur Stadium',
        }
    
    # ------------------------------------------------------------------ FPL API --

    def _get_fpl_bootstrap(self) -> Optional[Dict]:
        """Fetch and cache FPL bootstrap-static (teams + events). Cache for 10 min."""
        now = datetime.now()
        if (
            self._fpl_bootstrap_cache is not None
            and self._fpl_bootstrap_fetched_at is not None
            and (now - self._fpl_bootstrap_fetched_at).seconds < 600
        ):
            return self._fpl_bootstrap_cache
        try:
            resp = requests.get(
                f"{self.fpl_base_url}/bootstrap-static/",
                timeout=8,
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            if resp.status_code == 200:
                data = resp.json()
                self._fpl_bootstrap_cache = data
                self._fpl_bootstrap_fetched_at = now
                print("✅ FPL bootstrap-static fetched")
                return data
        except Exception as e:
            print(f"⚠️ FPL bootstrap error: {e}")
        return None

    def _fpl_team_map(self) -> Dict[int, str]:
        """
        Return FPL team-id → DB team name map.
        Tries bootstrap-static first; falls back to the hardcoded FPL_TEAM_ID_TO_NAME.
        """
        bootstrap = self._get_fpl_bootstrap()
        if bootstrap:
            fpl_id_to_short = {t['id']: t['name'] for t in bootstrap.get('teams', [])}
            # Build reverse lookup: FPL short name → DB full name
            short_to_db = {
                v.replace(' FC', '').replace(' AFC', '').lower(): v
                for v in self.stadiums.keys()
            }
            # Special cases that don't strip cleanly
            short_to_db.update({
                'afc bournemouth': 'AFC Bournemouth',
                'bournemouth': 'AFC Bournemouth',
                "nott'm forest": 'Nottingham Forest FC',
                'nottingham forest': 'Nottingham Forest FC',
                'man city': 'Manchester City FC',
                'man utd': 'Manchester United FC',
                'spurs': 'Tottenham Hotspur FC',
                'tottenham': 'Tottenham Hotspur FC',
                'brighton': 'Brighton & Hove Albion FC',
                'newcastle': 'Newcastle United FC',
                'crystal palace': 'Crystal Palace FC',
                'sunderland': 'Sunderland AFC',
                'hull': 'Hull City AFC',
                'hull city': 'Hull City AFC',
                'coventry': 'Coventry City FC',
                'coventry city': 'Coventry City FC',
                'ipswich': 'Ipswich Town FC',
                'ipswich town': 'Ipswich Town FC',
                'leeds': 'Leeds United FC',
                'leeds united': 'Leeds United FC',
            })
            result = {}
            for fpl_id, short_name in fpl_id_to_short.items():
                db_name = short_to_db.get(short_name.lower())
                if db_name is None:
                    # Try stripping 'FC' / 'AFC'
                    cleaned = short_name.lower().replace(' fc', '').replace(' afc', '').strip()
                    db_name = short_to_db.get(cleaned)
                result[fpl_id] = db_name or FPL_TEAM_ID_TO_NAME.get(fpl_id, short_name)
            return result
        return FPL_TEAM_ID_TO_NAME

    def get_fpl_fixtures(self, gameweek: Optional[int] = None) -> List[Dict]:
        """Fetch fixtures from FPL API and return in our standard match format."""
        try:
            url = f"{self.fpl_base_url}/fixtures/"
            params = {}
            if gameweek:
                params['event'] = gameweek
            resp = requests.get(
                url, params=params, timeout=8,
                headers={'User-Agent': 'Mozilla/5.0'}
            )
            if resp.status_code != 200:
                print(f"⚠️ FPL fixtures API returned {resp.status_code}")
                return []
            raw = resp.json()
            team_map = self._fpl_team_map()
            matches = []
            for m in raw:
                home_id = m.get('team_h')
                away_id = m.get('team_a')
                home = team_map.get(home_id, f'Team {home_id}')
                away  = team_map.get(away_id, f'Team {away_id}')
                gw   = m.get('event')
                fpl_id = m.get('id')
                finished = m.get('finished', False)
                started  = m.get('started', False)
                h_score  = m.get('team_h_score')
                a_score  = m.get('team_a_score')
                if finished:
                    status = 'FINISHED'
                elif started:
                    status = 'IN_PLAY'
                else:
                    status = 'SCHEDULED'
                matches.append({
                    'id': fpl_id,
                    'match_id': f'fpl_{fpl_id}',  # will be overridden by canonical resolution
                    'gameweek': gw,
                    'date': m.get('kickoff_time'),
                    'home_team': home,
                    'away_team': away,
                    'home_score': h_score,
                    'away_score': a_score,
                    'status': status,
                    'venue': self.stadiums.get(home, 'Stadium'),
                })
            print(f"✅ FPL fixtures: {len(matches)} matches for GW{gameweek}")
            return matches
        except Exception as e:
            print(f"⚠️ FPL fixtures error: {e}")
            return []

    def get_fpl_current_gameweek(self) -> Optional[int]:
        """Return the active/current GW from FPL bootstrap-static.
        Prefers is_current (active); falls back to is_next (upcoming)."""
        bootstrap = self._get_fpl_bootstrap()
        if bootstrap:
            for event in bootstrap.get('events', []):
                if event.get('is_current'):
                    return event['id']
            for event in bootstrap.get('events', []):
                if event.get('is_next'):
                    return event['id']
        return None

    # --------------------------------------------------------- end FPL API block --

    def _load_real_season_data(self) -> Dict:
        """Load real 2026-27 season data from saved API response"""
        
        try:
            data_path = Path(__file__).parent.parent / 'data' / 'raw' / 'formatted_2026_27_matches.json'
            if data_path.exists():
                with open(data_path, 'r') as f:
                    data = json.load(f)
                    print(f"✅ Loaded real 2026-27 season data: {len(data)} gameweeks")
                    return data
        except Exception as e:
            print(f"⚠️ Could not load real season data: {e}")
        return {}
        
    def get_season_info(self) -> Dict:
        """
        Fetch live season info. Priority: FPL bootstrap → football-data.org → config.
        Returns currentMatchday (the upcoming/active gameweek).
        """
        # 1️⃣ FPL bootstrap-static (free, no auth)
        fpl_gw = self.get_fpl_current_gameweek()
        if fpl_gw:
            return {'current_matchday': fpl_gw, 'source': 'fpl'}

        # 2️⃣ football-data.org
        try:
            url = f"{self.base_url}/competitions/{self.competition_id}"
            params = {'season': self.season}
            response = requests.get(url, headers=self.headers, params=params, timeout=5)
            if response.status_code == 200:
                data = response.json()
                current_matchday = (
                    data.get('currentSeason', {}).get('currentMatchday') or
                    data.get('currentMatchday')
                )
                if current_matchday:
                    return {'current_matchday': int(current_matchday), 'source': 'api'}
        except Exception as e:
            print(f"⚠️ Season info football-data.org error: {e}")

        # 3️⃣ Config fallback
        return {
            'current_matchday': self.get_current_gameweek(),
            'source': 'config'
        }

    def get_matches(self, status: Optional[str] = None, gameweek: Optional[int] = None) -> List[Dict]:
        """
        Get matches. Priority: FPL API → football-data.org → CSV fallback.
        status: 'SCHEDULED', 'LIVE', 'IN_PLAY', 'PAUSED', 'FINISHED'
        """
        # 1️⃣ Try FPL API first (free, no auth, reliably accessible)
        matches = self.get_fpl_fixtures(gameweek=gameweek)
        if matches:
            if status:
                matches = [m for m in matches if m.get('status') == status]
            return matches

        # 2️⃣ Try football-data.org
        try:
            url = f"{self.base_url}/competitions/{self.competition_id}/matches"
            params = {'season': self.season}
            if status:
                params['status'] = status
            if gameweek:
                params['matchday'] = gameweek
            response = requests.get(url, headers=self.headers, params=params, timeout=5)
            if response.status_code == 200:
                data = response.json()
                return self._format_matches(data.get('matches', []))
            elif response.status_code == 429:
                print("⚠️ football-data.org rate limit, using CSV fallback")
            else:
                print(f"⚠️ football-data.org status {response.status_code}, using CSV fallback")
        except Exception as e:
            print(f"⚠️ football-data.org error: {e}, using CSV fallback")

        # 3️⃣ CSV fallback
        return self._get_fallback_data(gameweek, status)
    
    def _format_matches(self, matches: List[Dict]) -> List[Dict]:
        """Format API response to our structure"""
        formatted = []
        for match in matches:
            home_team = match.get('homeTeam', {}).get('name', '')
            api_id = match.get('id')
            formatted.append({
                'id': api_id,
                'match_id': str(api_id) if api_id else None,
                'gameweek': match.get('matchday'),
                'date': match.get('utcDate'),
                'home_team': home_team,
                'away_team': match.get('awayTeam', {}).get('name', ''),
                'home_score': match.get('score', {}).get('fullTime', {}).get('home'),
                'away_score': match.get('score', {}).get('fullTime', {}).get('away'),
                'status': match.get('status', 'SCHEDULED'),
                'venue': self.stadiums.get(home_team, 'Stadium')
            })
        return formatted
    
    def _get_fallback_data(self, gameweek: Optional[int] = None, status: Optional[str] = None) -> List[Dict]:
        """
        Use real 2026-27 season data loaded from API response
        """
        if not self.real_matches_data:
            print("⚠️ No real season data available")
            return []
        
        matches = []
        
        # Filter by gameweek if specified
        if gameweek:
            gw_str = str(gameweek)
            if gw_str in self.real_matches_data:
                matches = self.real_matches_data[gw_str]
        else:
            # Get all matches
            for gw in sorted(self.real_matches_data.keys(), key=int):
                matches.extend(self.real_matches_data[gw])
        
        # Add venue information
        for match in matches:
            home_team = match.get('home_team', '')
            if 'venue' not in match:
                match['venue'] = self.stadiums.get(home_team, 'Stadium')
        
        # Filter by status if specified
        if status:
            matches = [m for m in matches if m.get('status') == status]
        
        return matches
    
    def get_current_gameweek(self) -> int:
        """Get current gameweek — FPL bootstrap is authoritative, config.json is fallback."""
        # 1. FPL bootstrap (free, always up-to-date with the real season)
        try:
            gw = self.get_fpl_current_gameweek()
            if gw:
                # Also write back to config so other consumers stay in sync
                base = Path(__file__).parent.parent
                for cfg_path in [base / 'required' / 'data' / 'config.json',
                                  base / 'data' / 'config.json']:
                    if cfg_path.exists():
                        try:
                            with open(cfg_path, 'r') as f:
                                cfg = json.load(f)
                            if cfg.get('current_gameweek') != gw:
                                cfg['current_gameweek'] = gw
                                with open(cfg_path, 'w') as f:
                                    json.dump(cfg, f, indent=2)
                        except Exception:
                            pass
                return gw
        except Exception:
            pass

        # 2. Local config fallback
        base = Path(__file__).parent.parent
        for config_path in [base / 'required' / 'data' / 'config.json',
                             base / 'data' / 'config.json']:
            try:
                if config_path.exists():
                    with open(config_path, 'r') as f:
                        return json.load(f).get('current_gameweek', 1)
            except Exception:
                pass
        return 1
    
    def _get_fpl_standings(self) -> Optional[List[Dict]]:
        """Fetch standings from FPL API - teams sorted by points"""
        try:
            bootstrap = self._get_fpl_bootstrap()
            if not bootstrap or 'teams' not in bootstrap:
                return None
            
            # Get team mapping
            team_map = self._fpl_team_map()
            
            # Build standings from bootstrap teams data
            standings = []
            for team in bootstrap.get('teams', []):
                team_id = team.get('id')
                fpl_team_name = team.get('name', '')
                db_team_name = team_map.get(team_id, '')
                
                # Use database team name for consistency
                if not db_team_name:
                    continue
                
                standings.append({
                    'team': db_team_name,
                    'played': team.get('played', 0),
                    'won': team.get('wins', 0),
                    'drawn': team.get('draws', 0),
                    'lost': team.get('losses', 0),
                    'gf': team.get('points_for', 0),  # FPL uses "points_for" for goals
                    'ga': team.get('points_against', 0),  # FPL uses "points_against" for goals against
                    'gd': team.get('points_for', 0) - team.get('points_against', 0),
                    'points': team.get('league_points', 0) or (team.get('wins', 0) * 3 + team.get('draws', 0)),
                    'form': ''
                })
            
            # Sort by points descending, then GD, then GF
            standings = sorted(
                standings,
                key=lambda x: (x['points'], x['gd'], x['gf']),
                reverse=True
            )
            
            # Add position and form (from finished matches)
            for i, s in enumerate(standings, 1):
                s['position'] = i
            
            # Try to populate form if available
            finished = self.get_matches(status='FINISHED')
            if finished:
                form_data = {}
                for team in self.stadiums.keys():
                    form_data[team] = []
                
                for m in sorted(finished, key=lambda x: str(x.get('date') or '')):
                    home = m.get('home_team')
                    away = m.get('away_team')
                    hg = m.get('home_goals') if m.get('home_goals') is not None else m.get('home_score')
                    ag = m.get('away_goals') if m.get('away_goals') is not None else m.get('away_score')
                    
                    if not home or not away or hg is None or ag is None:
                        continue
                    
                    hg, ag = int(hg), int(ag)
                    if hg > ag:
                        form_data[home].append('W')
                        form_data[away].append('L')
                    elif hg < ag:
                        form_data[away].append('W')
                        form_data[home].append('L')
                    else:
                        form_data[home].append('D')
                        form_data[away].append('D')
                
                # Update standings with form (last 5)
                for s in standings:
                    s['form'] = ','.join(form_data.get(s['team'], [])[-5:])
            
            if standings:
                print(f"✅ FPL standings fetched: {len(standings)} teams")
                return standings
        except Exception as e:
            print(f"⚠️ FPL standings error: {e}")
        
        return None
    
    def get_standings(self) -> List[Dict]:
        """Get current Premier League standings with multiple fallbacks:
        PRIORITY ORDER:
        1. Football-Data.org API (most reliable & accurate stats)
        2. FPL API as fallback
        3. Built from finished matches
        4. Hardcoded fallback
        """
        # Try football-data.org API FIRST (has most accurate stats)
        try:
            url = f"{self.base_url}/competitions/{self.competition_id}/standings"
            params = {'season': self.season}
            
            response = requests.get(url, headers=self.headers, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                standings = data.get('standings', [])
                if standings:
                    print("✅ Football-Data.org standings fetched")
                    return self._format_standings(standings[0].get('table', []))
        except Exception as e:
            print(f"⚠️ Football-Data.org standings error: {e}")
        
        # Try FPL API as backup (always current, no auth needed)
        fpl_result = self._get_fpl_standings()
        if fpl_result:
            return fpl_result

        # Build from live finished fixtures as fallback
        return self._build_standings_from_finished_matches()

    def _build_standings_from_finished_matches(self) -> List[Dict]:
        """Build standings from finished matches (FPL/API/CSV), newest reliable fallback."""
        try:
            finished = self.get_matches(status='FINISHED')
            if not finished:
                return self._get_fallback_standings()

            teams = sorted(set(self.stadiums.keys()))
            table = {
                t: {
                    'team': t,
                    'played': 0,
                    'won': 0,
                    'drawn': 0,
                    'lost': 0,
                    'gf': 0,
                    'ga': 0,
                    'gd': 0,
                    'points': 0,
                    '_form': []
                }
                for t in teams
            }

            for m in sorted(finished, key=lambda x: str(x.get('date') or '')):
                home = m.get('home_team')
                away = m.get('away_team')
                hg = m.get('home_goals') if m.get('home_goals') is not None else m.get('home_score')
                ag = m.get('away_goals') if m.get('away_goals') is not None else m.get('away_score')

                if not home or not away or hg is None or ag is None:
                    continue
                if home not in table or away not in table:
                    continue

                hg, ag = int(hg), int(ag)
                table[home]['played'] += 1
                table[away]['played'] += 1
                table[home]['gf'] += hg
                table[home]['ga'] += ag
                table[away]['gf'] += ag
                table[away]['ga'] += hg

                if hg > ag:
                    table[home]['won'] += 1
                    table[home]['points'] += 3
                    table[away]['lost'] += 1
                    table[home]['_form'].append('W')
                    table[away]['_form'].append('L')
                elif hg < ag:
                    table[away]['won'] += 1
                    table[away]['points'] += 3
                    table[home]['lost'] += 1
                    table[home]['_form'].append('L')
                    table[away]['_form'].append('W')
                else:
                    table[home]['drawn'] += 1
                    table[away]['drawn'] += 1
                    table[home]['points'] += 1
                    table[away]['points'] += 1
                    table[home]['_form'].append('D')
                    table[away]['_form'].append('D')

            rows = []
            for entry in table.values():
                entry['gd'] = entry['gf'] - entry['ga']
                entry['form'] = ','.join(entry['_form'][-5:])
                entry.pop('_form', None)
                rows.append(entry)

            rows = sorted(rows, key=lambda x: (x['points'], x['gd'], x['gf']), reverse=True)
            for i, r in enumerate(rows, 1):
                r['position'] = i

            return rows
        except Exception as e:
            print(f"⚠️ Standings build-from-matches error: {e}")
            return self._get_fallback_standings()
    
    def _format_standings(self, table: List[Dict]) -> List[Dict]:
        """Format standings data"""
        formatted = []
        for entry in table:
            formatted.append({
                'position': entry.get('position'),
                'team': entry.get('team', {}).get('name', ''),
                'played': entry.get('playedGames'),
                'won': entry.get('won'),
                'drawn': entry.get('draw'),
                'lost': entry.get('lost'),
                'gf': entry.get('goalsFor'),
                'ga': entry.get('goalsAgainst'),
                'gd': entry.get('goalDifference'),
                'points': entry.get('points'),
                'form': entry.get('form', '')
            })
        return formatted
    
    def _get_fallback_standings(self) -> List[Dict]:
        """Fallback standings data - 2026-27 Premier League placeholder (season start)"""
        return [
            {'position': 1,  'team': 'Arsenal FC',                 'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 2,  'team': 'Liverpool FC',               'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 3,  'team': 'Manchester City FC',         'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 4,  'team': 'Chelsea FC',                 'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 5,  'team': 'Aston Villa FC',             'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 6,  'team': 'Tottenham Hotspur FC',       'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 7,  'team': 'Newcastle United FC',        'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 8,  'team': 'Brighton & Hove Albion FC',  'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 9,  'team': 'Manchester United FC',       'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 10, 'team': 'Brentford FC',               'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 11, 'team': 'Fulham FC',                  'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 12, 'team': 'Nottingham Forest FC',       'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 13, 'team': 'Crystal Palace FC',          'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 14, 'team': 'Everton FC',                 'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 15, 'team': 'Sunderland AFC',             'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 16, 'team': 'AFC Bournemouth',            'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 17, 'team': 'Leeds United FC',            'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 18, 'team': 'Ipswich Town FC',            'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 19, 'team': 'Coventry City FC',           'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
            {'position': 20, 'team': 'Hull City AFC',              'played': 0, 'won': 0, 'drawn': 0, 'lost': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'points': 0, 'form': ''},
        ]

    def sync_actual_from_api(self, db, gameweeks: list = None) -> dict:
        """
        Fetch finished matches from the Football API and upsert into the actual table.
        Matches existing rows by (home_team, away_team, gameweek) — safe regardless of match_id source.
        When inserting a new Actual row, the canonical match_id is resolved in this priority:
          1. Existing Actual row's match_id (update path)
          2. Prediction table's match_id for the same (home, away, gw) — keeps alignment with saved predictions
          3. Football API's numeric match id
          4. Fallback: "{gw}_{home[:3]}_{away[:3]}"
        """
        from backend.database import Actual, Prediction

        if gameweeks is None:
            current = self.get_current_gameweek()
            gameweeks = list(range(max(1, current - 3), current + 2))

        updated = inserted = errors = 0

        for gw in gameweeks:
            try:
                matches = self.get_matches(gameweek=gw)
                for match in matches:
                    status = match.get('status', '')
                    if status not in ('FINISHED', 'COMPLETE', 'FT'):
                        continue

                    home   = match.get('home_team')
                    away   = match.get('away_team')
                    # Both field-name variants (_format_matches → home_score; fallback data → home_goals)
                    h_goals = match.get('home_goals') if match.get('home_goals') is not None else match.get('home_score')
                    a_goals = match.get('away_goals') if match.get('away_goals') is not None else match.get('away_score')

                    if not home or not away or h_goals is None or a_goals is None:
                        continue

                    h_goals, a_goals = int(h_goals), int(a_goals)
                    if h_goals > a_goals:   outcome = 'Home Win'
                    elif a_goals > h_goals: outcome = 'Away Win'
                    else:                   outcome = 'Draw'

                    match_date = None
                    try:
                        raw_date = match.get('date') or match.get('match_date')
                        if raw_date:
                            match_date = datetime.fromisoformat(str(raw_date).replace('Z', '+00:00'))
                    except Exception:
                        pass

                    try:
                        rec = db.query(Actual).filter(
                            Actual.season    == '2026-27',
                            Actual.home_team == home,
                            Actual.away_team == away,
                            Actual.gameweek  == gw,
                        ).first()

                        if rec:
                            rec.actual_home_goals = h_goals
                            rec.actual_away_goals = a_goals
                            rec.actual_outcome    = outcome
                            rec.status            = 'FINISHED'
                            rec.last_api_update   = datetime.utcnow()
                            if match_date:
                                rec.match_date = match_date
                            updated += 1
                        else:
                            # Resolve canonical match_id:
                            # prefer Prediction table's id (keeps frontend alignment)
                            pred_row = db.query(Prediction).filter(
                                Prediction.home_team == home,
                                Prediction.away_team == away,
                                Prediction.gameweek  == gw,
                            ).order_by(Prediction.created_at).first()

                            api_id = str(match.get('id', ''))
                            canonical_id = (
                                pred_row.match_id if pred_row and pred_row.match_id
                                else api_id
                                or f"{gw}_{home[:3]}_{away[:3]}"
                            )

                            db.add(Actual(
                                match_id          = canonical_id,
                                home_team         = home,
                                away_team         = away,
                                gameweek          = gw,
                                match_date        = match_date,
                                season            = '2026-27',
                                actual_home_goals = h_goals,
                                actual_away_goals = a_goals,
                                actual_outcome    = outcome,
                                status            = 'FINISHED',
                                last_api_update   = datetime.utcnow(),
                            ))
                            inserted += 1

                    except Exception as row_err:
                        print(f"  ⚠ sync_actual row error GW{gw} {home} vs {away}: {row_err}")
                        errors += 1

            except Exception as gw_err:
                print(f"  ⚠ sync_actual GW{gw} error: {gw_err}")
                errors += 1

        try:
            db.commit()
        except Exception as commit_err:
            db.rollback()
            print(f"  ⚠ sync_actual commit error: {commit_err}")

        return {'updated': updated, 'inserted': inserted, 'errors': errors}

    def get_standings_for_competition(self, competition_code: str) -> List[Dict]:
        """
        Fetch CURRENT-season standings for any football-data.org free-tier
        competition (PD=La Liga, SA=Serie A, BL1=Bundesliga, FL1=Ligue 1,
        CL=Champions League, PL=Premier League, ...).
        Cached in-memory for 10 min to stay within the free-tier rate limit.
        Returns a flat list of dicts; Champions League group tables include
        a 'group' key (e.g. 'GROUP_A'), league tables have 'group': None.
        """
        cache = self._standings_cache.get(competition_code)
        if cache and (datetime.utcnow() - cache['fetched_at']).total_seconds() < 600:
            return cache['data']

        try:
            url = f"{self.base_url}/competitions/{competition_code}/standings"
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                print(f"⚠️ get_standings_for_competition({competition_code}) → HTTP {response.status_code}")
                return cache['data'] if cache else []

            data = response.json()
            result = []
            for group in data.get('standings', []):
                if group.get('type') != 'TOTAL':
                    continue
                group_name = group.get('group')
                for entry in group.get('table', []):
                    result.append({
                        'position':        entry.get('position', 0),
                        'team':            entry.get('team', {}).get('name', ''),
                        'crest':           entry.get('team', {}).get('crest', ''),
                        'group':           group_name,
                        'played':          entry.get('playedGames', 0),
                        'won':             entry.get('won', 0),
                        'drawn':           entry.get('draw', 0),
                        'lost':            entry.get('lost', 0),
                        'goals_for':       entry.get('goalsFor', 0),
                        'goals_against':   entry.get('goalsAgainst', 0),
                        'goal_difference': entry.get('goalDifference', 0),
                        'points':          entry.get('points', 0),
                        'form':            entry.get('form', '') or '',
                    })
            self._standings_cache[competition_code] = {'data': result, 'fetched_at': datetime.utcnow()}
            return result
        except Exception as e:
            print(f"⚠️ get_standings_for_competition({competition_code}) error: {e}")
            return cache['data'] if cache else []

    def get_standings_for_season(self, season_year: int) -> List[Dict]:
        """
        Fetch the FINAL standings for a completed historical PL season.
        season_year is the START year (e.g. 2020 → 2020-21).
        Tries football-data.org API only (requires API key).
        Returns list of dicts with keys: position, team, played, won, drawn, lost,
        goals_for, goals_against, goal_difference, points.
        """
        season_label = f"{season_year}-{str(season_year + 1)[-2:]}"

        # Only football-data.org has reliable historical data for all PL seasons
        try:
            url = f"{self.base_url}/competitions/{self.competition_id}/standings"
            params = {'season': season_year}
            response = requests.get(url, headers=self.headers, params=params, timeout=10)

            if response.status_code == 200:
                data = response.json()
                standings = data.get('standings', [])
                if standings:
                    table = standings[0].get('table', [])
                    result = []
                    for entry in table:
                        result.append({
                            'position':       entry.get('position', 0),
                            'team':           entry.get('team', {}).get('name', ''),
                            'played':         entry.get('playedGames', 0),
                            'won':            entry.get('won', 0),
                            'drawn':          entry.get('draw', 0),
                            'lost':           entry.get('lost', 0),
                            'goals_for':      entry.get('goalsFor', 0),
                            'goals_against':  entry.get('goalsAgainst', 0),
                            'goal_difference': entry.get('goalDifference', 0),
                            'points':         entry.get('points', 0),
                        })
                    print(f"✅ Historical standings fetched for {season_label}: {len(result)} teams")
                    return result
            elif response.status_code == 400:
                print(f"⚠️ Season {season_year} not available on football-data.org (400)")
            elif response.status_code == 403:
                print(f"⚠️ API key tier does not cover season {season_year} (403)")
            elif response.status_code == 429:
                print(f"⚠️ Rate limited fetching {season_year} — wait and retry")
            else:
                print(f"⚠️ football-data.org returned {response.status_code} for season {season_year}")

        except Exception as e:
            print(f"⚠️ Error fetching historical standings for {season_year}: {e}")

        return []


# Create singleton instance
football_api = FootballAPI()
