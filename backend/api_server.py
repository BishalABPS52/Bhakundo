"""
Enhanced FastAPI Backend for Premier League Predictor 2026-27
Uses enhanced models with gameweek context and live standings
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict
import pickle
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import sys
import json
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import asyncio

# Import ML libraries (required for unpickling models)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from email.mime.multipart import MIMEMultipart
import asyncio

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import football API integration and ensemble predictor
from backend.football_api import football_api
from backend.ensemble_predictor import AlignmentEnsemble, format_prediction_with_confidence
from backend.database import (
    Prediction, Actual, Standing, Message,  # active 2026-27 season tables
    PLStandingsHistory,                     # historical final standings 2011-26
    init_db, get_db_session,
)
from backend.auth import verify_admin_credentials, verify_api_key, get_current_user

app = FastAPI(
    title="Premier League Predictor API 2026-27", 
    version="2.0.0",
    docs_url=None,  # Disable default docs
    redoc_url=None  # Disable default redoc
)

# ── Smart background sync ─────────────────────────────────────────────────────
# Runs every 5 min on match days (Fri–Mon 12:00–23:00 UTC) else every 30 min.
# After syncing results:
#   1. Update actual table (scores from FPL API)
#   2. Recompute standing table for current season
#   3. Write current GW back to config.json

def _is_likely_match_window() -> bool:
    """True when Premier League matches are most likely being played."""
    from datetime import timezone as tz
    now_utc = datetime.now(tz.utc)
    weekday = now_utc.weekday()   # 0=Mon … 6=Sun
    hour    = now_utc.hour
    # Matches typically Fri 19:00–22:00, Sat 11:00–23:00, Sun 13:00–22:00, Mon 19:00–22:00
    match_days = {4: (18, 23), 5: (11, 23), 6: (12, 23), 0: (18, 23)}
    if weekday in match_days:
        start, end = match_days[weekday]
        return start <= hour <= end
    return False


def _rebuild_current_standings(db, season: str = '2026-27'):
    """Recompute standings from finished actual rows and upsert into standing table."""
    from sqlalchemy import func as _f
    finished = db.query(Actual).filter(
        Actual.season == season, Actual.status == 'FINISHED'
    ).all()
    if not finished:
        return 0

    teams_26 = CURRENT_SEASON_TEAMS
    table = {t: dict(team=t, played=0, won=0, drawn=0, lost=0,
                     goals_for=0, goals_against=0, goal_difference=0,
                     points=0, form=[])
             for t in teams_26}

    for m in sorted(finished, key=lambda x: (x.gameweek or 0, x.match_date or datetime.min)):
        h, a   = m.home_team, m.away_team
        hg, ag = int(m.actual_home_goals or 0), int(m.actual_away_goals or 0)
        for team, gf, ga in [(h, hg, ag), (a, ag, hg)]:
            if team not in table:
                continue
            table[team]['played']       += 1
            table[team]['goals_for']    += gf
            table[team]['goals_against']+= ga
            if gf > ga:
                table[team]['won']   += 1; table[team]['points'] += 3
                table[team]['form'].append('W')
            elif gf < ga:
                table[team]['lost']  += 1; table[team]['form'].append('L')
            else:
                table[team]['drawn'] += 1; table[team]['points'] += 1
                table[team]['form'].append('D')

    for t in table.values():
        t['goal_difference'] = t['goals_for'] - t['goals_against']

    sorted_t = sorted(table.values(),
                      key=lambda x: (x['points'], x['goal_difference'], x['goals_for']),
                      reverse=True)

    current_gw = max((m.gameweek for m in finished if m.gameweek), default=1)

    # Upsert — delete old rows for this season/gw, insert fresh
    db.query(Standing).filter(Standing.season == season).delete()
    for pos, t in enumerate(sorted_t, 1):
        db.add(Standing(
            season=season, gameweek=current_gw, team=t['team'],
            position=pos, played=t['played'], won=t['won'],
            drawn=t['drawn'], lost=t['lost'],
            goals_for=t['goals_for'], goals_against=t['goals_against'],
            goal_difference=t['goal_difference'], points=t['points'],
            form=','.join(t['form'][-5:]),
            source='auto-computed',
            updated_at=datetime.utcnow(),
        ))
    db.commit()
    return current_gw


# ── Auto-pipeline state ────────────────────────────────────────────────────────
# Persisted to pipeline_state.json so retrains survive server restarts.
_PIPELINE_STATE_FILE = Path(__file__).parent.parent / 'required' / 'data' / 'pipeline_state.json'
_training_in_progress = False   # in-process guard (avoids concurrent retrains)

def _load_pipeline_state() -> dict:
    try:
        if _PIPELINE_STATE_FILE.exists():
            import json as _j
            return _j.loads(_PIPELINE_STATE_FILE.read_text())
    except Exception:
        pass
    return {'last_retrained_gw': 0, 'last_sync_time': None}

def _save_pipeline_state(state: dict):
    try:
        import json as _j
        _PIPELINE_STATE_FILE.write_text(_j.dumps(state, indent=2))
    except Exception as e:
        print(f"  ⚠ pipeline state save error: {e}")

def _gw_complete(db, season: str = '2026-27', gw: int = None) -> bool:
    """
    Returns True when a GW is 'complete':
    - All 10 matches FINISHED, OR
    - 9+ FINISHED and the remaining match's kickoff was >52 h ago (postponed).
    """
    from sqlalchemy import func as _sf
    if gw is None:
        return False
    rows = db.query(Actual).filter(
        Actual.season == season, Actual.gameweek == gw
    ).all()
    if not rows:
        return False
    finished = sum(1 for r in rows if r.status == 'FINISHED')
    if finished >= 10:
        return True
    if finished >= 9:
        # Check if the unplayed match kickoff was long ago (likely postponed)
        from datetime import timezone as _tz
        unplayed = [r for r in rows if r.status != 'FINISHED' and r.match_date]
        if unplayed:
            oldest_kick = min(r.match_date for r in unplayed)
            if oldest_kick.tzinfo is None:
                oldest_kick = oldest_kick.replace(tzinfo=_tz.utc)
            age_hours = (datetime.now(_tz.utc) - oldest_kick).total_seconds() / 3600
            return age_hours > 52
    return False

def _update_training_csv(db, season: str = '2026-27'):
    """Write completed 2026-27 matches to the training CSV so the model can learn from them."""
    import pandas as _pd
    finished = db.query(Actual).filter(
        Actual.season == season, Actual.status == 'FINISHED'
    ).order_by(Actual.gameweek, Actual.match_date).all()
    if not finished:
        return 0

    raw_dir = Path(__file__).parent.parent / 'required' / 'data' / 'raw' / 'pl'
    rows = []
    for m in finished:
        hg = int(m.actual_home_goals or 0)
        ag = int(m.actual_away_goals or 0)
        rows.append({
            'match_id':   m.match_id,
            'season':     season,
            'gameweek':   m.gameweek,
            'match_date': m.match_date.isoformat() if m.match_date else None,
            'home_team':  m.home_team,
            'away_team':  m.away_team,
            'home_goals': hg,
            'away_goals': ag,
            'status':     'FINISHED',
            'result':     'H' if hg > ag else ('A' if ag > hg else 'D'),
        })
    out = raw_dir / f'pl_{season.replace("-","_")}_completed_matches.csv'
    _pd.DataFrame(rows).to_csv(out, index=False)
    print(f"   ✓ Saved {len(rows)} {season} matches → {out.name}")
    return len(rows)

def _reload_models():
    """Hot-reload model pkl files into the global variables after retraining."""
    global base_model, base_weights, base_meta_learner, base_scaler, base_features
    global score_model_home, score_model_away, score_scaler, score_features
    global score_ensemble_weights, lineup_model, lineup_scaler, lineup_features
    try:
        models_dir = Path(__file__).parent.parent / 'required' / 'data' / 'models'
        ens  = joblib.load(models_dir / 'pl_ensemble_model.pkl')
        scr  = joblib.load(models_dir / 'pl_score_model.pkl')
        lin  = joblib.load(models_dir / 'pl_lineup_model.pkl')

        base_model        = ens['models']
        base_weights      = ens.get('weights', [1/len(ens['models'])] * len(ens['models']))
        base_meta_learner = ens.get('meta_learner')
        base_scaler       = ens['scaler']
        base_features     = ens['feature_columns']

        score_model_home     = scr['home_models']
        score_model_away     = scr['away_models']
        score_scaler         = scr['scaler']
        score_features       = scr['feature_columns']
        n_sc = len(score_model_home)
        score_ensemble_weights = [1.0 / n_sc] * n_sc

        lineup_model    = lin['model']
        lineup_scaler   = lin['scaler']
        lineup_features = lin['feature_columns']

        ts = ens.get('trained_at', '?')
        print(f"   ✓ Models hot-reloaded (trained_at={ts})")
    except Exception as e:
        print(f"   ⚠ Model reload error: {e}")


async def periodic_result_updater():
    """
    Smart background sync + auto-train pipeline:
    • Every 5 min on match days  (Fri–Mon evenings UTC)
    • Every 30 min otherwise
    Each cycle:
      1. Sync FPL results → actual table
      2. Rebuild standing table
      3. Refresh GW in config.json
      4. If a new GW just completed → update CSV + retrain model + hot-reload
    """
    global _training_in_progress
    while True:
        try:
            print("🔄 [AUTO-SYNC] Syncing match results…")
            db = get_db_session()

            # Step 1 — sync results
            result = football_api.sync_actual_from_api(db)
            print(f"   ✓ actual  updated={result['updated']} inserted={result['inserted']}")

            # Step 2 — rebuild standings
            current_gw = _rebuild_current_standings(db, '2026-27')
            if current_gw:
                print(f"   ✓ standings rebuilt GW{current_gw}")

            # Step 3 — update config GW
            fpl_gw = football_api.get_current_gameweek()
            print(f"   ✓ current GW = {fpl_gw}")

            # Step 4 — auto-retrain if a new GW completed
            state = _load_pipeline_state()
            last_trained = state.get('last_retrained_gw', 0)

            if not _training_in_progress:
                # Find the highest completed GW we haven't yet trained on
                new_complete_gw = None
                for gw in range((last_trained + 1), (fpl_gw or 38) + 1):
                    if _gw_complete(db, '2026-27', gw):
                        new_complete_gw = gw

                if new_complete_gw:
                    print(f"🚀 [AUTO-TRAIN] GW{new_complete_gw} complete — starting retrain")
                    _training_in_progress = True
                    _update_training_csv(db, '2026-27')
                    db.close()

                    # Run training as async subprocess (non-blocking)
                    train_script = Path(__file__).parent / 'scripts' / 'train_whole_model.py'
                    proc = await asyncio.create_subprocess_exec(
                        'python3', str(train_script),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=str(Path(__file__).parent.parent)
                    )
                    stdout, stderr = await proc.communicate()
                    if proc.returncode == 0:
                        print(f"   ✓ Model retrained for GW{new_complete_gw}")
                        _reload_models()
                        state['last_retrained_gw'] = new_complete_gw
                        state['last_sync_time']    = datetime.utcnow().isoformat()
                        _save_pipeline_state(state)
                    else:
                        err = (stderr or b'').decode()[-300:]
                        print(f"   ⚠ Training failed: {err}")
                    _training_in_progress = False
                else:
                    db.close()
            else:
                print("   ℹ Training already in progress — skipping")
                db.close()

        except Exception as e:
            _training_in_progress = False
            print(f"   ⚠ [AUTO-PIPELINE] error: {e}")

        sleep_secs = 300 if _is_likely_match_window() else 1800
        await asyncio.sleep(sleep_secs)

# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    """Initialize database tables on startup and start background tasks"""
    try:
        init_db()
        print("✓ Database initialized successfully")
    except Exception as e:
        print(f"⚠ Database initialization warning: {e}")
        print("  Predictions will work without database, but history won't be saved")
    
    # Start background result updater
    asyncio.create_task(periodic_result_updater())
    print("✓ Started automatic result updater (runs every hour)")

# CORS middleware - Allow multiple frontend URLs with fallback support
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "https://bhakundo.vercel.app",
        "https://bhakundo-frontend.vercel.app",
        "https://bhakundo.bishalshrestha52.com.np",
        "https://*.vercel.app",  # All Vercel deployments
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Premier League 2026-27 Teams
CURRENT_SEASON_TEAMS = [
    "Arsenal FC",
    "Aston Villa FC",
    "AFC Bournemouth",
    "Brentford FC",
    "Brighton & Hove Albion FC",
    "Chelsea FC",
    "Coventry City FC",  # Promoted
    "Crystal Palace FC",
    "Everton FC",
    "Fulham FC",
    "Hull City AFC",  # Promoted
    "Ipswich Town FC",
    "Leeds United FC",
    "Liverpool FC",
    "Manchester City FC",
    "Manchester United FC",
    "Newcastle United FC",
    "Nottingham Forest FC",
    "Sunderland AFC",
    "Tottenham Hotspur FC",
]

# Load optimized models from latest training
try:
    # Determine base path (works for both local and Render deployment)
    base_path = Path(__file__).resolve().parent.parent
    models_dir = base_path / 'required' / 'data' / 'models'
    
    # Load ensemble model (XGBoost + LightGBM weighted ensemble)
    ensemble_data = joblib.load(models_dir / 'pl_ensemble_model.pkl')
    base_model   = ensemble_data['models']   # [xgb, lgbm] or [xgb, lgbm, cat]
    # v4 uses OOF meta_learner; v3 used simple weights — support both
    base_weights = ensemble_data.get('weights')
    if base_weights is None:
        n = len(base_model)
        base_weights = [1.0 / n] * n
    base_meta_learner = ensemble_data.get('meta_learner')  # None for v3
    base_scaler       = ensemble_data['scaler']
    base_features     = ensemble_data['feature_columns']
    base_label_mapping = ensemble_data.get('reverse_mapping', {0: 'Home Win', 1: 'Draw', 2: 'Away Win'})
    base_accuracies    = ensemble_data.get('accuracies', {})
    
    # Load score prediction model (XGBoost + LightGBM regression ensemble)
    score_model_data = joblib.load(models_dir / 'pl_score_model.pkl')
    score_model_home     = score_model_data['home_models']
    score_model_away     = score_model_data['away_models']
    score_scaler         = score_model_data['scaler']
    score_features       = score_model_data['feature_columns']
    score_max_goals      = score_model_data.get('max_goals', 9)
    score_mae_home       = score_model_data.get('mae_home', 0.5)
    score_mae_away       = score_model_data.get('mae_away', 0.5)
    score_is_ensemble    = True
    n_score = len(score_model_home)
    score_ensemble_weights = [1.0 / n_score] * n_score  # equal weight for all models
    
    # Load lineup model
    lineup_data = joblib.load(models_dir / 'pl_lineup_model.pkl')
    lineup_model = lineup_data['model']
    lineup_scaler = lineup_data['scaler']
    lineup_features = lineup_data['feature_columns']
    lineup_label_mapping = lineup_data.get('reverse_mapping', {0: 'Home Win', 1: 'Draw', 2: 'Away Win'})
    
    n_models = len(base_model)
    model_names = ensemble_data.get('model_names', ['XGBoost','LightGBM','CatBoost'][:n_models])
    print(f"✅ Ensemble models loaded: {', '.join(model_names)}")
    print(f"📊 Outcome features: {len(base_features)}  Score features: {len(score_features)}")
    if base_meta_learner:
        print(f"🔀 Stacking meta-learner: {type(base_meta_learner).__name__}")
    if base_accuracies:
        print(f"🎯 Ensemble accuracy: {base_accuracies.get('ensemble', 0):.4f}")
    print(f"⚽ Score MAE — home: {score_mae_home:.3f}  away: {score_mae_away:.3f}")
    
    # Initialize ensemble predictor
    ensemble = AlignmentEnsemble()
    print("🤝 Alignment ensemble initialized")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise

# Load match data and enhanced features
# NOTE: pl_2010_2026_train_data.csv is the FULL 2010-11→2025-26 history (6,081
# matches) that the v4 model was actually trained on — pl_all_seasons_combined.csv
# only has ~1,050 recent rows and produces wildly different ELO/form features.
matches_df = pd.read_csv(base_path / 'required' / 'data' / 'raw' / 'pl' / 'pl_2010_2026_train_data.csv')

# Merge in Championship history for promoted teams (Coventry, Hull, etc.) —
# their top-flight-only record is too short for the 5-match feature window.
_promoted_hist_path = base_path / 'required' / 'data' / 'raw' / 'pl' / 'promoted_teams_history.csv'
if _promoted_hist_path.exists():
    _promoted = pd.read_csv(_promoted_hist_path)
    _promoted['match_date'] = pd.to_datetime(
        _promoted['match_date'], format='mixed', dayfirst=True, utc=True, errors='coerce'
    ).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    matches_df = pd.concat([matches_df, _promoted], ignore_index=True)

_current_path = base_path / 'required' / 'data' / 'raw' / 'pl' / 'pl_2026_27_completed_matches.csv'
if _current_path.exists():
    matches_df = pd.concat([matches_df, pd.read_csv(_current_path)], ignore_index=True)

matches_df['match_date'] = pd.to_datetime(matches_df['match_date'], format='mixed', utc=True, errors='coerce')
matches_df = matches_df[matches_df['status'].str.upper().isin(['FINISHED', 'COMPLETE'])].copy()

# Drop rows with NaN goals
matches_df = matches_df.dropna(subset=['home_goals', 'away_goals']).copy()

# Convert goals to integers
matches_df['home_goals'] = matches_df['home_goals'].astype(int)
matches_df['away_goals'] = matches_df['away_goals'].astype(int)

# Chronological order is required — v4 feature windows (_v4_attack_defense's
# .tail(window)) rely on row order, not a per-call sort, to find recent form.
matches_df = matches_df.dropna(subset=['match_date']).sort_values('match_date').reset_index(drop=True)

# Load player availability
try:
    availability_df = pd.read_csv(base_path / 'required' / 'data' / 'raw' / 'pl' / 'player_data' / 'team_availability_impact.csv')
    if 'team_name' in availability_df.columns:
        availability_df = availability_df.rename(columns={'team_name': 'team'})
    if 'top_11_availability_rate' in availability_df.columns:
        availability_df['availability_rate'] = availability_df['top_11_availability_rate']
    if 'squad_depth_score' in availability_df.columns:
        availability_df['squad_depth'] = availability_df['squad_depth_score']
except:
    # Default availability
    availability_df = pd.DataFrame({
        'team': CURRENT_SEASON_TEAMS,
        'availability_rate': [0.85] * len(CURRENT_SEASON_TEAMS),
        'key_players_out': [0] * len(CURRENT_SEASON_TEAMS),
        'squad_depth': [0.7] * len(CURRENT_SEASON_TEAMS)
    })


class PredictionRequest(BaseModel):
    home_team: str
    away_team: str
    gameweek: Optional[int] = None
    home_formation: Optional[str] = None
    away_formation: Optional[str] = None
    match_id: Optional[str] = None  # Match ID from football API


class StandingsEntry(BaseModel):
    position: int
    team: str
    played: int
    won: int
    drawn: int
    lost: int
    goals_for: int
    goals_against: int
    goal_difference: int
    points: int
    form: List[str]  # Last 5 results: W, D, L


def calculate_current_standings() -> List[StandingsEntry]:
    """
    Get current 2026-27 standings.
    Priority:
    1. actual DB table  (live results, always correct season)
    2. standing DB table (pre-computed snapshot)
    3. football-data.org API  (only if returns sane 2026-27 data)
    """
    # ── STEP 1: Build from actual table (most up-to-date, correct season) ──────
    try:
        db1 = get_db_session()
        finished_rows = (
            db1.query(Actual)
            .filter(Actual.season == '2026-27', Actual.status == 'FINISHED')
            .all()
        )
        db1.close()

        if finished_rows:
            table: dict = {t: dict(team=t, played=0, won=0, drawn=0, lost=0,
                                    goals_for=0, goals_against=0, goal_difference=0,
                                    points=0, form=[])
                           for t in CURRENT_SEASON_TEAMS}

            for m in sorted(finished_rows,
                            key=lambda x: (x.gameweek or 0, x.match_date or datetime.min)):
                for team, gf, ga in [
                    (m.home_team, int(m.actual_home_goals or 0), int(m.actual_away_goals or 0)),
                    (m.away_team, int(m.actual_away_goals or 0), int(m.actual_home_goals or 0)),
                ]:
                    if team not in table:
                        continue
                    table[team]['played']        += 1
                    table[team]['goals_for']     += gf
                    table[team]['goals_against'] += ga
                    if gf > ga:
                        table[team]['won']   += 1; table[team]['points'] += 3
                        table[team]['form'].append('W')
                    elif gf < ga:
                        table[team]['lost']  += 1; table[team]['form'].append('L')
                    else:
                        table[team]['drawn'] += 1; table[team]['points'] += 1
                        table[team]['form'].append('D')

            for t in table.values():
                t['goal_difference'] = t['goals_for'] - t['goals_against']

            sorted_t = sorted(table.values(),
                              key=lambda x: (x['points'], x['goal_difference'], x['goals_for']),
                              reverse=True)
            result = [
                StandingsEntry(
                    position=i, team=t['team'], played=t['played'],
                    won=t['won'], drawn=t['drawn'], lost=t['lost'],
                    goals_for=t['goals_for'], goals_against=t['goals_against'],
                    goal_difference=t['goal_difference'], points=t['points'],
                    form=t['form'][-5:],
                )
                for i, t in enumerate(sorted_t, 1)
            ]
            print(f"✅ [STANDINGS] Built from {len(finished_rows)} finished 2026-27 matches")
            return result
        print("⚠️ [STANDINGS] No finished 2026-27 matches yet — returning pre-season table")
        # Pre-season: return alphabetical roster with all zeros
        return [
            StandingsEntry(position=i, team=t, played=0, won=0, drawn=0, lost=0,
                           goals_for=0, goals_against=0, goal_difference=0, points=0, form=[])
            for i, t in enumerate(sorted(CURRENT_SEASON_TEAMS), 1)
        ]
    except Exception as e:
        print(f"⚠️ [STANDINGS] actual-table error: {e}")

    # ── STEP 2: standing table snapshot (fast fallback) ────────────────────────
    try:
        db2 = get_db_session()
        from sqlalchemy import func as sa_func2
        latest_gw = (
            db2.query(sa_func2.max(Standing.gameweek))
            .filter(Standing.season == '2026-27')
            .scalar()
        )
        if latest_gw is not None:
            rows = (
                db2.query(Standing)
                .filter(Standing.season == '2026-27', Standing.gameweek == latest_gw)
                .order_by(Standing.position)
                .all()
            )
            db2.close()
            if rows:
                result = []
                for row in rows:
                    form_raw = row.form or ''
                    form = [x.strip() for x in form_raw.split(',') if x.strip() in {'W','D','L'}]
                    result.append(StandingsEntry(
                        position=row.position, team=row.team, played=row.played,
                        won=row.won, drawn=row.drawn, lost=row.lost,
                        goals_for=row.goals_for, goals_against=row.goals_against,
                        goal_difference=row.goal_difference, points=row.points,
                        form=form[-5:]
                    ))
                print(f"✅ [STANDINGS] DB snapshot GW{latest_gw}")
                return result
        db2.close()
    except Exception as e:
        print(f"⚠️ [STANDINGS] standing-table error: {e}")

    # ── STEP 3: External API — only accept if data looks like 2026-27 ──────────
    try:
        api_rows = football_api.get_standings()
        if api_rows:
            max_played = max((r.get('played', r.get('playedGames', 0)) or 0) for r in api_rows)
            if max_played >= 38:
                # Stale — football-data.org is returning last season's final table
                print(f"⚠️ [STANDINGS] API returned stale data (played={max_played}), ignoring")
            else:
                result = []
                for row in api_rows:
                    form_raw = row.get('form', [])
                    if isinstance(form_raw, str):
                        form = [x.strip() for x in form_raw.split(',') if x.strip() in {'W','D','L'}]
                    elif isinstance(form_raw, list):
                        form = [str(x).strip() for x in form_raw if str(x).strip() in {'W','D','L'}]
                    else:
                        form = []
                    result.append(StandingsEntry(
                        position=int(row.get('position') or 0),
                        team=row.get('team',''),
                        played=int(row.get('played') or 0),
                        won=int(row.get('won') or 0),
                        drawn=int(row.get('drawn') or row.get('draw') or 0),
                        lost=int(row.get('lost') or 0),
                        goals_for=int(row.get('gf', row.get('goals_for', row.get('goalsFor', 0))) or 0),
                        goals_against=int(row.get('ga', row.get('goals_against', row.get('goalsAgainst', 0))) or 0),
                        goal_difference=int(row.get('gd', row.get('goal_difference', row.get('goalDifference', 0))) or 0),
                        points=int(row.get('points') or 0),
                        form=form[-5:]
                    ))
                if result:
                    print(f"✅ [STANDINGS] External API: {len(result)} teams")
                    return sorted(result, key=lambda x: x.position)
    except Exception as e:
        print(f"⚠️ [STANDINGS] external API error: {e}")

    print("❌ [STANDINGS] All methods failed")
    return []


def fill_missing_score_features(features: dict) -> dict:
    """
    Map v3 feature names → score-model feature names and fill in any gaps.
    Call this before running the score model so all score_features columns exist.
    """
    f = features.copy()
    LEAGUE_AVG = 1.5

    # ── ELO (estimated from standings position) ─────────────────────────────
    home_pos = f.get('home_position', 10)
    away_pos = f.get('away_position', 10)
    h_elo = 1500 - (home_pos - 1) * 28
    a_elo = 1500 - (away_pos - 1) * 28
    f.setdefault('home_elo', h_elo)
    f.setdefault('away_elo', a_elo)
    f.setdefault('elo_diff', h_elo - a_elo)
    f.setdefault('elo_ratio', h_elo / max(a_elo, 1))
    h_elo_win_prob = 1 / (1 + 10 ** ((a_elo - h_elo) / 400))
    f.setdefault('home_elo_win_prob', h_elo_win_prob)
    f.setdefault('away_elo_win_prob', 1 - h_elo_win_prob)
    f.setdefault('elo_momentum_home', f['home_elo'] * f.get('home_form_points_l5', 7) / 15.0)

    # ── Attack / defense strength ────────────────────────────────────────────
    h_goals     = f.get('home_venue_goals',     LEAGUE_AVG)
    h_conceded  = f.get('home_venue_conceded',  LEAGUE_AVG)
    a_goals     = f.get('away_venue_goals',     LEAGUE_AVG)
    a_conceded  = f.get('away_venue_conceded',  LEAGUE_AVG)
    f.setdefault('home_attack_strength',  h_goals    / LEAGUE_AVG)
    f.setdefault('home_defense_strength', h_conceded / LEAGUE_AVG)
    f.setdefault('away_attack_strength',  a_goals    / LEAGUE_AVG)
    f.setdefault('away_defense_strength', a_conceded / LEAGUE_AVG)
    f.setdefault('home_avg_goals_scored',    h_goals)
    f.setdefault('home_avg_goals_conceded',  h_conceded)
    f.setdefault('away_avg_goals_scored',    a_goals)
    f.setdefault('away_avg_goals_conceded',  a_conceded)
    f.setdefault('home_goal_difference',  f.get('home_gd', 0) / 10.0)
    f.setdefault('away_goal_difference',  f.get('away_gd', 0) / 10.0)
    f.setdefault('home_win_rate',       f.get('home_form_win_rate_l5', 0.33))
    f.setdefault('away_win_rate',       f.get('away_form_win_rate_l5', 0.33))
    f.setdefault('home_points_per_game', f.get('home_venue_ppg', 1.5))
    f.setdefault('away_points_per_game', f.get('away_venue_ppg', 1.0))

    # ── Last-5 overall ───────────────────────────────────────────────────────
    def _last5(pref):
        pts   = f.get(f'{pref}_form_points_l5', 7)
        goals = f.get(f'{pref}_form_goals_l5',    1.5) * 5
        conc  = f.get(f'{pref}_form_conceded_l5', 1.5) * 5
        wins  = f.get(f'{pref}_form_wins_l5',     2)
        draws = max(0, int(pts - wins * 3))
        losses= max(0, 5 - wins - draws)
        cs    = f.get(f'{pref}_form_clean_sheets_l5', 1)
        f.setdefault(f'{pref}_last5_overall_points',         pts)
        f.setdefault(f'{pref}_last5_overall_goals_scored',   goals)
        f.setdefault(f'{pref}_last5_overall_goals_conceded', conc)
        f.setdefault(f'{pref}_last5_overall_wins',           wins)
        f.setdefault(f'{pref}_last5_overall_draws',          draws)
        f.setdefault(f'{pref}_last5_overall_losses',         losses)
        f.setdefault(f'{pref}_last5_overall_clean_sheets',   cs)
    _last5('home')
    _last5('away')

    # ── Last-5 venue-specific ────────────────────────────────────────────────
    h_vwr  = f.get('home_venue_win_rate', 0.4)
    h_vcs  = f.get('home_venue_clean_sheets', 0.25)
    hw     = int(h_vwr * 5)
    hd     = max(0, 5 - hw - 2)
    hl     = max(0, 5 - hw - hd)
    f.setdefault('home_last5_home_points',          f.get('home_venue_ppg', 1.5) * 5)
    f.setdefault('home_last5_home_goals_scored',    h_goals * 5)
    f.setdefault('home_last5_home_goals_conceded',  h_conceded * 5)
    f.setdefault('home_last5_home_wins',            hw)
    f.setdefault('home_last5_home_draws',           hd)
    f.setdefault('home_last5_home_losses',          hl)
    f.setdefault('home_last5_home_clean_sheets',    int(h_vcs * 5))

    a_vwr  = f.get('away_venue_win_rate', 0.25)
    a_vcs  = f.get('away_venue_clean_sheets', 0.15)
    aw     = int(a_vwr * 5)
    ad     = max(0, 5 - aw - 2)
    al     = max(0, 5 - aw - ad)
    f.setdefault('away_last5_away_points',          f.get('away_venue_ppg', 1.0) * 5)
    f.setdefault('away_last5_away_goals_scored',    a_goals * 5)
    f.setdefault('away_last5_away_goals_conceded',  a_conceded * 5)
    f.setdefault('away_last5_away_wins',            aw)
    f.setdefault('away_last5_away_draws',           ad)
    f.setdefault('away_last5_away_losses',          al)
    f.setdefault('away_last5_away_clean_sheets',    int(a_vcs * 5))

    # ── Derived matchup features ─────────────────────────────────────────────
    f.setdefault('home_attack_vs_away_defense',
                 f['home_attack_strength'] / max(f['away_defense_strength'], 0.1))
    f.setdefault('away_attack_vs_home_defense',
                 f['away_attack_strength'] / max(f['home_defense_strength'], 0.1))
    f.setdefault('home_xg_estimate', f['home_attack_strength'] * LEAGUE_AVG)
    f.setdefault('away_xg_estimate', f['away_attack_strength'] * LEAGUE_AVG)
    f.setdefault('home_goal_diff_last5',
                 f.get('home_form_goals_l5', LEAGUE_AVG) - f.get('home_form_conceded_l5', LEAGUE_AVG))
    f.setdefault('away_goal_diff_last5',
                 f.get('away_form_goals_l5', LEAGUE_AVG) - f.get('away_form_conceded_l5', LEAGUE_AVG))
    f.setdefault('home_win_streak', min(f.get('home_form_wins_l5', 2), 5))
    f.setdefault('away_win_streak', min(f.get('away_form_wins_l5', 1), 5))
    f.setdefault('home_unbeaten_last5',
                 min(f.get('home_form_wins_l5', 2) + f.get('home_last5_overall_draws', 1), 5))
    f.setdefault('away_unbeaten_last5',
                 min(f.get('away_form_wins_l5', 2) + f.get('away_last5_overall_draws', 1), 5))
    f.setdefault('home_scoring_form',
                 f.get('home_form_goals_l5', LEAGUE_AVG) / max(f.get('away_form_conceded_l5', LEAGUE_AVG), 0.1))
    f.setdefault('away_scoring_form',
                 f.get('away_form_goals_l5', LEAGUE_AVG) / max(f.get('home_form_conceded_l5', LEAGUE_AVG), 0.1))
    f.setdefault('home_defensive_form', 1 / max(f.get('home_form_conceded_l5', LEAGUE_AVG), 0.1))
    f.setdefault('away_defensive_form', 1 / max(f.get('away_form_conceded_l5', LEAGUE_AVG), 0.1))

    # ── Venue stats ──────────────────────────────────────────────────────────
    f.setdefault('home_home_win_rate',    f.get('home_venue_win_rate',  0.4))
    f.setdefault('home_home_goals_avg',   h_goals)
    f.setdefault('home_home_conceded_avg', h_conceded)
    f.setdefault('away_away_loss_rate',   1 - f.get('away_venue_win_rate', 0.25))
    f.setdefault('away_away_goals_avg',   a_goals)
    f.setdefault('away_away_conceded_avg', a_conceded)
    f.setdefault('venue_advantage',
                 f['home_home_win_rate'] - (1 - f['away_away_loss_rate']) + 0.1)
    f.setdefault('venue_goal_diff', h_goals - a_conceded)

    # ── Rolling PPG & differentials ──────────────────────────────────────────
    h_ppg = f.get('home_form_points_l5', 7) / 5
    a_ppg = f.get('away_form_points_l5', 5) / 5
    f.setdefault('home_rolling_ppg',           h_ppg)
    f.setdefault('away_rolling_ppg',           a_ppg)
    f.setdefault('home_rolling_goals_for',     f.get('home_form_goals_l5',    LEAGUE_AVG))
    f.setdefault('away_rolling_goals_for',     f.get('away_form_goals_l5',    LEAGUE_AVG))
    f.setdefault('home_rolling_goals_against', f.get('home_form_conceded_l5', LEAGUE_AVG))
    f.setdefault('away_rolling_goals_against', f.get('away_form_conceded_l5', LEAGUE_AVG))
    f.setdefault('ppg_diff',           h_ppg - a_ppg)
    f.setdefault('goals_for_diff',
                 f['home_rolling_goals_for']  - f['away_rolling_goals_for'])
    f.setdefault('goals_against_diff',
                 f['home_rolling_goals_against'] - f['away_rolling_goals_against'])
    f.setdefault('overall_strength_diff',
                 f['home_attack_strength'] - f['away_defense_strength'])
    f.setdefault('form_diff',
                 f.get('home_form_points_l5', 7) - f.get('away_form_points_l5', 5))
    f.setdefault('momentum_score', (h_ppg - a_ppg) * 0.5)

    # ── Clean-sheet rates ────────────────────────────────────────────────────
    f.setdefault('home_clean_sheets_rate',  f.get('home_venue_clean_sheets', 0.25))
    f.setdefault('away_clean_sheets_rate',  f.get('away_venue_clean_sheets', 0.15))
    f.setdefault('home_clean_sheets_home',  f['home_last5_home_clean_sheets'] / 5)
    f.setdefault('away_clean_sheets_away',  f['away_last5_away_clean_sheets'] / 5)
    f.setdefault('home_defensive_solidity', f['home_clean_sheets_rate'])
    f.setdefault('away_defensive_solidity', f['away_clean_sheets_rate'])

    # ── Ratio / composite features ───────────────────────────────────────────
    f.setdefault('total_expected_goals',
                 f['home_xg_estimate'] + f['away_xg_estimate'])
    f.setdefault('expected_goal_ratio',
                 f['home_xg_estimate'] / max(f['away_xg_estimate'], 0.1))
    f.setdefault('strength_ratio',
                 f['home_attack_strength'] / max(f['away_defense_strength'], 0.1))
    f.setdefault('defense_ratio',
                 f['home_defense_strength'] / max(f['away_attack_strength'], 0.1))
    f.setdefault('win_rate_diff', f['home_win_rate'] - f['away_win_rate'])
    q_home = f['home_attack_strength'] + (1 - f['home_defense_strength'])
    q_away = f['away_attack_strength'] + (1 - f['away_defense_strength'])
    f.setdefault('quality_differential',         q_home - q_away)
    f.setdefault('reverse_quality_differential', q_away - q_home)
    f.setdefault('expected_home_xg_strength',
                 f['home_xg_estimate'] * f['home_attack_strength'])
    f.setdefault('expected_away_xg_strength',
                 f['away_xg_estimate'] * f['away_attack_strength'])

    # ── Rest / days ──────────────────────────────────────────────────────────
    f.setdefault('home_days_since_last_match', 7)
    f.setdefault('away_days_since_last_match', 7)
    f.setdefault('rest_differential', 0)

    return f


def calculate_team_features(team: str, opponent: str, is_home: bool, gameweek: int = None) -> Dict:
    """Calculate comprehensive team features for prediction"""
    
def get_team_form(team: str, up_to_gameweek: int = None) -> List[str]:
    """Get last 5 matches form for a team (W/D/L)"""
    current_season = matches_df[matches_df['season'] == '2026-27'].copy()
    
    # Filter matches up to the specified gameweek if provided
    if up_to_gameweek:
        current_season = current_season[current_season['gameweek'] < up_to_gameweek]
    
    team_matches = current_season[
        (current_season['home_team'] == team) | (current_season['away_team'] == team)
    ].sort_values('match_date')
    
    form = []
    for _, match in team_matches.iterrows():
        if match['home_team'] == team:
            gf, ga = match['home_goals'], match['away_goals']
        else:
            gf, ga = match['away_goals'], match['home_goals']
        
        if gf > ga:
            form.append('W')
        elif gf == ga:
            form.append('D')
        else:
            form.append('L')
    
    return form[-5:]  # Last 5 matches


# ══════════════════════════════════════════════════════════════════════════
# v4 feature engineering — ported verbatim from scripts/preview_gw1_gw2.py
# so live /predict produces the EXACT same 162 columns the v4 model was
# trained on (ELO, rolling f5/f10/f3 windows, attack/defense, H2H, lambdas).
# The legacy calculate_team_features() below only feeds display stats now.
# ══════════════════════════════════════════════════════════════════════════
V4_PROMOTED_TEAMS = {'Coventry City FC', 'Hull City AFC', 'Ipswich Town FC'}

def _v4_form(team, hist, n, venue='all'):
    if venue == 'home':
        tm = hist[hist['home_team'] == team].copy(); tm['gf'] = tm['home_goals']; tm['ga'] = tm['away_goals']
    elif venue == 'away':
        tm = hist[hist['away_team'] == team].copy(); tm['gf'] = tm['away_goals']; tm['ga'] = tm['home_goals']
    else:
        h = hist[hist['home_team'] == team].copy(); h['gf'] = h['home_goals']; h['ga'] = h['away_goals']
        a = hist[hist['away_team'] == team].copy(); a['gf'] = a['away_goals']; a['ga'] = a['home_goals']
        tm = pd.concat([h, a])
    tm = tm.sort_values('match_date').tail(n)
    if len(tm) == 0:
        return {'pts': 0, 'ppg': 0, 'gf': 0, 'ga': 0, 'gd': 0, 'wins': 0, 'draws': 0, 'losses': 0,
                'cs': 0, 'btts': 0, 'o25': 0, 'avg_gf': 0, 'avg_ga': 0, 'n': 0}
    tm = tm.copy()
    tm['W'] = (tm['gf'] > tm['ga']).astype(int); tm['D'] = (tm['gf'] == tm['ga']).astype(int); tm['L'] = (tm['gf'] < tm['ga']).astype(int)
    tm['pts_m'] = tm['W'] * 3 + tm['D']
    gf = int(tm['gf'].sum()); ga = int(tm['ga'].sum())
    return {'pts': int(tm['pts_m'].sum()), 'ppg': float(tm['pts_m'].mean()),
            'gf': gf, 'ga': ga, 'gd': gf - ga,
            'wins': int(tm['W'].sum()), 'draws': int(tm['D'].sum()), 'losses': int(tm['L'].sum()),
            'cs': int((tm['ga'] == 0).sum()), 'btts': int(((tm['gf'] > 0) & (tm['ga'] > 0)).sum()),
            'o25': int(((tm['gf'] + tm['ga']) > 2.5).sum()),
            'avg_gf': gf / len(tm), 'avg_ga': ga / len(tm), 'n': len(tm)}


def _v4_attack_defense(team, hist, role='home', window=10):
    if role == 'home':
        scored = hist[hist['home_team'] == team]['home_goals'].tail(window)
        conceded = hist[hist['home_team'] == team]['away_goals'].tail(window)
    else:
        scored = hist[hist['away_team'] == team]['away_goals'].tail(window)
        conceded = hist[hist['away_team'] == team]['home_goals'].tail(window)
    lg = (hist['home_goals'].mean() if role == 'home' else hist['away_goals'].mean()) if len(hist) > 0 else 1.3
    atk = scored.mean() if len(scored) > 0 else lg
    dfs = conceded.mean() if len(conceded) > 0 else lg
    return atk / max(lg, 0.1), dfs / max(lg, 0.1)


def _v4_h2h(home, away, hist, n=5):
    mask = (((hist['home_team'] == home) & (hist['away_team'] == away)) | ((hist['home_team'] == away) & (hist['away_team'] == home)))
    m = hist[mask].tail(n)
    if len(m) == 0:
        return {'h2h_n': 0, 'h2h_hw': 0, 'h2h_aw': 0, 'h2h_d': 0, 'h2h_hwr': 0.45, 'h2h_avg_g': 2.7}
    hw = ad = dr = 0; goals = []
    for _, r in m.iterrows():
        hg, ag = (r['home_goals'], r['away_goals']) if r['home_team'] == home else (r['away_goals'], r['home_goals'])
        goals.append(hg + ag)
        if hg > ag: hw += 1
        elif ag > hg: ad += 1
        else: dr += 1
    k = len(m)
    return {'h2h_n': k, 'h2h_hw': hw, 'h2h_aw': ad, 'h2h_d': dr, 'h2h_hwr': hw / k, 'h2h_avg_g': float(np.mean(goals))}


def build_v4_feature_dict(home: str, away: str, gw: int, hist=None, as_of_date=None) -> Dict:
    """Build the exact feature dict the v4 model was trained on for one fixture.

    as_of_date: if given, only matches strictly before this date are used —
    required whenever `hist` may contain matches AFTER the fixture being
    predicted (e.g. backfilling a past gameweek from a dataset that already
    has the full season), otherwise later results would leak into the
    "recent form" features."""
    if hist is None:
        hist = matches_df
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date)
        if cutoff.tzinfo is None and hist['match_date'].dt.tz is not None:
            cutoff = cutoff.tz_localize(hist['match_date'].dt.tz)
        hist = hist[hist['match_date'] < cutoff]
    f = {}

    for pfx, team, venue in [('home', home, 'all'), ('away', away, 'all'),
                              ('home_v', home, 'home'), ('away_v', away, 'away')]:
        for n, tag in [(5, '5'), (10, '10')]:
            for k, v in _v4_form(team, hist, n, venue).items():
                f[f'{pfx}_f{tag}_{k}'] = v

    for pfx, team in [('home', home), ('away', away)]:
        for k, v in _v4_form(team, hist, 3).items():
            f[f'{pfx}_f3_{k}'] = v

    for pfx, team in [('home', home), ('away', away)]:
        l5n = max(_v4_form(team, hist, 5)['n'], 1); l10n = max(_v4_form(team, hist, 10)['n'], 1)
        l5 = _v4_form(team, hist, 5)['pts'] / (l5n * 3); l10 = _v4_form(team, hist, 10)['pts'] / (l10n * 3)
        f[f'{pfx}_momentum'] = l5 - l10

    h_atk, h_def = _v4_attack_defense(home, hist, 'home', 10)
    a_atk, a_def = _v4_attack_defense(away, hist, 'away', 10)
    f.update({'home_atk_str': h_atk, 'home_def_str': h_def, 'away_atk_str': a_atk, 'away_def_str': a_def,
              'atk_diff': h_atk - a_atk, 'def_diff': a_def - h_def})

    hist_s = hist[hist['season'] == '2026-27']
    for pfx, team in [('home', home), ('away', away)]:
        h_ = hist_s[hist_s['home_team'] == team].copy(); h_['gf'] = h_['home_goals']; h_['ga'] = h_['away_goals']
        a_ = hist_s[hist_s['away_team'] == team].copy(); a_['gf'] = a_['away_goals']; a_['ga'] = a_['home_goals']
        tm_ = pd.concat([h_, a_])
        if len(tm_) > 0:
            tm_['W'] = (tm_['gf'] > tm_['ga']).astype(int); tm_['D'] = (tm_['gf'] == tm_['ga']).astype(int)
            n = len(tm_)
            f[f'{pfx}_season_ppg'] = (tm_['W'].sum() * 3 + tm_['D'].sum()) / n
            f[f'{pfx}_season_gf_pg'] = float(tm_['gf'].mean())
            f[f'{pfx}_season_ga_pg'] = float(tm_['ga'].mean())
            f[f'{pfx}_season_played'] = n
        else:
            f[f'{pfx}_season_ppg'] = 0; f[f'{pfx}_season_gf_pg'] = 0
            f[f'{pfx}_season_ga_pg'] = 0; f[f'{pfx}_season_played'] = 0

    for pfx, team in [('home', home), ('away', away)]:
        h_ = hist[hist['home_team'] == team].copy(); h_['gf'] = h_['home_goals']; h_['ga'] = h_['away_goals']
        a_ = hist[hist['away_team'] == team].copy(); a_['gf'] = a_['away_goals']; a_['ga'] = a_['home_goals']
        tm_ = pd.concat([h_, a_]).sort_values('match_date').tail(10)
        if len(tm_) > 2:
            tm_['p_'] = np.where(tm_['gf'] > tm_['ga'], 3, np.where(tm_['gf'] == tm_['ga'], 1, 0))
            f[f'{pfx}_consistency'] = float(tm_['p_'].std())
        else:
            f[f'{pfx}_consistency'] = 1.5

    f.update({'home_rest': 7.0, 'away_rest': 7.0, 'rest_adv': 0.0})

    # ELO: compute from scratch over full history (same as training/preview)
    elo = {}
    DEFAULT_PL = 1500.0; DEFAULT_PROMO = 1350.0
    for _, r in hist.sort_values('match_date').iterrows():
        for t in [r['home_team'], r['away_team']]:
            if t not in elo:
                elo[t] = DEFAULT_PROMO if t in V4_PROMOTED_TEAMS else DEFAULT_PL
        hg, ag = r['home_goals'], r['away_goals']
        h_, a_ = r['home_team'], r['away_team']
        outcome = 0 if hg > ag else (1 if hg == ag else 2)
        eh = 1 / (1 + 10 ** ((elo.get(a_, DEFAULT_PL) - elo.get(h_, DEFAULT_PL)) / 400))
        sh = [1, 0.5, 0][outcome]
        elo[h_] = elo.get(h_, DEFAULT_PL) + 32 * (sh - eh)
        elo[a_] = elo.get(a_, DEFAULT_PL) + 32 * ((1 - sh) - (1 - eh))
    he = elo.get(home, DEFAULT_PROMO if home in V4_PROMOTED_TEAMS else DEFAULT_PL)
    ae = elo.get(away, DEFAULT_PROMO if away in V4_PROMOTED_TEAMS else DEFAULT_PL)
    f.update({'home_elo': he, 'away_elo': ae, 'elo_diff': he - ae, 'elo_ratio': he / max(ae, 1)})

    f.update(_v4_h2h(home, away, hist))

    f.update({'gameweek': float(gw), 'season_progress': float(gw) / 38.0})
    f.update({'home_promoted': int(home in V4_PROMOTED_TEAMS), 'away_promoted': int(away in V4_PROMOTED_TEAMS),
              'promo_match': int(home in V4_PROMOTED_TEAMS or away in V4_PROMOTED_TEAMS)})

    lg_h = hist['home_goals'].mean() if len(hist) > 0 else 1.4
    lg_a = hist['away_goals'].mean() if len(hist) > 0 else 1.1
    lam_h = max(h_atk * a_def * lg_h, 0.1); lam_a = max(a_atk * h_def * lg_a, 0.1)
    f.update({'lambda_h': lam_h, 'lambda_a': lam_a, 'lambda_diff': lam_h - lam_a})

    for key in ['f5_pts', 'f5_ppg', 'f5_gd', 'f10_ppg', 'f10_gd', 'f5_wins']:
        f[f'diff_{key}'] = f.get(f'home_{key}', 0) - f.get(f'away_{key}', 0)

    return f


def calculate_team_features(team: str, opponent: str, is_home: bool, gameweek: int = None) -> Dict:
    """Calculate display-only stats (home_stats/away_stats/standings context).
    NOT used to feed the models — see build_v4_feature_dict() for that.
    Falls back to safe defaults for teams with sparse/no PL history (e.g.
    newly-promoted sides) instead of blocking the whole /predict call."""
    team_matches = matches_df[
        (matches_df['home_team'] == team) | (matches_df['away_team'] == team)
    ].sort_values('match_date').tail(20)

    features = {}
    prefix = 'home' if is_home else 'away'
    gw = gameweek if gameweek else 20
    
    # Match context
    if is_home:
        features['gameweek'] = gw
        features['season_progress'] = gw / 38.0
    
    # Get standings
    standings = calculate_current_standings()
    team_standing = next((s for s in standings if s.team == team), None)
    position = team_standing.position if team_standing else 10
    points = team_standing.points if team_standing else 0
    gd = team_standing.goal_difference if team_standing else 0
    gf = team_standing.goals_for if team_standing else 0
    ga = team_standing.goals_against if team_standing else 0
    
    # Form calculation functions
    def calc_form(matches_list, n):
        recent = matches_list.tail(min(n, len(matches_list)))
        pts, gs_list, gc_list, wins, clean_sheets = 0, [], [], 0, 0
        for _, m in recent.iterrows():
            if m['home_team'] == team:
                gs, gc = m['home_goals'], m['away_goals']
            else:
                gs, gc = m['away_goals'], m['home_goals']
            gs_list.append(gs)
            gc_list.append(gc)
            if gs > gc: pts += 3; wins += 1
            elif gs == gc: pts += 1
            if gc == 0: clean_sheets += 1
        return {
            'points': pts, 'goals': np.mean(gs_list) if gs_list else 1.5,
            'conceded': np.mean(gc_list) if gc_list else 1.5,
            'wins': wins, 'win_rate': wins/len(recent) if len(recent) > 0 else 0.33,
            'clean_sheets': clean_sheets
        }
    
    # Venue-specific stats
    if is_home:
        venue_matches = matches_df[matches_df['home_team'] == team].tail(10)
    else:
        venue_matches = matches_df[matches_df['away_team'] == team].tail(10)
    
    venue_pts, venue_gs, venue_gc, venue_wins, venue_cs = 0, [], [], 0, 0
    for _, m in venue_matches.iterrows():
        if is_home:
            gs, gc = m['home_goals'], m['away_goals']
        else:
            gs, gc = m['away_goals'], m['home_goals']
        venue_gs.append(gs)
        venue_gc.append(gc)
        if gs > gc: venue_pts += 3; venue_wins += 1
        elif gs == gc: venue_pts += 1
        if gc == 0: venue_cs += 1
    
    form_l5 = calc_form(team_matches, 5)
    form_l10 = calc_form(team_matches, 10)
    form_l20 = calc_form(team_matches, 20)
    
    # V3 Form features (L5)
    features[f'{prefix}_form_points_l5'] = form_l5['points']
    features[f'{prefix}_form_goals_l5'] = form_l5['goals']
    features[f'{prefix}_form_conceded_l5'] = form_l5['conceded']
    features[f'{prefix}_form_wins_l5'] = form_l5['wins']
    features[f'{prefix}_form_win_rate_l5'] = form_l5['win_rate']
    features[f'{prefix}_form_clean_sheets_l5'] = form_l5['clean_sheets']
    
    # V3 Form features (L10)
    features[f'{prefix}_form_points_l10'] = form_l10['points']
    features[f'{prefix}_form_goals_l10'] = form_l10['goals']
    features[f'{prefix}_form_conceded_l10'] = form_l10['conceded']
    features[f'{prefix}_form_win_rate_l10'] = form_l10['win_rate']
    
    # V3 Venue stats
    features[f'{prefix}_venue_ppg'] = venue_pts / len(venue_matches) if len(venue_matches) > 0 else 1.5
    features[f'{prefix}_venue_goals'] = np.mean(venue_gs) if venue_gs else 1.5
    features[f'{prefix}_venue_conceded'] = np.mean(venue_gc) if venue_gc else 1.5
    features[f'{prefix}_venue_win_rate'] = venue_wins / len(venue_matches) if len(venue_matches) > 0 else 0.33
    features[f'{prefix}_venue_clean_sheets'] = venue_cs / len(venue_matches) if len(venue_matches) > 0 else 0.2
    
    # V3 Standings
    features[f'{prefix}_position'] = position
    features[f'{prefix}_points'] = points
    features[f'{prefix}_gd'] = gd
    features[f'{prefix}_gf'] = gf
    features[f'{prefix}_ga'] = ga
    
    # V2 Additional form metrics
    features[f'{prefix}_ppg_l5'] = form_l5['points'] / 5
    features[f'{prefix}_ppg_l10'] = form_l10['points'] / 10
    features[f'{prefix}_ppg_l20'] = form_l20['points'] / 20
    features[f'{prefix}_avg_goals_scored_l5'] = form_l5['goals']
    features[f'{prefix}_avg_goals_scored_l10'] = form_l10['goals']
    features[f'{prefix}_avg_goals_scored_l20'] = form_l20['goals']
    features[f'{prefix}_avg_goals_conceded_l5'] = form_l5['conceded']
    features[f'{prefix}_avg_goals_conceded_l10'] = form_l10['conceded']
    features[f'{prefix}_avg_goals_conceded_l20'] = form_l20['conceded']
    features[f'{prefix}_win_rate_l5'] = form_l5['win_rate']
    features[f'{prefix}_win_rate_l10'] = form_l10['win_rate']
    features[f'{prefix}_win_rate_l20'] = form_l20['win_rate']
    features[f'{prefix}_momentum'] = form_l5['points'] - form_l10['points'] / 2
    
    # V2 Recent gameweek stats
    recent_10 = team_matches.tail(10)
    gw_pts, gw_gs, gw_gc, gw_wins, gw_draws, gw_losses = 0, [], [], 0, 0, 0
    for _, m in recent_10.iterrows():
        if m['home_team'] == team:
            gs, gc = m['home_goals'], m['away_goals']
        else:
            gs, gc = m['away_goals'], m['home_goals']
        gw_gs.append(gs)
        gw_gc.append(gc)
        if gs > gc: gw_pts += 3; gw_wins += 1
        elif gs == gc: gw_pts += 1; gw_draws += 1
        else: gw_losses += 1
    
    features[f'{prefix}_recent_gw_ppg'] = gw_pts / len(recent_10) if len(recent_10) > 0 else 1.5
    features[f'{prefix}_recent_gw_goals'] = np.mean(gw_gs) if gw_gs else 1.5
    features[f'{prefix}_recent_gw_conceded'] = np.mean(gw_gc) if gw_gc else 1.5
    features[f'{prefix}_recent_gw_wins'] = gw_wins
    features[f'{prefix}_recent_gw_draws'] = gw_draws
    features[f'{prefix}_recent_gw_losses'] = gw_losses
    features[f'{prefix}_recent_gw_win_rate'] = gw_wins / len(recent_10) if len(recent_10) > 0 else 0.33
    
    # V2 Position & previous GW
    features[f'{prefix}_position_strength'] = 1.0 if position <= 6 else 0.5 if position <= 14 else 0.0
    if len(team_matches) > 0:
        last = team_matches.iloc[-1]
        if last['home_team'] == team:
            prev_gs, prev_gc = last['home_goals'], last['away_goals']
        else:
            prev_gs, prev_gc = last['away_goals'], last['home_goals']
        features[f'{prefix}_prev_gw_result'] = 3 if prev_gs > prev_gc else 1 if prev_gs == prev_gc else 0
        features[f'{prefix}_prev_gw_goals'] = prev_gs
        features[f'{prefix}_prev_gw_conceded'] = prev_gc
    else:
        features[f'{prefix}_prev_gw_result'] = 1
        features[f'{prefix}_prev_gw_goals'] = 1
        features[f'{prefix}_prev_gw_conceded'] = 1
    
    # V2 Player availability (defaults for now)
    features[f'{prefix}_availability_rate'] = 0.85
    features[f'{prefix}_key_players_out'] = 1
    features[f'{prefix}_squad_depth'] = 0.7
    features[f'{prefix}_goalkeeper_available'] = 1
    features[f'{prefix}_defenders_available'] = 4
    features[f'{prefix}_midfielders_available'] = 4
    features[f'{prefix}_top_scorer_available'] = 1
    features[f'{prefix}_days_since_last_match'] = 7
    
    return features


# Protected documentation endpoints (admin only)
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.openapi.utils import get_openapi

@app.get("/docs", include_in_schema=False)
async def get_documentation(username: str = Depends(verify_admin_credentials)):
    """Protected Swagger UI documentation - requires admin login"""
    return get_swagger_ui_html(openapi_url="/openapi.json", title="API Docs")

@app.get("/redoc", include_in_schema=False)
async def get_redoc_documentation(username: str = Depends(verify_admin_credentials)):
    """Protected ReDoc documentation - requires admin login"""
    return get_redoc_html(openapi_url="/openapi.json", title="API Docs")

@app.get("/openapi.json", include_in_schema=False)
async def get_open_api_endpoint(username: str = Depends(verify_admin_credentials)):
    """Protected OpenAPI schema - requires admin login"""
    return get_openapi(title=app.title, version=app.version, routes=app.routes)


# Public root endpoint (no auth required)
@app.get("/")
async def root():
    return {
        "message": "Bhakundo - Prepare, Predict & Play API",
        "version": "3.0.0",
        "models": "Trained on Reliable datas with three models - Base, Lineup, Score and aligned using ensemble model.",
        "season": "2026-27",
        "note": "API key required for endpoints. Contact admin for access and visit bishalshrestha.com.np for more."
    }

# Health check endpoint (no auth required)
@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring and frontend connectivity testing"""
    return {
        "status": "healthy",
        "service": "bhakundo-predictor-api",
        "timestamp": datetime.now().isoformat()
    }

[{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1005",
	"severity": 8,
	"message": "',' expected.",
	"source": "ts",
	"startLineNumber": 88,
	"startColumn": 20,
	"endLineNumber": 88,
	"endColumn": 25,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "8010",
	"severity": 8,
	"message": "Type annotations can only be used in TypeScript files.",
	"source": "ts",
	"startLineNumber": 89,
	"startColumn": 9,
	"endLineNumber": 89,
	"endColumn": 11,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1005",
	"severity": 8,
	"message": "',' expected.",
	"source": "ts",
	"startLineNumber": 89,
	"startColumn": 12,
	"endLineNumber": 89,
	"endColumn": 13,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1005",
	"severity": 8,
	"message": "';' expected.",
	"source": "ts",
	"startLineNumber": 89,
	"startColumn": 36,
	"endLineNumber": 89,
	"endColumn": 47,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1128",
	"severity": 8,
	"message": "Declaration or statement expected.",
	"source": "ts",
	"startLineNumber": 90,
	"startColumn": 9,
	"endLineNumber": 90,
	"endColumn": 13,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1005",
	"severity": 8,
	"message": "',' expected.",
	"source": "ts",
	"startLineNumber": 91,
	"startColumn": 9,
	"endLineNumber": 91,
	"endColumn": 14,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1128",
	"severity": 8,
	"message": "Declaration or statement expected.",
	"source": "ts",
	"startLineNumber": 96,
	"startColumn": 3,
	"endLineNumber": 96,
	"endColumn": 4,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1128",
	"severity": 8,
	"message": "Declaration or statement expected.",
	"source": "ts",
	"startLineNumber": 96,
	"startColumn": 4,
	"endLineNumber": 96,
	"endColumn": 5,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1005",
	"severity": 8,
	"message": "';' expected.",
	"source": "ts",
	"startLineNumber": 96,
	"startColumn": 8,
	"endLineNumber": 96,
	"endColumn": 9,
	"origin": "extHost1"
},{
	"resource": "/home/bishal-shrestha/MyProjects/PL model/bhakundo-predictor/frontend/components/PredictorPL.jsx",
	"owner": "typescript",
	"code": "1128",
	"severity": 8,
	"message": "Declaration or statement expected.",
	"source": "ts",
	"startLineNumber": 1125,
	"startColumn": 1,
	"endLineNumber": 1125,
	"endColumn": 2,
	"origin": "extHost1"
}]
@app.get("/config")
async def get_config(user: str = Depends(get_current_user)):
    """Get API configuration including current gameweek"""
    try:
        return {
            "current_gameweek": football_api.get_current_gameweek(),
            "season": "2026-27",
            "total_gameweeks": 38
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/config/gameweek")
async def set_current_gameweek(gameweek: int, user: str = Depends(get_current_user)):
    """Set current gameweek dynamically from frontend"""
    try:
        if gameweek < 1 or gameweek > 38:
            raise HTTPException(status_code=400, detail="Gameweek must be between 1 and 38")
        
        # Store in config file
        config_path = Path(__file__).parent.parent / 'required' / 'data' / 'config.json'
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump({'current_gameweek': gameweek}, f)
        
        return {
            "success": True,
            "current_gameweek": gameweek,
            "message": f"Gameweek updated to {gameweek}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Protected endpoints (require API key from frontend OR admin credentials)
@app.get("/teams")
async def get_teams(user: str = Depends(get_current_user)):
    """Get current season teams"""
    return {"teams": sorted(CURRENT_SEASON_TEAMS)}


@app.get("/smart-gameweek")
async def get_smart_gameweek(user: str = Depends(get_current_user)):
    """
    Returns current and upcoming gameweek for 2026-27.
    Priority: FPL bootstrap (authoritative) → DB actual table (2026-27 only) → config fallback.
    """
    try:
        from sqlalchemy import func as sa_func
        import json as _json

        # 1. FPL bootstrap — always authoritative for current season
        fpl_current = football_api.get_fpl_current_gameweek()  # is_current first
        fpl_next    = None
        try:
            bs = football_api._get_fpl_bootstrap()
            if bs:
                for ev in bs.get('events', []):
                    if ev.get('is_next'):
                        fpl_next = ev['id']
                        break
        except Exception:
            pass

        # 2. DB: highest FINISHED GW for 2026-27 ONLY
        db = get_db_session()
        try:
            db_last_completed = (
                db.query(sa_func.max(Actual.gameweek))
                .filter(Actual.season == '2026-27', Actual.status == 'FINISHED')
                .scalar()
            )
        finally:
            db.close()

        # Resolve last_completed and upcoming
        if db_last_completed:
            last_completed = int(db_last_completed)
        elif fpl_current and fpl_current > 1:
            last_completed = fpl_current - 1
        else:
            last_completed = max((fpl_current or 1) - 1, 0)

        # Upcoming = current active GW (fpl_current), or next if GW just finished
        upcoming = fpl_current or (last_completed + 1)
        upcoming = min(max(upcoming, 1), 38)

        # Keep config.json in sync
        try:
            config_path = Path(__file__).parent.parent / 'required' / 'data' / 'config.json'
            with open(config_path, 'w') as f:
                _json.dump({'current_gameweek': upcoming, 'current_season': '2026-27'}, f)
        except Exception:
            pass

        return {
            'last_completed_gameweek': last_completed,
            'upcoming_gameweek':       upcoming,
            'results_gameweek':        last_completed,
            'fixtures_gameweek':       upcoming,
            'source': 'fpl' if fpl_current else 'db',
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/standings")
async def get_standings(user: str = Depends(get_current_user)):
    """Get current Premier League standings"""
    try:
        standings = calculate_current_standings()
        return {"standings": standings, "last_updated": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# European leagues shown in the frontend selector, mapped to their
# football-data.org free-tier competition codes (these are fixed API codes,
# NOT arbitrary abbreviations — using anything else 404s against the API).
OTHER_LEAGUE_CODES = {
    "La Liga":            "PD",
    "Serie A":            "SA",
    "Bundesliga":         "BL1",
    "Ligue 1":            "FL1",
    "Champions League":   "CL",
}


@app.get("/standings/other/{league}")
async def get_other_league_standings(league: str, user: str = Depends(get_current_user)):
    """Real-time standings for non-PL leagues, fetched live from football-data.org."""
    code = OTHER_LEAGUE_CODES.get(league)
    if not code:
        raise HTTPException(status_code=404, detail=f"Unsupported league: {league}")

    table = football_api.get_standings_for_competition(code)
    if not table:
        raise HTTPException(status_code=503, detail=f"Standings unavailable for {league} right now")

    return {"league": league, "standings": table, "last_updated": datetime.now().isoformat()}


@app.get("/standings/seasons")
async def get_standing_seasons(user: str = Depends(get_current_user)):
    """
    Return list of seasons available in pl_standings_history table,
    sorted newest-first. Each item: {"season": "2020-21", "season_year": 2020, "team_count": 20}
    """
    try:
        db = get_db_session()
        from sqlalchemy import func
        rows = (
            db.query(
                PLStandingsHistory.season,
                PLStandingsHistory.season_year,
                func.count(PLStandingsHistory.id).label("team_count"),
            )
            .group_by(PLStandingsHistory.season, PLStandingsHistory.season_year)
            .order_by(PLStandingsHistory.season_year.desc())
            .all()
        )
        db.close()
        return {
            "seasons": [
                {"season": r.season, "season_year": r.season_year, "team_count": r.team_count}
                for r in rows
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/standings/history")
async def get_historical_standings(
    season: str,
    user: str = Depends(get_current_user),
):
    """
    Get final standings for a historical PL season.
    ?season=2020-21  (format: YYYY-YY)
    Returns same structure as /standings for frontend compatibility.
    """
    try:
        db = get_db_session()
        rows = (
            db.query(PLStandingsHistory)
            .filter(PLStandingsHistory.season == season)
            .order_by(PLStandingsHistory.position)
            .all()
        )
        db.close()

        if not rows:
            raise HTTPException(
                status_code=404,
                detail=f"No standings found for season '{season}'. "
                       "Run /admin/populate-standings-history to fetch data."
            )

        standings = [
            {
                "position":        r.position,
                "team":            r.team,
                "played":          r.played,
                "won":             r.won,
                "drawn":           r.drawn,
                "lost":            r.lost,
                "goals_for":       r.goals_for,
                "goals_against":   r.goals_against,
                "goal_difference": r.goal_difference,
                "points":          r.points,
                "form":            [],   # historical — no live form
            }
            for r in rows
        ]
        return {
            "season":       season,
            "standings":    standings,
            "last_updated": rows[0].fetched_at.isoformat() if rows else None,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/standings/compute")
async def compute_season_standings(
    season: str,
    user: str = Depends(get_current_user),
):
    """
    Compute final standings for any historical season directly from the
    match CSV (no DB, no external API call).  Covers 2010-11 → 2025-26.
    Returns same shape as /standings/history so the frontend treats them
    identically.
    """
    try:
        if season == "2026-27":
            raise HTTPException(status_code=400, detail="Use /standings for the current 2026-27 season.")

        season_df = matches_df[matches_df["season"] == season].copy()
        if season_df.empty:
            raise HTTPException(status_code=404, detail=f"No match data found for season '{season}'.")

        teams: set = set(season_df["home_team"]) | set(season_df["away_team"])
        table: dict = {
            t: dict(team=t, played=0, won=0, drawn=0, lost=0,
                    goals_for=0, goals_against=0, goal_difference=0, points=0)
            for t in teams
        }

        for _, row in season_df.iterrows():
            h, a  = row["home_team"], row["away_team"]
            try:
                hg = int(row["home_goals"]); ag = int(row["away_goals"])
            except (ValueError, TypeError):
                continue

            table[h]["played"] += 1; table[a]["played"] += 1
            table[h]["goals_for"]     += hg; table[h]["goals_against"] += ag
            table[a]["goals_for"]     += ag; table[a]["goals_against"] += hg

            if hg > ag:
                table[h]["won"]    += 1; table[h]["points"] += 3
                table[a]["lost"]   += 1
            elif hg < ag:
                table[a]["won"]    += 1; table[a]["points"] += 3
                table[h]["lost"]   += 1
            else:
                table[h]["drawn"]  += 1; table[h]["points"] += 1
                table[a]["drawn"]  += 1; table[a]["points"] += 1

        for t in table.values():
            t["goal_difference"] = t["goals_for"] - t["goals_against"]

        sorted_table = sorted(
            table.values(),
            key=lambda x: (x["points"], x["goal_difference"], x["goals_for"]),
            reverse=True,
        )
        for pos, t in enumerate(sorted_table, 1):
            t["position"] = pos
            t["form"] = []

        return {
            "season":       season,
            "standings":    sorted_table,
            "last_updated": None,
            "source":       "csv",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/admin/populate-standings-history")
async def populate_standings_history(
    background_tasks: BackgroundTasks,
    seasons: Optional[List[int]] = None,
    user: str = Depends(get_current_user),
):
    """
    Admin: Fetch and store historical PL standings from football-data.org.
    Defaults to all seasons 2011-2025 (i.e. 2011-12 through 2025-26).
    Optionally pass {"seasons": [2020, 2021, 2022]} to refresh specific years.
    Rate-limited: 6 s delay between API calls (free tier = 10 req/min).
    """
    target_years = seasons or list(range(2011, 2026))

    async def _do_populate(years: List[int]):
        import asyncio
        db = get_db_session()
        fetched = 0
        skipped = 0
        errors = 0
        for yr in years:
            season_label = f"{yr}-{str(yr + 1)[-2:]}"
            try:
                table = football_api.get_standings_for_season(yr)
                if not table:
                    print(f"  ⚠ No data for {season_label}")
                    skipped += 1
                    await asyncio.sleep(6)
                    continue

                # Upsert: delete existing rows for the season, then bulk-insert
                db.query(PLStandingsHistory).filter(
                    PLStandingsHistory.season == season_label
                ).delete()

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
                        source="football-data.org",
                        fetched_at=datetime.utcnow(),
                    ))

                db.commit()
                fetched += 1
                print(f"  ✅ Saved {len(table)} teams for {season_label}")
            except Exception as e:
                db.rollback()
                errors += 1
                print(f"  ❌ Error for {season_label}: {e}")
            await asyncio.sleep(6)   # respect free-tier rate limit (10 req/min)

        db.close()
        print(f"📊 History populate done — fetched={fetched} skipped={skipped} errors={errors}")

    background_tasks.add_task(_do_populate, target_years)
    return {
        "message": f"Fetching standings for {len(target_years)} seasons in background",
        "seasons": [f"{yr}-{str(yr + 1)[-2:]}" for yr in target_years],
    }


@app.get("/fixtures")
async def get_fixtures(gameweek: Optional[int] = None, user: str = Depends(get_current_user)):
    """Get fixtures for a specific gameweek - shows upcoming and ongoing matches"""
    try:
        current_gw = football_api.get_current_gameweek()
        
        if not gameweek:
            gameweek = current_gw
        
        # Get matches from football API
        matches = football_api.get_matches(gameweek=gameweek)
        
        # Fallback to DB (Actual table) if live API returned nothing
        if not matches:
            db_sess = get_db_session()
            try:
                actuals = db_sess.query(Actual).filter(Actual.gameweek == gameweek).all()
                matches = [{
                    'id': a.match_id,
                    'match_id': a.match_id,
                    'gameweek': a.gameweek,
                    'date': a.updated_at.isoformat() if a.updated_at else None,
                    'home_team': a.home_team,
                    'away_team': a.away_team,
                    'home_score': a.actual_home_goals,
                    'away_score': a.actual_away_goals,
                    'status': a.status or ('FINISHED' if a.actual_home_goals is not None else 'SCHEDULED'),
                    'venue': football_api.stadiums.get(a.home_team, 'Stadium')
                } for a in actuals]
            finally:
                db_sess.close()

        # Second fallback: Prediction table — covers upcoming GWs where user already predicted
        # (Actual table empty for future GWs; Prediction table has them after user clicks Predict)
        if not matches:
            db_sess = get_db_session()
            try:
                preds = db_sess.query(Prediction).filter(Prediction.gameweek == gameweek).all()
                seen_mid: dict = {}
                for p in preds:
                    if p.match_id and p.match_id not in seen_mid:
                        seen_mid[p.match_id] = p
                matches = [{
                    'id': p.match_id,
                    'match_id': p.match_id,
                    'gameweek': p.gameweek,
                    'date': p.created_at.isoformat() if p.created_at else None,
                    'home_team': p.home_team,
                    'away_team': p.away_team,
                    'home_score': None,
                    'away_score': None,
                    'status': 'SCHEDULED',
                    'venue': football_api.stadiums.get(p.home_team, 'Stadium')
                } for p in seen_mid.values()]
            finally:
                db_sess.close()

        # Ensure each match has match_id field
        for m in matches:
            if 'match_id' not in m:
                m['match_id'] = str(m.get('id', ''))

        # Resolve canonical match_id: replace FPL/API IDs with the Prediction/Actual
        # table's own match_id so frontend predictions align correctly.
        _db_canon = get_db_session()
        try:
            for m in matches:
                home = m.get('home_team', '')
                away  = m.get('away_team', '')
                gw    = m.get('gameweek', gameweek)
                act = _db_canon.query(Actual).filter(
                    Actual.home_team == home, Actual.away_team == away, Actual.gameweek == gw
                ).first()
                if act and act.match_id:
                    m['match_id'] = act.match_id
                    continue
                pred = _db_canon.query(Prediction).filter(
                    Prediction.home_team == home, Prediction.away_team == away, Prediction.gameweek == gw
                ).order_by(Prediction.created_at).first()
                if pred and pred.match_id:
                    m['match_id'] = pred.match_id
        finally:
            _db_canon.close()

        # Add form data to each match
        for match in matches:
            match['home_form'] = get_team_form(match['home_team'], up_to_gameweek=gameweek)
            match['away_form'] = get_team_form(match['away_team'], up_to_gameweek=gameweek)
        
        # Separate by status
        upcoming = []
        live = []
        completed = []
        
        for match in matches:
            status = match.get('status', 'SCHEDULED')
            
            if status in ['FINISHED', 'COMPLETE']:
                completed.append(match)
            elif status in ['LIVE', 'IN_PLAY', 'PAUSED']:
                live.append(match)
            else:
                upcoming.append(match)
        
        # For current gameweek, show ALL matches (completed with scores, live, upcoming)
        # For future gameweeks, show only upcoming
        # For past gameweeks, show all matches with final scores
        if gameweek < current_gw:
            # Past gameweek - show all matches with final scores
            return {
                "fixtures": matches,  # Show all matches including completed ones
                "live_matches": [],
                "upcoming_matches": [],
                "completed_matches": completed,
                "gameweek": gameweek,
                "message": f"Gameweek {gameweek} completed. Showing final scores."
            }
        elif gameweek == current_gw:
            # Current gameweek - show ALL matches (completed, live, upcoming)
            all_fixtures = completed + live + upcoming  # Show everything
            return {
                "fixtures": all_fixtures,
                "live_matches": live,
                "upcoming_matches": upcoming,
                "completed_matches": completed,
                "gameweek": gameweek,
                "message": f"{len(completed)} finished, {len(live)} live, {len(upcoming)} upcoming" if (completed or live) else None
            }
        else:
            # Future gameweek - only upcoming
            return {
                "fixtures": upcoming,
                "live_matches": [],
                "upcoming_matches": upcoming,
                "completed_matches": [],
                "gameweek": gameweek
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/results")
async def get_results(gameweek: Optional[int] = None, user: str = Depends(get_current_user)):
    """Get results for a specific gameweek - only shows completed matches"""
    try:
        current_gw = football_api.get_current_gameweek()
        
        if not gameweek:
            gameweek = current_gw
        
        # Only show results for current or past gameweeks
        if gameweek > current_gw:
            return {
                "results": [],
                "gameweek": gameweek,
                "message": f"Gameweek {gameweek} has not started yet. Check Fixtures tab."
            }
        
        # Get all matches from football API for this gameweek
        matches = football_api.get_matches(gameweek=gameweek)
        
        # Fallback to DB (Actual table) if live API returned nothing
        if not matches:
            db_sess = get_db_session()
            try:
                actuals = db_sess.query(Actual).filter(Actual.gameweek == gameweek).all()
                matches = [{
                    'id': a.match_id,
                    'match_id': a.match_id,
                    'gameweek': a.gameweek,
                    'date': a.updated_at.isoformat() if a.updated_at else None,
                    'home_team': a.home_team,
                    'away_team': a.away_team,
                    'home_score': a.actual_home_goals,
                    'away_score': a.actual_away_goals,
                    'status': a.status or ('FINISHED' if a.actual_home_goals is not None else 'SCHEDULED'),
                    'venue': football_api.stadiums.get(a.home_team, 'Stadium')
                } for a in actuals]
            finally:
                db_sess.close()
        
        # Ensure each match has match_id field
        for m in matches:
            if 'match_id' not in m:
                m['match_id'] = str(m.get('id', ''))

        # Resolve canonical match_id: replace FPL/API IDs with the Prediction/Actual
        # table's own match_id so frontend predictions align correctly.
        _db_canon = get_db_session()
        try:
            for m in matches:
                home = m.get('home_team', '')
                away = m.get('away_team', '')
                gw   = m.get('gameweek', gameweek)
                act = _db_canon.query(Actual).filter(
                    Actual.home_team == home, Actual.away_team == away, Actual.gameweek == gw
                ).first()
                if act and act.match_id:
                    m['match_id'] = act.match_id
                    continue
                pred = _db_canon.query(Prediction).filter(
                    Prediction.home_team == home, Prediction.away_team == away, Prediction.gameweek == gw
                ).order_by(Prediction.created_at).first()
                if pred and pred.match_id:
                    m['match_id'] = pred.match_id
        finally:
            _db_canon.close()

        # Add form data to each match
        for match in matches:
            match['home_form'] = get_team_form(match['home_team'], up_to_gameweek=gameweek)
            match['away_form'] = get_team_form(match['away_team'], up_to_gameweek=gameweek)
        
        # For current or past gameweeks, show ALL matches
        # Completed matches will have scores, upcoming will show as scheduled
        completed = [m for m in matches if m.get('status') in ['FINISHED', 'COMPLETE']]
        upcoming = [m for m in matches if m.get('status') not in ['FINISHED', 'COMPLETE', 'LIVE', 'IN_PLAY', 'PAUSED']]
        live = [m for m in matches if m.get('status') in ['LIVE', 'IN_PLAY', 'PAUSED']]
        
        # Show all matches for results view
        all_results = completed + live + upcoming
        
        if not completed and gameweek == current_gw:
            message = "No matches completed yet. " + (f"{len(live)} live, {len(upcoming)} upcoming" if (live or upcoming) else "")
        else:
            message = f"{len(completed)} finished, {len(live)} live, {len(upcoming)} upcoming" if (live or upcoming) else None
        
        return {
            "results": all_results,
            "completed": completed,
            "live": live,
            "upcoming": upcoming,
            "gameweek": gameweek,
            "message": message
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict_match(request: PredictionRequest, user: str = Depends(get_current_user)):
    """Predict match outcome using enhanced models"""
    try:
        if request.home_team not in CURRENT_SEASON_TEAMS:
            raise HTTPException(status_code=400, detail=f"Invalid home team: {request.home_team}")
        if request.away_team not in CURRENT_SEASON_TEAMS:
            raise HTTPException(status_code=400, detail=f"Invalid away team: {request.away_team}")
        if request.home_team == request.away_team:
            raise HTTPException(status_code=400, detail="Home and away teams must be different")
        
        # Calculate features for both teams
        home_features = calculate_team_features(request.home_team, request.away_team, True, request.gameweek)
        away_features = calculate_team_features(request.away_team, request.home_team, False, request.gameweek)
        
        if home_features is None or away_features is None:
            raise HTTPException(status_code=400, detail="Insufficient match history for prediction")
        
        # Combine features
        all_features = {**home_features, **away_features}
        
        # H2H features - calculate from match history
        h2h_matches = matches_df[
            (((matches_df['home_team'] == request.home_team) & (matches_df['away_team'] == request.away_team)) |
             ((matches_df['home_team'] == request.away_team) & (matches_df['away_team'] == request.home_team)))
        ].tail(10)
        
        if len(h2h_matches) > 0:
            h_wins, a_wins, draws = 0, 0, 0
            h_goals, a_goals = [], []
            for _, m in h2h_matches.iterrows():
                if m['home_team'] == request.home_team:
                    hg, ag = m['home_goals'], m['away_goals']
                else:
                    hg, ag = m['away_goals'], m['home_goals']
                h_goals.append(hg)
                a_goals.append(ag)
                if hg > ag: h_wins += 1
                elif ag > hg: a_wins += 1
                else: draws += 1
            
            all_features['h2h_matches'] = len(h2h_matches)
            all_features['h2h_home_wins'] = h_wins
            all_features['h2h_away_wins'] = a_wins
            all_features['h2h_draws'] = draws
            all_features['h2h_home_goals_avg'] = np.mean(h_goals)
            all_features['h2h_away_goals_avg'] = np.mean(a_goals)
            all_features['h2h_total_goals_avg'] = np.mean(h_goals) + np.mean(a_goals)
            all_features['h2h_home_win_rate'] = h_wins / len(h2h_matches)
        else:
            all_features['h2h_matches'] = 0
            all_features['h2h_home_wins'] = 0
            all_features['h2h_away_wins'] = 0
            all_features['h2h_draws'] = 0
            all_features['h2h_home_goals_avg'] = 1.5
            all_features['h2h_away_goals_avg'] = 1.5
            all_features['h2h_total_goals_avg'] = 3.0
            all_features['h2h_home_win_rate'] = 0.33
        
        # Derived features - V3 (already calculated in home_features)
        all_features['position_diff'] = all_features['home_position'] - all_features['away_position']
        all_features['form_diff'] = all_features['home_form_points_l5'] - all_features['away_form_points_l5']
        all_features['gd_diff'] = all_features['home_gd'] - all_features['away_gd']
        all_features['momentum_home'] = all_features['home_form_points_l5'] - all_features['home_form_points_l10'] / 2
        all_features['momentum_away'] = all_features['away_form_points_l5'] - all_features['away_form_points_l10'] / 2
        
        # Derived features - V2
        all_features['attack_differential_l5'] = all_features['home_form_goals_l5'] - all_features['away_form_conceded_l5']
        all_features['defense_differential_l5'] = all_features['away_form_goals_l5'] - all_features['home_form_conceded_l5']
        all_features['points_differential'] = all_features['home_points'] - all_features['away_points']
        all_features['key_players_differential'] = all_features['home_key_players_out'] - all_features['away_key_players_out']
        all_features['availability_differential'] = all_features['home_availability_rate'] - all_features['away_availability_rate']
        all_features['rest_differential'] = 0

        # NOTE: `all_features` (legacy V2/V3 calc above) is kept only for the
        # human-readable home_stats/away_stats/standings context later in this
        # response — it does NOT feed the models. The v4 ensemble was trained
        # on ELO/rolling-window features, built here with the same pipeline
        # used by scripts/preview_gw1_gw2.py so live predictions match exactly.
        gw_for_features = request.gameweek or all_features['gameweek']
        v4_features = build_v4_feature_dict(request.home_team, request.away_team, gw_for_features)

        # Prepare feature vector — now contains every feature all three models need
        feature_df = pd.DataFrame([v4_features])
        # Safety: add any still-missing columns with 0
        for col in list(base_features) + list(lineup_features) + list(score_features):
            if col not in feature_df.columns:
                feature_df[col] = 0.0

        # STAGE 1: Get predictions from all models independently

        # Base outcome prediction — supports v3 (weighted) and v4 (meta_learner) formats
        base_feature_vector = feature_df[base_features].values
        base_feature_scaled = base_scaler.transform(base_feature_vector)

        if isinstance(base_model, list):
            base_probas = [m.predict_proba(base_feature_scaled)[0] for m in base_model]
            if base_meta_learner is not None:
                # v4: use OOF stacking meta-learner
                import numpy as _np
                meta_in = _np.concatenate(base_probas).reshape(1, -1)
                base_proba = base_meta_learner.predict_proba(meta_in)[0]
            else:
                # v3: weighted average
                base_proba = sum(w * p for w, p in zip(base_weights, base_probas))
        else:
            base_proba = base_model.predict_proba(base_feature_scaled)[0]

        # Lineup outcome prediction
        lineup_feature_vector = feature_df[lineup_features].values
        lineup_feature_scaled = lineup_scaler.transform(lineup_feature_vector)
        if isinstance(lineup_model, list):
            lineup_probas = []
            for model in lineup_model:
                proba = model.predict_proba(lineup_feature_scaled)[0]
                lineup_probas.append(proba)
            # If it's an ensemble, apply average weights
            lineup_proba = np.mean(lineup_probas, axis=0)
        else:
            lineup_proba = lineup_model.predict_proba(lineup_feature_scaled)[0]

        # Score prediction (outcome-aware - needs outcome probabilities)
        feature_df['outcome_prob_home']  = float(base_proba[0])
        feature_df['outcome_prob_draw']  = float(base_proba[1])
        feature_df['outcome_prob_away']  = float(base_proba[2])
        feature_df['outcome_prediction'] = int(np.argmax(base_proba))

        feature_df_for_score = feature_df.copy()
        # Ensure every required column exists (fill any remaining gap with 0)

        for col in score_features:
            if col not in feature_df_for_score.columns:
                feature_df_for_score[col] = 0.0

        score_feature_scaled = score_scaler.transform(feature_df_for_score[score_features])
        
        # Predict with ensemble (XGBoost + LightGBM with equal weights)
        if score_is_ensemble:
            home_preds = []
            away_preds = []
            
            # Iterate through models: [xgboost_model, lgbm_model]
            for i, (h_model, a_model) in enumerate(zip(score_model_home, score_model_away)):
                h_pred = h_model.predict(score_feature_scaled)[0]
                a_pred = a_model.predict(score_feature_scaled)[0]
                home_preds.append(h_pred * score_ensemble_weights[i])
                away_preds.append(a_pred * score_ensemble_weights[i])
            
            home_goals_pred = sum(home_preds)
            away_goals_pred = sum(away_preds)
        else:
            # Legacy single model prediction (fallback)
            home_goals_pred = score_model_home[0].predict(score_feature_scaled)[0] if isinstance(score_model_home, list) else score_model_home.predict(score_feature_scaled)[0]
            away_goals_pred = score_model_away[0].predict(score_feature_scaled)[0] if isinstance(score_model_away, list) else score_model_away.predict(score_feature_scaled)[0]
        
        # Keep raw λ values — Poisson grid in ensemble handles scoring
        lambda_home = float(max(home_goals_pred, 0.05))
        lambda_away = float(max(away_goals_pred, 0.05))
        
        # STAGE 2: Use Alignment Ensemble for consistent prediction
        # Detect if user provided custom formations (non-default)
        has_custom_formation = (
            request.home_formation is not None and request.home_formation != "4-3-3" or
            request.away_formation is not None and request.away_formation != "4-3-3"
        )
        
        aligned_prediction = ensemble.predict(
            base_proba=base_proba,
            score_pred=(lambda_home, lambda_away),
            lineup_proba=lineup_proba,
            has_custom_formation=has_custom_formation,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
        )
        # Read back the Poisson-derived scoreline
        home_goals = aligned_prediction['expected_score']['home']
        away_goals = aligned_prediction['expected_score']['away']
        
        # Format with confidence indicators
        formatted_prediction = format_prediction_with_confidence(aligned_prediction)
        
        # Calculate individual model confidence levels and priorities
        base_confidence = float(np.max(base_proba))
        lineup_confidence = float(np.max(lineup_proba))
        score_outcome = 'home_win' if home_goals > away_goals else 'draw' if home_goals == away_goals else 'away_win'
        
        # Determine individual model predictions (with CORRECT indices: 0=HW, 1=D, 2=AW)
        base_pred = 'home_win' if base_proba[0] > max(base_proba[1], base_proba[2]) else 'draw' if base_proba[1] > max(base_proba[0], base_proba[2]) else 'away_win'
        lineup_pred = 'home_win' if lineup_proba[0] > max(lineup_proba[1], lineup_proba[2]) else 'draw' if lineup_proba[1] > max(lineup_proba[0], lineup_proba[2]) else 'away_win'
        predictions_list = [base_pred, lineup_pred, score_outcome]
        all_same = len(set(predictions_list)) == 1
        
        # Models aligned if base and lineup agree
        models_consensus = (base_pred == lineup_pred)
        score_confidence = 0.80 if models_consensus else 0.60  # Higher if base+lineup agree
        
        # PRIORITY RULES:
        # - With edited lineup: Lineup #1, Base #2, Score #3 (Score never highest)
        # - Default lineup: Base #1, Lineup #2, Score #3 (Score never highest)
        # - When agreeing: Sort by confidence but Score never first
        if not all_same:
            # Models contradict - priority depends on lineup customization
            if has_custom_formation:
                # Edited lineup → Lineup gets highest priority
                model_priorities = {
                    'lineup': {'confidence': lineup_confidence, 'level': 'HIGH' if lineup_confidence >= 0.75 else 'MEDIUM' if lineup_confidence >= 0.60 else 'LOW', 'priority': 1},
                    'base': {'confidence': base_confidence, 'level': 'HIGH' if base_confidence >= 0.75 else 'MEDIUM' if base_confidence >= 0.60 else 'LOW', 'priority': 2},
                    'score': {'confidence': score_confidence, 'level': 'HIGH' if score_confidence >= 0.75 else 'MEDIUM' if score_confidence >= 0.60 else 'LOW', 'priority': 3}
                }
                top_model = 'lineup'
            else:
                # Default lineup → Base gets highest priority
                model_priorities = {
                    'base': {'confidence': base_confidence, 'level': 'HIGH' if base_confidence >= 0.75 else 'MEDIUM' if base_confidence >= 0.60 else 'LOW', 'priority': 1},
                    'lineup': {'confidence': lineup_confidence, 'level': 'HIGH' if lineup_confidence >= 0.75 else 'MEDIUM' if lineup_confidence >= 0.60 else 'LOW', 'priority': 2},
                    'score': {'confidence': score_confidence, 'level': 'HIGH' if score_confidence >= 0.75 else 'MEDIUM' if score_confidence >= 0.60 else 'LOW', 'priority': 3}
                }
                top_model = 'base'
        else:
            # Models agree - sort by confidence but ensure Score is never #1
            model_confidences = [
                ('base', base_confidence),
                ('lineup', lineup_confidence),
                ('score', score_confidence)
            ]
            model_confidences.sort(key=lambda x: x[1], reverse=True)
            
            # If score is ranked first, swap with second place
            if model_confidences[0][0] == 'score':
                model_confidences[0], model_confidences[1] = model_confidences[1], model_confidences[0]
            
            model_priorities = {}
            for idx, (model_name, conf) in enumerate(model_confidences):
                if conf >= 0.75:
                    level = 'HIGH'
                elif conf >= 0.60:
                    level = 'MEDIUM'
                else:
                    level = 'LOW'
                
                model_priorities[model_name] = {
                    'confidence': conf,
                    'level': level,
                    'priority': idx + 1
                }
            top_model = model_confidences[0][0]
        
        # Determine prediction statement based on agreement
        top_confidence = model_priorities[top_model]['confidence']
        
        if all_same and top_confidence >= 0.75:
            prediction_difficulty = 'EASY'
            prediction_statement = f"All models strongly agree - {formatted_prediction['prediction'].replace('_', ' ').title()}"
        elif all_same:
            prediction_difficulty = 'MODERATE'
            prediction_statement = f"All models agree - {formatted_prediction['prediction'].replace('_', ' ').title()}"
        elif models_consensus:
            prediction_difficulty = 'MODERATE'
            prediction_statement = f"Base + Lineup agree - {formatted_prediction['prediction'].replace('_', ' ').title()}"
        else:
            prediction_difficulty = 'DIFFICULT'
            prediction_statement = f"Mixed signals - {formatted_prediction['prediction'].replace('_', ' ').title()} (uncertain)"
        
        # Get standings for context
        standings = calculate_current_standings()
        home_standing = next((s for s in standings if s.team == request.home_team), None)
        away_standing = next((s for s in standings if s.team == request.away_team), None)
        
        # Build comprehensive response with ensemble predictions
        prediction_result = {
            "home_team": request.home_team,
            "away_team": request.away_team,
            "gameweek": request.gameweek or all_features['gameweek'],
            
            # Aligned ensemble prediction (primary)
            "predicted_score": formatted_prediction['expected_score'],
            "outcome_probabilities": formatted_prediction['probabilities'],
            "confidence": formatted_prediction['confidence_display'],
            "agreement": formatted_prediction['agreement_display'],
            
            # Model priorities and individual confidence
            "model_priorities": model_priorities,
            "prediction_difficulty": prediction_difficulty,
            "prediction_statement": prediction_statement,
            "top_priority_model": top_model,
            "base_and_lineup_consensus": models_consensus,
            
            # Individual model outputs (for transparency) - CORRECT INDICES: 0=HW, 1=D, 2=AW
            "base_outcome_probabilities": {
                "home_win": float(base_proba[0]),
                "draw": float(base_proba[1]),
                "away_win": float(base_proba[2])
            },
            "lineup_outcome_probabilities": {
                "home_win": float(lineup_proba[0]),
                "draw": float(lineup_proba[1]),
                "away_win": float(lineup_proba[2])
            },
            "score_outcome": score_outcome,
            
            # Context
            "home_standing": {
                "position": home_standing.position if home_standing else None,
                "points": home_standing.points if home_standing else None,
                "form": home_standing.form if home_standing else []
            },
            "away_standing": {
                "position": away_standing.position if away_standing else None,
                "points": away_standing.points if away_standing else None,
                "form": away_standing.form if away_standing else []
            },
            "home_stats": {
                "ppg": round(all_features['home_ppg_l10'], 2),
                "avg_goals_scored": round(all_features['home_avg_goals_scored_l10'], 2),
                "avg_goals_conceded": round(all_features['home_avg_goals_conceded_l10'], 2),
                "win_rate": round(all_features['home_win_rate_l10'] * 100, 1),
                "availability": round(all_features['home_availability_rate'] * 100, 1)
            },
            "away_stats": {
                "ppg": round(all_features['away_ppg_l10'], 2),
                "avg_goals_scored": round(all_features['away_avg_goals_scored_l10'], 2),
                "avg_goals_conceded": round(all_features['away_avg_goals_conceded_l10'], 2),
                "win_rate": round(all_features['away_win_rate_l10'] * 100, 1),
                "availability": round(all_features['away_availability_rate'] * 100, 1)
            },
            "timestamp": datetime.now().isoformat()
        }
        
        # Store prediction in database
        try:
            db = get_db_session()
            gw = request.gameweek or all_features['gameweek']
            verdict_text = prediction_statement

            canonical_mid = str(request.match_id) if request.match_id else None

            # ── Step 1: ensure an Actual row exists (FK requires it) ──────────
            if canonical_mid:
                # Try to find existing Actual by match_id first
                actual_row = db.query(Actual).filter(Actual.match_id == canonical_mid).first()
                if not actual_row:
                    # Also check by teams+gameweek (in case a different match_id exists)
                    actual_row = db.query(Actual).filter(
                        Actual.home_team == request.home_team,
                        Actual.away_team == request.away_team,
                        Actual.gameweek == gw,
                    ).first()
                if actual_row:
                    # Use the existing Actual row's match_id as canonical
                    canonical_mid = actual_row.match_id
                else:
                    # Create a placeholder SCHEDULED Actual row so FK is satisfied
                    actual_row = Actual(
                        match_id=canonical_mid,
                        home_team=request.home_team,
                        away_team=request.away_team,
                        gameweek=gw,
                        season="2026-27",
                        status="SCHEDULED",
                        updated_at=datetime.utcnow(),
                    )
                    db.add(actual_row)
                    db.flush()   # write to DB transaction so FK is visible

            # ── Step 2: upsert Prediction row ────────────────────────────────
            prediction_record = (
                db.query(Prediction).filter(Prediction.match_id == canonical_mid).first()
                if canonical_mid else None
            )
            if not prediction_record:
                # Also try matching by teams + gameweek (handles id mismatches)
                prediction_record = db.query(Prediction).filter(
                    Prediction.home_team == request.home_team,
                    Prediction.away_team == request.away_team,
                    Prediction.gameweek == gw,
                ).first()

            # A finished match's first-ever prediction is the ground truth —
            # never let a later /predict call (with drifted post-match features)
            # overwrite it. Surface the frozen stored values instead.
            match_finished = bool(actual_row and actual_row.status == 'FINISHED')

            if prediction_record and match_finished:
                prediction_result["predicted_score"] = {
                    "home": prediction_record.predicted_home_goals,
                    "away": prediction_record.predicted_away_goals,
                }
                prediction_result["outcome_probabilities"] = {
                    "home_win": prediction_record.ensemble_home_prob,
                    "draw":     prediction_record.ensemble_draw_prob,
                    "away_win": prediction_record.ensemble_away_prob,
                }
                prediction_result["base_outcome_probabilities"] = {
                    "home_win": prediction_record.base_home_prob,
                    "draw":     prediction_record.base_draw_prob,
                    "away_win": prediction_record.base_away_prob,
                }
                prediction_result["lineup_outcome_probabilities"] = {
                    "home_win": prediction_record.lineup_home_prob,
                    "draw":     prediction_record.lineup_draw_prob,
                    "away_win": prediction_record.lineup_away_prob,
                }
                prediction_result["confidence"] = prediction_record.confidence
                prediction_result["prediction_statement"] = prediction_record.verdict
            else:
                prediction_fields = dict(
                    match_id=canonical_mid,
                    home_team=request.home_team,
                    away_team=request.away_team,
                    gameweek=gw,
                    season="2026-27",
                    predicted_outcome=formatted_prediction['prediction'].replace('_', ' ').title(),
                    predicted_home_goals=home_goals,
                    predicted_away_goals=away_goals,
                    # CORRECT INDICES: 0=home_win, 1=draw, 2=away_win
                    base_home_prob=float(base_proba[0]),
                    base_draw_prob=float(base_proba[1]),
                    base_away_prob=float(base_proba[2]),
                    lineup_home_prob=float(lineup_proba[0]),
                    lineup_draw_prob=float(lineup_proba[1]),
                    lineup_away_prob=float(lineup_proba[2]),
                    # Ensemble probabilities from final verdict
                    ensemble_home_prob=float(aligned_prediction['probabilities']['home_win']),
                    ensemble_draw_prob=float(aligned_prediction['probabilities']['draw']),
                    ensemble_away_prob=float(aligned_prediction['probabilities']['away_win']),
                    ensemble_method='verdict_first_ensemble',
                    confidence=float(top_confidence),
                    verdict=verdict_text,
                    updated_at=datetime.utcnow(),
                )

                if prediction_record:
                    # UPDATE existing row (match not yet finished — allowed to change)
                    for k, v in prediction_fields.items():
                        setattr(prediction_record, k, v)
                else:
                    # INSERT new row
                    prediction_record = Prediction(**prediction_fields)
                    db.add(prediction_record)

            db.commit()
            prediction_result["prediction_id"] = prediction_record.id
            db.close()
        except Exception as db_error:
            print(f"Warning: Could not save to database: {db_error}")
            try:
                db.rollback()
                db.close()
            except Exception:
                pass
            # Continue without failing — prediction result is still returned
        
        return prediction_result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/prediction-history")
async def get_prediction_history(
    limit: int = 50,
    team: Optional[str] = None,
    gameweek: Optional[int] = None,
    user: str = Depends(get_current_user)
):
    """Get prediction history from database"""
    try:
        db = get_db_session()
        query = db.query(Prediction)
        
        # Filter by team if specified
        if team:
            query = query.filter(
                (Prediction.home_team == team) |
                (Prediction.away_team == team)
            )
        
        # Filter by gameweek if specified
        if gameweek:
            query = query.filter(Prediction.gameweek == gameweek)
        
        # Order by most recent first
        predictions = query.order_by(Prediction.created_at.desc()).limit(limit).all()
        
        # Fetch corresponding Actual records in bulk
        match_ids = [p.match_id for p in predictions if p.match_id]
        actuals_map = {}
        if match_ids:
            for act in db.query(Actual).filter(Actual.match_id.in_(match_ids)).all():
                actuals_map[act.match_id] = act
        
        result = []
        for pred in predictions:
            act = actuals_map.get(pred.match_id) if pred.match_id else None
            result.append({
                "id": pred.id,
                "match_id": pred.match_id,
                "home_team": pred.home_team,
                "away_team": pred.away_team,
                "gameweek": pred.gameweek,
                "season": pred.season,
                "predicted_outcome": pred.predicted_outcome,
                "predicted_score": f"{pred.predicted_home_goals}-{pred.predicted_away_goals}",
                "predicted_home_goals": pred.predicted_home_goals,
                "predicted_away_goals": pred.predicted_away_goals,
                "confidence": pred.confidence,
                "ensemble_method": pred.ensemble_method,
                "created_at": pred.created_at.isoformat(),
                "actual_result": {
                    "score": f"{act.actual_home_goals}-{act.actual_away_goals}" if act and act.actual_home_goals is not None else None,
                    "outcome": act.actual_outcome if act else None
                } if act else None
            })
        
        db.close()
        return {
            "predictions": result,
            "total": len(result),
            "filters": {
                "team": team,
                "gameweek": gameweek,
                "limit": limit
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving prediction history: {str(e)}")


@app.get("/saved-prediction/{match_id}")
async def get_saved_prediction_by_match(match_id: str, user: str = Depends(get_current_user)):
    """Get the earliest saved prediction for a specific match (first prediction made before match)"""
    try:
        db = get_db_session()
        
        # Get the prediction for this match_id
        prediction = db.query(Prediction).filter(
            Prediction.match_id == match_id
        ).order_by(Prediction.created_at.asc()).first()
        
        if not prediction:
            db.close()
            raise HTTPException(status_code=404, detail=f"No saved prediction found for match {match_id}")
        
        # Get actual result if it exists
        actual = db.query(Actual).filter(Actual.match_id == match_id).first()
        db.close()
        
        # Use saved ensemble probabilities
        ensemble_home = prediction.ensemble_home_prob or prediction.base_home_prob
        ensemble_draw = prediction.ensemble_draw_prob or prediction.base_draw_prob
        ensemble_away = prediction.ensemble_away_prob or prediction.base_away_prob
        
        return {
            "prediction": {
                "id": prediction.id,
                "match_id": prediction.match_id,
                "home_team": prediction.home_team,
                "away_team": prediction.away_team,
                "gameweek": prediction.gameweek,
                "predicted_outcome": prediction.predicted_outcome,
                "predicted_score": {
                    "home": prediction.predicted_home_goals,
                    "away": prediction.predicted_away_goals
                },
                "outcome_probabilities": {
                    "home_win": ensemble_home,
                    "draw": ensemble_draw,
                    "away_win": ensemble_away
                },
                "base_outcome_probabilities": {
                    "home_win": prediction.base_home_prob,
                    "draw": prediction.base_draw_prob,
                    "away_win": prediction.base_away_prob
                },
                "lineup_outcome_probabilities": {
                    "home_win": prediction.lineup_home_prob,
                    "draw": prediction.lineup_draw_prob,
                    "away_win": prediction.lineup_away_prob
                },
                "confidence": prediction.confidence,
                "ensemble_method": prediction.ensemble_method,
                "created_at": prediction.created_at.isoformat(),
                "actual_result": {
                    "home_goals": actual.actual_home_goals,
                    "away_goals": actual.actual_away_goals,
                    "outcome": actual.actual_outcome
                } if actual else None
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving saved prediction: {str(e)}")


@app.get("/gameweek-predictions/{gameweek}")
async def get_gameweek_predictions(gameweek: int, user: str = Depends(get_current_user)):
    """Get all earliest saved predictions for a specific gameweek"""
    try:
        db = get_db_session()
        
        # Get one prediction per match_id for this gameweek
        predictions = db.query(Prediction).filter(
            Prediction.gameweek == gameweek,
            Prediction.match_id.isnot(None)
        ).all()
        
        # Deduplicate: keep one per match_id (the one with earliest created_at)
        seen = {}
        for pred in predictions:
            if pred.match_id not in seen or pred.created_at < seen[pred.match_id].created_at:
                seen[pred.match_id] = pred
        predictions = list(seen.values())
        
        # Fetch corresponding Actual records
        match_ids = [p.match_id for p in predictions]
        actuals_map = {}
        if match_ids:
            for act in db.query(Actual).filter(Actual.match_id.in_(match_ids)).all():
                actuals_map[act.match_id] = act
        
        db.close()
        
        result = {}
        for pred in predictions:
            if pred.match_id:
                act = actuals_map.get(pred.match_id)
                ensemble_home = pred.ensemble_home_prob or pred.base_home_prob
                ensemble_draw = pred.ensemble_draw_prob or pred.base_draw_prob
                ensemble_away = pred.ensemble_away_prob or pred.base_away_prob
                
                result[pred.match_id] = {
                    "id": pred.id,
                    "match_id": pred.match_id,
                    "home_team": pred.home_team,
                    "away_team": pred.away_team,
                    "gameweek": pred.gameweek,
                    "predicted_outcome": pred.predicted_outcome,
                    "predicted_score": {
                        "home": pred.predicted_home_goals,
                        "away": pred.predicted_away_goals
                    },
                    "outcome_probabilities": {
                        "home_win": ensemble_home,
                        "draw": ensemble_draw,
                        "away_win": ensemble_away
                    },
                    "base_outcome_probabilities": {
                        "home_win": pred.base_home_prob,
                        "draw": pred.base_draw_prob,
                        "away_win": pred.base_away_prob
                    },
                    "lineup_outcome_probabilities": {
                        "home_win": pred.lineup_home_prob,
                        "draw": pred.lineup_draw_prob,
                        "away_win": pred.lineup_away_prob
                    },
                    "confidence": pred.confidence,
                    "ensemble_method": pred.ensemble_method,
                    "created_at": pred.created_at.isoformat(),
                    "actual_result": {
                        "home_goals": act.actual_home_goals if act else None,
                        "away_goals": act.actual_away_goals if act else None,
                        "outcome": act.actual_outcome if act else None
                    } if act else None
                }
        
        return {
            "gameweek": gameweek,
            "predictions": result,
            "total": len(result)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving gameweek predictions: {str(e)}")


@app.get("/prediction-stats")
async def get_prediction_stats(user: str = Depends(get_current_user)):
    """Get prediction accuracy statistics"""
    try:
        db = get_db_session()
        
        # Get all Actual records with outcome, joined with Prediction for correctness check
        completed_actuals = db.query(Actual).filter(
            Actual.actual_outcome.isnot(None)
        ).all()
        
        if not completed_actuals:
            return {
                "total_predictions": 0,
                "outcome_accuracy": 0,
                "message": "No completed matches to analyze yet"
            }
        
        # Fetch corresponding predictions for correctness + ensemble_method grouping
        act_match_ids = [a.match_id for a in completed_actuals if a.match_id]
        preds_map = {}
        if act_match_ids:
            for p in db.query(Prediction).filter(Prediction.match_id.in_(act_match_ids)).all():
                preds_map[p.match_id] = p
        
        total = len(completed_actuals)
        correct_outcomes = sum(
            1 for a in completed_actuals
            if preds_map.get(a.match_id) and preds_map[a.match_id].predicted_outcome == a.actual_outcome
        )
        outcome_accuracy = (correct_outcomes / total * 100) if total > 0 else 0
        
        # Group by ensemble method
        by_method = {}
        for act in completed_actuals:
            pred = preds_map.get(act.match_id)
            method = (pred.ensemble_method if pred else None) or "unknown"
            if method not in by_method:
                by_method[method] = {"total": 0, "correct_outcomes": 0}
            by_method[method]["total"] += 1
            if pred and pred.predicted_outcome == act.actual_outcome:
                by_method[method]["correct_outcomes"] += 1
        
        # Calculate accuracy by method
        method_accuracy = {}
        for method, stats in by_method.items():
            method_accuracy[method] = {
                "total": stats["total"],
                "correct_outcomes": stats["correct_outcomes"],
                "outcome_accuracy": round(stats["correct_outcomes"] / stats["total"] * 100, 2) if stats["total"] > 0 else 0
            }
        
        db.close()
        return {
            "total_predictions": total,
            "correct_outcomes": correct_outcomes,
            "outcome_accuracy": round(outcome_accuracy, 2),
            "by_method": method_accuracy
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating statistics: {str(e)}")


class ContactMessage(BaseModel):
    """Contact form message"""
    email: EmailStr
    message: str


class ContactMessageDB(BaseModel):
    """Contact form message for database storage"""
    sender_name: Optional[str] = None  # Optional
    social_handle: Optional[str] = None  # Optional
    email: EmailStr  # Required
    message: str  # Required


@app.post("/send-contact")
async def send_contact_message(contact: ContactMessage, user: str = Depends(get_current_user)):
    """Send contact form message to admin email"""
    try:
        # Email configuration
        recipient_email = "bs426808@gmail.com"
        sender_email = "noreply@bhakundo.com"  # This will be overridden by Gmail
        
        # Create message
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"Bhakundo Contact Form - Message from {contact.email}"
        msg['From'] = contact.email
        msg['To'] = recipient_email
        
        # Create email body
        html_content = f"""
        <html>
          <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
            <div style="max-width: 600px; margin: 0 auto; padding: 20px; border: 1px solid #ddd; border-radius: 10px;">
              <h2 style="color: #3B82F6; border-bottom: 2px solid #3B82F6; padding-bottom: 10px;">New Contact Form Message</h2>
              
              <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 20px 0;">
                <p style="margin: 5px 0;"><strong>From:</strong> {contact.email}</p>
                <p style="margin: 5px 0;"><strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
              </div>
              
              <div style="margin: 20px 0;">
                <h3 style="color: #3B82F6;">Message:</h3>
                <div style="background-color: #ffffff; padding: 15px; border-left: 4px solid #3B82F6; border-radius: 5px;">
                  <p style="white-space: pre-wrap;">{contact.message}</p>
                </div>
              </div>
              
              <hr style="border: none; border-top: 1px solid #ddd; margin: 20px 0;">
              <p style="color: #666; font-size: 12px; text-align: center;">
                This message was sent from the Bhakundo Premier League Predictor contact form.
              </p>
            </div>
          </body>
        </html>
        """
        
        text_content = f"""
        New Contact Form Message from Bhakundo Premier League Predictor
        
        From: {contact.email}
        Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Message:
        {contact.message}
        
        ---
        This message was sent from the Bhakundo Premier League Predictor contact form.
        """
        
        # Attach both plain text and HTML versions
        part1 = MIMEText(text_content, 'plain')
        part2 = MIMEText(html_content, 'html')
        msg.attach(part1)
        msg.attach(part2)
        
        # Try to send email using Gmail's SMTP (requires app password or OAuth2)
        # Note: For production, you'll need to configure Gmail app password or use a transactional email service
        try:
            # Using local SMTP server or Gmail (you'll need to configure credentials)
            # For now, we'll just log and return success
            print(f"\n{'='*60}")
            print(f"📧 NEW CONTACT FORM MESSAGE")
            print(f"{'='*60}")
            print(f"From: {contact.email}")
            print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"\nMessage:\n{contact.message}")
            print(f"{'='*60}\n")
            
            # For production: Uncomment and configure with Gmail app password
            # server = smtplib.SMTP('smtp.gmail.com', 587)
            # server.starttls()
            # server.login('your_gmail@gmail.com', 'your_app_password')
            # server.send_message(msg)
            # server.quit()
            
            return {
                "success": True,
                "message": "Message sent successfully! We'll get back to you soon.",
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as email_error:
            print(f"⚠️  Email sending failed: {str(email_error)}")
            print(f"Message logged locally from {contact.email}")
            # Still return success since message is logged
            return {
                "success": True,
                "message": "Message received and logged. We'll get back to you soon.",
                "timestamp": datetime.now().isoformat()
            }
            
    except Exception as e:
        print(f"❌ Error processing contact form: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error sending message: {str(e)}")


@app.post("/contact-message")
async def submit_contact_message(contact: ContactMessageDB, user: str = Depends(get_current_user)):
    """Submit contact form message and save to database"""
    try:
        db = get_db_session()
        
        # Create new message record
        message = Message(
            sender_name=contact.sender_name,
            social_handle=contact.social_handle,
            email=contact.email,
            message=contact.message
        )
        
        # Add to database
        db.add(message)
        db.commit()
        
        message_id = str(message.message_id)
        db.close()
        
        print(f"\n{'='*60}")
        print(f"📧 NEW CONTACT FORM MESSAGE RECEIVED")
        print(f"{'='*60}")
        print(f"Message ID: {message_id}")
        if contact.sender_name:
            print(f"Name: {contact.sender_name}")
        if contact.social_handle:
            print(f"Instagram: {contact.social_handle}")
        print(f"Email: {contact.email}")
        print(f"Message: {contact.message}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")
        
        return {
            "success": True,
            "message": "Message sent successfully! We'll get back to you soon.",
            "message_id": message_id,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        print(f"❌ Error saving contact message: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error saving message: {str(e)}")


@app.post("/update-prediction-results")
async def update_prediction_results(gameweek: Optional[int] = None, user: str = Depends(get_current_user)):
    """
    Fetch finished matches from the Football API and upsert scores into the actual table.
    Matches by (home_team, away_team, gameweek) so match_id source doesn't matter.
    """
    try:
        db = get_db_session()
        current_gw = football_api.get_current_gameweek()
        gameweeks_to_sync = [gameweek] if gameweek else list(range(max(1, current_gw - 4), current_gw + 1))
        result = football_api.sync_actual_from_api(db, gameweeks=gameweeks_to_sync)
        db.close()
        return {
            "status": "success",
            "message": f"Synced actual results for gameweeks {gameweeks_to_sync}",
            "updated": result["updated"],
            "inserted": result["inserted"],
            "errors": result["errors"],
            "gameweeks_synced": gameweeks_to_sync,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating results: {str(e)}")


@app.get("/sync-all-results")
async def sync_all_results(user: str = Depends(get_current_user)):
    """
    Sync actual results for all tracked gameweeks (GW1 → current) from the Football API.
    """
    try:
        db = get_db_session()
        current_gw = football_api.get_current_gameweek()
        all_gameweeks = list(range(1, current_gw + 1))
        result = football_api.sync_actual_from_api(db, gameweeks=all_gameweeks)
        db.close()
        return {
            "status": "success",
            "message": f"Synced GW1-{current_gw}",
            "updated": result["updated"],
            "inserted": result["inserted"],
            "errors": result["errors"],
            "gameweeks_synced": len(all_gameweeks),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error syncing results: {str(e)}")


@app.get("/game-of-gw")
async def get_game_of_the_gw(user: str = Depends(get_current_user)):
    """
    Return the latest active Game of the GW entry, joined with prediction & actual tables.
    Table: game_of_the_gw
    """
    from sqlalchemy import text as sa_text
    try:
        db = get_db_session()
        row = db.execute(sa_text("""
            SELECT
                m.id            AS gotgw_id,
                m.actual_id,
                m.gameweek,
                m.match_date,
                m.home_team,
                m.away_team,
                m.reason,
                p.predicted_home_goals,
                p.predicted_away_goals,
                p.predicted_outcome,
                p.ensemble_home_prob,
                p.ensemble_draw_prob,
                p.ensemble_away_prob,
                p.confidence,
                p.verdict,
                a.actual_home_goals,
                a.actual_away_goals,
                a.status
            FROM game_of_the_gw m
            LEFT JOIN actual     a ON a.id      = m.actual_id
            LEFT JOIN prediction p ON p.match_id = a.match_id
            WHERE m.is_active = true
            ORDER BY m.id DESC
            LIMIT 1
        """)).fetchone()
        db.close()

        if not row:
            raise HTTPException(status_code=404, detail="No active game of the GW found")

        data = dict(row._mapping)
        if data.get("match_date") is not None:
            data["match_date"] = data["match_date"].isoformat()
        return data

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching Game of the GW: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Enhanced Premier League Predictor API 2026-27...")
    print(f"📊 Models: Enhanced v3 (125 combined features)")
    print(f"⚽ Teams: {len(CURRENT_SEASON_TEAMS)}")
    print("📝 Manual retraining mode: Retrain locally and redeploy")
    uvicorn.run(app, host="0.0.0.0", port=8000)
