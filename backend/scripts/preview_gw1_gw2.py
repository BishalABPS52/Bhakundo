#!/usr/bin/env python3
"""
Preview: GW1 + GW2 2026-27 predictions using the newly trained v4 models.
Runs standalone — no server needed.

Usage:
  python3 backend/scripts/preview_gw1_gw2.py
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from backend.ensemble_predictor import poisson_scoreline
load_dotenv(PROJECT_ROOT / 'backend' / '.env')

MODELS_DIR = PROJECT_ROOT / 'required' / 'data' / 'models'
RAW_DIR    = PROJECT_ROOT / 'required' / 'data' / 'raw' / 'pl'

# ── Load models ────────────────────────────────────────────────────────────────
import joblib

print("Loading models...", end=' ', flush=True)
ens  = joblib.load(MODELS_DIR / 'pl_ensemble_model.pkl')
sc   = joblib.load(MODELS_DIR / 'pl_score_model.pkl')
print("✅")

models      = ens['models']        # [xgb, lgbm, cat]
meta_lr     = ens['meta_learner']
scaler_out  = ens['scaler']
feat_cols   = ens['feature_columns']
rev_map     = ens['reverse_mapping']  # {0:'Home Win', 1:'Draw', 2:'Away Win'}

score_h_models = sc['home_models']   # [xgb, lgbm, cat]
score_a_models = sc['away_models']
scaler_sc      = sc['scaler']
score_feats    = sc['feature_columns']

# ── Fetch GW1+GW2 fixtures from DB ────────────────────────────────────────────
from backend.database import engine
import sqlalchemy as sa

with engine.connect() as conn:
    rows = conn.execute(sa.text("""
        SELECT gameweek, home_team, away_team, match_date
        FROM actual
        WHERE season = '2026-27' AND gameweek <= 2
        ORDER BY gameweek, match_date
    """)).fetchall()

fixtures = [{'gw': r[0], 'home': r[1], 'away': r[2], 'date': r[3]} for r in rows]
print(f"Found {len(fixtures)} fixtures for GW1–GW2")

# ── Load historical data for feature computation ───────────────────────────────
df_hist = pd.read_csv(RAW_DIR / 'pl_2010_2026_train_data.csv')
df_hist['match_date'] = pd.to_datetime(df_hist['match_date'], utc=True, errors='coerce')
df_hist = df_hist.dropna(subset=['match_date']).sort_values('match_date').reset_index(drop=True)

# Promoted to 2026-27 from Championship — Leeds & Sunderland SURVIVED 2025-26 (not promoted)
PROMOTED = {'Coventry City FC', 'Hull City AFC', 'Ipswich Town FC'}


def _form(team, hist, n, venue='all'):
    if venue == 'home':
        tm = hist[hist['home_team']==team].copy(); tm['gf']=tm['home_goals']; tm['ga']=tm['away_goals']
    elif venue == 'away':
        tm = hist[hist['away_team']==team].copy(); tm['gf']=tm['away_goals']; tm['ga']=tm['home_goals']
    else:
        h = hist[hist['home_team']==team].copy(); h['gf']=h['home_goals']; h['ga']=h['away_goals']
        a = hist[hist['away_team']==team].copy(); a['gf']=a['away_goals']; a['ga']=a['home_goals']
        tm = pd.concat([h, a])
    tm = tm.sort_values('match_date').tail(n)
    if len(tm)==0:
        return {'pts':0,'ppg':0,'gf':0,'ga':0,'gd':0,'wins':0,'draws':0,'losses':0,
                'cs':0,'btts':0,'o25':0,'avg_gf':0,'avg_ga':0,'n':0}
    tm=tm.copy()
    tm['W']=(tm['gf']>tm['ga']).astype(int); tm['D']=(tm['gf']==tm['ga']).astype(int); tm['L']=(tm['gf']<tm['ga']).astype(int)
    tm['pts_m']=tm['W']*3+tm['D']
    gf=int(tm['gf'].sum()); ga=int(tm['ga'].sum())
    return {'pts':int(tm['pts_m'].sum()),'ppg':float(tm['pts_m'].mean()),
            'gf':gf,'ga':ga,'gd':gf-ga,
            'wins':int(tm['W'].sum()),'draws':int(tm['D'].sum()),'losses':int(tm['L'].sum()),
            'cs':int((tm['ga']==0).sum()),'btts':int(((tm['gf']>0)&(tm['ga']>0)).sum()),
            'o25':int(((tm['gf']+tm['ga'])>2.5).sum()),
            'avg_gf':gf/len(tm),'avg_ga':ga/len(tm),'n':len(tm)}


def _attack_defense(team, hist, role='home', window=10):
    if role=='home':
        scored=hist[hist['home_team']==team]['home_goals'].tail(window)
        conceded=hist[hist['home_team']==team]['away_goals'].tail(window)
    else:
        scored=hist[hist['away_team']==team]['away_goals'].tail(window)
        conceded=hist[hist['away_team']==team]['home_goals'].tail(window)
    lg=(hist['home_goals'].mean() if role=='home' else hist['away_goals'].mean()) if len(hist)>0 else 1.3
    atk=scored.mean() if len(scored)>0 else lg
    dfs=conceded.mean() if len(conceded)>0 else lg
    return atk/max(lg,0.1), dfs/max(lg,0.1)


def _h2h(home, away, hist, n=5):
    mask=(((hist['home_team']==home)&(hist['away_team']==away))|((hist['home_team']==away)&(hist['away_team']==home)))
    m=hist[mask].tail(n)
    if len(m)==0:
        return {'h2h_n':0,'h2h_hw':0,'h2h_aw':0,'h2h_d':0,'h2h_hwr':0.45,'h2h_avg_g':2.7}
    hw=ad=dr=0; goals=[]
    for _,r in m.iterrows():
        hg,ag=(r['home_goals'],r['away_goals']) if r['home_team']==home else (r['away_goals'],r['home_goals'])
        goals.append(hg+ag)
        if hg>ag: hw+=1
        elif ag>hg: ad+=1
        else: dr+=1
    k=len(m)
    return {'h2h_n':k,'h2h_hw':hw,'h2h_aw':ad,'h2h_d':dr,'h2h_hwr':hw/k,'h2h_avg_g':float(np.mean(goals))}


def build_match_features(home, away, gw, hist):
    """Build the same feature vector used during training."""
    f = {}

    for pfx, team, venue in [('home',home,'all'),('away',away,'all'),
                               ('home_v',home,'home'),('away_v',away,'away')]:
        for n, tag in [(5,'5'),(10,'10')]:
            for k,v in _form(team, hist, n, venue).items():
                f[f'{pfx}_f{tag}_{k}'] = v

    for pfx, team in [('home',home),('away',away)]:
        for k,v in _form(team, hist, 3).items():
            f[f'{pfx}_f3_{k}'] = v

    for pfx, team in [('home',home),('away',away)]:
        l5n=max(_form(team,hist,5)['n'],1); l10n=max(_form(team,hist,10)['n'],1)
        l5=_form(team,hist,5)['pts']/(l5n*3); l10=_form(team,hist,10)['pts']/(l10n*3)
        f[f'{pfx}_momentum'] = l5-l10

    h_atk,h_def=_attack_defense(home,hist,'home',10)
    a_atk,a_def=_attack_defense(away,hist,'away',10)
    f.update({'home_atk_str':h_atk,'home_def_str':h_def,'away_atk_str':a_atk,'away_def_str':a_def,
              'atk_diff':h_atk-a_atk,'def_diff':a_def-h_def})

    hist_s=hist[hist['season']=='2025-26']
    for pfx, team in [('home',home),('away',away)]:
        h_=hist_s[hist_s['home_team']==team].copy(); h_['gf']=h_['home_goals']; h_['ga']=h_['away_goals']
        a_=hist_s[hist_s['away_team']==team].copy(); a_['gf']=a_['away_goals']; a_['ga']=a_['home_goals']
        tm_=pd.concat([h_,a_])
        if len(tm_)>0:
            tm_['W']=(tm_['gf']>tm_['ga']).astype(int); tm_['D']=(tm_['gf']==tm_['ga']).astype(int)
            n=len(tm_)
            f[f'{pfx}_season_ppg']=(tm_['W'].sum()*3+tm_['D'].sum())/n
            f[f'{pfx}_season_gf_pg']=float(tm_['gf'].mean())
            f[f'{pfx}_season_ga_pg']=float(tm_['ga'].mean())
            f[f'{pfx}_season_played']=n
        else:
            f[f'{pfx}_season_ppg']=0; f[f'{pfx}_season_gf_pg']=0
            f[f'{pfx}_season_ga_pg']=0; f[f'{pfx}_season_played']=0

    for pfx, team in [('home',home),('away',away)]:
        h_=hist[hist['home_team']==team].copy(); h_['gf']=h_['home_goals']; h_['ga']=h_['away_goals']
        a_=hist[hist['away_team']==team].copy(); a_['gf']=a_['away_goals']; a_['ga']=a_['home_goals']
        tm_=pd.concat([h_,a_]).sort_values('match_date').tail(10)
        if len(tm_)>2:
            tm_['p_']=np.where(tm_['gf']>tm_['ga'],3,np.where(tm_['gf']==tm_['ga'],1,0))
            f[f'{pfx}_consistency']=float(tm_['p_'].std())
        else:
            f[f'{pfx}_consistency']=1.5

    f.update({'home_rest':7.0,'away_rest':7.0,'rest_adv':0.0})

    # ELO: compute from scratch using full history
    elo = {}
    DEFAULT_PL=1500.0; DEFAULT_PROMO=1350.0
    for _,r in hist.iterrows():
        for t in [r['home_team'],r['away_team']]:
            if t not in elo:
                elo[t]=DEFAULT_PROMO if t in PROMOTED else DEFAULT_PL
        hg,ag=r['home_goals'],r['away_goals']
        h_=r['home_team']; a_=r['away_team']
        outcome=0 if hg>ag else (1 if hg==ag else 2)
        eh=1/(1+10**((elo.get(a_,DEFAULT_PL)-elo.get(h_,DEFAULT_PL))/400))
        sh=[1,0.5,0][outcome]
        elo[h_]=elo.get(h_,DEFAULT_PL)+32*(sh-eh)
        elo[a_]=elo.get(a_,DEFAULT_PL)+32*((1-sh)-(1-eh))
    he=elo.get(home,DEFAULT_PROMO if home in PROMOTED else DEFAULT_PL)
    ae=elo.get(away,DEFAULT_PROMO if away in PROMOTED else DEFAULT_PL)
    f.update({'home_elo':he,'away_elo':ae,'elo_diff':he-ae,'elo_ratio':he/max(ae,1)})

    f.update(_h2h(home,away,hist))

    f.update({'gameweek':float(gw),'season_progress':float(gw)/38.0})
    f.update({'home_promoted':int(home in PROMOTED),'away_promoted':int(away in PROMOTED),
              'promo_match':int(home in PROMOTED or away in PROMOTED)})

    lg_h=hist['home_goals'].mean() if len(hist)>0 else 1.4
    lg_a=hist['away_goals'].mean() if len(hist)>0 else 1.1
    lam_h=max(h_atk*a_def*lg_h,0.1); lam_a=max(a_atk*h_def*lg_a,0.1)
    f.update({'lambda_h':lam_h,'lambda_a':lam_a,'lambda_diff':lam_h-lam_a})

    for key in ['f5_pts','f5_ppg','f5_gd','f10_ppg','f10_gd','f5_wins']:
        f[f'diff_{key}']=f.get(f'home_{key}',0)-f.get(f'away_{key}',0)

    # Align to model feature columns (fill missing with 0)
    vec = np.array([f.get(c, 0) for c in feat_cols], dtype=float)
    vec = np.nan_to_num(vec, nan=0.0)
    return vec


def predict_match(home, away, gw):
    """Full ensemble prediction for a single match."""
    vec = build_match_features(home, away, gw, df_hist)

    # Outcome
    X_sc = scaler_out.transform([vec])
    probas = []
    for m in models:
        probas.append(m.predict_proba(X_sc)[0])
    meta_in = np.concatenate(probas).reshape(1, -1)
    outcome_probs = meta_lr.predict_proba(meta_in)[0]   # [home_win, draw, away_win]

    pred_outcome_idx = int(outcome_probs.argmax())
    pred_outcome = rev_map[pred_outcome_idx]

    # Score
    vec_sc = scaler_sc.transform([vec[:len(score_feats)]] if len(score_feats) < len(vec)
                                  else [vec])
    # Use score model features (may differ from outcome features)
    sc_vec = np.array([f_dict.get(c, 0) if (f_dict := {c2: vec[i2] for i2, c2 in enumerate(feat_cols)}) else 0
                       for c in score_feats], dtype=float)
    sc_vec = np.nan_to_num(sc_vec, nan=0.0)
    vec_sc2 = scaler_sc.transform([sc_vec])
    hg_pred = np.mean([m.predict(vec_sc2)[0] for m in score_h_models])
    ag_pred = np.mean([m.predict(vec_sc2)[0] for m in score_a_models])
    # Use stochastic Poisson sampling for realistic scorelines (0-0, 3-1, etc.)
    # outcome_probs is [home, draw, away], poisson_scoreline expects [away, draw, home]
    outcome_proba = np.array([outcome_probs[2], outcome_probs[1], outcome_probs[0]])
    hg_pred, ag_pred = poisson_scoreline(hg_pred, ag_pred, outcome_proba)

    return {
        'outcome': pred_outcome,
        'home_win': outcome_probs[0],
        'draw':     outcome_probs[1],
        'away_win': outcome_probs[2],
        'pred_home_goals': hg_pred,
        'pred_away_goals': ag_pred,
    }


# ── Print predictions ──────────────────────────────────────────────────────────
BAR = '═' * 90

print(f'\n{BAR}')
print(f'  🏴󠁧󠁢󠁥󠁮󠁧󠁿  2026-27 PREMIER LEAGUE — MATCH PREDICTIONS  (Model v4 · XGB+LGBM+CatBoost OOF Ensemble)')
print(f'{BAR}')

current_gw = None
for fix in fixtures:
    gw   = fix['gw']
    home = fix['home']
    away = fix['away']
    raw_date = fix['date']

    try:
        if hasattr(raw_date, 'tzinfo') and raw_date.tzinfo:
            dt = raw_date
        else:
            dt = pd.to_datetime(raw_date, utc=True)
        date_str = dt.strftime('%a %d %b %Y  %H:%M UTC')
    except Exception:
        date_str = str(raw_date)[:16]

    if gw != current_gw:
        current_gw = gw
        print(f'\n  ┌─ GAMEWEEK {gw} ──────────────────────────────────────────────────────────────┐')

    p = predict_match(home, away, gw)

    hn = round(p['home_win'] * 100)
    dn = round(p['draw']     * 100)
    an = round(p['away_win'] * 100)
    score = f"{int(round(p['pred_home_goals']))} - {int(round(p['pred_away_goals']))}"
    outcome_short = {'Home Win':'HOME WIN','Draw':'DRAW','Away Win':'AWAY WIN'}[p['outcome']]

    # Confidence bar (★ per 10%)
    conf_pct = max(hn, dn, an)
    stars = '★' * (conf_pct // 10) + '☆' * (10 - conf_pct // 10)

    print(f'  │')
    print(f'  │  📅  {date_str}')
    print(f'  │  ⚽  {home:<35}  vs  {away:<35}')
    print(f'  │  🎯  Predicted score : {score}')
    print(f'  │  📊  Probabilities   : Home {hn:2d}%  │  Draw {dn:2d}%  │  Away {an:2d}%')
    print(f'  │  🏆  Verdict         : {outcome_short}  (confidence: {stars}  {conf_pct}%)')

print(f'\n  └{"─"*86}┘')
print(f'\n{BAR}')
print(f'  Model: XGBoost + LightGBM + CatBoost  │  5-fold OOF Stacking  │  v4 (trained 2026-07-29)')
print(f'  Data:  6,019 PL matches (2010-26) + 1,264 promoted-team Championship matches')
print(f'{BAR}\n')
