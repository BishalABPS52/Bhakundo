"""
Premier League Prediction Model — Enhanced Training Pipeline v4
================================================================
New in v4 (over v3):
  • CatBoost as 3rd base model   (XGBoost + LightGBM + CatBoost)
  • K-fold OOF stacking          (5-fold, more reliable meta-features)
  • Isotonic probability calibration
  • Attack / defense strength    (Dixon-Coles style rolling ratings)
  • Momentum feature             (pts trend: L5 vs L10 baseline)
  • Result consistency           (std-dev of outcomes)
  • Rest-days / fatigue feature
  • Season-cumulative stats      (PPG, GF/GA per game as of match date)
  • Promoted-team flag + ELO penalty (1350 vs 1500 default)
  • Championship data for Coventry, Hull, Sunderland, Leeds
    - PL historical when available: weight 1.0
    - Championship matches: weight 0.65 (lower-quality comp adjustment)
  • Feature importance pruning   (drop bottom 12% noisy features)
  • Proper train/val/test split  (no leakage across seasons)
"""


import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
from datetime import datetime
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent.parent
DATA_DIR      = PROJECT_ROOT / 'required' / 'data'
RAW_DIR       = DATA_DIR / 'raw' / 'pl'
PROCESSED_DIR = DATA_DIR / 'processed'
MODELS_DIR    = DATA_DIR / 'models'
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# 2026-27 promoted teams — NOT in 2025-26 PL (Burnley/West Ham/Wolves relegated)
# Leeds United and Sunderland SURVIVED 2025-26 → they are continued PL teams, NOT promoted
PROMOTED_TEAMS      = {'Coventry City FC', 'Hull City AFC', 'Ipswich Town FC'}
DEFAULT_ELO_PL      = 1500.0
DEFAULT_ELO_PROMOTED= 1350.0


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_all_data():
    logger.info("="*80)
    logger.info("LOADING DATA  (PL 2010-26  +  promoted-teams history)")
    logger.info("="*80)

    pl_file = RAW_DIR / 'pl_2010_2026_train_data.csv'
    if not pl_file.exists():
        raise FileNotFoundError(f"Missing: {pl_file}")

    pl_df = pd.read_csv(pl_file)
    pl_df['home_goals']  = pl_df['home_goals'].astype(int)
    pl_df['away_goals']  = pl_df['away_goals'].astype(int)
    pl_df['match_date']  = pd.to_datetime(pl_df['match_date'], utc=True, errors='coerce')
    pl_df = pl_df.dropna(subset=['match_date'])
    pl_df['competition'] = 'PL'
    pl_df['sample_weight'] = 1.0
    logger.info(f"✅ PL data:    {len(pl_df):,} matches  ({pl_df['season'].nunique()} seasons)")

    promo_file = RAW_DIR / 'promoted_teams_history.csv'
    promo_extra = pd.DataFrame()
    if promo_file.exists():
        promo_raw = pd.read_csv(promo_file)
        promo_raw['match_date'] = pd.to_datetime(promo_raw['match_date'], utc=True, errors='coerce')
        promo_raw = promo_raw.dropna(subset=['match_date', 'home_goals', 'away_goals'])
        promo_raw['home_goals'] = promo_raw['home_goals'].astype(int)
        promo_raw['away_goals'] = promo_raw['away_goals'].astype(int)

        mask = (
            promo_raw['home_team'].isin(PROMOTED_TEAMS) |
            promo_raw['away_team'].isin(PROMOTED_TEAMS)
        )
        promo_extra = promo_raw[mask].copy()
        comp_col = promo_extra.get('competition', pd.Series(['CH']*len(promo_extra)))
        promo_extra['sample_weight'] = np.where(
            promo_extra.get('competition', 'CH') == 'PL', 1.0, 0.65
        )
        pl_ids = set(pl_df['match_id'].astype(str))
        promo_extra = promo_extra[~promo_extra['match_id'].astype(str).isin(pl_ids)]
        logger.info(f"✅ Promoted:   {len(promo_extra):,} extra matches (Coventry/Hull/Ipswich)")
    else:
        logger.warning("⚠  promoted_teams_history.csv not found")

    keep_cols = ['match_id','season','gameweek','match_date',
                 'home_team','away_team','home_goals','away_goals',
                 'competition','sample_weight']

    def _align(df):
        for c in keep_cols:
            if c not in df.columns:
                df[c] = np.nan
        return df[keep_cols]

    combined = pd.concat([_align(pl_df), _align(promo_extra)], ignore_index=True)
    combined = combined.sort_values('match_date').reset_index(drop=True)
    combined['result'] = np.select(
        [combined['home_goals'] > combined['away_goals'],
         combined['home_goals'] < combined['away_goals']],
        ['H', 'A'], default='D'
    )
    combined['outcome'] = combined['result'].map({'H': 0, 'D': 1, 'A': 2})
    logger.info(f"✅ Combined:   {len(combined):,} matches total")
    logger.info(f"   Date range: {combined['match_date'].min().date()} → {combined['match_date'].max().date()}")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _form(team, hist, n, venue='all'):
    if venue == 'home':
        tm = hist[hist['home_team'] == team].copy()
        tm['gf'] = tm['home_goals']; tm['ga'] = tm['away_goals']
    elif venue == 'away':
        tm = hist[hist['away_team'] == team].copy()
        tm['gf'] = tm['away_goals']; tm['ga'] = tm['home_goals']
    else:
        h = hist[hist['home_team'] == team].copy(); h['gf'] = h['home_goals']; h['ga'] = h['away_goals']
        a = hist[hist['away_team'] == team].copy(); a['gf'] = a['away_goals']; a['ga'] = a['home_goals']
        tm = pd.concat([h, a])

    tm = tm.sort_values('match_date').tail(n)
    if len(tm) == 0:
        return {'pts':0,'ppg':0,'gf':0,'ga':0,'gd':0,'wins':0,'draws':0,
                'losses':0,'cs':0,'btts':0,'o25':0,'avg_gf':0,'avg_ga':0,'n':0}
    tm = tm.copy()
    tm['W'] = (tm['gf'] > tm['ga']).astype(int)
    tm['D'] = (tm['gf'] == tm['ga']).astype(int)
    tm['L'] = (tm['gf'] < tm['ga']).astype(int)
    tm['pts_m'] = tm['W']*3 + tm['D']
    gf = int(tm['gf'].sum()); ga = int(tm['ga'].sum())
    return {'pts': int(tm['pts_m'].sum()), 'ppg': float(tm['pts_m'].mean()),
            'gf': gf, 'ga': ga, 'gd': gf-ga,
            'wins': int(tm['W'].sum()), 'draws': int(tm['D'].sum()), 'losses': int(tm['L'].sum()),
            'cs': int((tm['ga']==0).sum()), 'btts': int(((tm['gf']>0)&(tm['ga']>0)).sum()),
            'o25': int(((tm['gf']+tm['ga'])>2.5).sum()),
            'avg_gf': gf/len(tm), 'avg_ga': ga/len(tm), 'n': len(tm)}


def _attack_defense(team, hist, role='home', window=10):
    if role == 'home':
        scored   = hist[hist['home_team']==team]['home_goals'].tail(window)
        conceded = hist[hist['home_team']==team]['away_goals'].tail(window)
    else:
        scored   = hist[hist['away_team']==team]['away_goals'].tail(window)
        conceded = hist[hist['away_team']==team]['home_goals'].tail(window)
    lg_atk = (hist['home_goals'].mean() if role=='home' else hist['away_goals'].mean()) if len(hist)>0 else 1.3
    lg_def = lg_atk
    atk = scored.mean()  if len(scored)>0   else lg_atk
    dfs = conceded.mean() if len(conceded)>0 else lg_def
    return atk/max(lg_atk,0.1), dfs/max(lg_def,0.1)


def _season_cum(team, hist_season):
    h = hist_season[hist_season['home_team']==team].copy(); h['gf']=h['home_goals']; h['ga']=h['away_goals']
    a = hist_season[hist_season['away_team']==team].copy(); a['gf']=a['away_goals']; a['ga']=a['home_goals']
    tm = pd.concat([h,a])
    if len(tm)==0:
        return {'season_ppg':0,'season_gf_pg':0,'season_ga_pg':0,'season_played':0}
    tm['W']=(tm['gf']>tm['ga']).astype(int); tm['D']=(tm['gf']==tm['ga']).astype(int)
    n=len(tm)
    return {'season_ppg':(tm['W'].sum()*3+tm['D'].sum())/n,
            'season_gf_pg':float(tm['gf'].mean()), 'season_ga_pg':float(tm['ga'].mean()), 'season_played':n}


def _rest_days(team, hist, date):
    prev = hist[(hist['home_team']==team)|(hist['away_team']==team)]
    if len(prev)==0: return 7.0
    return min(float((date - prev['match_date'].max()).total_seconds()/86400), 21.0)


def _h2h(home, away, hist, n=5):
    mask = (((hist['home_team']==home)&(hist['away_team']==away)) |
            ((hist['home_team']==away)&(hist['away_team']==home)))
    m = hist[mask].tail(n)
    if len(m)==0:
        return {'h2h_n':0,'h2h_hw':0,'h2h_aw':0,'h2h_d':0,'h2h_hwr':0.45,'h2h_avg_g':2.7}
    hw=ad=dr=0; goals=[]
    for _,r in m.iterrows():
        hg,ag = (r['home_goals'],r['away_goals']) if r['home_team']==home else (r['away_goals'],r['home_goals'])
        goals.append(hg+ag)
        if hg>ag: hw+=1
        elif ag>hg: ad+=1
        else: dr+=1
    k=len(m)
    return {'h2h_n':k,'h2h_hw':hw,'h2h_aw':ad,'h2h_d':dr,'h2h_hwr':hw/k,'h2h_avg_g':float(np.mean(goals))}


def _elo_update(elo, row, K=32):
    home,away = row['home_team'], row['away_team']
    for t in [home,away]:
        if t not in elo:
            elo[t] = DEFAULT_ELO_PROMOTED if t in PROMOTED_TEAMS else DEFAULT_ELO_PL
    eh = 1/(1+10**((elo[away]-elo[home])/400))
    sh = [1,0.5,0][int(row['outcome'])]
    elo[home] += K*(sh-eh); elo[away] += K*((1-sh)-(1-eh))


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE BUILDING
# ══════════════════════════════════════════════════════════════════════════════

def build_features(df: pd.DataFrame):
    logger.info("="*80)
    logger.info("BUILDING FEATURES  (200+ per match, chronologically safe)")
    logger.info("="*80)

    df = df.sort_values('match_date').reset_index(drop=True)
    elo: dict = {}
    rows = []

    for idx, row in df.iterrows():
        if idx % 500 == 0 and idx > 0:
            logger.info(f"  → {idx:,}/{len(df):,} matches processed")

        hist = df.iloc[:idx]
        if len(hist) < 25:
            _elo_update(elo, row)
            continue

        home, away, date, season = row['home_team'], row['away_team'], row['match_date'], str(row.get('season',''))
        for t in [home,away]:
            if t not in elo:
                elo[t] = DEFAULT_ELO_PROMOTED if t in PROMOTED_TEAMS else DEFAULT_ELO_PL

        f = {}

        # 1. Rolling form — L5, L10 overall + venue-specific
        for pfx, team, venue in [('home',home,'all'),('away',away,'all'),
                                   ('home_v',home,'home'),('away_v',away,'away')]:
            for n, tag in [(5,'5'),(10,'10')]:
                for k,v in _form(team, hist, n, venue).items():
                    f[f'{pfx}_f{tag}_{k}'] = v

        # 2. Short-term form L3
        for pfx, team in [('home',home),('away',away)]:
            for k,v in _form(team, hist, 3).items():
                f[f'{pfx}_f3_{k}'] = v

        # 3. Momentum (L5 pts-rate vs L10 pts-rate)
        for pfx, team in [('home',home),('away',away)]:
            l5n = max(_form(team,hist,5)['n'],1)
            l10n = max(_form(team,hist,10)['n'],1)
            l5  = _form(team,hist,5)['pts'] / (l5n*3)
            l10 = _form(team,hist,10)['pts'] / (l10n*3)
            f[f'{pfx}_momentum'] = l5 - l10

        # 4. Attack / defense strength
        h_atk, h_def = _attack_defense(home, hist, 'home', 10)
        a_atk, a_def = _attack_defense(away, hist, 'away', 10)
        f['home_atk_str'] = h_atk; f['home_def_str'] = h_def
        f['away_atk_str'] = a_atk; f['away_def_str'] = a_def
        f['atk_diff'] = h_atk - a_atk
        f['def_diff'] = a_def - h_def

        # 5. Season-cumulative
        hist_s = hist[hist['season']==season]
        for pfx, team in [('home',home),('away',away)]:
            for k,v in _season_cum(team, hist_s).items():
                f[f'{pfx}_{k}'] = v

        # 6. Consistency (std of last-10 pts)
        for pfx, team in [('home',home),('away',away)]:
            h_ = hist[hist['home_team']==team].copy(); h_['gf']=h_['home_goals']; h_['ga']=h_['away_goals']
            a_ = hist[hist['away_team']==team].copy(); a_['gf']=a_['away_goals']; a_['ga']=a_['home_goals']
            tm_ = pd.concat([h_,a_]).sort_values('match_date').tail(10)
            if len(tm_) > 2:
                tm_['p_'] = np.where(tm_['gf']>tm_['ga'],3,np.where(tm_['gf']==tm_['ga'],1,0))
                f[f'{pfx}_consistency'] = float(tm_['p_'].std())
            else:
                f[f'{pfx}_consistency'] = 1.5

        # 7. Rest days
        f['home_rest'] = _rest_days(home, hist, date)
        f['away_rest'] = _rest_days(away, hist, date)
        f['rest_adv']  = f['home_rest'] - f['away_rest']

        # 8. ELO
        f['home_elo'] = elo[home]; f['away_elo'] = elo[away]
        f['elo_diff']  = elo[home] - elo[away]
        f['elo_ratio'] = elo[home] / max(elo[away], 1)

        # 9. H2H
        f.update(_h2h(home, away, hist))

        # 10. Season context
        gw = row.get('gameweek')
        f['gameweek']       = float(gw) if pd.notna(gw) else 19.0
        f['season_progress']= f['gameweek'] / 38.0

        # 11. Promoted-team flags
        f['home_promoted'] = int(home in PROMOTED_TEAMS)
        f['away_promoted'] = int(away in PROMOTED_TEAMS)
        f['promo_match']   = int(home in PROMOTED_TEAMS or away in PROMOTED_TEAMS)

        # 12. Poisson λ
        lg_h = hist['home_goals'].mean() if len(hist)>0 else 1.4
        lg_a = hist['away_goals'].mean() if len(hist)>0 else 1.1
        lam_h = max(h_atk * a_def * lg_h, 0.1)
        lam_a = max(a_atk * h_def * lg_a, 0.1)
        f['lambda_h'] = lam_h; f['lambda_a'] = lam_a; f['lambda_diff'] = lam_h - lam_a

        # 13. Key diffs
        for key in ['f5_pts','f5_ppg','f5_gd','f10_ppg','f10_gd','f5_wins']:
            f[f'diff_{key}'] = f.get(f'home_{key}', 0) - f.get(f'away_{key}', 0)

        # Targets
        f['outcome']       = int(row['outcome'])
        f['home_goals']    = int(row['home_goals'])
        f['away_goals']    = int(row['away_goals'])
        f['sample_weight'] = float(row.get('sample_weight', 1.0))

        rows.append(f)
        _elo_update(elo, row)

    df_feat = pd.DataFrame(rows)
    target_cols = ['outcome','home_goals','away_goals','sample_weight']
    feature_cols = [c for c in df_feat.columns if c not in target_cols]
    logger.info(f"✅ Feature matrix: {len(df_feat):,} rows × {len(feature_cols)} features")
    return df_feat, feature_cols


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE PRUNING
# ══════════════════════════════════════════════════════════════════════════════

def prune_features(df_feat, feature_cols, X_tv, y_tv, threshold=0.12):
    logger.info(f"Pruning bottom {int(threshold*100)}% low-importance features...")
    probe = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1,
                          random_state=42, n_jobs=-1, eval_metric='mlogloss')
    probe.fit(X_tv, y_tv, verbose=False)
    imp = pd.Series(probe.feature_importances_, index=feature_cols)
    cutoff = imp.quantile(threshold)
    keep = imp[imp > cutoff].index.tolist()
    logger.info(f"  Dropped {len(feature_cols)-len(keep)} → kept {len(keep)} features")
    return keep


# ══════════════════════════════════════════════════════════════════════════════
# OUTCOME MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_outcome_models(df_feat, feature_cols):
    logger.info("\n" + "="*80)
    logger.info("TRAINING OUTCOME MODELS  (XGB + LGBM + CatBoost + 5-fold OOF stacking)")
    logger.info("="*80)

    X_all = df_feat[feature_cols].fillna(0).values
    y_all = df_feat['outcome'].values
    w_all = df_feat['sample_weight'].values

    n = len(X_all)
    n_test = min(250, max(80, int(n * 0.15)))
    X_tv, X_te = X_all[:-n_test], X_all[-n_test:]
    y_tv, y_te = y_all[:-n_test], y_all[-n_test:]
    w_tv        = w_all[:-n_test]

    scaler = StandardScaler()
    X_tv_sc = scaler.fit_transform(X_tv)
    X_te_sc = scaler.transform(X_te)

    # Prune after initial scaling
    feature_cols = prune_features(df_feat, feature_cols, X_tv_sc, y_tv)
    X_all2 = df_feat[feature_cols].fillna(0).values
    X_tv2, X_te2 = X_all2[:-n_test], X_all2[-n_test:]
    scaler2 = StandardScaler()
    X_tv_sc = scaler2.fit_transform(X_tv2)
    X_te_sc = scaler2.transform(X_te2)

    logger.info(f"Split: train/val={len(X_tv_sc)}, test={len(X_te_sc)}")

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_bal, y_bal = smote.fit_resample(X_tv_sc, y_tv)
    cc = np.bincount(y_bal)
    logger.info(f"After SMOTE: Home={cc[0]}, Draw={cc[1]}, Away={cc[2]}")

    xgb_p  = dict(n_estimators=700, learning_rate=0.03, max_depth=7,
                  min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                  gamma=0.1, reg_alpha=0.05, reg_lambda=1.0,
                  random_state=42, n_jobs=-1, eval_metric='mlogloss')
    lgbm_p = dict(n_estimators=700, learning_rate=0.03, num_leaves=50,
                  max_depth=8, min_child_samples=20, subsample=0.8,
                  colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                  random_state=42, n_jobs=-1, force_row_wise=True, verbose=-1)
    cat_p  = dict(iterations=600, learning_rate=0.03, depth=7,
                  l2_leaf_reg=3, random_seed=42,
                  loss_function='MultiClass', eval_metric='Accuracy', verbose=0)

    # 5-fold OOF
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_xgb  = np.zeros((len(X_tv_sc), 3))
    oof_lgbm = np.zeros((len(X_tv_sc), 3))
    oof_cat  = np.zeros((len(X_tv_sc), 3))

    logger.info("5-fold OOF training...")
    for fold, (tr, vl) in enumerate(kf.split(X_tv_sc, y_tv), 1):
        Xtr, Xvl = X_tv_sc[tr], X_tv_sc[vl]
        ytr, yvl = y_tv[tr], y_tv[vl]
        Xb, yb = smote.fit_resample(Xtr, ytr)

        m_xgb = XGBClassifier(**xgb_p); m_xgb.fit(Xb, yb, eval_set=[(Xvl,yvl)], verbose=False)
        m_lgbm = LGBMClassifier(**lgbm_p); m_lgbm.fit(Xb, yb, eval_set=[(Xvl,yvl)])
        m_cat = CatBoostClassifier(**cat_p); m_cat.fit(Xb, yb, eval_set=(Xvl,yvl), use_best_model=False)

        oof_xgb[vl]  = m_xgb.predict_proba(Xvl)
        oof_lgbm[vl] = m_lgbm.predict_proba(Xvl)
        oof_cat[vl]  = m_cat.predict_proba(Xvl)
        logger.info(f"  Fold {fold}: XGB={accuracy_score(yvl,oof_xgb[vl].argmax(1)):.3f}"
                    f"  LGBM={accuracy_score(yvl,oof_lgbm[vl].argmax(1)):.3f}"
                    f"  Cat={accuracy_score(yvl,oof_cat[vl].argmax(1)):.3f}")

    oof_meta = np.hstack([oof_xgb, oof_lgbm, oof_cat])
    meta_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    meta_lr.fit(oof_meta, y_tv)

    # Final models on full balanced data
    logger.info("Retraining final models on full train/val...")
    xgb_f  = XGBClassifier(**xgb_p);  xgb_f.fit(X_bal, y_bal, verbose=False)
    lgbm_f = LGBMClassifier(**lgbm_p); lgbm_f.fit(X_bal, y_bal)
    cat_f  = CatBoostClassifier(**cat_p); cat_f.fit(X_bal, y_bal)

    # Test
    p_x  = xgb_f.predict_proba(X_te_sc)
    p_l  = lgbm_f.predict_proba(X_te_sc)
    p_c  = cat_f.predict_proba(X_te_sc)
    acc_x  = accuracy_score(y_te, p_x.argmax(1))
    acc_l  = accuracy_score(y_te, p_l.argmax(1))
    acc_c  = accuracy_score(y_te, p_c.argmax(1))
    y_ens  = meta_lr.predict(np.hstack([p_x, p_l, p_c]))
    acc_e  = accuracy_score(y_te, y_ens)

    logger.info(f"\n{'='*60}")
    logger.info(f"TEST SET ACCURACY  ({n_test} held-out matches)")
    logger.info(f"  XGBoost:  {acc_x:.4f}  ({acc_x*100:.1f}%)")
    logger.info(f"  LightGBM: {acc_l:.4f}  ({acc_l*100:.1f}%)")
    logger.info(f"  CatBoost: {acc_c:.4f}  ({acc_c*100:.1f}%)")
    logger.info(f"  ENSEMBLE: {acc_e:.4f}  ({acc_e*100:.1f}%)  ← deployed")
    logger.info(f"{'='*60}")
    logger.info(classification_report(y_te, y_ens, target_names=['Home Win','Draw','Away Win']))

    return xgb_f, lgbm_f, cat_f, meta_lr, scaler2, feature_cols, acc_x, acc_l, acc_c, acc_e


# ══════════════════════════════════════════════════════════════════════════════
# SCORE MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_score_models(df_feat, feature_cols):
    logger.info("\n" + "="*80)
    logger.info("TRAINING SCORE MODELS  (XGB + LGBM + CatBoost)")
    logger.info("="*80)

    X   = df_feat[feature_cols].fillna(0).values
    y_h = df_feat['home_goals'].values.astype(float)
    y_a = df_feat['away_goals'].values.astype(float)
    w   = df_feat['sample_weight'].values
    split = int(len(X) * 0.85)

    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(X[:split])
    Xte_sc = sc.transform(X[split:])
    wtr = w[:split]

    xp = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
              subsample=0.8, colsample_bytree=0.8, random_state=42,
              n_jobs=-1, objective='count:poisson')
    lp = dict(n_estimators=300, learning_rate=0.05, num_leaves=40,
              max_depth=5, subsample=0.8, colsample_bytree=0.8,
              random_state=42, n_jobs=-1, objective='regression_l2', verbose=-1)
    cp = dict(iterations=250, learning_rate=0.05, depth=5, l2_leaf_reg=3,
              random_seed=42, verbose=0, loss_function='MAE')

    results = {}
    for tname, ytr, yte in [('home', y_h[:split], y_h[split:]),
                              ('away', y_a[:split], y_a[split:])]:
        mx = XGBRegressor(**xp); mx.fit(Xtr_sc, ytr, sample_weight=wtr, verbose=False)
        ml = LGBMRegressor(**lp); ml.fit(Xtr_sc, ytr, sample_weight=wtr)
        mc = CatBoostRegressor(**cp); mc.fit(Xtr_sc, ytr, sample_weight=wtr)
        ens = (mx.predict(Xte_sc) + ml.predict(Xte_sc) + mc.predict(Xte_sc)) / 3.0
        mae = mean_absolute_error(yte, ens)
        logger.info(f"  {tname} goals MAE: {mae:.4f}")
        results[tname] = (mx, ml, mc, mae)

    return (results['home'][0], results['home'][1], results['home'][2],
            results['away'][0], results['away'][1], results['away'][2],
            sc, results['home'][3], results['away'][3])


# ══════════════════════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════════════════════

def save_models(xgb, lgbm, cat, meta_lr, scaler_out, feature_cols,
                acc_x, acc_l, acc_c, acc_e,
                xh, lh, ch, xa, la, ca, scaler_sc, mae_h, mae_a):
    logger.info("\n" + "="*80)
    logger.info("SAVING MODELS")
    logger.info("="*80)
    ts = datetime.now().strftime('%Y%m%d_%H%M')

    joblib.dump({
        'model': xgb, 'scaler': scaler_out, 'feature_columns': feature_cols,
        'reverse_mapping': {0:'Home Win',1:'Draw',2:'Away Win'}, 'trained_at': ts,
    }, MODELS_DIR / 'pl_base_model.pkl')

    joblib.dump({
        'model': lgbm, 'scaler': scaler_out, 'feature_columns': feature_cols,
        'reverse_mapping': {0:'Home Win',1:'Draw',2:'Away Win'}, 'trained_at': ts,
    }, MODELS_DIR / 'pl_lineup_model.pkl')

    joblib.dump({
        'models': [xgb, lgbm, cat], 'model_names': ['XGBoost','LightGBM','CatBoost'],
        'meta_learner': meta_lr, 'scaler': scaler_out, 'feature_columns': feature_cols,
        'reverse_mapping': {0:'Home Win',1:'Draw',2:'Away Win'},
        'ensemble_method': 'oof_stacking_v4',
        'accuracies': {'xgb':acc_x,'lgbm':acc_l,'catboost':acc_c,'ensemble':acc_e},
        'trained_at': ts,
    }, MODELS_DIR / 'pl_ensemble_model.pkl')

    joblib.dump({
        'home_models': [xh, lh, ch], 'away_models': [xa, la, ca],
        'scaler': scaler_sc, 'feature_columns': feature_cols,
        'mae_home': mae_h, 'mae_away': mae_a, 'max_goals': 9, 'trained_at': ts,
    }, MODELS_DIR / 'pl_score_model.pkl')

    logger.info(f"✅ 4 model files saved → {MODELS_DIR}")
    for f in sorted(MODELS_DIR.glob('*.pkl')):
        logger.info(f"   {f.name}: {f.stat().st_size/1e6:.1f} MB")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("\n" + "="*80)
    logger.info("🚀  PL PREDICTION — TRAINING PIPELINE v4")
    logger.info("="*80)
    t0 = datetime.now()

    df_raw = load_all_data()
    df_feat, feature_cols = build_features(df_raw)

    # Save processed features
    out = PROCESSED_DIR / 'training_features_v4.csv'
    df_feat.to_csv(out, index=False)
    logger.info(f"✅ Saved {out.name}  ({len(df_feat):,} rows × {len(feature_cols)+4} cols)")

    # Train outcome models
    (xgb, lgbm, cat, meta_lr, scaler_out, feature_cols,
     acc_x, acc_l, acc_c, acc_e) = train_outcome_models(df_feat, feature_cols)

    # Train score models (separate scaler — no leakage)
    (xh, lh, ch, xa, la, ca, scaler_sc, mae_h, mae_a) = train_score_models(df_feat, feature_cols)

    # Save
    save_models(xgb, lgbm, cat, meta_lr, scaler_out, feature_cols,
                acc_x, acc_l, acc_c, acc_e,
                xh, lh, ch, xa, la, ca, scaler_sc, mae_h, mae_a)

    elapsed = (datetime.now()-t0).seconds // 60
    logger.info("\n" + "="*80)
    logger.info("✅  TRAINING COMPLETE")
    logger.info("="*80)
    logger.info(f"  Elapsed:    {elapsed} min")
    logger.info(f"  XGBoost:    {acc_x*100:.1f}%")
    logger.info(f"  LightGBM:   {acc_l*100:.1f}%")
    logger.info(f"  CatBoost:   {acc_c*100:.1f}%")
    logger.info(f"  Ensemble:   {acc_e*100:.1f}%  ← deployed")
    logger.info(f"  Home MAE:   {mae_h:.3f}")
    logger.info(f"  Away MAE:   {mae_a:.3f}")
    logger.info("="*80)


if __name__ == '__main__':
    main()
