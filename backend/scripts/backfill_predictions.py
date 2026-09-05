#!/usr/bin/env python3
"""
One-off backfill: run the corrected v4 prediction pipeline for
  • 2025-26 season, gameweeks 35-38
  • 2026-27 season, gameweeks 1-3
print every prediction, then upsert the results into the `prediction`
(and, where missing, `actual`) DB tables.

Usage:
  ./venv/bin/python3 backend/scripts/backfill_predictions.py
"""
import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'backend'))

import api_server as srv  # noqa: E402  (reuses loaded models, matches_df, build_v4_feature_dict)
from backend.database import get_db_session, Prediction, Actual  # noqa: E402


def predict_one(home: str, away: str, gw: int, as_of_date=None):
    """Run the full v4 ensemble pipeline for one fixture (mirrors /predict STAGE 1+2)."""
    v4 = srv.build_v4_feature_dict(home, away, gw, as_of_date=as_of_date)
    fd = pd.DataFrame([v4])
    for col in list(srv.base_features) + list(srv.lineup_features) + list(srv.score_features):
        if col not in fd.columns:
            fd[col] = 0.0

    base_x = srv.base_scaler.transform(fd[srv.base_features].values)
    base_probas = [m.predict_proba(base_x)[0] for m in srv.base_model]
    if srv.base_meta_learner is not None:
        meta_in = np.concatenate(base_probas).reshape(1, -1)
        base_proba = srv.base_meta_learner.predict_proba(meta_in)[0]
    else:
        base_proba = sum(w * p for w, p in zip(srv.base_weights, base_probas))

    lineup_x = srv.lineup_scaler.transform(fd[srv.lineup_features].values)
    if isinstance(srv.lineup_model, list):
        lineup_proba = np.mean([m.predict_proba(lineup_x)[0] for m in srv.lineup_model], axis=0)
    else:
        lineup_proba = srv.lineup_model.predict_proba(lineup_x)[0]

    score_x = srv.score_scaler.transform(fd[srv.score_features].values)
    lam_h = max(float(np.mean([m.predict(score_x)[0] for m in srv.score_model_home])), 0.05)
    lam_a = max(float(np.mean([m.predict(score_x)[0] for m in srv.score_model_away])), 0.05)

    aligned = srv.ensemble.predict(
        base_proba=base_proba,
        score_pred=(lam_h, lam_a),
        lineup_proba=lineup_proba,
        has_custom_formation=False,
        lambda_home=lam_h,
        lambda_away=lam_a,
    )
    formatted = srv.format_prediction_with_confidence(aligned)
    return base_proba, lineup_proba, aligned, formatted


def upsert(db, match_id: str, home: str, away: str, gw: int, season: str,
           actual_hg, actual_ag, base_proba, lineup_proba, aligned, formatted):
    # Ensure an Actual row exists so prediction-history joins resolve correctly.
    actual_row = db.query(Actual).filter(Actual.match_id == match_id).first()
    if not actual_row:
        actual_row = db.query(Actual).filter(
            Actual.home_team == home, Actual.away_team == away,
            Actual.season == season, Actual.gameweek == gw,
        ).first()
    if actual_row:
        match_id = actual_row.match_id
    else:
        actual_row = Actual(
            match_id=match_id, home_team=home, away_team=away, gameweek=gw,
            season=season, actual_home_goals=int(actual_hg), actual_away_goals=int(actual_ag),
            actual_outcome=('Home Win' if actual_hg > actual_ag else 'Away Win' if actual_ag > actual_hg else 'Draw'),
            status='FINISHED', updated_at=datetime.utcnow(), last_api_update=datetime.utcnow(),
        )
        db.add(actual_row)
        db.flush()

    pred_row = db.query(Prediction).filter(Prediction.match_id == match_id).first()
    if not pred_row:
        pred_row = db.query(Prediction).filter(
            Prediction.home_team == home, Prediction.away_team == away,
            Prediction.season == season, Prediction.gameweek == gw,
        ).first()

    home_goals = int(round(formatted['expected_score']['home']))
    away_goals = int(round(formatted['expected_score']['away']))
    fields = dict(
        match_id=match_id, home_team=home, away_team=away, gameweek=gw, season=season,
        predicted_outcome=formatted['prediction'].replace('_', ' ').title(),
        predicted_home_goals=home_goals, predicted_away_goals=away_goals,
        base_home_prob=float(base_proba[0]), base_draw_prob=float(base_proba[1]), base_away_prob=float(base_proba[2]),
        lineup_home_prob=float(lineup_proba[0]), lineup_draw_prob=float(lineup_proba[1]), lineup_away_prob=float(lineup_proba[2]),
        ensemble_home_prob=float(aligned['probabilities']['home_win']),
        ensemble_draw_prob=float(aligned['probabilities']['draw']),
        ensemble_away_prob=float(aligned['probabilities']['away_win']),
        ensemble_method='verdict_first_ensemble',
        confidence=float(formatted['confidence_display']['value']),
        verdict=f"Backfilled v4 — {formatted['prediction'].replace('_', ' ').title()}",
        updated_at=datetime.utcnow(),
    )
    if pred_row:
        for k, v in fields.items():
            setattr(pred_row, k, v)
    else:
        pred_row = Prediction(**fields)
        db.add(pred_row)
    db.commit()


def run_2025_26_gw35_38(db):
    print("\n" + "=" * 100)
    print("  2025-26 SEASON — GAMEWEEKS 35-38")
    print("=" * 100)
    # GW35-38 results aren't in any local dataset (max local coverage was GW33) —
    # fetched from football-data.org and cached here (see git history for fetch step).
    fixtures = pd.read_csv(PROJECT_ROOT / 'required' / 'data' / 'raw' / 'pl' / 'pl_2025_26_gw35_38.csv')
    fixtures = fixtures.sort_values(['gameweek', 'match_date'])

    for _, row in fixtures.iterrows():
        home, away, gw = row['home_team'], row['away_team'], int(row['gameweek'])
        actual_hg, actual_ag = int(row['home_goals']), int(row['away_goals'])
        base_proba, lineup_proba, aligned, formatted = predict_one(home, away, gw, as_of_date=row['match_date'])
        hg = round(formatted['expected_score']['home']); ag = round(formatted['expected_score']['away'])
        verdict = formatted['prediction'].replace('_', ' ').title()
        print(f"GW{gw:<3} {home:<28} vs {away:<28} pred {hg}-{ag}  actual {actual_hg}-{actual_ag}  "
              f"[{verdict}]  H{base_proba[0]*100:.0f}/D{base_proba[1]*100:.0f}/A{base_proba[2]*100:.0f}")
        match_id = str(row.get('match_id') or f"2025-26_gw{gw}_{home[:3]}_{away[:3]}")
        upsert(db, match_id, home, away, gw, '2025-26', actual_hg, actual_ag,
               base_proba, lineup_proba, aligned, formatted)


def run_2026_27_gw1_3(db):
    print("\n" + "=" * 100)
    print("  2026-27 SEASON — GAMEWEEKS 1-3")
    print("=" * 100)
    actuals = db.query(Actual).filter(
        Actual.season == '2026-27', Actual.gameweek.in_([1, 2, 3])
    ).order_by(Actual.gameweek, Actual.match_date).all()

    for a in actuals:
        home, away, gw = a.home_team, a.away_team, a.gameweek
        base_proba, lineup_proba, aligned, formatted = predict_one(home, away, gw, as_of_date=a.match_date)
        hg = round(formatted['expected_score']['home']); ag = round(formatted['expected_score']['away'])
        verdict = formatted['prediction'].replace('_', ' ').title()
        actual_str = (f"{a.actual_home_goals}-{a.actual_away_goals}"
                      if a.actual_home_goals is not None else "?")
        print(f"GW{gw:<3} {home:<28} vs {away:<28} pred {hg}-{ag}  actual {actual_str}  "
              f"[{verdict}]  H{base_proba[0]*100:.0f}/D{base_proba[1]*100:.0f}/A{base_proba[2]*100:.0f}")
        upsert(db, a.match_id, home, away, gw, '2026-27',
               a.actual_home_goals or 0, a.actual_away_goals or 0,
               base_proba, lineup_proba, aligned, formatted)


if __name__ == '__main__':
    db = get_db_session()
    try:
        run_2025_26_gw35_38(db)
        run_2026_27_gw1_3(db)
        print("\n✅ Backfill complete — all predictions saved to the database.")
    finally:
        db.close()
