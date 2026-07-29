"""
Ensemble Predictor — v2
=======================
Architecture:
  1. OUTCOME  — Base (XGBoost) + Lineup (LightGBM) models decide the outcome.
                Score model NEVER votes on outcome.
                Priority:
                  • Base + Lineup agree  →  average their probas  (BHAKUNDO PREDICTS)
                  • Disagree             →  Base 80% + Lineup 20%
                  • No lineup            →  Base alone

  2. SCORE    — Score model gives λ_home, λ_away (raw float expected-goals).
                Build a 9×9 Poisson grid  P(h,a) = Poisson(h;λ_h)×Poisson(a;λ_a).
                Calibrate grid so each partition sums to the outcome probability:
                  • cells where h>a   scale by  (q_hw / Σ_hw)
                  • cells where h==a  scale by  (q_dr / Σ_dr)
                  • cells where h<a   scale by  (q_aw / Σ_aw)
                Most-likely scoreline = argmax calibrated grid.
                Outcome naturally matches score — no crude flipping needed.

This gives realistic scorelines: 0-0, 3-0, 1-1, 5-4, etc.
"""

import math
import numpy as np
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

MAX_GOALS = 9   # grid is MAX_GOALS × MAX_GOALS  (0..8)


# ── Poisson helpers (no scipy required) ───────────────────────────────────────

def _poisson_pmf(k: int, lam: float) -> float:
    """P(X=k) for Poisson(λ)."""
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    try:
        return math.exp(-lam) * (lam ** k) / math.factorial(k)
    except (OverflowError, ValueError):
        return 0.0


def _poisson_grid(lam_h: float, lam_a: float, max_g: int = MAX_GOALS) -> np.ndarray:
    """Build a (max_g × max_g) Poisson joint-probability grid."""
    grid = np.zeros((max_g, max_g))
    for h in range(max_g):
        ph = _poisson_pmf(h, lam_h)
        for a in range(max_g):
            grid[h, a] = ph * _poisson_pmf(a, lam_a)
    total = grid.sum()
    if total > 0:
        grid /= total          # normalise — handles tail truncation
    return grid


def _calibrate_grid(grid: np.ndarray,
                    q_hw: float, q_dr: float, q_aw: float) -> np.ndarray:
    """
    Scale each partition of the grid so that:
      Σ{h>a}  P_adj(h,a) = q_hw
      Σ{h==a} P_adj(h,a) = q_dr
      Σ{h<a}  P_adj(h,a) = q_aw
    """
    n = grid.shape[0]
    cal = grid.copy()

    mask_hw = np.zeros((n, n), dtype=bool)
    mask_dr = np.zeros((n, n), dtype=bool)
    mask_aw = np.zeros((n, n), dtype=bool)
    for h in range(n):
        for a in range(n):
            if h > a:   mask_hw[h, a] = True
            elif h == a: mask_dr[h, a] = True
            else:        mask_aw[h, a] = True

    for mask, q in [(mask_hw, q_hw), (mask_dr, q_dr), (mask_aw, q_aw)]:
        raw = grid[mask].sum()
        if raw > 1e-10:
            cal[mask] *= q / raw

    return cal


def poisson_scoreline(lam_h: float, lam_a: float,
                       outcome_proba: np.ndarray) -> Tuple[int, int]:
    """
    Return the most-likely scoreline consistent with the ensemble outcome.

    outcome_proba: [away_win_prob, draw_prob, home_win_prob]

    Steps:
      1. Build raw Poisson grid.
      2. Calibrate partitions to match outcome_proba.
      3. Pick the highest-probability cell.
      4. If that cell's implied outcome doesn't match the model's verdict
         (can happen when probabilities are very close), pick the highest
         cell WITHIN the correct outcome partition instead.
    """
    lam_h = max(float(lam_h), 0.05)
    lam_a = max(float(lam_a), 0.05)

    q_aw = float(outcome_proba[0])
    q_dr = float(outcome_proba[1])
    q_hw = float(outcome_proba[2])

    # Normalise
    total = q_hw + q_dr + q_aw
    if total > 0:
        q_hw /= total; q_dr /= total; q_aw /= total

    grid = _poisson_grid(lam_h, lam_a)
    n    = grid.shape[0]
    cal  = _calibrate_grid(grid, q_hw, q_dr, q_aw)

    best_idx = np.unravel_index(cal.argmax(), cal.shape)
    best_h, best_a = int(best_idx[0]), int(best_idx[1])

    # Determine which outcome the model predicts
    verdict_idx = int(np.argmax([q_aw, q_dr, q_hw]))   # 0=aw,1=dr,2=hw
    verdict     = ['aw', 'dr', 'hw'][verdict_idx]

    # Check if best cell already matches
    cell_outcome = ('hw' if best_h > best_a else 'dr' if best_h == best_a else 'aw')
    if cell_outcome == verdict:
        return best_h, best_a

    # Mismatch (close probabilities) — constrain to the correct partition
    mask = np.zeros((n, n), dtype=bool)
    for h in range(n):
        for a in range(n):
            if verdict == 'hw' and h > a:   mask[h, a] = True
            elif verdict == 'dr' and h == a: mask[h, a] = True
            elif verdict == 'aw' and h < a:  mask[h, a] = True

    restricted = cal.copy()
    restricted[~mask] = 0.0
    if restricted.sum() > 0:
        best_idx  = np.unravel_index(restricted.argmax(), restricted.shape)
        return int(best_idx[0]), int(best_idx[1])

    # Absolute fallback (should never reach here)
    if verdict == 'hw': return (1, 0)
    if verdict == 'aw': return (0, 1)
    return (1, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Main Ensemble Class
# ══════════════════════════════════════════════════════════════════════════════

class AlignmentEnsemble:
    """
    Ensemble predictor — outcome from base+lineup, scoreline from Poisson grid.
    """

    def __init__(self):
        self.outcome_labels = {0: 'away_win', 1: 'draw', 2: 'home_win'}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _argmax_label(self, proba: np.ndarray) -> str:
        return self.outcome_labels[int(np.argmax(proba))]

    def _check_agreement(self, base_out: str, lineup_out: str) -> str:
        return 'agree' if base_out == lineup_out else 'disagree'

    # ── Core predict ──────────────────────────────────────────────────────────

    def predict(
        self,
        base_proba: np.ndarray,
        score_pred: Tuple[float, float],         # raw λ values from score model
        lineup_proba: Optional[np.ndarray] = None,
        has_custom_formation: bool = False,
        score_model_proba: Optional[np.ndarray] = None,
        # NEW: preferred — raw lambdas; falls back to score_pred integers if absent
        lambda_home: Optional[float] = None,
        lambda_away: Optional[float] = None,
    ) -> Dict:
        """
        Generate prediction.

        Parameters
        ----------
        base_proba      : [away_win, draw, home_win]  from XGBoost base model
        score_pred      : (home_goals, away_goals) raw floats from score model
                          used as λ_h, λ_a if lambda_home/away not passed
        lineup_proba    : [away_win, draw, home_win]  from LightGBM lineup model
        has_custom_formation : user edited lineup?
        lambda_home/away: explicit λ values (preferred over score_pred integers)
        """
        # ── Step 1: Outcome from base + lineup only ───────────────────────────
        base_proba = np.asarray(base_proba, dtype=float)

        if lineup_proba is not None:
            lineup_proba  = np.asarray(lineup_proba, dtype=float)
            base_out      = self._argmax_label(base_proba)
            lineup_out    = self._argmax_label(lineup_proba)
            agreement     = self._check_agreement(base_out, lineup_out)

            if agreement == 'agree':
                # Both agree → average probabilities (most confident)
                final_proba       = (base_proba + lineup_proba) / 2.0
                prediction_source = '🎯 BHAKUNDO PREDICTS (Base + Lineup Agree)'
                primary_model     = 'bhakundo'
                conf_factor       = 0.88
            else:
                # Disagree → base leads (80%) unless user edited formation
                if has_custom_formation:
                    final_proba   = lineup_proba * 0.70 + base_proba * 0.30
                    prediction_source = 'Lineup Priority (Edited Formation)'
                    primary_model = 'lineup'
                else:
                    final_proba   = base_proba * 0.80 + lineup_proba * 0.20
                    prediction_source = 'Base Priority'
                    primary_model = 'base'
                conf_factor = 0.70
        else:
            final_proba       = base_proba.copy()
            prediction_source = 'Base Model'
            primary_model     = 'base'
            agreement         = 'no_lineup'
            conf_factor       = 0.65

        # ── Step 2: Resolve λ values ─────────────────────────────────────────
        if lambda_home is not None and lambda_away is not None:
            lam_h = max(float(lambda_home), 0.05)
            lam_a = max(float(lambda_away), 0.05)
        else:
            # score_pred may be integer goals already — use as λ approximation
            raw_h, raw_a = score_pred
            lam_h = max(float(raw_h), 0.3)
            lam_a = max(float(raw_a), 0.3)

        # ── Step 3: Poisson scoreline calibrated to outcome proba ─────────────
        best_h, best_a = poisson_scoreline(lam_h, lam_a, final_proba)

        # ── Step 4: Confidence ────────────────────────────────────────────────
        confidence = float(min(0.95, conf_factor * float(np.max(final_proba))))

        # ── Step 5: Build agreement dict (for UI compatibility) ───────────────
        if lineup_proba is not None:
            agree_level = 'all_agree' if agreement == 'agree' else 'two_agree'
        else:
            agree_level = 'two_agree'

        agreement_dict = {
            'level': agree_level,
            'agreement': 'full' if agreement == 'agree' else 'majority',
            'outcome': self._argmax_label(final_proba),
            'confidence_factor': conf_factor,
        }

        return {
            'prediction':   self._argmax_label(final_proba),
            'probabilities': {
                'away_win':  float(final_proba[0]),
                'draw':      float(final_proba[1]),
                'home_win':  float(final_proba[2]),
            },
            'expected_score': {
                'home': best_h,
                'away': best_a,
            },
            'lambda_home':  lam_h,
            'lambda_away':  lam_a,
            'confidence':   confidence,
            'agreement':    agreement_dict,
            'model_used':   primary_model,
            'prediction_source': prediction_source,
            'models_aligned': agreement in ('agree', 'all_agree'),
            'bhakundo_verified': primary_model == 'bhakundo',
        }

    # ── Legacy shims (kept so nothing breaks) ────────────────────────────────

    def score_to_outcome(self, home_goals: int, away_goals: int) -> str:
        if home_goals > away_goals:   return 'home_win'
        elif home_goals < away_goals: return 'away_win'
        else:                         return 'draw'

    def align_score_with_outcome(self, home_goals, away_goals, required_outcome):
        """Legacy — no longer called; kept for backward compat."""
        return (home_goals, away_goals)

    def proba_to_outcome(self, proba: np.ndarray) -> str:
        return self._argmax_label(np.asarray(proba))

    def check_agreement(self, predictions: list) -> Dict:
        unique = list(set(predictions))
        if len(unique) == 1:
            return {'level': 'all_agree', 'agreement': 'full',
                    'outcome': unique[0], 'confidence_factor': 0.85}
        votes = {}
        for p in predictions:
            votes[p] = votes.get(p, 0) + 1
        mv = max(votes.values())
        if mv >= 2:
            winner = [k for k, v in votes.items() if v == mv][0]
            return {'level': 'two_agree', 'agreement': 'majority',
                    'outcome': winner, 'votes': votes, 'confidence_factor': 0.70}
        return {'level': 'disagree', 'agreement': 'none',
                'outcome': None, 'votes': votes, 'confidence_factor': 0.55}

    def weighted_average(self, probas, weights):
        result = np.zeros(3)
        tw = sum(weights.values())
        for name, p in probas.items():
            result += np.asarray(p) * weights.get(name, 0)
        return result / tw

    def calibrate_confidence(self, prediction, meta_features=None):
        return prediction


# ── UI formatter (unchanged interface) ────────────────────────────────────────

def format_prediction_with_confidence(prediction: Dict) -> Dict:
    confidence = prediction['confidence']
    if confidence >= 0.75:
        level, color = 'HIGH',   'green'
    elif confidence >= 0.60:
        level, color = 'MEDIUM', 'orange'
    else:
        level, color = 'LOW',    'red'

    agreement = prediction['agreement']
    return {
        **prediction,
        'confidence_display': {
            'value':      confidence,
            'percentage': f"{confidence * 100:.1f}%",
            'level':      level,
            'color':      color,
            'text':       f"{level} ({confidence * 100:.0f}%)",
        },
        'agreement_display': {
            'aligned': prediction['models_aligned'],
            'level':   agreement['level'],
            'text': {
                'all_agree':  '✓ All models agree',
                'two_agree':  '~ Majority consensus',
                'disagree':   '! Models disagree',
            }.get(agreement['level'], 'Unknown'),
        },
    }
