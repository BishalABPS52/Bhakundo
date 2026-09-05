"""
Ensemble Predictor — v2.4 (Deterministic Mode Scoreline, Dixon-Coles)
======================================================================
Architecture:
1. OUTCOME  — Base (XGBoost) + Lineup (LightGBM) models decide the outcome.
2. SCORE    — Score model gives λ_home, λ_away.
   v2.4 UPDATE: Scoreline is now always drawn from the predicted outcome's
   own partition, guaranteeing the displayed scoreline never contradicts
   the displayed verdict. Selection within that partition is deterministic
   (highest-probability cell), not stochastic — removed random sampling
   and RNG seeding entirely since they're no longer needed.

History:
   • FIX 1 (v2.3): Fixed unbound `conf_factor` crash when custom formation is used.
   • FIX 2 (v2.3, superseded in v2.4): Proportional partition sampling — removed,
     it could pick a scoreline from a different partition than the displayed
     verdict (e.g. "HOME WIN" next to a 1-2 scoreline).
   • FIX 3 (v2.3, superseded in v2.4): Seeded RNG for reproducibility — no
     longer needed now that scoreline selection is deterministic.
   • FIX 4 (v2.3): Dixon-Coles tau correction for low-scoring cells — kept.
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

# ── Dixon-Coles Low-Score Correction ──────────────────────────────────────────
def _dixon_coles_adjustment(h: int, a: int, lam_h: float, lam_a: float, rho: float) -> float:
    """
    Returns the Dixon-Coles tau correction factor for a specific (h, a) cell.
    Applies to low-scoring cells (0,0), (1,0), (0,1), (1,1) only.
    """
    if h == 0 and a == 0:
        return 1.0 - (lam_h * lam_a * rho)
    elif h == 1 and a == 0:
        return 1.0 + (lam_a * rho)
    elif h == 0 and a == 1:
        return 1.0 + (lam_h * rho)
    elif h == 1 and a == 1:
        return 1.0 - rho
    return 1.0

def poisson_scoreline(lam_h: float, lam_a: float,
                      outcome_proba: np.ndarray) -> Tuple[int, int]:
    """
    Return a realistic scoreline consistent with the ensemble outcome.

    Deterministic: the scoreline is always the single highest-probability
    cell within the PREDICTED outcome's own partition (home win / draw /
    away win), so it can never contradict the outcome label shown alongside
    it. Uses confidence-based lambda shrinkage and Dixon-Coles low-score
    correction to shape which cell within that partition is most likely.

    outcome_proba: [home_win_prob, draw_prob, away_win_prob]
    """
    lam_h = max(float(lam_h), 0.05)
    lam_a = max(float(lam_a), 0.05)

    q_hw = float(outcome_proba[0])   # model index 0 = Home Win (trained as H→0)
    q_dr = float(outcome_proba[1])   # model index 1 = Draw
    q_aw = float(outcome_proba[2])   # model index 2 = Away Win (trained as A→2)

    # Normalise
    total = q_hw + q_dr + q_aw
    if total > 0:
        q_hw /= total; q_dr /= total; q_aw /= total

    # ── Outcome-aware λ amplification ────────────────────────────────────────
    # Scale λ so that dominant teams produce realistic extreme scores.
    # Historical PL baselines: ~46% HW, ~26% D, ~28% AW.
    # If q_hw=0.79 (Arsenal vs Coventry), scale λ_h UP by (0.79/0.46)^0.8=1.54
    # and λ_a DOWN by (0.08/0.28)^0.8=0.36 → lam_h ≈ 3.0+, lam_a ≈ 0.3-0.5
    # giving Poisson peaks at 3-0, 4-0, etc.
    # For balanced games (q_hw≈0.37), scales are near 1.0 → no distortion.
    BASELINE_HW, BASELINE_AW, ALPHA = 0.46, 0.28, 0.80
    scale_h = (q_hw / BASELINE_HW) ** ALPHA if q_hw > 0 else 1.0
    scale_a = (q_aw / BASELINE_AW) ** ALPHA if q_aw > 0 else 1.0
    lam_h = max(float(lam_h) * scale_h, 0.08)   # allow very low λ for tight defences
    lam_a = max(float(lam_a) * scale_a, 0.08)

    # ── Build Poisson Grid ────────────────────────────────────────────
    grid = _poisson_grid(lam_h, lam_a)

    # ── Dixon-Coles Low-Score Correction ──────────────────────────────
    # rho≈-0.10 fitted on European top-flight data; corrects slight
    # under-representation of 0-0 and slight over-representation of 1-1.
    rho = -0.10
    for h in range(min(2, grid.shape[0])):
        for a in range(min(2, grid.shape[1])):
            grid[h, a] *= _dixon_coles_adjustment(h, a, lam_h, lam_a, rho)

    grid_sum = grid.sum()
    if grid_sum > 0:
        grid /= grid_sum

    n   = grid.shape[0]
    cal = _calibrate_grid(grid, q_hw, q_dr, q_aw)

    # ── Predicted outcome from canonical [home, draw, away] order ─────
    verdict = ['hw', 'dr', 'aw'][int(np.argmax([q_hw, q_dr, q_aw]))]

    # Mask restricted to ONLY the predicted outcome's partition —
    # the scoreline can never land outside the displayed verdict.
    mask = np.zeros((n, n), dtype=bool)
    for h in range(n):
        for a in range(n):
            if verdict == 'hw' and h > a:   mask[h, a] = True
            elif verdict == 'dr' and h == a: mask[h, a] = True
            elif verdict == 'aw' and h < a:  mask[h, a] = True

    restricted = cal.copy()
    restricted[~mask] = 0.0

    # ── Deterministic selection: highest-probability cell in partition ─
    prob_sum = restricted.sum()
    if prob_sum > 1e-10:
        flat_idx = int(np.argmax(restricted))
        best_h, best_a = np.unravel_index(flat_idx, restricted.shape)
        best_h, best_a = int(best_h), int(best_a)
    else:
        if verdict == 'hw': best_h, best_a = 1, 0
        elif verdict == 'aw': best_h, best_a = 0, 1
        else: best_h, best_a = 1, 1

    return best_h, best_a

# ══════════════════════════════════════════════════════════════════════════════
# Main Ensemble Class
# ══════════════════════════════════════════════════════════════════════════════
class AlignmentEnsemble:
    """
    Ensemble predictor — outcome from base+lineup, scoreline from Poisson grid.
    """
    def __init__(self):
        self.outcome_labels = {0: 'home_win', 1: 'draw', 2: 'away_win'}  # matches training H→0 D→1 A→2

    # ── Helpers ───────────────────────────────────────────────────────────
    def _argmax_label(self, proba: np.ndarray) -> str:
        return self.outcome_labels[int(np.argmax(proba))]

    def _check_agreement(self, base_out: str, lineup_out: str) -> str:
        return 'agree' if base_out == lineup_out else 'disagree'

    # ── Core predict ──────────────────────────────────────────────────────
    def predict(
        self,
        base_proba: np.ndarray,
        score_pred: Tuple[float, float],
        lineup_proba: Optional[np.ndarray] = None,
        has_custom_formation: bool = False,
        score_model_proba: Optional[np.ndarray] = None,
        lambda_home: Optional[float] = None,
        lambda_away: Optional[float] = None,
    ) -> Dict:
        """
        Prediction pipeline (VERDICT FIRST):
        1. Decide outcome from base_model + lineup_model consensus
        2. Validate & calibrate λ values align with outcome
        3. Call poisson_scoreline with outcome-calibrated λ values
        """
        base_proba = np.asarray(base_proba, dtype=float)
        
        # ── STEP 1: Determine VERDICT from base + lineup ──────────────────────
        if lineup_proba is not None:
            lineup_proba = np.asarray(lineup_proba, dtype=float)
            base_out   = self._argmax_label(base_proba)
            lineup_out = self._argmax_label(lineup_proba)
            agreement  = 'agree' if base_out == lineup_out else 'disagree'
            
            if agreement == 'agree':
                # Both models agree → average probabilities
                final_proba = (base_proba + lineup_proba) / 2.0
                primary_model = 'consensus'
                conf_factor = 0.88
            else:
                # Disagreement → apply priority based on formation edit
                if has_custom_formation:
                    # User edited formation → lineup is primary (70%), base is secondary (30%)
                    final_proba = lineup_proba * 0.70 + base_proba * 0.30
                    primary_model = 'lineup'
                    conf_factor = 0.75
                else:
                    # No formation edit → base is primary (80%), lineup is secondary (20%)
                    final_proba = base_proba * 0.80 + lineup_proba * 0.20
                    primary_model = 'base'
                    conf_factor = 0.70
        else:
            # No lineup data → base model only
            final_proba = base_proba.copy()
            primary_model = 'base'
            agreement = 'no_lineup'
            conf_factor = 0.65

        # Verdict is the argmax of final_proba (outcome that base+lineup decided)
        verdict_idx = int(np.argmax(final_proba))
        verdict = self.outcome_labels[verdict_idx]
        verdict_proba = float(final_proba[verdict_idx])

        # ── STEP 2: Get λ values from score model ─────────────────────────────
        if lambda_home is not None and lambda_away is not None:
            lam_h = max(float(lambda_home), 0.05)
            lam_a = max(float(lambda_away), 0.05)
        else:
            raw_h, raw_a = score_pred
            lam_h = max(float(raw_h), 0.3)
            lam_a = max(float(raw_a), 0.3)

        # ── STEP 3: Validate λ alignment with verdict ─────────────────────────
        # Ensure λ values support the predicted verdict
        # If verdict says HW but λ_away > λ_home, amplify λ_home proportional to verdict_proba
        if verdict == 'home_win':
            if lam_a > lam_h:
                # Score model contradicts verdict → boost home λ
                ratio = (final_proba[0] / (final_proba[0] + final_proba[2] + 1e-6))
                lam_h = lam_h * (1.0 + ratio * 0.5)  # boost by up to 50%
        elif verdict == 'away_win':
            if lam_h > lam_a:
                # Score model contradicts verdict → boost away λ
                ratio = (final_proba[2] / (final_proba[0] + final_proba[2] + 1e-6))
                lam_a = lam_a * (1.0 + ratio * 0.5)  # boost by up to 50%
        elif verdict == 'draw':
            # For draw: keep λ values balanced
            avg_lambda = (lam_h + lam_a) / 2.0
            lam_h = lam_a = avg_lambda

        # ── STEP 4: Generate scoreline after the verdict is final ─────────────
        best_h, best_a = poisson_scoreline(lam_h, lam_a, final_proba)

        # ── STEP 5: Calculate confidence ──────────────────────────────────────
        confidence = float(min(0.95, conf_factor * verdict_proba))

        # ── STEP 6: Build result dictionary ───────────────────────────────────
        if lineup_proba is not None:
            agree_level = 'all_agree' if agreement == 'agree' else 'two_agree'
        else:
            agree_level = 'base_only'

        return {
            'prediction':    verdict,
            'probabilities': {
                'home_win':  float(final_proba[0]),
                'draw':      float(final_proba[1]),
                'away_win':  float(final_proba[2]),
            },
            'expected_score': {
                'home': best_h,
                'away': best_a,
            },
            'lambda_home':   lam_h,
            'lambda_away':   lam_a,
            'confidence':    confidence,
            'models_aligned': agreement == 'agree',
            'agreement': {
                'level':             agree_level,
                'consensus':         'full' if agreement == 'agree' else 'partial',
                'primary_model':     primary_model,
                'verdict':           verdict,
                'verdict_probability': verdict_proba,
            },
        }

    # ── Legacy shims ────────────────────────────────────────────────────────
    def score_to_outcome(self, home_goals: int, away_goals: int) -> str:
        if home_goals > away_goals:   return 'home_win'
        elif home_goals < away_goals: return 'away_win'
        else:                         return 'draw'

    def align_score_with_outcome(self, home_goals, away_goals, required_outcome):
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

# ── UI formatter ──────────────────────────────────────────────────────────────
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