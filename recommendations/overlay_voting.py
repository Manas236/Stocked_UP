"""Fold sector overlay outcomes into weighted votes for the ``SignalScorer``.

This is the shared machinery behind the **first-class voter** model: instead of
the technical signal deciding direction and overlays merely vetoing or nudging
it afterwards, every available overlay casts a weighted vote that is scored
*alongside* the technical sub-signals. A strong franchise or a bullish sector
regime can therefore lift a technically-neutral stock to BUY, and a weak one can
push it to SELL — the fundamentals genuinely drive the call.

Both the banking and FMCG signal modules use these helpers; the functions are
deliberately **duck-typed** over the overlay object (they read ``available``,
``category``, ``hint``, ``detail`` and set ``applied``) so the two modules'
structurally-identical ``OverlayOutcome`` dataclasses both work without a shared
base type.

Hint → direction
----------------
* ``bullish`` / ``strong`` / ``improving`` → **BUY** vote
* ``bearish`` / ``weak`` / ``deteriorating`` → **SELL** vote
* ``neutral`` / ``stable`` (and unavailable overlays) → **no vote** (they never
  dilute the aggregate, mirroring how the technical engine skips NaN indicators)

Hybrid risk-guard
-----------------
The asset-quality (banking) and margin-pressure (FMCG) overlays — the
``RISK_CATEGORIES`` — are treated asymmetrically, by design:

* a **deteriorating** read is a one-way **veto**: it can only cap a BUY down to
  HOLD (never manufacture a SELL vote, never ride a bullish technical up), and
* an **improving** read is an ordinary BUY vote at the configured weight.

This keeps downside protection (weak fundamentals never help a buy) while still
letting genuinely improving fundamentals count toward a directional call.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# Hints that map to a directional vote.
_BUY_HINTS = frozenset({"bullish", "strong", "improving"})
_SELL_HINTS = frozenset({"bearish", "weak", "deteriorating"})

# Overlay categories that get the hybrid risk-guard treatment (see module
# docstring): banking asset quality and FMCG margin pressure.
RISK_CATEGORIES = frozenset({"asset_quality_gate", "margin_gate"})

# Fallback weight for a category absent from the configured weight map.
_DEFAULT_WEIGHT = 1.0


def build_votes(
    outcomes: List[Any], weights: Dict[str, float]
) -> Tuple[List[Tuple[str, float]], List[Any], List[str]]:
    """Turn available overlay outcomes into weighted votes.

    Args:
        outcomes: The overlay outcome objects for one instrument. Only those
            with ``available`` truthy are considered.
        weights: Per-category vote weight map (``OverlayOutcome.category`` ->
            weight), e.g. ``settings.OVERLAY_VOTE_WEIGHTS``.

    Returns:
        ``(votes, vetoes, notes)`` where:

        * *votes* is the list of ``(signal, weight)`` pairs to concatenate with
          the technical sub-signals before scoring,
        * *vetoes* is the list of available risk overlays reading
          ``"deteriorating"`` — pass them to :func:`apply_risk_veto` *after*
          scoring, and
        * *notes* is a human audit line for each overlay that cast a vote.

        Every overlay that casts a vote is marked ``applied = True``; risk
        vetoes are only marked applied by :func:`apply_risk_veto` when they
        actually bite (so a veto that finds nothing to suppress reads as
        "available but no effect").
    """
    votes: List[Tuple[str, float]] = []
    vetoes: List[Any] = []
    notes: List[str] = []

    for o in outcomes:
        if not o.available:
            continue
        weight = weights.get(o.category, _DEFAULT_WEIGHT)

        if o.category in RISK_CATEGORIES:
            # Hybrid risk-guard: deteriorating vetoes (no vote), improving votes
            # BUY, stable does nothing.
            if o.hint == "deteriorating":
                vetoes.append(o)
            elif o.hint == "improving":
                votes.append(("BUY", weight))
                o.applied = True
                notes.append(f"{o.name}: {o.detail}")
            continue

        if o.hint in _BUY_HINTS:
            votes.append(("BUY", weight))
            o.applied = True
            notes.append(f"{o.name}: {o.detail}")
        elif o.hint in _SELL_HINTS:
            votes.append(("SELL", weight))
            o.applied = True
            notes.append(f"{o.name}: {o.detail}")
        # neutral / anything else -> no vote

    return votes, vetoes, notes


def apply_risk_veto(signal: str, vetoes: List[Any]) -> Tuple[str, List[str]]:
    """Cap a BUY to HOLD when any deteriorating risk overlay is present.

    The risk-guard is one-directional: it only ever suppresses a BUY (weak
    fundamentals must not ride a bullish signal). A HOLD or SELL is returned
    unchanged, and when there is nothing to suppress the vetoes leave no trace.

    Args:
        signal: The aggregate signal after scoring the combined votes.
        vetoes: Deteriorating risk overlays from :func:`build_votes`.

    Returns:
        ``(signal, notes)`` — the possibly-downgraded signal and a downgrade
        note per veto that bit (empty when nothing changed). Marks each biting
        veto ``applied = True``.
    """
    if signal == "BUY" and vetoes:
        notes: List[str] = []
        for o in vetoes:
            o.applied = True
            notes.append(f"Downgraded BUY->HOLD - {o.detail}")
        return "HOLD", notes
    return signal, []
