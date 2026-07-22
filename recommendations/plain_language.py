"""Plain-language summary of a recommendation.

The technical engine and the sector modules produce a precise, terse list of
``reasons`` ("RSI neutral at 66.1", "MACD histogram negative (-0.0272)", ...).
Those are diagnostics: accurate, but they assume the reader knows what an EMA
crossover or a Bollinger Band *means*. This module translates the same underlying
readings into one short, everyday-English paragraph — the kind of thing a person
who has never heard of MACD can act on: *is the stock likely to rise or fall,
over what horizon, why in plain terms, and what a sensible posture is right now.*

It is deliberately **rule-based and deterministic** (no API, no network): it reads
the structured fields already on a
:class:`~recommendations.base_engine.RecommendationResult` — ``signal``,
``confidence``, ``timeframe`` and the ``indicator_values`` snapshot — and composes
the sentence from templates. Because it only touches those universal fields, the
same summary works for the plain technical path and for every sector (banking,
FMCG, ...) without any per-engine wiring.

Two things keep the output from reading like a stuck record:

* **Horizon anchoring** — each summary names *when* it applies ("over the coming
  months", ...), taken from the result's ``timeframe``. Side-by-side cards for the
  same stock therefore read distinctly even when the underlying call matches.
* **Deterministic variety** — every clause is drawn from a pool of phrasings,
  picked by a stable hash of the reading. The same card always yields the same
  words (no flicker across Streamlit reruns), but different cards / stocks get
  different wording, so three cards never come out byte-identical.

For the cross-horizon story ("likely to rise near term, then weaken later") see
:func:`plain_language_consensus`, which needs *all* the timeframes at once and so
is rendered in the consensus banner rather than on any single card.

The wording describes what the indicators *suggest*; it is not a promise. Callers
render it alongside — never instead of — the precise reasons, so a curious reader
can always drill into the diagnostics.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import List, Optional

from recommendations.base_engine import RecommendationResult

# Confidence bands → how emphatic the headline should read. Confidence is in
# [0, 1]; below ``_WEAK`` the read is barely better than a coin toss.
_STRONG: float = 0.66
_WEAK: float = 0.50

# Layman RSI bands. These are intentionally generic (not the profile's exact
# BUY/SELL thresholds): the point is a feel — "running hot" vs "beaten down" —
# not to restate the precise trigger, which lives in the diagnostics.
_RSI_HOT: float = 70.0
_RSI_WARM: float = 58.0
_RSI_COOL: float = 42.0
_RSI_COLD: float = 30.0

# How close to a Bollinger Band counts as "stretched" (fraction of the band's
# half-width from the middle). 0.85 → within the outer 15% of the band.
_STRETCH_FRAC: float = 0.85

# Everyday horizon phrase per timeframe label. Anchoring the summary to *when* it
# applies is what stops two same-direction cards from reading identically. Each
# phrase carries a distinctive word (session / weeks / months) the tests key on.
_HORIZONS = {
    "Intraday": "in today's session",
    "Short term": "over the next few days to weeks",
    "Long term": "over the coming months",
}


# ── Phrasing pools ────────────────────────────────────────────────────────────
# Each pool is a set of interchangeable phrasings for one clause; a stable hash
# of the reading picks which one is used (see ``_pick``). Every variant in a pool
# is designed to carry the same guaranteed keyword the tests assert on (noted per
# pool), so diversity never changes the meaning. ``{horizon}`` is filled in later.

# Headlines, keyed by (signal, confidence-band). Guaranteed keywords: BUY pools
# all contain "buy"; SELL pools all contain "sell"; the *weak* pools additionally
# all contain "mixed" (and the stronger pools never do).
_HEADLINES = {
    ("BUY", "strong"): [
        "The indicators point firmly toward buying {horizon}.",
        "The read is decidedly bullish {horizon}, favouring buyers.",
        "Buyers clearly have the upper hand {horizon}.",
    ],
    ("BUY", "moderate"): [
        "The indicators lean toward buying {horizon}, though not by a wide margin.",
        "There's a modest buy-side tilt {horizon}.",
        "The read leans toward buyers {horizon}, without strong conviction.",
    ],
    ("BUY", "weak"): [
        "There's a slight tilt toward buying {horizon}, but the picture is mixed.",
        "It only faintly favours buyers {horizon}, and the signals are mixed.",
        "The read leans marginally buy-side {horizon}, though the signals are mixed.",
    ],
    ("SELL", "strong"): [
        "The indicators point firmly toward selling {horizon}.",
        "The read is decidedly bearish {horizon}, favouring sellers.",
        "Sellers clearly have the upper hand {horizon}.",
    ],
    ("SELL", "moderate"): [
        "The indicators lean toward selling {horizon}, though not by a wide margin.",
        "There's a modest sell-side tilt {horizon}.",
        "The read leans toward sellers {horizon}, without strong conviction.",
    ],
    ("SELL", "weak"): [
        "There's a slight tilt toward selling {horizon}, but the picture is mixed.",
        "It only faintly favours sellers {horizon}, and the signals are mixed.",
        "The read leans marginally sell-side {horizon}, though the signals are mixed.",
    ],
}

# HOLD headlines. "balanced" when merely neutral; "unsure" when confidence is so
# low the indicators actively disagree.
_HOLD_BALANCED = [
    "The signals are balanced {horizon}, with no clear edge either way.",
    "There's no decisive direction {horizon} — buyers and sellers look evenly matched.",
    "The read is broadly neutral {horizon}, without a clear lean.",
]
_HOLD_UNSURE = [
    "The signals are muddled {horizon}, with little to act on.",
    "It's close to a coin toss {horizon} — the indicators don't agree.",
    "The picture is unclear {horizon}, with no side in control.",
]

# Driver clauses. trend-up all contain "up"; trend-down all contain "down";
# momentum-up all contain "buy"; momentum-down all contain "sell"; the RSI tails
# all begin with "and " (the join in ``_driver`` relies on that) and the hot /
# cold pools guarantee "overbought" / "oversold".
_TREND_UP = [
    "the broader uptrend is still intact",
    "price is still trending up",
    "the move is still pointing up",
]
_TREND_DOWN = [
    "the trend has rolled over to the downside",
    "price has started trending down",
    "the prior uptrend has broken down",
]
_MOM_UP = [
    "buying momentum has been picking up",
    "buyers have been stepping in",
    "buyers have been in control",
]
_MOM_DOWN = [
    "selling pressure has been building",
    "sellers have been in control",
    "sellers have been driving it lower",
]
_RSI_HOT_CLAUSE = [
    "and it's starting to look overbought after a strong run",
    "and it looks overbought after running hot",
    "and it may be overbought following a sharp rally",
]
_RSI_COLD_CLAUSE = [
    "and it looks oversold after heavy selling",
    "and it looks oversold following a steep drop",
    "and it may be oversold after being beaten down",
]
_RSI_WARM_CLAUSE = [
    "and buyers still hold the edge",
    "and the balance still favours buyers",
    "and buyers remain in front",
]
_RSI_COOL_CLAUSE = [
    "and sellers still hold the edge",
    "and the balance still favours sellers",
    "and sellers remain in front",
]

# Takeaways. Guaranteed keywords: the "dip" pool (pullback-in-uptrend) all
# contain "dip"; the stretched-buy pool all contain "chase"; every HOLD takeaway
# contains "wait".
_BUY_STRETCHED = [
    "It may pay to wait for a pullback rather than chase it at this level.",
    "Rather than chase the current price, waiting for a small dip could give a better entry.",
    "The easy gains may be behind it, so it's better to wait than chase strength here.",
]
_BUY_NORMAL = [
    "Momentum favours buyers, but a protective stop guards against a sudden turn.",
    "The setup favours buyers; just keep a stop in case it reverses.",
    "Buyers have the edge for now — trailing a stop helps lock in gains.",
]
_SELL_DIP = [
    "This looks more like a dip within a still-rising trend, so a pullback could offer patient buyers a better entry.",
    "The bigger trend is still up, so this weakness may be a buy-the-dip chance rather than a top.",
    "It reads as a temporary dip rather than a breakdown — weakness could be an opportunity for patient buyers.",
]
_SELL_OVERSOLD = [
    "It's already fallen a long way, so chasing it lower is risky — waiting for it to steady is safer.",
    "Much of the drop may be done, so it's better to wait for it to stabilise than sell into the hole.",
    "It looks stretched to the downside, so a bounce wouldn't be a surprise — selling here is risky.",
]
_SELL_NORMAL = [
    "It may be better to wait for signs of a bottom than to catch a falling stock.",
    "Standing aside until it steadies looks wiser than fighting the downtrend.",
    "Caution is warranted; letting the selling exhaust itself first is the prudent move.",
]
_HOLD_TAKEAWAY = [
    "With no clear edge, holding and waiting for a cleaner signal is reasonable.",
    "It's a wait-and-watch situation until a clearer direction appears.",
    "Sitting tight and waiting for the picture to sharpen is the sensible play.",
]


@dataclass
class _Read:
    """The handful of plain-English facts we distil from the raw indicators."""

    rsi: Optional[float] = None
    trend_up: Optional[bool] = None       # short average above long average
    momentum_up: Optional[bool] = None    # MACD histogram positive
    stretched_high: bool = False          # price pinned near the upper band
    stretched_low: bool = False           # price pinned near the lower band


def _finite(value) -> Optional[float]:
    """Return *value* as a float, or ``None`` if it is missing / NaN."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _period(key: str) -> int:
    """Trailing integer of an indicator key (``"SMA_10"`` → 10; 0 if none)."""
    m = re.search(r"(\d+)$", key)
    return int(m.group(1)) if m else 0


def _short_long(values: dict, prefix: str) -> Optional[bool]:
    """Is the shorter-period average above the longer one, for *prefix*?

    Looks up the two ``prefix`` keys (e.g. the two ``"SMA_"`` entries), picks the
    smaller and larger look-back by their trailing period, and returns whether the
    faster one sits above the slower one — the everyday meaning of "trending up".
    Returns ``None`` when both aren't present and finite.
    """
    matches = sorted(
        (k for k in values if k.startswith(prefix) and _finite(values[k]) is not None),
        key=_period,
    )
    if len(matches) < 2:
        return None
    short = _finite(values[matches[0]])
    long = _finite(values[matches[-1]])
    if short == long:
        return None
    return short > long


def _read_indicators(result: RecommendationResult) -> _Read:
    """Distil the raw ``indicator_values`` snapshot into a :class:`_Read`.

    Reads only well-known keys by prefix, so extra sector-specific entries are
    ignored and missing ones simply leave that fact ``None``.
    """
    v = result.indicator_values or {}
    read = _Read()

    rsi_key = next((k for k in v if k.startswith("RSI_")), None)
    if rsi_key is not None:
        read.rsi = _finite(v[rsi_key])

    # Prefer SMA for the trend read; fall back to EMA if SMA is absent.
    read.trend_up = _short_long(v, "SMA_")
    if read.trend_up is None:
        read.trend_up = _short_long(v, "EMA_")

    hist = _finite(v.get("MACD_Histogram"))
    if hist is not None and hist != 0:
        read.momentum_up = hist > 0

    close = _finite(v.get("Close"))
    upper = _finite(v.get("BB_Upper"))
    lower = _finite(v.get("BB_Lower"))
    middle = _finite(v.get("BB_Middle"))
    if None not in (close, upper, lower, middle):
        half = max(upper - middle, middle - lower)
        if half > 0:
            offset = (close - middle) / half
            read.stretched_high = offset >= _STRETCH_FRAC
            read.stretched_low = offset <= -_STRETCH_FRAC

    return read


# ── Deterministic phrasing selection ──────────────────────────────────────────

def _seed(result: RecommendationResult, read: _Read) -> str:
    """Stable seed string for phrasing choices.

    Includes the ticker *and* timeframe so the three cards for one stock draw
    different wording, and the coarse reading so genuinely different setups vary
    too — while the same card, re-rendered, always reproduces the same words.
    """
    return "|".join(
        [
            result.ticker or "",
            result.timeframe or "",
            result.signal,
            f"{result.confidence:.2f}",
            "-" if read.rsi is None else f"{read.rsi:.0f}",
            str(read.trend_up),
            str(read.momentum_up),
            str(read.stretched_high),
            str(read.stretched_low),
        ]
    )


def _pick(options: List[str], seed: str, salt: str) -> str:
    """Deterministically choose one phrasing from *options*.

    ``salt`` distinguishes independent choices sharing a seed (headline vs
    takeaway vs each driver clause) so they vary independently rather than in
    lockstep. Uses md5 rather than :func:`hash` because the latter is salted per
    process and would flicker across reruns.
    """
    digest = hashlib.md5(f"{seed}#{salt}".encode()).hexdigest()
    return options[int(digest, 16) % len(options)]


def _norm(text: str) -> str:
    """Collapse whitespace and tidy spaces left where an empty horizon was filled."""
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,;])", r"\1", text)


def _fill(template: str, horizon: str) -> str:
    return _norm(template.replace("{horizon}", horizon))


def _band(confidence: float) -> str:
    if confidence >= _STRONG:
        return "strong"
    if confidence >= _WEAK:
        return "moderate"
    return "weak"


def _headline(signal: str, confidence: float, horizon: str, seed: str) -> str:
    band = _band(confidence)
    if signal == "HOLD":
        pool = _HOLD_UNSURE if band == "weak" else _HOLD_BALANCED
    else:
        pool = _HEADLINES[(signal, band)]
    return _fill(_pick(pool, seed, "headline"), horizon)


def _driver(read: _Read, seed: str) -> Optional[str]:
    """Middle sentence: why, in everyday terms — trend, pressure, and stretch."""
    clauses: List[str] = []

    if read.trend_up is True:
        clauses.append(_pick(_TREND_UP, seed, "trend"))
    elif read.trend_up is False:
        clauses.append(_pick(_TREND_DOWN, seed, "trend"))

    if read.momentum_up is True:
        clauses.append(_pick(_MOM_UP, seed, "mom"))
    elif read.momentum_up is False:
        clauses.append(_pick(_MOM_DOWN, seed, "mom"))

    if read.rsi is not None:
        if read.rsi >= _RSI_HOT:
            clauses.append(_pick(_RSI_HOT_CLAUSE, seed, "rsi"))
        elif read.rsi <= _RSI_COLD:
            clauses.append(_pick(_RSI_COLD_CLAUSE, seed, "rsi"))
        elif read.rsi >= _RSI_WARM:
            clauses.append(_pick(_RSI_WARM_CLAUSE, seed, "rsi"))
        elif read.rsi <= _RSI_COOL:
            clauses.append(_pick(_RSI_COOL_CLAUSE, seed, "rsi"))

    if not clauses:
        return None

    # Join naturally: "a, b and c" — but the RSI tail already starts with "and",
    # so it is appended without an extra ", and".
    tail = clauses[-1]
    head = clauses[:-1]
    if tail.startswith("and "):
        sentence = (", ".join(head) + " " + tail) if head else tail[4:]
    elif len(clauses) == 1:
        sentence = clauses[0]
    else:
        sentence = ", ".join(head) + " and " + tail
    return sentence[0].upper() + sentence[1:] + "."


def _takeaway(signal: str, read: _Read, horizon: str, seed: str) -> str:
    """Closing sentence: a plain, non-prescriptive posture to consider."""
    hot = read.rsi is not None and read.rsi >= _RSI_HOT
    cold = read.rsi is not None and read.rsi <= _RSI_COLD

    if signal == "BUY":
        pool = _BUY_STRETCHED if (read.stretched_high or hot) else _BUY_NORMAL
    elif signal == "SELL":
        if read.trend_up is True and read.momentum_up is False:
            pool = _SELL_DIP
        elif read.stretched_low or cold:
            pool = _SELL_OVERSOLD
        else:
            pool = _SELL_NORMAL
    else:
        pool = _HOLD_TAKEAWAY
    return _fill(_pick(pool, seed, "takeaway"), horizon)


def plain_language_summary(result: RecommendationResult) -> str:
    """Return a short everyday-English summary of *result*.

    Composes two-to-three sentences — where the read leans (and how firmly) over
    *this result's horizon*, why in plain terms, and a sensible posture to
    consider — from the result's ``signal``, ``confidence``, ``timeframe`` and
    ``indicator_values``. Deterministic and offline; the wording varies by card
    and stock but is stable for a given reading, so it never flickers across
    reruns. Never raises: missing or malformed indicators simply drop a clause.
    """
    read = _read_indicators(result)
    seed = _seed(result, read)
    horizon = _HORIZONS.get(result.timeframe, "")

    sentences = [_headline(result.signal, result.confidence, horizon, seed)]
    driver = _driver(read, seed)
    if driver:
        sentences.append(driver)
    sentences.append(_takeaway(result.signal, read, horizon, seed))
    return _norm(" ".join(sentences))


def plain_language_consensus(results: dict) -> Optional[str]:
    """One plain sentence tying the horizons together, or ``None`` if unremarkable.

    Given the timeframe → result map (ordered near-term → long-term, ``None`` for
    any horizon that couldn't be evaluated), this spots the cases a reader most
    needs spelled out: a call that *flips* across horizons (the "rise now, weaken
    later" story) or one that *lines up* on every horizon. For a muddled mix it
    returns ``None`` so the banner just shows the per-timeframe chips.

    Rendered in the consensus banner, not on a card, because it needs every
    timeframe at once — no single :class:`RecommendationResult` carries the others.
    """
    ordered = [(label, r) for label, r in results.items() if r is not None]
    if len(ordered) < 2:
        return None

    direction = {"BUY": 1, "SELL": -1, "HOLD": 0}
    near_label, near = ordered[0]
    far_label, far = ordered[-1]
    nd = direction.get(near.signal, 0)
    fd = direction.get(far.signal, 0)

    near_h = _HORIZONS.get(near_label, "the near term")
    far_h = _HORIZONS.get(far_label, "the longer term")

    if nd > 0 and fd < 0:
        return (
            f"Taken together: the read is positive {near_h} but turns negative "
            f"{far_h} — a possible rise now, then weakness later."
        )
    if nd < 0 and fd > 0:
        return (
            f"Taken together: it may stay soft {near_h}, but the read improves "
            f"{far_h} — near-term weakness, then recovery."
        )
    if nd != 0 and nd == fd:
        word = "bullish" if nd > 0 else "bearish"
        return f"Taken together: the signals line up {word} across every horizon."
    return None
