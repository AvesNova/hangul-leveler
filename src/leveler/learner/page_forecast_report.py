"""Markdown report of `page_forecast`: does the level scorer forecast the learner's taps?

A word's gloss is opened by a lookup (a tap kept as a tap) or a check (a tap then marked "just
checking"). The retelling's budget counts gloss openings, so calibration, ranking and scores
are on gloss openings; lookups and checks are also shown apart wherever the model forecasts
them apart (the chronological and in-sample forecasts).

Three questions, each answered on the chronological forecast and, for comparison, the in-sample
and logged forecasts:

- Calibration: are forecast counts right on average, per page and per probability band? A
  page's count of gloss openings is a sum of independent Bernoulli draws under the model
  (Poisson binomial), so its standard deviation is sqrt(sum p(1-p)) and z = (observed -
  forecast) / sd. A mean z^2 near 1 means pages scatter as the model expects; well above 1
  means page effects the model does not have (or a bias).
- Ranking: does the forecast rate of gloss openings order pages from easy to hard? Spearman's
  rho across pages, with a bootstrap interval over pages.
- Where it is wrong: frequency-rank bands, resolver match kinds, and the lemmas with the largest
  summed surprise in each direction.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import timedelta, timezone

import numpy as np
from scipy.stats import spearmanr

from leveler.learner.page_forecast import OccurrenceForecast, PageForecast

KOREA = timezone(timedelta(hours=9))
FORECASTS: dict[str, Callable[[OccurrenceForecast], float | None]] = {
    "chronological": lambda occurrence: occurrence.forecast_gloss_opened,
    "in-sample": lambda occurrence: occurrence.in_sample_gloss_opened,
    "logged at the time": lambda occurrence: occurrence.logged_tap,
}
# The forecasts that split a gloss opening into (lookup, check).
SPLIT_FORECASTS: dict[str, Callable[[OccurrenceForecast], tuple[float, float]]] = {
    "chronological": lambda occurrence: (occurrence.forecast_tap, occurrence.forecast_check),
    "in-sample": lambda occurrence: (occurrence.in_sample_tap, occurrence.in_sample_check),
}
PROBABILITY_BANDS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
RANK_BANDS = ((1, 1000), (1001, 3000), (3001, 10000), (10001, 30000), (30001, None))
RANK_LABELS = (
    *(f"{low:,}–{high:,}" if high else f"> {low - 1:,}" for low, high in RANK_BANDS),
    "unranked",
)
RANKING_MINIMUM_WORDS = 20  # pages with fewer content words are left out of the ranking
BOOTSTRAP_RESAMPLES = 2000
SURPRISE_ROWS = 20


def format_page_report(pages: Sequence[PageForecast], book: str, seed: int = 0) -> str:
    """The whole report: data, totals, per-page table, ranking, scores, breakdowns, surprises."""
    scored = [page for page in pages if page.occurrences]
    occurrences = [occurrence for page in scored for occurrence in page.occurrences]
    later = [occurrence for page in scored if page.book_reading for occurrence in page.occurrences]
    lines = [
        f"# Level scorer against the reading log: {book}",
        "",
        f"{len(scored)} completed pages with content words, {len(occurrences)} content "
        f"occurrences, {sum(o.tapped for o in occurrences)} lookups and "
        f"{sum(o.checked for o in occurrences)} checks (a check: tapped, then marked "
        f'"just checking"; an undone tap counts as no tap; attachment taps are left out). A '
        f"gloss opening is a lookup or a check. Times are KST.",
        "",
        "Chronological forecast: the static model refitted when each page was shown, on the "
        "quiz answers and the reading outcomes of every book known before then, with the repeat "
        "curve fitted on the pairs known before then; the level scorer's three-way forecast "
        "(lookup, check, no tap) of each occurrence with this book's tap-rate offset, its repeat "
        "count counted from the page's start. In-sample: the same model fitted on all "
        "evidence, this page included. Logged: 1 - the no-tap baseline the reader stored when it "
        "showed the page (the model of that time: before the three-way readout it read a check "
        "as no tap, so it forecast lookups only; missing values count as 0).",
        "",
        "## Totals",
        "",
        "| Forecast | Pages | Words | Lookups | Forecast lookups | Checks | Forecast checks "
        "| Gloss openings | Forecast openings | Ratio | z |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, forecast in FORECASTS.items():
        for label, sample in (("all", occurrences), ("after reading in this book", later)):
            if not sample:
                continue
            observed, predicted = _arrays(sample, forecast)
            sd = np.sqrt((predicted * (1 - predicted)).sum())
            z = (observed.sum() - predicted.sum()) / sd if sd else 0.0
            lookups, checks = _split_totals(sample, name)
            lines.append(
                f"| {name} | {label} | {len(sample)} | {sum(o.tapped for o in sample)} | "
                f"{lookups} | {sum(o.checked for o in sample)} | {checks} | "
                f"{observed.sum():.0f} | {predicted.sum():.1f} | "
                f"{predicted.sum() / max(observed.sum(), 1):.2f} | "
                f"{z:+.1f} |"
            )
    lines += [
        "",
        "Ratio is forecast / observed gloss openings. z uses the Poisson-binomial sd of the "
        "total; it ignores the uncertainty of the fitted model itself, so it overstates "
        "significance.",
        "",
        *_page_table(scored),
        "",
        *_ranking(scored, seed),
        "",
        *_scores(scored),
        "",
        *_bands(
            "Calibration by forecast probability (chronological)",
            "Forecast P(gloss opened)",
            occurrences,
            lambda occurrence: _band_label(occurrence.forecast_gloss_opened),
        ),
        "",
        *_bands("By frequency rank", "Rank", occurrences, _rank_label, RANK_LABELS),
        "",
        *_bands("By resolver match", "Match", occurrences, lambda occurrence: occurrence.match),
        "",
        *_ratings(occurrences),
        "",
        *_surprises(occurrences),
    ]
    return "\n".join(lines) + "\n"


def _arrays(
    occurrences: Sequence[OccurrenceForecast],
    forecast: Callable[[OccurrenceForecast], float | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Whether each gloss was opened (lookup or check) and its forecast probability."""
    observed = np.array([occurrence.gloss_opened for occurrence in occurrences], dtype=float)
    predicted = np.array([forecast(occurrence) or 0.0 for occurrence in occurrences])
    return observed, predicted


def _split_totals(occurrences: Sequence[OccurrenceForecast], name: str) -> tuple[str, str]:
    """Forecast lookups and forecast checks of a named forecast, "–" if it does not split."""
    if name not in SPLIT_FORECASTS:
        return "–", "–"
    lookups, checks = np.sum([SPLIT_FORECASTS[name](o) for o in occurrences], axis=0)
    return f"{lookups:.1f}", f"{checks:.1f}"


def _page_table(pages: Sequence[PageForecast]) -> list[str]:
    lines = [
        "## Pages",
        "",
        "| # | Shown | Ch. | Groups | Words | Book read before | Lookups | Checks "
        "| Forecast lookups | Forecast checks | Forecast openings ± sd | z | In-sample openings "
        "| Logged |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    squared = []
    for number, page in enumerate(pages):
        observed, predicted = _arrays(page.occurrences, FORECASTS["chronological"])
        sd = np.sqrt((predicted * (1 - predicted)).sum())
        z = (observed.sum() - predicted.sum()) / sd if sd else 0.0
        if page.book_reading:
            squared.append(z * z)
        in_sample = sum(occurrence.in_sample_gloss_opened for occurrence in page.occurrences)
        lookups, checks = _split_totals(page.occurrences, "chronological")
        logged = sum(occurrence.logged_tap or 0.0 for occurrence in page.occurrences)
        lines.append(
            f"| {number} | {page.shown_at.astimezone(KOREA):%m-%d %H:%M} | {page.chapter} | "
            f"{page.start}–{page.end} | {len(page.occurrences)} | {page.book_reading} | "
            f"{sum(o.tapped for o in page.occurrences)} | "
            f"{sum(o.checked for o in page.occurrences)} | {lookups} | {checks} | "
            f"{predicted.sum():.1f} ± {sd:.1f} | {z:+.1f} | "
            f"{in_sample:.1f} | {logged:.1f} |"
        )
    lines += [
        "",
        "The forecasts in this table are chronological except the last two columns; z is of "
        "gloss openings (lookups + checks) against the forecast openings.",
        "",
        f"Mean z² over the {len(squared)} pages after reading in this book: "
        f"{np.mean(squared):.2f} (1 if pages scatter only by chance under the model).",
    ]
    return lines


def _ranking(pages: Sequence[PageForecast], seed: int) -> list[str]:
    ranked = [page for page in pages if len(page.occurrences) >= RANKING_MINIMUM_WORDS]
    if len(ranked) < 3:
        return [
            "## Ranking pages by difficulty",
            "",
            f"Too few pages with at least {RANKING_MINIMUM_WORDS} content words to rank.",
        ]
    generator = np.random.default_rng(seed)
    resamples = generator.integers(0, len(ranked), size=(BOOTSTRAP_RESAMPLES, len(ranked)))
    lines = [
        "## Ranking pages by difficulty",
        "",
        f"Spearman's rho between forecast and observed rate of gloss openings over the "
        f"{len(ranked)} pages with at least {RANKING_MINIMUM_WORDS} content words; 95% interval "
        f"from {BOOTSTRAP_RESAMPLES} bootstrap resamples of pages.",
        "",
        "| Forecast | rho | 95% interval |",
        "|---|---:|---:|",
    ]
    observed = np.array([np.mean([o.gloss_opened for o in page.occurrences]) for page in ranked])
    for name, forecast in FORECASTS.items():
        predicted = np.array(
            [np.mean([forecast(o) or 0.0 for o in page.occurrences]) for page in ranked]
        )
        rho = spearmanr(predicted, observed).statistic
        boot = [spearmanr(predicted[rows], observed[rows]).statistic for rows in resamples]
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        lines.append(f"| {name} | {rho:.2f} | {low:.2f} to {high:.2f} |")
    return lines


def _scores(pages: Sequence[PageForecast]) -> list[str]:
    """Per-occurrence log loss and Brier score of "gloss opened" on pages after reading in this
    book, against a forecast that knows nothing about words: the rate of all earlier pages."""
    rows = []
    taps = words = 0
    for page in pages:
        if page.book_reading:
            rows += [(o, taps / words) for o in page.occurrences]
        taps += sum(o.gloss_opened for o in page.occurrences)
        words += len(page.occurrences)
    observed = np.array([o.gloss_opened for o, _ in rows], dtype=float)
    lines = [
        "## Occurrence scores (pages after reading in this book)",
        "",
        'Of the yes/no outcome "gloss opened" (lookup or check); lower is better. The running '
        "rate forecasts every word on a page with the rate of gloss openings of all earlier "
        "pages: a model must beat it to be using what it knows about words.",
        "",
        "| Forecast | Log loss | Brier |",
        "|---|---:|---:|",
    ]
    candidates = {
        name: [forecast(o) or 0.0 for o, _ in rows] for name, forecast in FORECASTS.items()
    }
    candidates["running rate"] = [rate for _, rate in rows]
    for name, values in candidates.items():
        predicted = np.clip(np.array(values), 1e-6, 1 - 1e-6)
        loss = -np.mean(observed * np.log(predicted) + (1 - observed) * np.log1p(-predicted))
        brier = np.mean((predicted - observed) ** 2)
        lines.append(f"| {name} | {loss:.3f} | {brier:.4f} |")
    return lines


def _band_label(probability: float) -> str:
    for low, high in zip(PROBABILITY_BANDS, PROBABILITY_BANDS[1:], strict=False):
        if probability < high or high == 1.0:
            return f"{low:.2f}–{high:.2f}"
    raise ValueError(probability)


def _rank_label(occurrence: OccurrenceForecast) -> str:
    rank = occurrence.rank
    if rank is None:
        return RANK_LABELS[-1]
    return next(
        label
        for (_, high), label in zip(RANK_BANDS, RANK_LABELS, strict=False)
        if high is None or rank <= high
    )


def _bands(
    title: str,
    heading: str,
    occurrences: Sequence[OccurrenceForecast],
    label: Callable[[OccurrenceForecast], str],
    order: Sequence[str] = (),
) -> list[str]:
    """Observed and forecast lookups and checks per group; groups in `order`, else
    alphabetically."""
    groups = defaultdict(list)
    for occurrence in occurrences:
        groups[label(occurrence)].append(occurrence)
    lines = [
        f"## {title}",
        "",
        f"| {heading} | Words | Lookups | Forecast lookups | Checks | Forecast checks "
        "| In-sample lookups | In-sample checks | Observed rate of gloss openings "
        "(95% interval) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in order or sorted(groups):
        if key not in groups:
            continue
        group = groups[key]
        lookups, checks = (sum(o.tapped for o in group), sum(o.checked for o in group))
        low, high = _wilson(lookups + checks, len(group))
        lines.append(
            f"| {key} | {len(group)} | {lookups} | {sum(o.forecast_tap for o in group):.1f} | "
            f"{checks} | {sum(o.forecast_check for o in group):.1f} | "
            f"{sum(o.in_sample_tap for o in group):.1f} | "
            f"{sum(o.in_sample_check for o in group):.1f} | "
            f"{(lookups + checks) / len(group):.3f} ({low:.3f}–{high:.3f}) |"
        )
    lines += ["", "Forecast columns are chronological unless marked in-sample."]
    return lines


def _wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if not trials:
        return (0.0, 1.0)
    rate = successes / trials
    centre = (rate + z * z / (2 * trials)) / (1 + z * z / trials)
    half = (
        z
        * np.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials))
        / (1 + z * z / trials)
    )
    return (centre - half, centre + half)


def _ratings(occurrences: Sequence[OccurrenceForecast]) -> list[str]:
    groups = defaultdict(list)
    for occurrence in occurrences:
        groups[occurrence.outcome].append(occurrence)
    lines = [
        "## What the outcomes meant",
        "",
        "The mean chronological forecast of the words that ended in each outcome. The model "
        "reads a check as lying between a lookup and no tap on one scale; if that holds, the "
        "forecast P(lookup) of checked words lies between that of looked-up and untapped words.",
        "",
        "| Outcome | Occurrences | Mean P(lookup) | Mean P(check) | Mean P(no tap) |",
        "|---|---:|---:|---:|---:|",
    ]
    for outcome, name in (("tap", "lookup"), ("check", "check"), ("no_tap", "no tap")):
        group = groups.get(outcome)
        if not group:
            continue
        lookup = np.mean([o.forecast_tap for o in group])
        check = np.mean([o.forecast_check for o in group])
        lines.append(
            f"| {name} | {len(group)} | {lookup:.2f} | {check:.2f} | {1 - lookup - check:.2f} |"
        )
    return lines


def _surprises(occurrences: Sequence[OccurrenceForecast]) -> list[str]:
    """Lemmas whose summed (observed - forecast) gloss openings are largest, in each
    direction."""
    by_lemma = defaultdict(list)
    for occurrence in occurrences:
        by_lemma[occurrence.lemma].append(occurrence)
    rows = []
    for lemma, group in by_lemma.items():
        lookups, checks = sum(o.tapped for o in group), sum(o.checked for o in group)
        forecast = sum(o.forecast_gloss_opened for o in group)
        surfaces = sorted(
            {o.surface for o in group}, key=lambda s: -sum(o.surface == s for o in group)
        )
        difference = lookups + checks - forecast
        rows.append((difference, lemma, group[0], len(group), lookups, checks, forecast, surfaces))
    lines = []
    for title, ordered in (
        ("Gloss opened more than forecast (forecast too easy)", sorted(rows, key=lambda r: -r[0])),
        ("Gloss opened less than forecast (forecast too hard)", sorted(rows, key=lambda r: r[0])),
    ):
        lines += [
            f"## {title}",
            "",
            "| Lemma | Surfaces | Match | Rank | Words | Lookups | Checks | Forecast openings "
            "| Difference |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in ordered[:SURPRISE_ROWS]:
            difference, lemma, first, count, lookups, checks, forecast, surfaces = row
            lines.append(
                f"| {lemma} | {', '.join(surfaces[:3])} | {first.match} | "
                f"{first.rank if first.rank is not None else '–'} | {count} | {lookups} | "
                f"{checks} | {forecast:.1f} | {difference:+.1f} |"
            )
        lines.append("")
    return lines[:-1]
