"""How far ahead of the reader each part is prepared, and by which route (docs/preparation.md).

One function of each part's time and cost, the reader's pace and what the reader needs. With
`P` the reading minutes per section and `chain(part, route)` the minutes of the longest chain of
parts from `part` to the record (`part` included, each part by `route`):

    ahead(part)  = written + ceil(chain(part, batch) / P) - ceil(chain(retelling, batch) / P)
    route(part, d): the cheapest route with  d - reader - 1 >= ceil(chain(part, route) / P),
                    else the fastest

`ahead` is the furthest section after the one being read for which the part may be started, and
`written` (the setting `sections_written_ahead`) is that number for the retelling. The other
parts follow from it: a part started at its depth, with every part after it started as soon as
its prerequisites are done, has the section ready when one whose retelling was started at its own
depth is, the reader reading at `P` from the moment they open a section (when the decision is
made). The cumulative chain is what makes this exact: the staggering
`ahead(part) >= ahead(next) + ceil(time(part) / P)` holds up to the rounding, and no part is
prepared further ahead than its chain needs. A section `d` after the one being read is made by the
cheapest route that still has it ready for the reader (`reader` sections ahead) even when the reader
is already at the end of the section they are on: the reader must never wait, while the depth ahead
may be reached a little late.

The owner may set a part to go always or never in batches (`batching`, rewrite/step_settings.py):
the route is then that one at any distance. The depths stay as they are.

The term list and the break ratings are asked of the chapter of the section at their depth: the
chapter is their smallest step. A chapter's quiz is needed by the chapter's last section, whose
distance is the quiz's.

With the settings' numbers this is what the constants it replaced decided: the retelling is
started up to 7 sections ahead and made directly within 2; the next section's questions up to 8
ahead and directly within 3 (tests/test_preparation_depth.py).
"""

from __future__ import annotations

import math
from functools import cache

from leveler.preparation.parts import PARTS, PREREQUISITES, RETELLING
from leveler.preparation.settings import ALWAYS, BATCH, DIRECT, NEVER, PreparationSettings

ROUTES = (BATCH, DIRECT)


@cache
def _followers() -> dict[str, tuple[str, ...]]:
    """part -> the parts that need it."""
    return {part: tuple(other for other in PARTS if part in PREREQUISITES[other]) for part in PARTS}


def chain_minutes(part: str, route: str, settings: PreparationSettings) -> float:
    """Minutes of the longest chain of parts from `part` (included) to the end, each by
    `route`."""
    after = [chain_minutes(other, route, settings) for other in _followers()[part]]
    return settings.parts[part].minutes(route) + max(after, default=0.0)


def _sections_of(minutes: float, settings: PreparationSettings) -> int:
    return math.ceil(minutes / settings.reading_minutes_per_section)


def ahead(part: str, settings: PreparationSettings) -> int:
    """The furthest section after the one being read for which `part` may be started."""
    chain, of_retelling = (
        _sections_of(chain_minutes(which, BATCH, settings), settings) for which in (part, RETELLING)
    )
    return settings.sections_written_ahead + chain - of_retelling


def route(part: str, distance: int, settings: PreparationSettings) -> str:
    """The route of `part` for the section `distance` after the one being read (0: that one): as
    the module says, unless the owner set the part to go always or never in batches."""
    if settings.batching[part] == ALWAYS:
        return BATCH
    if settings.batching[part] == NEVER:
        return DIRECT
    spare = distance - settings.reader_sections - 1
    in_time = [
        way for way in ROUTES if _sections_of(chain_minutes(part, way, settings), settings) <= spare
    ]
    if not in_time:
        return min(ROUTES, key=lambda way: chain_minutes(part, way, settings))
    return min(in_time, key=lambda way: settings.parts[part].usd(way))
