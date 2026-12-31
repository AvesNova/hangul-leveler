"""What the home page says when the preparation's spending nears or reaches one of its ceilings, in
plain words. `what`: what the money went to."""

from __future__ import annotations

REACHED = "SPENDING LIMIT REACHED."  # what every message about a reached ceiling starts with


def near(what: str, spent: float, ceiling: float) -> str:
    return f"Spending is close to a limit: {what} cost ${spent:.2f} of the ${ceiling:.2f} allowed."


def reached(what: str, spent: float, ceiling: float) -> str:
    return f"{REACHED} {what} cost ${spent:.2f}; ${ceiling:.2f} is allowed."
