"""What made a retold section: the code, the learner model and the settings in force when it was
written. Every record of a run's `sections.jsonl` holds its own copy under `made_by`, and no other
file says it: a run lasts a whole book while its code, model and settings change under it.

A section that used questions prepared earlier (prepared.py) names only the retelling's commit: the
questions have the same roles and prompts, but may have been made by an earlier commit.

Records written before data format 16 were filled in from what the files of their time say. Their
commit, fit and model version are inferred from the times of the logged calls, not recorded by the
process itself. What the files cannot say is the text `NOT_RECORDED`, and a setting the code no
longer has is under `earlier_settings`. Where only the call log was left, `roles` holds the roles it
has calls of.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from leveler.errors import Refusal

from .difficulty import Budget
from .plan import PlanSettings
from .roles import RoleSettings
from .sections import SectionSizes

NOT_RECORDED = "not recorded"

# The settings all sections of an experiment's run must share. The commit and the learner model
# may differ between its sections: each section's record says its own.
RUN_SETTINGS = (
    "book",
    "prompt_version",
    "roles",
    "section_sizes",
    "budget",
    "plan",
    "retelling",
)


@dataclass(frozen=True)
class MadeBy:
    book: str  # the source book
    learner_version: int  # `MODEL_VERSION` of learner/current_strength.py
    learner_fingerprint: str  # of the fit that scored the section (`StrengthLearner.fingerprint`)
    code_commit: str  # `paths.git_commit`: ends in "+dirty" when the code had other changes
    prompt_version: str  # `prompts.PROMPT_VERSION`; the mend prompt is known by the commit alone
    roles: dict[str, RoleSettings]  # the loop's (`roles.LOOP_ROLES`)
    section_sizes: SectionSizes
    budget: Budget
    plan: PlanSettings  # how the section's vocabulary plan is made
    retelling: dict  # how the rewriter works: passes, the reader's level, brief, cost limit

    def __post_init__(self):
        for name in ("book", "learner_fingerprint", "code_commit", "prompt_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"what makes a section must be known, but {name} is {value!r}")

    def to_json(self) -> dict:
        """As it reads back from a record: tuples are lists."""
        fields = {
            "book": self.book,
            "learner_model": {
                "version": self.learner_version,
                "fingerprint": self.learner_fingerprint,
            },
            "code_commit": self.code_commit,
            "prompt_version": self.prompt_version,
            "roles": {role: asdict(settings) for role, settings in self.roles.items()},
            "section_sizes": asdict(self.section_sizes),
            "budget": asdict(self.budget),
            "plan": asdict(self.plan),
            "retelling": self.retelling,
        }
        return json.loads(json.dumps(fields))


def check_same_settings(run_dir: Path, records: Iterable[dict], made_by: MadeBy) -> None:
    """Refuse to add to an experiment's run a section made with other settings than the sections
    it already wrote itself (those continued from another run may differ)."""
    now = made_by.to_json()
    for record in records:
        if "continued_from" in record:
            continue
        changed = [key for key in RUN_SETTINGS if record["made_by"][key] != now[key]]
        if changed:
            raise Refusal(
                f"{run_dir} wrote {record['id']} with different {', '.join(changed)}; use a new run"
            )
