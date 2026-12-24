"""Reading and checking a terms-pass reply (docs/glossary.md section 3.1).

The schema fixes the form, so `parse_reply` only rejects a reply that is not that JSON (the
step is then retried). `check_proposals` checks the content; a rejected item is dropped and
logged, the rest is kept. Gloss and description length and language are counted, not enforced.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from leveler.books.glossary.prompt import MAX_DESCRIPTION_WORDS, MAX_GLOSS_WORDS
from leveler.books.glossary.terms import (
    KIND_ALIAS,
    KIND_INVENTED,
    KIND_NAME,
    KIND_TITLE,
    KIND_UPDATE,
    Proposal,
    TermList,
)
from leveler.text.names import normalise

# answer key, proposal kind, and the string fields the key's items carry
_SECTIONS = (
    ("names", KIND_NAME, ("term", "description")),
    ("invented", KIND_INVENTED, ("term", "gloss", "description")),
    ("titles", KIND_TITLE, ("term", "description")),
    ("aliases", KIND_ALIAS, ("term", "of")),
    ("updates", KIND_UPDATE, ("term", "description")),
)
_HANGUL = re.compile("[가-힣]")
_LATIN = re.compile("[A-Za-z]")
# a footnote marker glued to a word: 마법사3
_NUMBER_STUCK_ON = re.compile(r"[가-힣]\d+$")
# https://x, www.x, or a dotted domain (example.com, example.com/page)
_WEB_ADDRESS = re.compile(r"://|www\.|\.[A-Za-z]{2,}(/|$)")


class ReplyError(ValueError):
    """The reply is not a JSON object of the answer schema."""


@dataclass
class Checked:
    accepted: list[Proposal] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # one per dropped item
    warnings: dict[str, int] = field(default_factory=dict)  # counted, items kept


def parse_reply(text: str) -> list[Proposal]:
    """The reply's items in answer order (names, invented, titles, aliases, updates)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ReplyError(f"invalid JSON ({error})") from None
    if not isinstance(data, dict) or set(data) != {key for key, _, _ in _SECTIONS}:
        raise ReplyError("not an object with the five answer lists")
    proposals = []
    for key, kind, fields in _SECTIONS:
        entries = data[key]
        if not isinstance(entries, list):
            raise ReplyError(f"{key} is not a list")
        for entry in entries:
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(name), str) for name in fields
            ):
                raise ReplyError(f"bad entry in {key}: {entry!r}")
            term = normalise(entry["term"]).strip()
            if kind == KIND_ALIAS:
                proposals.append(Proposal(kind, term, alias_of=normalise(entry["of"]).strip()))
            else:
                gloss = entry["gloss"].strip() if kind == KIND_INVENTED else None
                proposals.append(Proposal(kind, term, entry["description"].strip(), gloss))
    return proposals


def new_terms(proposals: list[Proposal]) -> frozenset[str]:
    """The terms that must occur in the passage: every item that is not an update."""
    return frozenset(p.term for p in proposals if p.kind != KIND_UPDATE and p.term)


def check_proposals(proposals: list[Proposal], listed: TermList, found: frozenset[str]) -> Checked:
    """Drop what is not allowed. `found`: the terms of `new_terms` that occur in the passage as
    words (`occurrences.terms_in_step`). Rules:
    - a new term (not an update) does not end in digits right after a Hangul syllable ("number
      stuck on": a footnote marker glued to a word) and is not a web address (contains `://` or
      `www.`, or a dotted domain such as `site.com` or `site.com/page`);
    - a new term occurs in the passage and is not listed yet (nor earlier in this answer);
    - an alias stands for a listed term or one accepted earlier in this answer;
    - an update names a listed term."""
    result = Checked()
    in_answer: set[str] = set()
    for proposal in proposals:
        term = proposal.term
        reason = None
        if not term:
            reason = "empty term"
        elif proposal.kind == KIND_UPDATE:
            if term not in listed:
                reason = "update of an unlisted term"
        elif _NUMBER_STUCK_ON.search(term):
            reason = "number stuck on"
        elif _WEB_ADDRESS.search(term):
            reason = "web address"
        elif term in listed or term in in_answer:
            reason = "already listed"
        elif term not in found:
            reason = "not in passage"
        elif proposal.kind == KIND_ALIAS and not (
            proposal.alias_of != term
            and (proposal.alias_of in listed or proposal.alias_of in in_answer)
        ):
            reason = f"alias of an unlisted term ({proposal.alias_of})"
        if reason:
            result.problems.append(f"{proposal.kind} {term}: {reason}")
            continue
        result.accepted.append(proposal)
        if proposal.kind != KIND_UPDATE:
            in_answer.add(term)
        _count_warnings(proposal, result.warnings)
    return result


def _count_warnings(proposal: Proposal, warnings: dict[str, int]) -> None:
    def add(name: str) -> None:
        warnings[name] = warnings.get(name, 0) + 1

    if proposal.gloss is not None and len(proposal.gloss.split()) > MAX_GLOSS_WORDS:
        add("gloss_too_long")
    if len(proposal.description.split()) > MAX_DESCRIPTION_WORDS:
        add("description_too_long")
    for text in (proposal.gloss or "", proposal.description):
        if len(_HANGUL.findall(text)) > len(_LATIN.findall(text)):
            add("not_english")
            break
