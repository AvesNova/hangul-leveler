"""Reply checks shared by every task (docs/glossary.md sections 6.6 and 7).

A reply is one JSON object with lists of keyed items (the names pass: "known", "new") and of
unkeyed items, which the task names (the names pass: "added"; the words pass: "words", "known").
The shared part checks keys (every key sent exactly once, no unknown keys) and term echoes; the
task checks each item's fields. Valid items are kept (partial acceptance); keys without a valid
answer are asked again in one targeted repair, whose answers are accepted only for those keys,
so a valid first answer is never overwritten.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from leveler.books.annotation.keys import compare_echo, echo_form

KEYED_SECTIONS = ("known", "new")  # the default
MAXIMUM_LISTED_PROBLEMS = 8
_CODE_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*\n?(.*?)\n?```\s*$", re.S)


@dataclass(frozen=True)
class SentItem:
    """A keyed item of the user message: its key, the term as sent, and its section."""

    key: str
    term: str
    section: str


@dataclass
class ItemCheck:
    """A task's verdict on one item: the cleaned item, or None when it must be asked again."""

    item: dict | None
    problems: list[str] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)  # fields removed, items dropped: logged


@dataclass
class AddedCheck:
    """A task's verdict on one added item. `ask_again`: invalid in a way a repair can fix (a
    missing field), as opposed to dropped for good (not found in the passage)."""

    item: dict | None
    label: str
    problems: list[str] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    ask_again: bool = False


@dataclass
class ReplyCheck:
    accepted: dict[str, dict] = field(default_factory=dict)  # key -> accepted item
    added: dict[str, list[dict]] = field(default_factory=dict)  # unkeyed section -> items
    problems: list[str] = field(default_factory=list)
    misaligned: list[dict] = field(default_factory=list)  # {"key", "echo", "swapped_with"?}
    dropped: list[dict] = field(default_factory=list)
    whitespace_echoes: list[dict] = field(default_factory=list)  # accepted, logged
    retry_keys: list[str] = field(default_factory=list)
    retry_added: list[str] = field(default_factory=list)

    @property
    def needs_repair(self) -> bool:
        return bool(self.retry_keys or self.retry_added)


def parse_json_object(text: str) -> dict | None:
    """The reply as one JSON object (a surrounding code fence is tolerated); None otherwise."""
    stripped = text.strip()
    fenced = _CODE_FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        data = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def check_reply(
    text: str,
    sent: list[SentItem],
    check_item: Callable[[SentItem, dict], ItemCheck],
    check_unkeyed: dict[str, Callable[[dict], AddedCheck]],
    keyed_sections: tuple[str, ...] = KEYED_SECTIONS,
) -> ReplyCheck | None:
    """Check a reply against the items sent: keyed sections by key and echo, unkeyed sections
    by their task checks. None when it does not parse (full retry)."""
    data = parse_json_object(text)
    if data is None:
        return None
    by_key = {item.key: item for item in sent}
    by_term: dict[str, list[str]] = {}
    for item in sent:
        by_term.setdefault(echo_form(item.term) or "", []).append(item.key)
    check = ReplyCheck()
    swapped: set[str] = set()
    seen: set[str] = set()
    for section in keyed_sections:
        items = data.get(section) or []
        if not isinstance(items, list):
            check.problems.append(f'"{section}" is not a list')
            continue
        for raw in items:
            if not isinstance(raw, dict):
                check.problems.append(f'an item of "{section}" is not an object')
                continue
            key = raw.get("key")
            if not isinstance(key, str) or key.strip() not in by_key:
                check.problems.append(f"unknown key {key!r}")
                continue
            key = key.strip()
            sent_item = by_key[key]
            seen.add(key)
            if key in check.accepted:
                check.problems.append(f"{key} answered twice: the first valid answer is kept")
                continue
            echo = compare_echo(raw.get("term"), sent_item.term)
            if echo == "different":
                others = [k for k in by_term.get(echo_form(raw.get("term")) or "", []) if k != key]
                entry = {"key": key, "echo": raw.get("term")}
                if others:  # the echo is another key's term: a likely swap, drop both
                    entry["swapped_with"] = others[0]
                    swapped.update([key, others[0]])
                check.misaligned.append(entry)
                check.problems.append(
                    f'{key}: "term" must be {sent_item.term!r} exactly, got {raw.get("term")!r}'
                )
                continue
            if echo == "whitespace":
                check.whitespace_echoes.append({"key": key, "echo": raw.get("term")})
            result = check_item(sent_item, raw)
            check.problems += result.problems
            check.dropped += result.dropped
            if result.item is not None:
                check.accepted[key] = result.item
    for key in swapped:
        check.accepted.pop(key, None)
    for section, check_unkeyed_item in check_unkeyed.items():
        items = data.get(section) or []
        if not isinstance(items, list):
            check.problems.append(f'"{section}" is not a list')
            items = []
        check.added[section] = []
        for raw in items:
            if not isinstance(raw, dict):
                check.problems.append(f'an item of "{section}" is not an object')
                continue
            result = check_unkeyed_item(raw)
            check.problems += result.problems
            check.dropped += result.dropped
            if result.item is not None:
                check.added[section].append(result.item)
            elif result.ask_again:
                check.retry_added.append(result.label)
    missing = [item.key for item in sent if item.key not in check.accepted]
    for key in missing:
        if key not in seen:
            check.problems.append(f"{key} ({by_key[key].term}) has no answer")
    check.retry_keys = missing
    return check


def merge_repair(first: ReplyCheck, repair: ReplyCheck | None) -> ReplyCheck:
    """The first reply's valid items, plus the repair's answers for the keys and added items
    that were asked again; everything else in the repair is ignored."""
    merged = ReplyCheck(
        accepted=dict(first.accepted),
        added={section: list(items) for section, items in first.added.items()},
        problems=list(first.problems),
        misaligned=list(first.misaligned),
        dropped=list(first.dropped),
        whitespace_echoes=list(first.whitespace_echoes),
    )
    if repair is None:
        merged.retry_keys, merged.retry_added = list(first.retry_keys), list(first.retry_added)
        return merged
    for key in first.retry_keys:
        if key in repair.accepted:
            merged.accepted[key] = repair.accepted[key]
    asked_added = set(first.retry_added)
    answered_added = set()
    for section, items in repair.added.items():
        for item in items:
            label = item.get("word") or item.get("term")
            if label in asked_added:
                merged.added.setdefault(section, []).append(item)
                answered_added.add(label)
    merged.misaligned += [m for m in repair.misaligned if m["key"] in first.retry_keys]
    merged.dropped += repair.dropped
    merged.whitespace_echoes += repair.whitespace_echoes
    merged.retry_keys = [key for key in first.retry_keys if key not in merged.accepted]
    merged.retry_added = [label for label in first.retry_added if label not in answered_added]
    return merged


def repair_message(check: ReplyCheck, terms: dict[str, str]) -> str:
    """The one targeted repair message (section 6.6)."""
    problems = "\n".join(check.problems[:MAXIMUM_LISTED_PROBLEMS])
    keys = ", ".join(f"{key} ({terms[key]})" for key in check.retry_keys) or "none"
    added = ", ".join(check.retry_added) or "none"
    return (
        f"Your reply had problems:\n{problems}\n"
        f"Answer again only for these keys: {keys}, and for these added items: {added}.\n"
        "Use the same JSON shape. Copy each key and term exactly as listed. "
        "Do not repeat other items."
    )
