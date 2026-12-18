"""Check the reader in an emulated phone browser (Playwright, Chromium, Pixel 7 profile).

Drives the dev view (/dev/reader), so nothing reaches the reading log: opens a chapter, taps a
grammar point, taps elsewhere with the bubble open, marks the point "just checking", undoes it,
switches fonts, and checks on the next page that time with the menu open is not logged as
reading time. Prints each check and saves a screenshot per step. Screenshots show book text:
keep them out of the repository (the default folder is outside it).

    uv run --with playwright python tools/reader_check.py BOOK CHAPTER [--out DIR] [--url URL]

Needs the app running and Chromium installed once:
    uv run --with playwright python -m playwright install chromium
"""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright


def chapter_data(url: str, book: str, chapter: int) -> dict:
    with urllib.request.urlopen(f"{url}/dev/reader/books/{book}/chapters/{chapter}") as response:
        return json.load(response)


def visible(page: Page, word: str) -> bool:
    """Whether the unit's button is on the current page (inside the viewport)."""
    return page.evaluate(
        """(word) => {
          const button = document.querySelector(`[data-lookup="${word}"]`);
          if (!button) return false;
          const box = button.getBoundingClientRect();
          return box.width > 0 && box.left >= 0 && box.right <= window.innerWidth;
        }""",
        word,
    )


def classes(page: Page, word: str) -> set[str]:
    return set(page.evaluate(f'document.querySelector(`[data-lookup="{word}"]`).className').split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("book")
    parser.add_argument("chapter", type=int)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "reader-check")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = chapter_data(args.url, args.book, args.chapter)
    failures = 0

    def check(name: str, ok: bool) -> None:
        nonlocal failures
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(**playwright.devices["Pixel 7"])
        # Open the book at the chapter, as if the dev view had been left there.
        context.add_init_script(
            f"""localStorage.setItem("dev:reader:book", {json.dumps(json.dumps(args.book))});
            localStorage.setItem("dev:reader:{args.book}:resume", "{args.chapter}");"""
        )
        page = context.new_page()
        posted: list[dict] = []  # the reading events the page sends

        def take_events(request) -> None:
            if request.method == "POST" and request.url.endswith("/dev/reader/events"):
                posted.extend(json.loads(request.post_data)["events"])

        page.on("request", take_events)
        page.goto(f"{args.url}/dev/reader")
        page.wait_for_selector(".reading-word")
        page.evaluate("document.fonts.ready")
        shot = 0

        def screenshot(name: str) -> None:
            nonlocal shot
            shot += 1
            path = args.out / f"{shot:02d}-{name}.png"
            page.screenshot(path=path)
            print(f"     screenshot {path}")

        screenshot("page")
        groups = {
            tuple(entry["group"])
            for entry in data.get("constructions", {}).values()
            if len(entry["group"]) > 1
        }
        grammar = {key for key, word in data["words"].items() if word["kind"] == "grammar"}
        group = next((g for g in sorted(groups) if all(visible(page, unit) for unit in g)), None)
        check("a grammar point of several units is on the first page", group is not None)
        if group is None:
            browser.close()
            raise SystemExit(1)
        piece = next(unit for unit in group if unit in grammar)

        page.tap(f'[data-lookup="{piece}"]')
        screenshot("grammar-point")
        check("the bubble opens", page.is_visible("#reading-gloss"))
        check(
            "every unit of the grammar point is marked as one run",
            all({"marked", "run"} <= classes(page, unit) for unit in group),
        )
        check(
            "the bubble is headed by the construction's form",
            page.inner_text("#reading-lemma") == data["constructions"][piece]["form"],
        )
        order = page.eval_on_selector_all(
            ".reading-gloss-actions button", "bs => bs.map(b => b.id)"
        )
        check(
            "buttons read back | check | close",
            order == ["undo-lookup", "check-lookup", "close-gloss"],
        )

        other = next(w for w in data["words"] if w not in group and visible(page, w))
        page.tap(f'[data-lookup="{other}"]')
        screenshot("tap-elsewhere")
        check("a tap elsewhere closes the bubble", not page.is_visible("#reading-gloss"))
        check("and does not look the tapped word up", "marked" not in classes(page, other))

        page.tap(f'[data-lookup="{piece}"]')
        if page.is_visible("#reading-more"):
            page.tap("#reading-context")
            check(
                "tapping the bubble opens the dictionary list", page.is_visible("#reading-meanings")
            )
            check("the arrow points up", page.inner_text("#reading-more") == "▴")
            page.tap("#reading-context")
            check("tapping again folds it", not page.is_visible("#reading-meanings"))
        page.tap("#check-lookup")
        screenshot("checked")
        check("the check closes the bubble", not page.is_visible("#reading-gloss"))
        check(
            "the grammar point is outlined as one run",
            all({"checked", "run"} <= classes(page, unit) for unit in group),
        )
        page.tap(f'[data-lookup="{piece}"]')
        check(
            "reopened, the check shows pressed",
            page.get_attribute("#check-lookup", "aria-pressed") == "true",
        )
        page.tap("#undo-lookup")
        check(
            "undo clears the whole grammar point",
            not any({"marked", "checked"} & classes(page, unit) for unit in group),
        )

        families = {}
        for font in ("serif", "sans", "system"):
            page.evaluate(
                """(font) => {
                  const select = document.getElementById("reader-font");
                  select.value = font;
                  select.dispatchEvent(new Event("change"));
                }""",
                font,
            )
            page.evaluate("document.fonts.ready")
            families[font] = page.evaluate(
                "getComputedStyle(document.getElementById('reading-text')).fontFamily"
            )
            screenshot(f"font-{font}")
        loaded = page.evaluate(
            """[document.fonts.check('16px "Noto Serif KR"', '가'),
                document.fonts.check('16px "Noto Sans KR"', '가')]"""
        )
        check("the Korean web fonts loaded", all(loaded))
        check("the three font settings differ", len(set(families.values())) == 3)

        # On the next page, about two seconds of reading around three seconds with the menu
        # open, then a turn.
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(1000)
        page.tap("#open-reader-menu")
        page.wait_for_timeout(3000)
        page.keyboard.press("Escape")
        page.wait_for_timeout(1000)
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(1500)
        advance = next(event for event in reversed(posted) if event["kind"] == "advance")
        shown = next(
            event
            for event in posted
            if event["kind"] == "shown" and event["page_view"] == advance["page_view"]
        )
        seconds = (advance["elapsed_ms"] - shown["elapsed_ms"]) / 1000
        print(f"     page time logged: {seconds:.2f} s")
        check("time with the menu open is not reading time", 1.5 < seconds < 3.5)
        browser.close()
    print(f"{failures} failed" if failures else "all checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
