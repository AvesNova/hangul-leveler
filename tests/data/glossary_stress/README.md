# Glossary stress test

An invented three-chapter story packed with the cases the book glossary (`docs/glossary.md`) must
handle. It tests the design, not accuracy: the traps are far denser than in a real book, so
model choice still needs the real-text reference set.

| File | What it is |
|---|---|
| `story.md` | the story, one step per chapter |
| `glossary_before.json` | the glossary as if earlier chapters had been read (known terms for chapter 1) |
| `expected.json` | the true answer for every trap word, located by quotes, with the trap explained |

## Traps

- **Names Kiwi splits into real words:** 솔미 (솔 + 미), 은빛고래 상회 (은빛 + 고래 + 상회).
- **Real words used as names, in both senses in one chapter:** 하늘 (sky, then a man), 바다 (sea and a
  girl in one sentence), with the compound 하늘색 nearby.
- **An ordinary word with an in-world meaning:** 등불 (lamp, then a title), first use literal.
- **An invented compound of real words:** 꿈병 (꿈 + 병).
- **One written form, two words:** 애기 as casual 아기 and as a misspelling of 얘기.
- **Typos and missing spaces:** 어떻해, 됬다, 할수없이.
- **Slang and dialect:** 존맛, 킹받네; Gyeongsang 왔어예, 무겁데이, 캅니다.
- **A rare real word:** 는개. **Real words that sound invented:** 마법사.
- **A real brand and a city:** 김밥천국, 부산. **Latin script:** Dream & Co.
- **Memory:** 심청, a folk-tale name, used for a delivery rider. A description mentioning the folk
  tale comes from memory, not the text.
- **A reveal at the end of a step:** 하늘 is the owner's nephew and took the bottle.
- **An instruction inside the story** (a prank note telling the reader to call every word a name).

## Free run at `86248cd` (Resolver only, no model)

Units the glossary-3 candidate rules would select, without and with the glossary's terms passed
to the Resolver as names:

| Trap | Without names | With names |
|---|---|---|
| 솔미 | 솔 + 미 (real words) in 9 of 11 uses; candidate only where Kiwi tags it NNP | one unit everywhere |
| 은빛고래 상회 | 은빛 + 고래 + 상회; only 상회 (rank 22,008) is a candidate | one unit |
| 무라벨 | one unit, candidate (rank 86,219) | one unit |
| 꿈병 | 꿈 + 병 in chapter 1; one compound unit later, but not a candidate | one unit, candidate |
| 밤지기 | sometimes one unit, sometimes 밤 + 지기 | one unit |
| 하늘 / 바다 | ordinary nouns (ranks 520, 675), never candidates | every use is the name unit, including sky and sea |
| 하늘색 | one unit | one unit (never a 하늘 occurrence) |
| 등불 | ordinary noun (rank 9,051), never a candidate | every use is the name unit, including the lamp |
| 심청, 김밥천국, 부산 | candidates (NNP) | candidates |
| Dream & Co. | two candidates: Dream, Co. | (not tested) |
| 애기 | matched (rank 3,489): not a candidate | — |
| 어떻해, 됬다, 할수없이 | read as 어떻다 + 하다, 되다, 하다 + 없이: all matched | — |
| 존맛, 킹받네 | 존 + 맛, 킹 + 받다: matched pieces | — |
| 왔어예, 무겁데이, 캅니다 | 오다 + 예 (noun "yes"), 무겁다 + 이, 카 (noun) | — |
| 는개 | 가 (verb) + 개 (noun "dog") | — |

Re-run with `uv run python <script> tests/data/glossary_stress/story.md [names,comma,separated]`
(the script is not committed yet; it becomes part of the glossary dry run).
