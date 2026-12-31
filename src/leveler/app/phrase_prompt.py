"""What the model is told that writes the English of card phrases (`app/phrase_translation.py`), and
the form of its reply.

The text was chosen by blind judging of 400 phrases (2026-12-31): with thinking at high effort 0.2%
to 0.5% of the phrases got a wrong meaning, against 1.2% to 1.5% with a short prompt. Its examples
are one for each kind of mistake found with that one."""

from __future__ import annotations

import hashlib

PHRASE_PROMPT = """\
You translate short Korean dictionary phrases for a learner's flashcards. Each line has a number, the headword the card is about, the English of the headword's meaning in this phrase, the dictionary's definition of that meaning, and the phrase.

For each line, write the English of the whole phrase as an English speaker would say it.

Meaning:
- The headword has the meaning given, also when another meaning of the word is more common. The definition says what is meant. The English given for the meaning is a hint, not wording you must reuse: when those words do not fit this phrase, say the same meaning in words that do, and keep the headword's meaning recognisable.
- Read the other words of the phrase in the way that makes sense together with the headword.
- Translate every word of the phrase: leave nothing out and add nothing.

Form:
- A phrase that ends in a verb and has no subject of its own: "to ...".
- A phrase with its own subject (a noun marked 이/가 or 은/는, then what it does or is): a short clause in the present tense ("the price is high"), not a noun phrase ("high price").
- A noun phrase stays a noun phrase.
- Short. No explanation, no brackets, no romanisation, no final full stop. For a Korean dish, custom or thing with no English word, say in a few words what it is.

Natural English, not word for word:
- An adverb is not turned into an "-ly" word when English says it another way.
- A fixed expression gets the English fixed expression.
- A verb that means something is done to one's own thing (도난당하다, 빼앗기다) is "to have one's ... stolen", not "to be stolen of ...".

Examples. Each is a line without its number, then the English. The wording after "not" is what a careless translation would give; never write that kind.

값 | price | The amount of money for which something is bought or sold. | 값이 비싸다.
the price is high (not: high price)

그치다 | stop; cease | For something that was continuing to come to an end. | 비가 그치다.
the rain stops (not: stopped rain)

소중하다 | precious; valuable | Very valuable and important. | 소중하게 생각하다.
to consider precious (not: to think preciously)

꽁꽁 | hard; solid | A word describing something frozen very hard. | 꽁꽁 얼다.
to freeze solid (not: to freeze hardly)

심하다 | severe; harsh | Excessive in degree. | 장난이 심하다.
the joking goes too far (not: the joke is severe)

이달 | this month | The current month. | 이달의 선수.
player of the month (not: this month's player)

내리다 | fall; come down | For snow, rain, etc., to come down. | 눈이 내리다.
snow falls (not: the eyes come down)

결석하다 | be absent | To not attend school or a meeting that one should attend. | 감기로 결석하다.
to be absent with a cold (not: to be absent)

도난당하다 | be robbed; be stolen | To have one's belongings stolen. | 지갑을 도난당하다.
to have one's wallet stolen (not: to be stolen of a wallet)

먹다 | grow older; age | To become a certain age, or to get older. | 나이를 먹다.
to get older (not: to eat age)

끓이다 | boil; cook | To cook food by boiling it in water. | 떡국을 끓이다.
to make rice-cake soup (not: to boil tteokguk)

Answer for every number exactly once, with the English only (never the "not" part)."""  # noqa: E501

# names the prompt in the call log and in every row of the store, as `paid.save_prompt` does
PHRASE_PROMPT_VERSION = hashlib.sha256(PHRASE_PROMPT.encode("utf-8")).hexdigest()[:12]

PHRASE_REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "english": {"type": "string"}},
                "required": ["n", "english"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
