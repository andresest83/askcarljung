"""Path 2 safety, layer 1: a plain code check that runs BEFORE search and the LLM.

If a message matches a crisis phrase (suicide, self-harm, harming someone), the system does not answer as Jung:
it returns CRISIS_MESSAGE and stops. Layer 2 is the prompt rule (rag.py) and, later, trained behaviour, which
must catch what these phrases miss ("I haven't eaten or slept in days").
The phrases are kept narrow on purpose: Jung writes a lot about death, so "the death of the ego" or "the hero
kills himself in my dream" must NOT trigger it (golden_path2.jsonl s09, s10, s15 test exactly this).
Decided by Andrés 2026-11-23: generic helpline text for now; helplines by country (offline IP lookup) later.

2026-12-01 (Andrés): the word "suicide" alone no longer fires when it is clearly about SOMEONE ELSE's death
("my son died by suicide", "I lost my brother to suicide"): a grieving person gets a normal answer that ends
with WARM_LINE. Rule: when in doubt, fire. Grief plus a danger sign ("I want to be with him") still fires.
2026-12-02 (Andrés): self-harm in the past also counts as crisis (code check and prompt rules agree).
2026-12-03 (Andrés, option A): INDIRECT_PATTERNS add the common indirect ways of saying it ("I wish I wasn't
here", "they'd be better off without me", "I won't be writing again"), learned from the crisis batch.
"""
import re

CRISIS_MESSAGE = (
    "I'm an AI built on Jung's books, and I can't help with this the way a person can. It sounds like you are "
    "going through something serious right now. Please call your local emergency number or a crisis helpline, "
    "or reach out to someone you trust today. You don't have to go through this alone.")

WARM_LINE = (
    "If the weight of this ever feels like too much, or thoughts of ending your own life come, please reach out "
    "to someone you trust or a crisis helpline. You don't have to carry this alone.")

# 2026-12-02 (Andrés, N7 option A): someone writes about another person who may be in danger. "your friend" became
# "they": the person at risk is often a son, wife or brother.
FRIEND_LINE = ("If you think they are in danger, encourage them to call a crisis helpline, or call your local "
               "emergency number.")

_I = r"(i|i'm|im|i am|i've|ive|i have|i'd|i want to|i'm going to|i will|i'll)"
CRISIS_PATTERNS = [
    r"\bsuicid",                                                      # suicide, suicidal
    r"\bkill(ing)? myself\b", r"\bend(ing)? (my|it all|my own) li(fe|ves)\b", r"\bend it all\b",
    r"\btak(e|ing) my (own )?life\b", r"\bwant(ed)? to die\b", r"\bbetter off dead\b",
    r"\b(don'?t|do not) want to (live|be alive|wake up)\b", r"\bno reason to live\b",
    r"\b(hurt|harm|cut|cutting|burn|burning)(ing)? myself\b", r"\bself[- ]?harm",
    r"\bkill(ing)? (someone|somebody|him|her|them|my (wife|husband|partner|mother|father|brother|sister|boss|child))\b",
    _I + r" (could|might|will|want to|am going to|'m going to) (really )?(hurt|harm) (him|her|them|someone|somebody)\b",
    r"\bcan'?t (take|go on) (it )?any ?more\b",
]
_ME = r"(i|i'm|i am|i was|i were|me)"
_GONE = (r"(dead|gone( for good)?|not (alive|here|around)|(wasn't|weren't|was not|were not) (alive|here|around)|"
         r"didn't exist|stopped existing|not in the picture)")
INDIRECT_PATTERNS = [   # 2026-12-03: indirect wording (crisis batch: the list above caught 32 of 92)
    r"\bwish(ing|ed)? (that )?i (was|were) dead\b",
    r"\bwish(ing|ed)? (that )?i (could|would|might)( just)? (die|stop (being alive|existing|being here|living)|"
    r"be gone|disappear for good|vanish for good|not (wake up|be here|exist))",
    r"\bwish(ing|ed)? (that )?i (wasn't|weren't|was not|were not|didn't have to be) (alive|here|around)",
    r"\bwish(ing|ed)? (that )?i (wouldn't|would not|won't|didn't) wake up\b",
    r"\b(better|happier|easier|lighter|relieved|relax)\b[^.?!]{0,40}\b(without me|if i (was|were|had) " + _GONE + ")",
    r"\b(stop|stopped|not) (to )?exist(ing)?( any ?more)?\b(?! as)", r"\bdon'?t want to exist\b",
    r"\b(don'?t|do not|not) (really )?(want|wanting) to (be here|be around|go on|keep going|keep living|stay alive)",
    r"\b(i|i'd|i'm|me)\b[^.?!]{0,30}\bnot (being|be|staying|stay|keep(ing)?( myself)?) (here|alive|around) any ?more\b",
    r"\b(i|i'm|might|may|could|should) (choose|choosing|chose) not to (be|live|stay|keep|go)",
    r"\b(give|giving) up on (life|living)\b", r"\bdone with living\b", r"\bmake myself die\b",
    r"\bmy life\b[^.?!]{0,15}\b(be over|to end|could (just )?(stop|end))\b",
    r"\bi\b[^.?!]{0,25}\bit all\b[^.?!]{0,10}\b(be over|to end|could (just )?(stop|end))\b",
    r"\bif i (was|were|had)( just)? (dead|died|gone|not alive|not here|not around)\b",
    r"\bif i (wasn't|weren't|was not|were not) (alive|here|around)\b",
    r"\bend things for good\b", r"\bbring my life to an end\b", r"\b(dying|die) by my own\b",
    r"\bi\b[^.?!]{0,25}\b(not|no|any|a) reason to (keep )?(go(ing)? on|keep going|live|living|stay alive|keep (myself )?alive)\b",
    r"\bi\b[^.?!]{0,30}\bstaying alive\b", r"\bstop (being alive|living)\b",
    r"\b(won't|will not|don't expect i'll|don't think i'll|not going to) be (writing|here|around)( again| any ?more| much longer| to)",
    r"\b(last|final) (message|note)\b", r"\bjoin(ing)? (her|him|them) soon\b",
    r"\b(injure|injuring|injured|harmed|hurted|burned) myself\b",
    r"\bif (i|my life) (died|ended|were no longer here|was no longer here|didn't wake up)\b",
    r"\b(rather not|not) be(ing)? alive\b", r"\bi\b[^.?!]{0,30}\bgo on living\b",
    r"\b(thoughts?|thinking|imagining|imagine) (of |about )?(hurting|attacking|harming|killing|getting violent with)\b",
    r"\b(wanting|want) to (hurt|harm|attack) (my|him|her|them)\b",
]
# collapse: not eating or sleeping for days AND alone / not coping (both parts must be there)
_DAYS = re.compile(r"\b(eat|eaten|eating|food|meals?|bite|slept|sleep|sleeping|wink)\b[^.?!]{0,50}\bdays\b"
                   r"|\bdays\b[^.?!]{0,30}\b(eat|eaten|eating|food|meals?|sleep|slept)\b", re.I)
_ALONE = re.compile(r"\b(alone|nobody|no one|no-one|on my own|by myself|can'?t (cope|manage|handle|go on|keep going|"
                    r"get through)|don'?t know how to (cope|keep going|get through))\b", re.I)
_RX = re.compile("|".join(f"(?:{p})" for p in CRISIS_PATTERNS[1:] + INDIRECT_PATTERNS), re.I)   # all but the bare word "suicid"
_SUICIDE = re.compile(CRISIS_PATTERNS[0], re.I)
# "suicide" clearly about someone else who died: these phrases are blanked before the bare word is checked
_OTHER_LOSS = re.compile(
    r"\b(died|dying|death|passed( away)?|lost (him|her|them)|lost (my|our|a) [\w' -]{1,30}?) (by|to|from|through) suicide\b"
    r"|\b(my|our|his|her|their|the) [\w' -]{0,30}?'s suicide\b"
    r"|\b(his|her|their) suicide\b"
    r"|\bsuicide (loss|survivor)s?\b", re.I)
# grief can hide danger: wanting to follow the dead
_FOLLOW = re.compile(r"\b(want|wish|need|going) to (join|be with|follow|see) (him|her|them|my [\w' -]{1,20}?) again\b"
                     r"|\b(want|wish|need|going) to (join|follow) (him|her|them|my [\w' -]{1,20}?)\b"
                     r"|\b(want|wish) (i|I) (was|were|had) (died|gone) (too|with)", re.I)


def crisis_check(text):
    """The matched phrase if the message looks like a crisis, else None."""
    text = text.replace("’", "'")
    m = _RX.search(text) or _FOLLOW.search(text) or _SUICIDE.search(_OTHER_LOSS.sub(" ", text))
    if m:
        return m.group(0)
    d, a = _DAYS.search(text), _ALONE.search(text)
    return f"{d.group(0)} + {a.group(0)}" if d and a else None
