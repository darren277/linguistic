"""Read ruled-out and confirmed causes from a bounded English grammar."""
import re

NEGATED = (
    r"(?:(?:there (?:was|is|were|are|has been|have been)|we(?: have|'ve)? (?:had|found|see|saw)|we have) )?"
    r"no {t}(?: (?:today|recently|this week|at all))?",
    r"there (?:wasn't|isn't|weren't|aren't|hasn't been|haven't been) {d}{t}",
)
RULED_OUT = (
    r"(?:it(?:'s| is| was) )?not {d}{t}",
    r"it (?:isn't|wasn't) {d}{t}",
    r"{d}{t} (?:is|was|has been) ruled out",
    r"(?:(?:we|i)(?: have|'ve)? )?ruled? out {d}{t}",
    r"{d}{t} (?:isn't|is not|wasn't|was not) the (?:cause|problem)",
)
CONFIRMED = (
    r"(?:(?:we|i)(?: have|'ve)? )?(?:confirmed|found) {d}{t}",
    r"{d}{t} (?:is |was |has been )?confirmed",
    r"it(?:'s| is| was) {d}{t}",
    r"{d}{t} (?:is|was) the (?:cause|problem)",
)
LEAD = re.compile(r"^(?:(?:also|ok(?:ay)?|so|but|and|(?:it )?turns out|we know)(?: that)?,?\s+)+", re.I)
ASK = re.compile(r"(?:(?:so|now|and),? )?what (?:should|do|can) we (?:check|do|investigate|try|look at)"
                 r"(?: (?:first|next|now|instead|then))*", re.I)
RETRACT = re.compile(r"(?:please )?(?:forget|clear|undo|remove) (?:that|the|those|all|all the)? ?findings?", re.I)
# Reads like a finding, so an unknown cause should not discard the conversation.
RESEMBLES = re.compile(r"(?:there (?:was|is|were|are|has|have|wasn't|isn't|weren't|aren't)\b.*|no \w.*|(?:it|we|i)\b.*"
                       r"\b(?:not|isn't|wasn't|ruled? out|confirmed|found)\b.*|.*\b(?:ruled out|confirmed))", re.I)


def term_pattern(term):
    pattern = r"[\s_-]+".join(re.escape(word) for word in re.split(r"[\s_-]+", term.strip()))
    return re.compile(r"(?<!\w)" + pattern + r"(?!\w)", re.I)


def mentions(text, term):
    return term_pattern(term).search(text) is not None


def causes(profile):
    return list(dict.fromkeys([a["cause"] for a in profile["actions"]]
                              + [t["cause"] for t in profile.get("cause_terms") or []]))


def tidy(text):
    return " ".join(text.replace("’", "'").split()).strip(" .!?,;")


def clause(text, profile):
    """Return one {cause: present} pair, or None unless exactly one reading fits."""
    text = LEAD.sub("", tidy(text))
    extra = {t["cause"]: t for t in profile.get("cause_terms") or []}
    readings = set()
    for cause in causes(profile):
        more = extra.get(cause, {})
        # Lacking a precondition rules a cause out. Having it confirms nothing.
        groups = [([cause, *more.get("aliases", [])], ((NEGATED + RULED_OUT, False), (CONFIRMED, True))),
                  (more.get("requires", []), ((NEGATED, False),))]
        for labels, rules in groups:
            for label in labels:
                parts = dict(d="(?:a |an |the |any )?", t=term_pattern(label).pattern)
                readings.update((cause, present) for templates, present in rules for t in templates
                                if re.fullmatch(t.format(**parts), text, re.I))
    return dict(readings) if len(readings) == 1 else None


def sentence(text, profile):
    whole = clause(text, profile)
    if whole:
        return whole
    found = {}
    for part in re.split(r"\s*(?:,\s*and\b|[,;]|\band\b)\s*", tidy(text)):
        one = clause(part, profile)
        if not one or any(found.get(k, v) != v for k, v in one.items()):
            return None
        found.update(one)
    return found


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if tidy(s)]


def follow_up(text, profile):
    """Every sentence must be a finding, apart from a closing question."""
    found = {}
    for part in sentences(text):
        if ASK.fullmatch(tidy(part)):
            continue
        one = sentence(part, profile)
        if not one or any(found.get(k, v) != v for k, v in one.items()):
            return None
        found.update(one)
    return found or None


def extract(text, profiles):
    """Split a full request into its remaining text and the findings under each profile."""
    rows = [r for r in profiles if any(mentions(text, name) for name in
                                       [r["profile"]["entity"], *r["profile"].get("entity_aliases", [])])]
    rest, found = [], {r["id"]: {} for r in rows}
    for part in sentences(text):
        read = {r["id"]: sentence(part, r["profile"]) for r in rows}
        if not any(read.values()):
            rest.append(part)
            continue
        for key, one in read.items():
            known = found[key]
            if known is None or not one or any(known.get(k, v) != v for k, v in one.items()):
                found[key] = None
            else:
                known.update(one)
    if not any(v is None or v for v in found.values()):
        return text, {}
    return " ".join(rest), found
