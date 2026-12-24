"""Offline checks of the findings grammar. Run python test_findings.py."""
from findings import RETRACT, extract, follow_up

DEPLOY, CACHE, PAY = "bad deploy", "cache failure", "payment provider slowdown"
profile = dict(entity="Checkout", actions=[dict(cause=c) for c in (DEPLOY, CACHE, PAY)],
               cause_terms=[dict(cause=DEPLOY, aliases=["faulty release"], requires=["recent deploy"])])
rows = [dict(id="p", profile=profile)]

for text, expected in {
    "There was no recent deploy": {DEPLOY: False},
    "there wasn’t a recent deploy": {DEPLOY: False},
    "No recent deploy. What should we check next?": {DEPLOY: False},
    "It's not the cache failure": {CACHE: False},
    "We ruled out the payment provider slowdown": {PAY: False},
    "Cache failure is ruled out and there was no recent deploy": {CACHE: False, DEPLOY: False},
    "We confirmed a faulty release": {DEPLOY: True},
    "It turns out it was the cache failure": {CACHE: True},
    # Not findings, unknown causes, or claims that say less than they seem to.
    "There was a recent deploy": None,
    "We confirmed a recent deploy": None,
    "There was no network change": None,
    "There was no recent deploy or cache failure": None,
    "There was no recent deploy and the moon is full": None,
    "Maybe it's the cache failure": None,
    "It might not be the cache failure": None,
    "We have not ruled out the cache failure": None,
    "Is it the cache failure or not": None,
    "It's the cache failure. It's not the cache failure.": None,
    "What should we check next?": None,
}.items():
    assert follow_up(text, profile) == expected, (text, follow_up(text, profile))

full = "Checkout is slow. There was no recent deploy. We have $150. What should we check first?"
assert extract(full, rows) == ("Checkout is slow. We have $150. What should we check first?", {"p": {DEPLOY: False}})
plain = "Checkout is slow.  We have $150. What should we check first?"
assert extract(plain, rows) == (plain, {})
for text in ("forget the findings", "Clear that finding", "undo findings"):
    assert RETRACT.fullmatch(text), text
print("Findings grammar passed")
