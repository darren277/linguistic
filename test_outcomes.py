"""Checks of the outcome grammar. Run python test_outcomes.py inside the linguistic service."""
from outcomes import answer, read

ROLL, POOL, CACHE = "Roll back the deploy", "Restart the connection pool", "Replace the cache"
profile = dict(actions=[dict(name=n) for n in (ROLL, POOL, CACHE)],
               action_terms=[dict(action=ROLL, aliases=["rollback", "rolled back the deploy"])])
for text, expected in {
    "The rollback didn't work": (ROLL, False),
    "The rollback didn’t work. What should we try next?": (ROLL, False),
    "We tried the rollback but it failed": (ROLL, False),
    "We rolled back the deploy and that fixed the problem": (ROLL, True),
    "Restarting the connection pool worked!": (POOL, True),
    "We tried to restart the connection pool, but it made no difference": (POOL, False),
    "Replacing the cache fixed it": (CACHE, True),
    "It worked": (None, True),
    "That did not help": (None, False),
    # Hedged, mixed, unknown or untested actions are never recorded.
    "The rollback might have worked": None,
    "The rollback partly worked": None,
    "Did the rollback work?": None,
    "The rollback worked. It didn't work.": None,
    "Rebooting the router worked": None,
    "If the rollback failed": None,
    "The rollback will not work": None,
    "We tried the rollback": None,
}.items():
    assert read(text, profile) == expected, (text, read(text, profile))
assert answer("Yes, it was") == (True,) and answer("no.") == (False,) and answer("Not sure") == (None,)
assert answer("We're not sure") == (None,) and answer("yes but maybe not") is None and answer("rollback") is None
print("Outcome grammar passed")
