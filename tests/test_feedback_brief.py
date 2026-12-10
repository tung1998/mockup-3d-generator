"""The agents' agent_feedback listing: the open list ran to 1.6k lines and agents stopped reading it (round 30), so
their listing is the most voted rows, each cut short."""
from fullprint import feedback


def test_brief_listing_is_short(tmp_path):
    import random
    rnd = random.Random(1)
    for i in range(60):
        words = " ".join("".join(rnd.choice("abcdefghijklmnop") for _ in range(7)) for _ in range(40))
        feedback.add(tmp_path, "tool", words)
    out = feedback.listing(tmp_path, "open", brief=True)
    assert out["total"] == 60 and len(out["rows"]) == feedback.BRIEF_ROWS
    assert all(len(r["text"]) <= feedback.BRIEF_TEXT for r in out["rows"])
    assert len(feedback.listing(tmp_path, "open")["rows"]) == 60
