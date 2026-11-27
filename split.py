import re

# Words ending in a dot that do NOT end a sentence.
ABBR = [
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "Jr.", "Sr.", "Mt.", "No.",
    "vs.", "etc.", "e.g.", "i.e.", "Inc.", "Ltd.", "Co.", "Corp.", "et al.",
    "U.S.", "U.K.", "U.N.", "a.m.", "p.m.", "approx.", "Fig.", "Jan.", "Feb.",
    "Aug.", "Sept.", "Oct.", "Nov.", "Dec.",
]
DOT = "<DOT>"
# A sentence shorter than this is merged into its neighbour instead of being
# scored on its own ("Yes.", "No.", "Paris."), so no text is ever dropped.
MIN_CLAIM_CHARS = 15


def split_claims(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    for a in ABBR:
        text = text.replace(a, a.replace(".", DOT))
    # Single-letter initials such as "A. Vaswani" or "J. R. R. Tolkien".
    text = re.sub(r"(?<![.\w])([A-Z])\.(?=\s+[A-Z])", r"\1" + DOT, text)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text) if p.strip()]

    claims = []
    for p in parts:
        if claims and len(p) < MIN_CLAIM_CHARS:
            claims[-1] += " " + p          # too short: attach to previous sentence
        elif claims and len(claims[-1]) < MIN_CLAIM_CHARS:
            claims[-1] += " " + p          # previous was too short: attach this one to it
        else:
            claims.append(p)
    return [c.replace(DOT, ".") for c in claims]


if __name__ == "__main__":
    for t in [
        "I couldn't find any information on Dr. Rameshwar Talukdar. Paris is in France. It is a big city.",
        "Yes. The paper was written by A. Vaswani et al. in 2017. It introduced the Transformer.",
        "Paris.",
        "The U.S. capital is Washington, D.C. It is not a state.",
    ]:
        print(split_claims(t))
