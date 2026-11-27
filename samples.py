import os
from concurrent.futures import ThreadPoolExecutor

from generate import get_answer

WORKERS = int(os.environ.get("XRAY_WORKERS", "4"))


def get_samples(question, n=8):
    """Ask the same question n times at temperature 1. Empty answers are dropped."""
    with ThreadPoolExecutor(max_workers=max(1, min(WORKERS, n))) as ex:
        answers = list(ex.map(lambda _: get_answer(question, 1.0), range(n)))
    return [a for a in answers if a]


if __name__ == "__main__":
    for i, a in enumerate(get_samples("Who wrote the paper Neural Gradient Folding?"), 1):
        print(i, a, "\n")
