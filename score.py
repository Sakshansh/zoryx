import hashlib
import re

from compare import NLI_MODEL, nli
from generate import MODEL, SYSTEM, get_answer
from samples import get_samples
from split import split_claims

# Which score the website shows and the colours use: "contra" or "unsupported".
#   contra      = how strongly the extra answers CONTRADICT the claim
#   unsupported = how often the extra answers FAIL TO SUPPORT the claim (1 - entailment)
# Run `python eval.py report` and keep whichever has the higher AUROC.
METRIC = "contra"
GREEN_MAX, YELLOW_MAX = 0.30, 0.60
SAMPLE_COUNT = 8

# Contradiction score = total P(contradict) / (total P(contradict) + total P(support) + PRIOR).
# Samples the NLI model calls "unrelated" have tiny P(contradict) and P(support)
# and barely count. The old per-sample ratio pc / (pc + pe) turned
# 0.001 / (0.001 + 0.002) into 33% "contradiction" and painted correct answers
# yellow. PRIOR works like one imaginary supporting answer, so a single
# disagreeing sample alone can't push a claim to red.
CONTRA_PRIOR = 1.0

# Bump this whenever scoring changes so old cached results are not reused.
SCORING_VERSION = 2

REFUSAL = re.compile(
    r"\b(I (couldn't|could not|can't|cannot|was unable to|am unable to) (find|locate|verify|confirm)"
    r"|I('m| am) not (aware|familiar|sure)"
    r"|I don't (know|have (any )?(information|data|records?))"
    r"|no (record|information|evidence) (of|on|about)"
    r"|(does not|doesn't) (appear to )?exist)",
    re.IGNORECASE,
)


def band(score):
    return "green" if score < GREEN_MAX else "yellow" if score < YELLOW_MAX else "red"


def config():
    """Everything that changes the result. Used as part of the cache key."""
    return {
        "model": MODEL,
        "prompt": hashlib.sha1(SYSTEM.encode()).hexdigest()[:8],
        "nli_model": NLI_MODEL,
        "metric": METRIC,
        "n_samples": SAMPLE_COUNT,
        "version": SCORING_VERSION,
    }


def _score_claims(main, samples, question):
    claims = split_claims(main) or ["(The model returned an empty answer.)"]
    pairs = [(s, c) for c in claims for s in samples]
    results = nli([p[0] for p in pairs], [p[1] for p in pairs])
    out, k = [], 0
    for c in claims:
        sum_c = sum_e = 0.0
        unsupp, evidence = [], []
        for i, s in enumerate(samples):
            pc, pe, pn = results[k]
            k += 1
            sum_c += pc
            sum_e += pe
            unsupp.append(1 - pe)
            label = ("contradicts", "supports", "unrelated")[max(range(3), key=lambda j: (pc, pe, pn)[j])]
            evidence.append({
                "sample_no": i + 1,
                "label": label,
                "p_contradiction": round(pc, 3),
                "p_entailment": round(pe, 3),
                "p_neutral": round(pn, 3),
                "text": s,
            })
        sc_c = sum_c / (sum_c + sum_e + CONTRA_PRIOR)
        sc_u = sum(unsupp) / len(unsupp)
        chosen = sc_u if METRIC == "unsupported" else sc_c
        supports = sum(e["label"] == "supports" for e in evidence)
        contradicts = sum(e["label"] == "contradicts" for e in evidence)
        out.append({
            "claim": c,
            "score": round(chosen, 3),
            "score_contra": round(sc_c, 3),
            "score_unsupported": round(sc_u, 3),
            "band": band(chosen),
            "supports": supports,
            "contradicts": contradicts,
            "unrelated": len(evidence) - supports - contradicts,
            # No extra answer backs this sentence up. It may be an invented detail
            # even when nothing contradicts it.
            "unverified": supports == 0,
            "refusal": bool(REFUSAL.search(c)),
            "evidence": evidence,
        })

    def avg(key):
        return round(sum(c[key] for c in out) / len(out), 3)

    def worst(key):
        return round(max(c[key] for c in out), 3)

    # The headline colour comes from the WORST sentence. Averaging let one
    # made-up sentence hide behind two safe ones and still show green.
    return {
        "question": question,
        **config(),
        "n_samples": len(samples),
        "main": main,
        "claims": out,
        "overall": avg("score"),
        "overall_contra": avg("score_contra"),
        "overall_unsupported": avg("score_unsupported"),
        "worst": worst("score"),
        "worst_contra": worst("score_contra"),
        "worst_unsupported": worst("score_unsupported"),
        "overall_band": band(worst("score")),
        "unverified": sum(c["unverified"] for c in out),
        "refusal": bool(REFUSAL.search(main)),
        "thresholds": {"green_max": GREEN_MAX, "yellow_max": YELLOW_MAX},
    }


def analyze_steps(question, n=SAMPLE_COUNT):
    yield {"step": "main", "detail": "Generating the main answer at temperature 0…"}
    main = get_answer(question, 0)
    yield {"step": "samples", "detail": f"Asking the same question {n} more times at temperature 1…"}
    samples = get_samples(question, n)
    if not samples:
        raise RuntimeError("The model returned only empty answers. Try rephrasing the question.")
    yield {"step": "compare", "detail": "Comparing each sentence with the extra answers (DeBERTa NLI)…"}
    result = _score_claims(main, samples, question)
    yield {"step": "done", "detail": "Scoring complete.", "result": result}


def analyze(question, n=SAMPLE_COUNT, on_progress=None):
    result = None
    for event in analyze_steps(question, n):
        if on_progress:
            on_progress(event.get("step"), event.get("detail", ""))
        if event.get("step") == "done":
            result = event["result"]
    return result


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Who wrote the paper Attention Is All You Need?"
    r = analyze(q, on_progress=lambda step, detail: print("…", detail))
    print("MAIN:", r["main"])
    for c in r["claims"]:
        print(
            f"  {c['band'].upper():6s} shown={c['score']:.2f} contra={c['score_contra']:.2f} "
            f"unsupported={c['score_unsupported']:.2f} "
            f"(supports {c['supports']}, contradicts {c['contradicts']}) {c['claim']}"
        )
    print(f"WORST: {r['worst']} {r['overall_band']}   AVERAGE: {r['overall']}")
