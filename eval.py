"""Step 1:  python eval.py run     -> reads questions.csv, writes results.csv
   Step 2:  open results.csv, read each main_answer, fill 'correct' (1 = correct, 0 = wrong)
   Step 3:  python eval.py report  -> prints metrics for every score, saves eval_chart.png"""
import sys
from pathlib import Path

import pandas as pd

import score

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions.csv"
RESULTS = ROOT / "results.csv"
CHART = ROOT / "eval_chart.png"
SCORE_COLS = ["score", "worst", "score_contra", "worst_contra", "score_unsupported", "worst_unsupported"]


def run():
    df = pd.read_csv(QUESTIONS)
    rows = []
    for i, r in enumerate(df.itertuples(), 1):
        print(f"[{i}/{len(df)}] {r.question}")
        try:
            res = score.analyze(r.question)
        except Exception as e:
            print(f"   skipped: {e}")
            continue
        rows.append({
            "question": r.question, "type": r.type, "main_answer": res["main"],
            "score": res["overall"], "worst": res["worst"],
            "score_contra": res["overall_contra"], "worst_contra": res["worst_contra"],
            "score_unsupported": res["overall_unsupported"], "worst_unsupported": res["worst_unsupported"],
            "band": res["overall_band"], "correct": "",
        })
        pd.DataFrame(rows).to_csv(RESULTS, index=False)  # saved after every question
    print(f"\nWrote {RESULTS}. Fill the 'correct' column with 1 or 0, then run: python eval.py report")


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    df = pd.read_csv(RESULTS)
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])].copy()
    if df.empty:
        sys.exit("No labelled rows yet. Fill the 'correct' column in results.csv with 1 or 0.")
    df["wrong"] = 1 - df["correct"]
    print(f"Labelled questions: {len(df)} ({int(df.wrong.sum())} wrong, {int((1 - df.wrong).sum())} correct)\n")

    for col in [c for c in SCORE_COLS if c in df]:
        print(f"== {col} ==")
        print(f"  mean, correct answers: {df[df.wrong == 0][col].mean():.2f}")
        print(f"  mean, wrong answers:   {df[df.wrong == 1][col].mean():.2f}")
        if df.wrong.nunique() == 2:
            print(f"  AUROC: {roc_auc_score(df.wrong, df[col]):.2f}  (0.5 = useless, 1.0 = perfect)")

    col = "worst" if "worst" in df else "score"
    print(f"\n== colour bands using '{col}' (METRIC = {score.METRIC}) ==")
    for name, lo, hi in [("green", 0, score.GREEN_MAX), ("yellow", score.GREEN_MAX, score.YELLOW_MAX),
                         ("red", score.YELLOW_MAX, 9)]:
        b = df[(df[col] >= lo) & (df[col] < hi)]
        if len(b):
            print(f"  {name:6s}: {len(b)} answers, {b.wrong.mean() * 100:.0f}% wrong")

    groups = [(df[df.wrong == 0][col], "correct", "#6aa84f"), (df[df.wrong == 1][col], "wrong", "#cc4125")]
    groups = [g for g in groups if len(g[0])]
    plt.figure(figsize=(6, 4))
    plt.hist([g[0] for g in groups], bins=8, range=(0, 1),
             label=[g[1] for g in groups], color=[g[2] for g in groups])
    for t in (score.GREEN_MAX, score.YELLOW_MAX):
        plt.axvline(t, color="#888", linestyle="--", linewidth=1)
    plt.xlabel(f"Suspicion score ({col})")
    plt.ylabel("Number of answers")
    plt.legend()
    plt.title("Do suspicion scores separate right from wrong?")
    plt.tight_layout()
    plt.savefig(CHART, dpi=150)
    print(f"\nSaved {CHART}")


if __name__ == "__main__":
    commands = {"run": run, "report": report}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("Usage: python eval.py run | report")
    commands[sys.argv[1]]()
