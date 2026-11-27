# Zoryx: a local hallucination scanner

Zoryx asks a local LLM a factual question and colours each sentence of its answer by how likely it is to be made up. Everything runs on your own machine. No API keys, no cloud.

**Green** = stable · **Yellow** = shaky · **Red** = the model contradicts itself

> Colour shows *consistency*, not truth. A model can repeat the same mistake every time and still come out green.

## How it works

1. The model (`llama3.2:3b` via Ollama) answers once at temperature 0. This is the answer you see.
2. It answers the same question 8 more times at temperature 1, where it is free to vary.
3. The main answer is split into sentences.
4. A DeBERTa NLI model (`cross-encoder/nli-deberta-v3-small`) checks each sentence against each extra answer: *supports*, *contradicts* or *unrelated*.
5. Sentences that the extra answers contradict get a high suspicion score. The worst sentence sets the verdict.

The idea: when a model knows a fact it repeats it, and when it invents something the story changes between answers. This is the [SelfCheckGPT](https://arxiv.org/abs/2303.08896) approach.

## Results

On a hand-graded test of 45 questions (15 easy facts, 20 harder facts, 10 questions about things that don't exist):

| | |
|---|---|
| `llama3.2:3b` answers correct | 36 / 45 (80%) |
| Detector accuracy (yellow/red = "don't trust") | **91%** |
| Wrong answers caught | 8 / 9 |
| False alarms on correct answers | 3 / 36 |
| AUROC | 0.94 |
| Green answers that were actually correct | 33 / 34 (97%) |

The one miss: the model said "Rajendra Prasad" was India's second President in all 9 answers. It was consistent but wrong, which is exactly the blind spot noted above.

## Run it

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
# 1. Get the model
ollama pull llama3.2:3b
ollama serve            # skip if the Ollama app is already running

# 2. Install
git clone https://github.com/Sakshansh/zoryx.git
cd zoryx
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# 3. Start
venv/bin/python app.py
```

Open http://127.0.0.1:5050. The first scan downloads the DeBERTa model (about 500 MB) from Hugging Face.

### Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `XRAY_MODEL` | `llama3.2:3b` | Any Ollama model, e.g. `llama3.1:8b` |
| `PORT` | `5050` | Web server port |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama runs |
| `XRAY_TIMEOUT` | `120` | Seconds before an Ollama call gives up |
| `XRAY_WORKERS` | `4` | Extra answers generated in parallel |

Example: `XRAY_MODEL=llama3.1:8b venv/bin/python app.py`

## Evaluate it yourself

```bash
venv/bin/python eval.py run      # scans every question in questions.csv, writes results.csv
# open results.csv and fill the 'correct' column with 1 (right) or 0 (wrong)
venv/bin/python eval.py report   # accuracy per score, AUROC, and eval_chart.png
```

Use the report to pick the metric (`METRIC` in `score.py`) and tune the colour thresholds (`GREEN_MAX`, `YELLOW_MAX`).

## Project layout

| File | What it does |
|---|---|
| `app.py` | Flask server: page, `/api/analyze` (streams progress), `/api/health`, cache |
| `generate.py` | Talks to Ollama |
| `samples.py` | Generates the extra answers in parallel |
| `split.py` | Splits an answer into sentences |
| `compare.py` | DeBERTa NLI scoring |
| `score.py` | Turns NLI probabilities into suspicion scores and colours |
| `eval.py` | Measures how well the scores separate right from wrong answers |
| `templates/`, `static/` | The web UI |
