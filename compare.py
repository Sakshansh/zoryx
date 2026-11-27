import threading

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

_tok = None
_model = None
_C = _E = _N = None
_device = None
# Flask serves requests on several threads. One lock stops two requests from
# loading the model at the same time or running it in parallel on MPS/CUDA.
_lock = threading.Lock()


def _device_name():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load():
    global _tok, _model, _C, _E, _N, _device
    if _model is not None:
        return
    device = _device_name()
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.to(device).eval()
    labels = {str(v).lower(): k for k, v in model.config.id2label.items()}
    _C, _E, _N = labels["contradiction"], labels["entailment"], labels["neutral"]
    _tok, _device, _model = tok, device, model


def load_nli():
    """Load DeBERTa NLI once, the first time it is needed."""
    with _lock:
        _load()


def is_loaded():
    return _model is not None


@torch.no_grad()
def nli(premises, hypotheses, batch_size=16):
    """Returns (p_contradiction, p_entailment, p_neutral) for each pair."""
    if len(premises) != len(hypotheses):
        raise ValueError("premises and hypotheses must be the same length")
    out = []
    with _lock:
        _load()
        for i in range(0, len(premises), batch_size):
            enc = _tok(
                premises[i:i + batch_size],
                hypotheses[i:i + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(_device)
            probs = torch.softmax(_model(**enc).logits, dim=-1).cpu()
            out.extend((float(p[_C]), float(p[_E]), float(p[_N])) for p in probs)
    return out


if __name__ == "__main__":
    p = "Paris is the capital of France."
    tests = [
        "France's capital is Paris.",
        "Berlin is the capital of France.",
        "Bananas are yellow.",
    ]
    for t, r in zip(tests, nli([p] * 3, tests)):
        print(f"{t:40s} contradiction={r[0]:.2f} entailment={r[1]:.2f} neutral={r[2]:.2f}")
