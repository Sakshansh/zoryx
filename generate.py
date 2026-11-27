import os

import ollama

MODEL = os.environ.get("XRAY_MODEL", "llama3.2:3b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
TIMEOUT = float(os.environ.get("XRAY_TIMEOUT", "120"))
SYSTEM = (
    "Answer in one or two short sentences. Give only the key fact. "
    "No background, no extra details, no lists, no markdown."
)

# One shared client with a timeout, so a stuck model can't hang a request forever.
client = ollama.Client(host=OLLAMA_HOST, timeout=TIMEOUT)


def ollama_error(e):
    return RuntimeError(
        f"Could not get an answer from Ollama model '{MODEL}' at {OLLAMA_HOST}. "
        f"Start it with `ollama serve` and make sure the model is pulled (`ollama pull {MODEL}`). "
        f"Details: {e}"
    )


def get_answer(question, temperature):
    temperature = float(temperature)
    options = {"temperature": temperature, "num_predict": 160}
    if temperature == 0:
        options["seed"] = 0  # makes the main answer repeatable
    try:
        r = client.chat(
            model=MODEL,
            options=options,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ],
        )
    except Exception as e:
        raise ollama_error(e) from e
    return (r.message.content or "").strip()


def installed_models():
    """Names of models Ollama has pulled. Raises if Ollama is not reachable."""
    return [m.model for m in client.list().models if m.model]


def model_installed(names):
    # "llama3.2" and "llama3.2:latest" are the same model in Ollama.
    want = MODEL if ":" in MODEL else MODEL + ":latest"
    return any(n == want or n == MODEL for n in names)


if __name__ == "__main__":
    print(get_answer("What is the capital of Australia?", 0))
