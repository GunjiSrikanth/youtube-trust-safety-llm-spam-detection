"""Step 3: classify a labeled sample with an LLM. Three backends, pick one with --provider:

  anthropic  (paid API key)   export ANTHROPIC_API_KEY=...
  ollama     (FREE, local)    ollama serve is running; model pulled, e.g. `ollama pull llama3.2:3b`
  openai     (any OpenAI-compatible endpoint, many have free tiers: Groq, Gemini, OpenRouter...)
                              needs --base-url, --key-env, --model

Examples:
  python src/llm_classify.py --provider ollama --model llama3.2:3b --prompt v1
  python src/llm_classify.py --provider ollama --model llama3.2:3b --prompt v2 --split eval
  python src/llm_classify.py --provider anthropic --prompt v1

Writes predictions/llm_<prompt>_<model>_<split>.csv. Iterate prompts on --split dev (default); run eval once at the end.
Safe to re-run: finished ids are skipped.
"""
import argparse, csv, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from prompts import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
VALID = {"spam", "not_spam"}


# ---------- backends: each has complete(system, user) -> str ----------
class AnthropicBackend:
    def __init__(self, model):
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("Set ANTHROPIC_API_KEY first (or use --provider ollama for a free local model).")
        self.client, self.model = anthropic.Anthropic(), model

    def complete(self, system, user):
        msg = self.client.messages.create(model=self.model, max_tokens=150, temperature=0, system=system,
                                          messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in msg.content if b.type == "text")


def _post_json(url, body, headers=None, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class OllamaBackend:
    """Local, free. Talks to the Ollama server on your own machine; no key, no internet needed after the model download."""
    def __init__(self, model, host="http://localhost:11434"):
        self.model, self.host = model, host.rstrip("/")

    def complete(self, system, user):
        data = _post_json(f"{self.host}/api/chat", {
            "model": self.model, "stream": False, "format": "json", "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        return data["message"]["content"]


class OpenAICompatBackend:
    """Any provider that exposes POST {base_url}/chat/completions (Groq, Gemini's OpenAI endpoint, OpenRouter, ...)."""
    def __init__(self, model, base_url, key_env):
        self.key = os.environ.get(key_env)
        if not self.key:
            sys.exit(f"Set the {key_env} environment variable to your provider's API key.")
        self.model, self.base = model, base_url.rstrip("/")

    def complete(self, system, user):
        data = _post_json(f"{self.base}/chat/completions", {
            "model": self.model, "temperature": 0, "max_tokens": 150,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            headers={"Authorization": f"Bearer {self.key}"})
        return data["choices"][0]["message"]["content"]


# ---------- shared logic ----------
def parse(text: str):
    """Parse the model's JSON reply; tolerate stray markdown fences. Returns (label, reason) or ('invalid', raw)."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(cleaned)
        label = str(obj.get("label", "")).strip().lower()
        if label in VALID:
            return label, str(obj.get("reason", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        pass
    return "invalid", text.strip()[:200]


def classify_one(backend, system, comment, retries=5, delay=0.0):
    for attempt in range(retries):
        try:
            if delay:
                time.sleep(delay)
            return parse(backend.complete(system, f"Comment:\n{comment}"))
        except Exception as e:  # rate limit / transient errors: back off and retry
            if attempt == retries - 1:
                return "error", str(e)[:200]
            time.sleep(2 ** attempt)


def make_backend(args):
    if args.provider == "anthropic":
        return AnthropicBackend(args.model or "claude-haiku-5-5")
    if args.provider == "ollama":
        return OllamaBackend(args.model or "llama3.2:3b", args.host)
    if not (args.base_url and args.model and args.key_env):
        sys.exit("--provider openai needs --base-url, --model and --key-env")
    return OpenAICompatBackend(args.model, args.base_url, args.key_env)


def main(backend=None, model_name=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "ollama", "openai"], default="ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", choices=PROMPTS, default="v1")
    ap.add_argument("--split", choices=["dev", "eval"], default="dev")
    ap.add_argument("--n", type=int, default=None, help="only first N rows (cheap smoke test)")
    ap.add_argument("--workers", type=int, default=None, help="parallel calls (default: 1 local, 4 anthropic, 2 openai)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait before each call (for rate-limited free tiers)")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama address")
    ap.add_argument("--base-url", default=None, help="for --provider openai")
    ap.add_argument("--key-env", default=None, help="name of the env var holding the key, for --provider openai")
    args = ap.parse_args()

    if backend is None:
        backend = make_backend(args)
    model = model_name or backend.model
    tag = re.sub(r"[^A-Za-z0-9]+", "-", model).strip("-")
    workers = args.workers or {"ollama": 1, "anthropic": 4, "openai": 2}[args.provider]

    df = pd.read_csv(ROOT / f"data/{args.split}_sample.csv")
    if args.n:
        df = df.head(args.n)
    out = ROOT / f"predictions/llm_{args.prompt}_{tag}_{args.split}.csv"
    done = set(pd.read_csv(out).id) if out.exists() else set()
    todo = df[~df.id.isin(done)]
    print(f"{len(done)} done, {len(todo)} to go | prompt {args.prompt} | {args.provider}:{model} | {args.split}")

    new_file = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(f)
        if new_file:
            w.writerow(["id", "pred", "reason"])
        system = PROMPTS[args.prompt]
        futs = [(r.id, ex.submit(classify_one, backend, system, r.text, 5, args.delay)) for r in todo.itertuples()]
        for i, (cid, fut) in enumerate(futs, 1):
            label, reason = fut.result()
            w.writerow([cid, label, reason])
            f.flush()
            if i % 10 == 0:
                print(f"  {i}/{len(futs)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
