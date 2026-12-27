"""Run the same cases against the local, OpenAI-compatible Ollama endpoint."""
import argparse
import json
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

from gtm_context.collector import demo_db
from gtm_context.evaluate import read_cases
from . import run

ENDPOINT = "http://127.0.0.1:11434"
RATES = {"ministral-3:3b": ("0.10", "0.10"), "ministral-3:8b": ("0.15", "0.15")}


def main():
    parser = argparse.ArgumentParser(description="GTM pipeline integration test on loopback")
    parser.add_argument("--size", choices=("3b", "8b"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = "ministral-3:" + args.size
    run.URL = ENDPOINT + "/v1/chat/completions"
    run.TIMEOUT = 300
    run.RATES.update(RATES)
    with urlopen(ENDPOINT + "/api/tags", timeout=10) as response:
        info = next(m for m in json.load(response)["models"] if m["name"] == model)
        print("GTM_MODEL", json.dumps(info, ensure_ascii=False))
    # Load weights into memory before serving user requests. No user prompt.
    payload = json.dumps({"model": model, "stream": False, "keep_alive": "30m"}).encode()
    load = Request(ENDPOINT + "/api/generate", payload, {"Content-Type": "application/json"})
    with urlopen(load, timeout=300) as response:
        json.load(response)
    with closing(demo_db()) as db, args.output.open("x", encoding="utf-8") as file:
        for case in read_cases():
            row = run.run_one(db, model, case)
            row.update(run.totals(row))
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            file.write(line + "\n")
            file.flush()
            print("GTM_RUN " + line, flush=True)


if __name__ == "__main__":
    main()
