"""Thin wrapper over the local Ollama HTTP API. No extra dependency beyond
`requests` (already a base dep) — deliberately not pulling in the `ollama`
package for one function's worth of usage.
"""
from __future__ import annotations

import time

import requests

DEFAULT_HOST = "http://localhost:11434"
# Several small local models default to a 2048-token context in Ollama,
# which silently truncates a pooled-document prompt with no error. Set this
# explicitly rather than trust the per-model default.
DEFAULT_NUM_CTX = 8192
DEFAULT_MAX_RETRIES = 3


def generate_json(
    model: str,
    prompt: str,
    seed: int,
    host: str = DEFAULT_HOST,
    num_ctx: int = DEFAULT_NUM_CTX,
    temperature: float = 0.2,
    timeout: int = 180,
    keep_alive: str = "30m",
    max_retries: int = DEFAULT_MAX_RETRIES,
    json_mode: bool = False,
) -> dict:
    """Calls /api/generate. Returns raw text plus token counts and latency —
    the caller parses/validates the JSON (consensai.agent has a multi-tier
    parser precisely because json_mode defaults to False, see below).

    `seed` is required, not optional: without it Ollama samples freshly
    every call even at low temperature (confirmed empirically — same
    prompt, same model, different answers across runs), which breaks the
    reproducibility requirement in RESEARCH_PLAN.md Section 15.

    `json_mode=False` is deliberate, not a missing feature: Ollama's
    grammar-constrained `format: "json"` was found to hang indefinitely
    (not just slowly — the same prompt without it returns in ~7s, with it,
    the server-side worker never returns and doesn't release for later
    requests either — confirmed by killing and restarting the llama-server
    worker, which did not unstick it for that request) on a RAMDocs example
    during the Phase 3 test run. A client-side timeout doesn't protect
    against this because the hang is server-side. Free-form output is
    parsed defensively instead (regex field extraction as a fallback tier).

    Retries transient connection/timeout errors with backoff. `keep_alive`
    is set generously so Ollama doesn't unload the model between calls in a
    long batch, which would make the next call pay reload time too.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"num_ctx": num_ctx, "temperature": temperature, "seed": seed},
            }
            if json_mode:
                payload["format"] = "json"
            resp = requests.post(f"{host}/api/generate", json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return {
                "raw_text": data.get("response", ""),
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
                "latency_s": time.time() - t0,
            }
        except requests.exceptions.RequestException as e:
            last_error = e
            if attempt < max_retries - 1:
                backoff = 2**attempt
                print(f"  [retry] {model} call failed ({e.__class__.__name__}), "
                      f"retrying in {backoff}s (attempt {attempt + 2}/{max_retries})")
                time.sleep(backoff)
    raise RuntimeError(f"generate_json failed after {max_retries} attempts") from last_error
