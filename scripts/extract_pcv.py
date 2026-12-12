#!/usr/bin/env python3
"""Standalone asynchronous PCV nine-cue (or baseline) extractor via OpenRouter / OpenAI-compatible APIs.

Usage:
    export OPENROUTER_API_KEY="sk-or-..."
    python scripts/extract_pcv.py \
        --input data/synthetic/paired_workflows_3882.jsonl.gz \
        --output out_pcv.jsonl \
        --variant pcv \
        --models hy4,deepseek,glm \
        --limit 20

All calls enforce temperature=0, strict JSON-schema output, reasoning disabled
(effort="minimal" on GLM-5.3), and zero-retention routing (data_collection="deny").
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcv.config import EMAIL_MAX_CHARS, MODEL_BY_SHORT, MODEL_NAMES, PCV_KEYS, ModelSpec  # noqa: E402
from pcv.prompts import VARIANTS, PromptVariant  # noqa: E402
from pcv.text_clean import clean_email_symmetric  # noqa: E402

OPENROUTER_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    return [orjson.loads(line) for line in opener(path, "rb") if line.strip()]


def parse_response_content(raw: str, variant: PromptVariant) -> dict[str, int] | float | None:
    text = raw.strip()
    if text.startswith("```"):
        text = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```")).strip()
    obj = json.loads(text)
    if variant.output_kind == "pcv":
        parsed: dict[str, int] = {}
        for k in PCV_KEYS:
            v = obj.get(k)
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            if not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3):
                return None
            parsed[k] = v
        return parsed
    val = float(obj["phishing_probability"])
    return val if 0.0 <= val <= 1.0 else None


async def run_extraction(
    rows: list[dict[str, Any]],
    models: tuple[ModelSpec, ...],
    variant: PromptVariant,
    output_path: Path,
    api_key: str,
    concurrency: int = 36,
    max_retries: int = 6,
) -> dict[str, Any]:
    done: set[tuple[str, str]] = set()
    if output_path.exists():
        for r in load_jsonl(output_path):
            if r.get("status") == "ok":
                done.add((r["email_id"], r["model_short"]))

    jobs = [(r, m) for r in rows for m in models if (r["email_id"], m.short_name) not in done]
    print(f"[{variant.variant_id}] emails={len(rows)} models={len(models)} todo={len(jobs)} cached={len(done)}", flush=True)
    if not jobs:
        return {"ok": 0, "err": 0, "cost_usd": 0.0}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "err": 0, "cost_usd": 0.0}
    t0 = time.time()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(
        base_url=OPENROUTER_BASE,
        headers=headers,
        timeout=httpx.Timeout(65.0, connect=15.0),
        limits=httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency),
    ) as client:

        async def _call_one(row: dict[str, Any], model: ModelSpec) -> None:
            raw_text = row.get("text")
            if not raw_text:
                raw_text = clean_email_symmetric(row.get("subject", ""), row.get("body", ""), max_chars=EMAIL_MAX_CHARS)
            else:
                raw_text = raw_text[:EMAIL_MAX_CHARS]

            payload: dict[str, Any] = {
                "model": model.model_id,
                "messages": variant.build_messages(raw_text),
                "response_format": variant.response_format,
                "temperature": 0,
                "max_tokens": max(240, model.default_max_tokens) if variant.output_kind == "pcv" else model.default_max_tokens,
                "usage": {"include": True},
            }
            if model.default_reasoning:
                payload["reasoning"] = model.default_reasoning
            if model.provider_order:
                payload["provider"] = {
                    "order": list(model.provider_order),
                    "allow_fallbacks": True,
                    "data_collection": "deny",
                }
            else:
                payload["provider"] = {"data_collection": "deny"}

            parsed: dict[str, int] | float | None = None
            status = "error"
            cost = 0.0
            ptok = ctok = 0
            latency = 0.0

            for attempt in range(max_retries):
                async with sem:
                    ts = time.time()
                    try:
                        resp = await client.post("/chat/completions", json=payload)
                        latency = time.time() - ts
                        if resp.status_code != 200:
                            await asyncio.sleep(min(10.0, 0.7 * (attempt + 1)))
                            continue
                        data = resp.json()
                        usage = data.get("usage") or {}
                        cost += float(usage.get("cost") or 0.0)
                        ptok = int(usage.get("prompt_tokens") or 0)
                        ctok = int(usage.get("completion_tokens") or 0)
                        content = (data["choices"][0]["message"].get("content") or "").strip()
                        parsed = parse_response_content(content, variant)
                        if parsed is not None:
                            status = "ok"
                            break
                    except Exception:
                        await asyncio.sleep(min(10.0, 0.7 * (attempt + 1)))

            rec = {
                "email_id": row["email_id"],
                "model_short": model.short_name,
                "model_id": model.model_id,
                "variant_id": variant.variant_id,
                "status": status,
                "parsed": parsed,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "cost_usd": round(cost, 7),
                "latency_s": round(latency, 3),
            }
            async with lock:
                with open(output_path, "ab") as fh:
                    fh.write(orjson.dumps(rec) + b"\n")
                stats["cost_usd"] += cost
                if status == "ok":
                    stats["ok"] += 1
                else:
                    stats["err"] += 1
                done_n = stats["ok"] + stats["err"]
                if done_n % 250 == 0 or done_n == len(jobs):
                    print(
                        f"  [{variant.variant_id}] {done_n}/{len(jobs)} ok={stats['ok']} err={stats['err']} "
                        f"cost=${stats['cost_usd']:.4f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

        await asyncio.gather(*(_call_one(r, m) for r, m in jobs))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 9-cue PCV or baseline scalar scores via OpenRouter.")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL or JSONL.GZ with email_id and text (or subject/body).")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path (resumable).")
    parser.add_argument("--variant", choices=sorted(VARIANTS.keys()), default="pcv")
    parser.add_argument("--models", type=str, default=",".join(MODEL_NAMES), help="Comma-separated model short names.")
    parser.add_argument("--concurrency", type=int, default=36)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of input emails.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: OPENROUTER_API_KEY environment variable is required for live extraction.")

    models = tuple(MODEL_BY_SHORT[m.strip()] for m in args.models.split(",") if m.strip())
    rows = load_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]

    stats = asyncio.run(run_extraction(rows, models, VARIANTS[args.variant], args.output, api_key, concurrency=args.concurrency))
    print(f"[DONE] ok={stats['ok']} err={stats['err']} cost=${stats['cost_usd']:.4f} -> {args.output}")


if __name__ == "__main__":
    main()
