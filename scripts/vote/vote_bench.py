#!/usr/bin/env python3
"""Fork and vote on amql-server: the same cases answered with and without a vote.

Reads cases as `amql-cli entail bench --write-cases` writes them (one JSON object a line:
category, prompt, answer), sends each to an OpenAI-compatible /v1/chat/completions with
thinking on, and scores the committed answer as entail bench does: the last \\boxed{} number,
else the last "Answer: N" line, else the last number, after the reasoning. With --vote K each
request carries "vote": K; the server's usage then reports how many answers agreed.

  python scripts/vote/vote_bench.py --url http://127.0.0.1:8000 --model qwen --cases cases.jsonl \
      --thinking-budget 1536 --max-tokens 4096 [--vote 5] [--report out.json] [--clients 1]

Standard library only. Prints accuracy, tokens, and accuracy by agreement.
"""
import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request

NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
ANSWER_LINE = re.compile(r"^[\s*#>_]*(?:final\s+)?answer[\s*_]*[:=][\s*_$]*(-?\d[\d,]*(?:\.\d+)?)[\s*_$.]*$",
                         re.IGNORECASE | re.MULTILINE)


def normalise(n):
    n = n.replace(",", "")
    if "." in n and set(n.split(".", 1)[1]) <= {"0"}:
        n = n.split(".", 1)[0]
    return n


def extract(text):
    """ReplyAnalysis.Extract: the committed number in a final text, or None."""
    for box in reversed(BOXED.findall(text)):
        nums = NUMBER.findall(box)
        if nums:
            return normalise(nums[-1])
    lines = ANSWER_LINE.findall(text)
    if lines:
        return normalise(lines[-1])
    nums = NUMBER.findall(text)
    return normalise(nums[-1]) if nums else None


def ask(args, case):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if args.thinking_budget:
        body["thinking_budget"] = args.thinking_budget
    if args.vote is not None:
        body["vote"] = args.vote if args.vote_temperature is None else {"answers": args.vote, "temperature": args.vote_temperature}
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    if args.api_key:
        request.add_header("Authorization", "Bearer " + args.api_key)
    start = time.time()
    with urllib.request.urlopen(request, timeout=3600) as response:
        reply = json.load(response)
    seconds = time.time() - start
    choice = reply["choices"][0]
    content = choice["message"].get("content") or ""
    answer = extract(content) if choice.get("finish_reason") == "stop" else None
    usage = reply.get("usage", {})
    return {
        "category": case.get("category"), "expected": str(case["answer"]), "answer": answer,
        "correct": answer == str(case["answer"]), "finish": choice.get("finish_reason"),
        "tokens": usage.get("completion_tokens", 0), "vote": usage.get("vote"), "seconds": round(seconds, 2),
        "content": content,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--api-key")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--thinking-budget", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--vote", type=int, help="answers per reply (3 to 8); 0 turns a server default off")
    p.add_argument("--vote-temperature", type=float)
    p.add_argument("--clients", type=int, default=1, help="requests at once")
    p.add_argument("--limit", type=int)
    p.add_argument("--report")
    args = p.parse_args()

    with open(args.cases, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    cases = cases[: args.limit] if args.limit else cases
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.clients)) as pool:
        results = list(pool.map(lambda c: ask(args, c), cases))
    seconds = time.time() - start

    correct = sum(r["correct"] for r in results)
    tokens = sum(r["tokens"] for r in results)
    print(f"{correct}/{len(results)} correct; {tokens} completion tokens ({tokens / max(1, len(results)):.0f} a reply); {seconds:.0f}s")
    voted = [r for r in results if r["vote"] and r["vote"].get("answers", 1) > 1]
    if voted:
        print(f"voted on {len(voted)}; answer 0 overruled on {sum(r['vote']['chosen'] != 0 for r in voted)}")
        by = {}
        for r in voted:
            by.setdefault(r["vote"]["agreed"], []).append(r["correct"])
        for agreed in sorted(by, reverse=True):
            hits = by[agreed]
            print(f"  {agreed} of {voted[0]['vote']['answers']} agreed: {sum(hits)}/{len(hits)} correct")
    notes = {r["vote"].get("note") for r in results if r["vote"] and r["vote"].get("answers", 1) <= 1}
    for note in notes:
        print(f"vote not run: {note}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"vote": args.vote, "correct": correct, "cases": len(results), "tokens": tokens,
                       "seconds": round(seconds, 1), "results": results}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
