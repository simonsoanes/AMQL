"""Loopback-only generation/decision interference check. Requires a decision container with choice questions."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import tempfile
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("reader", type=Path)
    parser.add_argument("generator", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--generations", type=int, default=3, help="consecutive replies in each measurement")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--require-background", action="store_true")
    args = parser.parse_args()
    key = secrets.token_hex(24)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if args.rounds < 1 or args.generations < 1:
        parser.error("--rounds and --generations must be positive")
    address = f"http://127.0.0.1:{port}"
    command = [str(args.server.resolve()), "--urls", address, "--model", "read=" + str(args.reader.resolve()),
               "--model", "write=" + str(args.generator.resolve())]
    if args.cold:
        command.append("--no-warm")

    def post(path, body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            start = time.monotonic()
            conn.request("POST", "/v1/" + path, json.dumps(body),
                         {"Content-Type": "application/json", "Authorization": "Bearer " + key})
            r = conn.getresponse()
            data = json.load(r)
            if r.status != 200:
                raise RuntimeError(data)
            return data, time.monotonic() - start, r.getheader("Server-Timing")
        finally:
            conn.close()

    def latest():
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/amql/status", headers={"Authorization": "Bearer " + key})
            rows = json.load(conn.getresponse())["recent"]
            return next(r for r in rows if r.get("model") == "read")
        finally:
            conn.close()

    def generate():
        data, duration, _ = post("chat/completions", dict(
            model="write", messages=[dict(role="user", content="Write a numbered list of 500 unique scientific discoveries with a paragraph about each.")],
            temperature=0, max_tokens=256))
        digest = hashlib.sha256(json.dumps(data["choices"][0]["message"], sort_keys=True).encode()).hexdigest()
        return digest, data["usage"]["completion_tokens"] / duration

    def decide(seq, count=1, repeated=False):
        state = "Account history shows an earlier order was delivered on time. " * 52
        state += f"Ticket {0 if repeated else seq}. Please refund my order. I do not want a replacement."

        def question(i):
            options = [("refund", "Get money back"), ("replace", "Get a replacement")]
            return dict(type="choice", instructions="Which action does the customer request?",
                        criteria=dict(options if i % 2 == 0 else reversed(options)))

        questions = {f"q{i}": question(i) for i in range(count)}
        d, seconds, timing = post("decisions", dict(model="read", state=state, questions=questions))
        answers = d["answers"]
        if list(answers) != list(questions):
            raise ValueError("Decision response changed question order")
        if not all(a["choice"] == "refund" for a in answers.values()):
            raise ValueError(f"Unexpected decision in {count}-question refund example")
        return seconds * 1000, timing

    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=log, env=dict(os.environ, AMQL_API_KEY=key))
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.25):
                        break
                except OSError:
                    time.sleep(.25)
            print("Local server ready")
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                print("Concurrent first requests", list(pool.map(decide, range(4))))
            print("17 questions", decide(0, 17))
            print("Reused state", decide(0))
            recent = latest()
            print("Decision telemetry", recent.get("decision"), "cached", recent.get("cached_tokens"))
            if args.require_background and not (recent.get("decision") or {}).get("independent"):
                raise RuntimeError("This reader did not open an independent stream")
            expected, _ = generate()
            generate()
            rates = {mode: [] for mode in ("alone", "cached", "fresh", "continuous")}
            for repeat in range(args.rounds):
                order = list(rates)
                if repeat % 2:
                    order.reverse()
                for index, mode in enumerate(order):
                    stop = threading.Event()

                    def reader():
                        samples = []
                        while not stop.is_set():
                            samples.append(decide((repeat * len(order) + index + 1) * 10000 + len(samples), repeated=mode == "cached"))
                            if mode != "continuous":
                                stop.wait(.4)
                        return samples

                    with concurrent.futures.ThreadPoolExecutor(1) as pool:
                        other = pool.submit(reader) if mode != "alone" else None
                        try:
                            replies = [generate() for _ in range(args.generations)]
                        finally:
                            stop.set()
                        if any(digest != expected for digest, _ in replies):
                            raise ValueError("Generated response changed")
                        tps = statistics.harmonic_mean(speed for _, speed in replies)
                        samples = other.result() if other else []
                    rates[mode].append(tps)
                    print(mode, round(tps, 2), "tokens/s", len(samples), "decisions",
                          round(statistics.median(s[0] for s in samples), 2) if samples else "-", "ms")
            print("Median tokens/s", {m: round(statistics.median(v), 2) for m, v in rates.items()})
        except BaseException:
            log.seek(0)
            print(log.read().decode(errors="replace")[-1200:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
