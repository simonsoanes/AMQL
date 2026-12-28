"""Compare two local AMQL builds against the same KnowLine container. Python 3.10+."""
import concurrent.futures
import contextlib
import http.client
import json
import os
import pathlib
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time


@contextlib.contextmanager
def server(executable, model):
    key = secrets.token_hex(20)
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as log:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [str(executable.resolve()), "--model", "knowline-4b=" + str(model.resolve()),
             "--urls", f"http://127.0.0.1:{port}"],
            cwd=root, env=dict(os.environ, AMQL_API_KEY=key), stdout=log, stderr=log)

        def request(state, questions):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                body = dict(model="knowline-4b", state=state, questions=questions)
                conn.request("POST", "/v1/decisions", json.dumps(body),
                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
                response = conn.getresponse()
                data = json.load(response)
                if response.status != 200:
                    raise ValueError(data)
                return data["answers"]
            finally:
                conn.close()

        try:
            for _ in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode()[-600:])
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(.25)
            yield request
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def binary(text):
    return dict(type="noul", instructions=text, criteria={"true": "Yes", "false": "No"})


# Explicit expected labels. Pairs share all background except the final sentence.
cases = [
    ("Please refund my order. I do not want another one.", "refund"),
    ("Please replace my order. I do not want a refund.", "replace"),
    ("The shoes do not fit. Send a replacement in size 42.", "replace"),
    ("The shoes do not fit. Return my money, please.", "refund"),
    ("Cancel my subscription effective immediately.", "cancel"),
    ("Do not cancel my subscription. Just update my address.", "address"),
    ("Please change my shipping address to 24 Elm Street.", "address"),
    ("My address is still 24 Elm Street. Please cancel the order.", "cancel"),
    ("I was billed twice. Please refund the duplicate charge.", "refund"),
    ("I was billed twice. Please cancel my membership.", "cancel"),
    ("My parcel is damaged. Please send a new one.", "replace"),
    ("My parcel is damaged. Please reimburse me instead of replacing it.", "refund"),
    ("Move my delivery to my new address at 8 Lake Road.", "address"),
    ("Stop my monthly plan. No money back is needed.", "cancel"),
    ("I want to exchange the broken phone for another one.", "replace"),
    ("My order is fine. Correct the address on my account.", "address"),
]
labels = dict(refund="Get money back", replace="Get a replacement",
              cancel="Cancel an order or service", address="Update an address")
questions = [binary("Is the customer requesting this action: " + text + "?")
             for text in labels.values()]
questions += [dict(type="choice", instructions="Which action does the customer request?",
                   criteria=dict(order)) for order in (labels.items(), reversed(list(labels.items())))]


def state(ticket, n=55):
    return "Account history shows an earlier order was delivered on time. " * n + ticket


def classify(read):
    scores = []
    for i, (ticket, label) in enumerate(cases):
        expected = [name == label for name in labels] + [label, label]
        for j in range(len(questions)):
            k = (j + i) % len(questions)
            # Reuse the same ID even when question, type and answer change.
            a = read(state(ticket, [8, 55, 165][(i // 2) % 3]), {"q": questions[k]})["q"]
            if k < len(labels):
                scores.append((a["noul"] >= .5, expected[k], [a["noul"]]))
            else:
                scores.append((a["choice"], expected[k], [a["probabilities"][key] for key in labels]))
    return scores


def measure(read):
    def timed(fn):
        start = time.monotonic()
        fn()
        return (time.monotonic() - start) * 1000

    times = {}
    def sample(tag, fn):
        values = [timed(lambda: fn(i)) for i in range(9)]
        times[tag] = round(statistics.median(values[2:]), 1)

    ticket = cases[0][0]
    for n in (1, 55, 165):
        sample(f"new-{n}", lambda i: read(state(f"ID {i}. " + ticket, n), {"q": questions[i % 4]}))
        sample(f"repeat-{n}", lambda i: read(state(ticket, n), {"q": questions[i % 4]}))
    sample("five-new", lambda i: read(state(f"Batch {i}. " + ticket), dict(zip("abcde", questions))))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        def together(i):
            text = state("Concurrent " + ticket)
            answers = list(pool.map(lambda q: read(text, {"q": q})["q"]["noul"], questions[:4]))
            assert [p >= .5 for p in answers] == [True, False, False, False], answers
        sample("four-concurrent", together)
    return times


if __name__ == "__main__":
    baseline, candidate, container = map(pathlib.Path, sys.argv[1:])
    results = []
    for name, executable in [("baseline", baseline), ("candidate", candidate)]:
        with server(executable, container) as read:
            print(name, measure(read), flush=True)
            scores = classify(read)
            print(name, "correct", sum(a == b for a, b, _ in scores), "/", len(scores), flush=True)
            results.append(scores)
    pairs = list(zip(*results))
    print("changed", [i for i, (x, y) in enumerate(pairs) if x[0] != y[0]],
          "max probability delta", max(abs(a-b) for x, y in pairs for a, b in zip(x[2], y[2])))
