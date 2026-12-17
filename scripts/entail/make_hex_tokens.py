"""Writes the table of hexadecimal tokens into an Entail program.

  python make_hex_tokens.py <program.entail.txt> <tokenizer.json> [<tokenizer.json> ...]

A tokenizer cuts hexadecimal wherever it likes: 0xDEADBEEF is 0|xDE|ADB|EE|F, and 0x7fffffff
is 0|x|7|fffffff. A program that reads or writes hexadecimal therefore has to know every
token that is nothing but hexadecimal letters, with or without a blank or an `x` in front.
This script finds them in the tokenizers it is given and writes one `token` statement each
between the two marker lines of the program:

    # >>> hex tokens
    # <<< hex tokens

A token says how many digits it holds (hl), their value a byte to a lane (hb0 the lowest,
so every lane stays exact in a 16-bit embedding), whether it starts with a blank (hsp) or
an x (hpx, in which case it is a prefix and not a run of digits, hc), and the case of its
letters (hup, hlo), and its first digit (h1). Tokens of mixed case (`De`, `Bad`) are words, not numbers, and are left
out. The lone `b` is also the mark of a binary number (tB).

It also writes the program's offers of those tokens, between two more pairs of markers. A
model that means to write 0xAB7 writes `0`, `xAB`, `7`: told to write a lone `x`, it takes
a digit to follow, and the letter it is offered next has no probability left. So where the
next digits of an answer are letters, the program offers the token that holds them: after
a lone 0 the tokens with an x (near its `=` or further from it, at the thresholds of a
first digit), and inside a number the runs of two to four letters. The longest comes first,
and each is said only if the model gives it the probability asked: the cut the model itself
would make is the one that passes. dv, h2, h3 and h4 are the next four digits of the answer,
one lane per value.

And it writes the rule that ends a hexadecimal answer: once the answer is complete, no token
of letters may be joined to it.
"""
import json
import re
import sys

START, END = "# >>> hex tokens", "# <<< hex tokens"
PREFIX = ("# >>> hex prefix offers", "# <<< hex prefix offers")
RUN = ("# >>> hex run offers", "# <<< hex run offers")
STOP = ("# >>> hex stop", "# <<< hex stop")
NEXT = ["dv", "h2", "h3", "h4"]
SHAPE = re.compile(r"( ?)(x?)([a-f]+|[A-F]+)")


def offers(found):
    """The offers of the tokens with an x, and of the runs of letters, each longest first."""
    prefix, run = [], []
    for text in sorted(found, key=lambda t: (-len(t), t)):
        blank, x, digits = SHAPE.fullmatch(text).groups()
        if blank or len(digits) > 4:
            continue
        case = "u" if digits.isupper() else "l"
        conds = [f"{NEXT[i]}[{int(c, 16)}]" for i, c in enumerate(digits)]
        conds.append("not low" if case == "u" else "low")
        if x:
            name = f"ox{case}_{digits}"
            # (one or two letters: also where a field's element opens a reply, wPp at ASK_OPEN)
            opens = len(digits) <= 2
            prefix += [f"    state {name}n, {name}f" + (f", {name}p" if opens else ""),
                       f"    entail {name}n when wPn, " + ", ".join(conds),
                       f"    entail {name}f when wPf, " + ", ".join(conds)]
            prefix += [f"    entail {name}p when wPp, " + ", ".join(conds)] if opens else []
            prefix += [f'    prefer "{text}" at ASK_NEAR when {name}n',
                       f'    prefer "{text}" at ASK_FAR when {name}f']
            prefix += [f'    prefer "{text}" at ASK_OPEN when {name}p'] if opens else []
        elif len(digits) >= 2:
            name = f"or{case}_{digits}"
            run += [f"    state {name}",
                    f"    entail {name} when onH, " + ", ".join(conds),
                    f'    prefer "{text}" at ASK_ON when {name}']
    return prefix, run


def between(source, marks, lines):
    head, rest = source.split(marks[0], 1)
    _, tail = rest.split(marks[1], 1)
    return head + marks[0] + "\n" + "\n".join(lines) + "\n    " + marks[1] + tail


def pieces(path):
    """Every token of a tokenizer, as text."""
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    for raw in model["model"]["vocab"]:
        yield raw.replace("Ġ", " ").replace("▁", " ")


def line(text):
    blank, x, digits = SHAPE.fullmatch(text).groups()
    value = int(digits, 16)
    facts = ["hpx = 1" if x else "hc = 1"]
    if blank:
        facts.append("hsp = 1")
    facts.append(f"hl = {len(digits)}")
    for i in range(4):
        byte = (value >> (8 * i)) & 255
        if byte:
            facts.append(f"hb{i} = {byte}")
    facts.append(f"h1 = {int(digits[0], 16)}")
    facts.append("hup = 1" if digits.isupper() else "hlo = 1")
    if text == "b":
        facts.append("tB = 1")
    return f'token "{text}" means ' + ", ".join(facts)


def main():
    program, tokenizers = sys.argv[1], sys.argv[2:]
    found = set()
    for path in tokenizers:
        for text in pieces(path):
            m = SHAPE.fullmatch(text)
            # a blank and an x together (` xb`) is a word, and more than eight digits is no number here
            if m and len(m.group(3)) <= 8 and not (m.group(1) and m.group(2)):
                found.add(text)
    # the single letters are always wanted: the program writes its answers with them
    for c in "abcdefABCDEF":
        found.add(c)
    table = [line(t) for t in sorted(found, key=lambda t: (len(t), t))]
    with open(program, encoding="utf-8") as f:
        source = f.read()
    head, rest = source.split(START, 1)
    _, tail = rest.split(END, 1)
    source = head + START + "\n" + "\n".join(table) + "\n" + END + tail
    prefix, run = offers(found)
    if PREFIX[0] in source:
        source = between(source, PREFIX, prefix)
        source = between(source, RUN, run)
    if STOP[0] in source:
        # after a complete hexadecimal answer, no token of letters joined to it
        joined = sorted((t for t in found if SHAPE.fullmatch(t).group(1) == "" and SHAPE.fullmatch(t).group(2) == ""),
                        key=lambda t: (len(t), t))
        source = between(source, STOP, ["    forbid " + ", ".join(f'"{t}"' for t in joined) + " when wDoneH"])
    with open(program, "w", encoding="utf-8", newline="\n") as f:
        f.write(source)
    print(f"{len(table)} hexadecimal tokens, {len(prefix) // 5} with an x and {len(run) // 3} runs offered")


if __name__ == "__main__":
    main()
