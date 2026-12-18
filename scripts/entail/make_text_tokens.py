"""Writes the spelling of every token into reverse.entail.txt.

  python make_text_tokens.py <program.entail.txt> [--out <file>] [<tokenizer.json> ...]

A program that works on the characters of a text has to be told what characters each token
holds: a model's tokenizer cuts `igjqhyskirne` into `ig`, `jq`, `hy`, `sk`, `ir`, `ne`, and
the word ` strawberry` is one token. This script finds, in the tokenizers it is given, every
token of one to ML printable ASCII characters (no quotation marks, which end a string) and
writes one `token` statement each between

    # >>> text tokens
    # <<< text tokens

xn[L] says the token has L characters, xr[i] is the code of its i-th character from the end
(its ASCII code less 31, so a blank is 1), sp that it is a blank and then letters or digits,
and xa that it is letters and digits with or without that blank. A token of such characters and
then a quotation mark (`."`, `!'`) is written too, with tQc: it ends the string it is in. The single characters are
always written, so with no tokenizer the table is those alone: what `entail run` and a
tokenizer of characters need, and what the file in the repository holds. A real tokenizer has
some hundred thousand such tokens, so its table is written to a copy (`--out`) that the
adapter is built from.

Between `# >>> text offers` and `# <<< text offers` it writes the offer of each character as
the next one of an answer, and of each token of two to OL letters and digits as the next
few (the model writes a string in tokens, not letters), and between `# >>> text stop` and `# <<< text stop` the rule that
ends an answer: no token that begins with a letter or a digit may be joined to it.
"""
import json
import re
import sys

ML = 16
OL = 4
CHARS = [chr(c) for c in range(32, 127) if chr(c) not in "\"'`"]
SHAPE = re.compile(r"[ -~]{1,%d}" % ML)
WORD = re.compile(r" ?[A-Za-z0-9]+")
CLOSED = re.compile(r"([!-~][ -~]{0,%d}?(?<![(\[{:=, ]))([\"'`])([.,!?;:)]*)" % (ML - 2))
OPENED = re.compile(r" ([\"'`])([ -~]{1,%d})" % (ML - 1))
MARKS = {'"': 1, "'": 2, "`": 3}


def quote(text):
    return '"' + text.replace("\\", "\\e").replace("{", "\\{").replace('"', "\\q") + '"'


def between(source, marks, lines):
    head, rest = source.split(marks[0], 1)
    _, tail = rest.split(marks[1], 1)
    return head + marks[0] + "\n" + "\n".join(lines) + "\n" + marks[1] + tail


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        at = args.index("--out")
        out = args[at + 1]
        del args[at:at + 2]
    program, tokenizers = args[0], args[1:]
    found, closed, opened = set(CHARS), set(), set()
    for path in tokenizers:
        vocab = json.load(open(path, encoding="utf-8"))["model"]["vocab"]
        for token in vocab:
            text = token.replace("\u0120", " ").replace("\u2581", " ")
            if SHAPE.fullmatch(text) and not any(q in text for q in "\"'`"):
                found.add(text)
            elif (m := CLOSED.fullmatch(text)) and not any(q in m.group(1) for q in "\"'`"):
                closed.add(text)
            elif (m := OPENED.fullmatch(text)) and not any(q in m.group(2) for q in "\"'`"):
                opened.add(text)
    table, stop = [], []
    for text in sorted(found, key=lambda t: (len(t), t)):
        says = ["xt = 1"]
        if WORD.fullmatch(text):
            says.append("xa = 1")
            if text[0] == " ":
                says.append("sp = 1")
        says.append(f"xn[{len(text)}] = 1")
        says += [f"xr[{i}] = {ord(c) - 31}" for i, c in enumerate(reversed(text))]
        table.append(f"token {quote(text)} means " + ", ".join(says))
        if text[0].isalnum():
            stop.append(quote(text))
    # characters and then a quotation mark: the last of a string, and its end
    for text in sorted(closed, key=lambda t: (len(t), t)):
        inside, mark, _ = CLOSED.fullmatch(text).groups()
        says = ["xt = 1", f"tQ{MARKS[mark]} = 1", "tQc = 1", f"xn[{len(inside)}] = 1"]
        says += [f"xr[{i}] = {ord(c) - 31}" for i, c in enumerate(reversed(inside))]
        table.append(f"token {quote(text)} means " + ", ".join(says))
    # a blank, a quotation mark and then characters: the first of a string
    for text in sorted(opened, key=lambda t: (len(t), t)):
        mark, inside = OPENED.fullmatch(text).groups()
        says = [f"tQ{MARKS[mark]} = 1", "tQo = 1", f"xn[{len(inside)}] = 1"]
        says += [f"xr[{i}] = {ord(c) - 31}" for i, c in enumerate(reversed(inside))]
        table.append(f"token {quote(text)} means " + ", ".join(says))
    several = [t for t in found if 2 <= len(t) <= OL and WORD.fullmatch(t)]
    several.sort(key=lambda t: (-len(t), t))
    offers = [f"state tk[{max(len(several), 1)}]"]
    for at, text in enumerate(several):
        spelled = ", ".join(f"ch[{j * 96 + ord(c) - 31}]" for j, c in enumerate(text))
        offers.append(f"entail tk[{at}] when gAny, {spelled}")
    offers.append("if SAY == 1")
    for c in CHARS:
        v = ord(c) - 31
        offers += [f"    emit {quote(c)} when o{m}[{v}]" for m in "SMOF"]
    offers.append("else")
    for at, text in enumerate(several):
        offers.append(f"    prefer {quote(text)} at ASK_T when tk[{at}]")
    for c in CHARS:
        v = ord(c) - 31
        offers += [f"    prefer {quote(c)} at ASK_S when oS[{v}]",
                   f"    prefer {quote(c)} at ASK_M when oM[{v}]",
                   f"    prefer {quote(c)} at ASK_F when oO[{v}]",
                   f"    prefer {quote(c)} at ASK_F when oF[{v}]"]
        if c.isalnum():
            offers.append(f"    prefer {quote(' ' + c)} at ASK_M when oM[{v}]")
    offers.append("end")
    rows = [", ".join(stop[i:i + 16]) for i in range(0, len(stop), 16)]
    rule = ["if SAY == 0", "    forbid " + ",\n           ".join(rows) + " when fin", "end"]
    source = open(program, encoding="utf-8").read()
    source = between(source, ("# >>> text tokens", "# <<< text tokens"), table)
    source = between(source, ("# >>> text offers", "# <<< text offers"), offers)
    source = between(source, ("# >>> text stop", "# <<< text stop"), rule)
    open(out or program, "w", encoding="utf-8", newline="\n").write(source)
    print(f"{len(table)} tokens spelled, {len(several)} offered whole, {len(stop)} that begin with a letter or a digit")


if __name__ == "__main__":
    main()
