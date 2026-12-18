"""Writes the table of bracket tokens into brackets.entail.txt.

  python make_bracket_tokens.py <program.entail.txt> <tokenizer.json> [<tokenizer.json> ...]

A tokenizer joins brackets as it likes: `([{}])` may be `([`, `{}`, `])`, and a string that
ends a sentence ends in `).` or `}?`. The program's stack machine takes one bracket a step,
so it has to be told what every such token holds. This script finds, in the tokenizers it is
given, each token that is one to K brackets ( ) [ ] { } with at most a blank or a quotation
mark in front and punctuation behind, and writes one `token` statement each between

    # >>> bracket tokens
    # <<< bracket tokens

o[j] or c[j] says the j-th bracket opens or closes, to[j] or tc[j] its kind (1 round, 2
square, 3 curly), bn how many there are, and bEnd that the token goes on after them, which
ends the string. Between `# >>> bracket stop` and `# <<< bracket stop` it writes the rule
that ends a run of closing brackets: no token of the table may follow it.
"""
import json
import re
import sys

K = 5
SHAPE = re.compile(r"( ?)([`\"']?)([()\[\]{}]{1,%d})([`\"'?.,:;! \n]*)" % K)
KIND = {"(": 1, ")": 1, "[": 2, "]": 2, "{": 3, "}": 3}


def quote(text):
    return '"' + text.replace("\\", "\\e").replace('"', "\\q").replace("\n", "\\n").replace("{", "\\{") + '"'


def between(source, marks, lines):
    head, rest = source.split(marks[0], 1)
    _, tail = rest.split(marks[1], 1)
    return head + marks[0] + "\n" + "\n".join(lines) + "\n" + marks[1] + tail


def main():
    program, tokenizers = sys.argv[1], sys.argv[2:]
    found = set("()[]{}")
    for path in tokenizers:
        vocab = json.load(open(path, encoding="utf-8"))["model"]["vocab"]
        for token in vocab:
            text = token.replace("\u0120", " ").replace("\u010a", "\n").replace("\u2581", " ")
            if SHAPE.fullmatch(text):
                found.add(text)
    table, stop = [], []
    for text in sorted(found, key=lambda t: (len(t), t)):
        blank, mark, brackets, rest = SHAPE.fullmatch(text).groups()
        says = ["isB = 1", f"bn = {len(brackets)}"] + (["bEnd = 1"] if rest.strip(" ") or rest.endswith(" ") else [])
        for j, b in enumerate(brackets, 1):
            says += [f"o[{j}] = 1", f"to[{j}] = {KIND[b]}"] if b in "([{" else [f"c[{j}] = 1", f"tc[{j}] = {KIND[b]}"]
        table.append(f"token {quote(text)} means " + ", ".join(says))
        stop.append(quote(text))
    source = open(program, encoding="utf-8").read()
    source = between(source, ("# >>> bracket tokens", "# <<< bracket tokens"), table)
    rows = [", ".join(stop[i:i + 12]) for i in range(0, len(stop), 12)]
    rule = ["if SAY == 0", "    forbid " + ",\n           ".join(rows) + " when cstop", "end"]
    source = between(source, ("# >>> bracket stop", "# <<< bracket stop"), rule)
    open(program, "w", encoding="utf-8", newline="\n").write(source)
    print(f"{len(table)} bracket tokens")


if __name__ == "__main__":
    main()
