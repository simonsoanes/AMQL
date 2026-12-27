# The Entail language

Reference for the language compiled by `amql-cli entail`. For why it exists, how
the weights stay exact and what it achieved on a real model, see
[entail.md](entail.md). The full worked program is
[`scripts/entail/mathematics.entail.txt`](../scripts/entail/mathematics.entail.txt).

An Entail program says what each token means, what follows from that, and what
token must come next. It has no runtime of its own: `compile` turns it into a
model, and from then on it is just weights.

## A first program

This program answers `7?` with `8`: the digit after the one before the `?`,
wrapping 9 round to 0.

```
program next_digit

# Input facts: what each token is.
state val, known, asked
for d in 0 to 9
    token "{d}" means val = d, known = 1
end
token "?" means asked = 1

# Sight: the token one place back.
state before, there
attend back 1
    before <- val
    there  <- known
end

# Consequences.
state ask, wrap, answer
entail ask when asked, there
entail wrap when before >= 9, ask
entail answer = before + 1 - 10*wrap when ask

# Output facts: the token that must come next.
state o[10]
for d in 0 to 9
    entail o[d] when answer == d, ask
    emit "{d}" when o[d]
end
```

Save it as `next-digit.entail.txt`, then:

```bash
amql-cli entail check next-digit.entail.txt
```

```bash
amql-cli entail run next-digit.entail.txt --expr " 9?"
```

`check` reports the size of the compiled model and `run` prints ` 9?0`. Note the
leading space: see [The start of the text](#the-start-of-the-text).

## Lexical rules

- A statement is one line. A line may break after a comma in a `state`, `token`
  or `when` list.
- `#` starts a comment that runs to the end of the line.
- Indentation means nothing; blocks close with `end`.
- Names are letters, digits and `_`, starting with a letter or `_`.
- Numbers are decimal, with an optional fraction: `9`, `0.5`.
- Strings are in double quotes. `\n` is a newline, `\t` a tab, `\r` a carriage return,
  `\q` a double quote, `\{` a literal brace and `\e` a backslash, for when one comes
  before a letter. There are no other escape sequences: `"\"` is one backslash.
- `{x}` inside a name or string is replaced by the value of the loop variable or
  `def` parameter `x`, or by a text constant: `token "{d}"`, `state {p}_carry[n]`,
  `emit phrase "{NOTE}"`. Number constants cannot be used this way.

Reserved words: `program const state scale let token means for in to if else end
def call attend back by entail when not emit only forbid vote sum min floor`.
`len code find hex matches count` are functions only when a bracket follows them, and
`for token NAME matching` is a token loop only in that shape, so a state may still be called
`code` or a loop variable `token`.
`carry` starts a carry statement only when a name follows it, so a state may still be
called `carry`. Likewise `prefer` and `decide` start an output only when a quoted token
follows them.

## Expressions

An expression is a *linear form*: a constant plus lanes multiplied by constants.

| Form | Meaning |
|---|---|
| `a + b`, `a - b`, `-a` | sum, difference, negation |
| `3 * a`, `a * 3` | scaling; one side must be constant |
| `a / 2` | scaling; the divisor must be constant |
| `2 ^ k` | power, of constants only |
| `(sum i in 0 to n-1 : 10^i * d[i])` | sum over a range; the brackets are required |
| `min(a, b)`, `floor(a)` | of constants only |
| `len(T)`, `code(T, i)`, `find(S, T, i)`, `hex(T)`, `hex(T, i)`, `matches(T, P)`, `count(P)` | numbers read from a text, see [Token loops](#token-loops-the-tokens-of-the-model-it-is-built-for) |
| `x`, `x[i]`, `x[i][j]` | a constant, loop variable, `let` or state |

A product of two states is refused, because it is not linear. Gate one by the
other instead, with `when`. Index expressions must be constant.

## Declarations

```
program NAME
```
Names the program. Optional.

```
const NAME = EXPR
const NAME = "TEXT"
```
A compile-time number, or a text. Constants are global, and assigning one again replaces it.
A text constant is used as `{NAME}` inside a quoted string, so a phrase a program says can be
set when it is built (`entail adapter --const NOTE="..."`) without editing the program.

```
state NAME, NAME[DIM], NAME[DIM][DIM] scale EXPR, ...
```
Declares interim facts. A state with dimensions is an array, indexed from 0. Each
element is one residual lane, allocated the first time it is used. Dimensions are
reused once a lane is dead, so a large program can compile to a narrow model.

`scale` is the raw value stored per unit of meaning. Use a power of two, and use
one for any state that holds large numbers: `state rem[9] scale 1/8192` holds a
remainder near 100,000 as a raw value near 12, keeping it clear of the norm's
exactness budget (see [Limits](#limits-a-program-must-respect)).

```
let NAME = EXPR
let NAME[I] = EXPR
```
A name for a linear form. It costs no weights: its value is substituted wherever
it is used. Its right-hand side is evaluated at this point, and `let`s are global.

```
token "TEXT", "TEXT" means LANE = VALUE, LANE = VALUE
```
What an input token is: the lanes its embedding row sets. Values are constants.
Tokens missing from a model's vocabulary are skipped and listed in the build
report, so one program can list spellings for several tokenizers.

## Generators

These run at compile time and leave nothing in the weights.

```
for VAR in FROM to TO
    ...
end
```
Both bounds are inclusive. If `FROM` is above `TO` the body does not run.

```
if LEFT OP RIGHT
    ...
else
    ...
end
```
A compile-time choice between constants. `OP` is one of `< > <= >= == !=`, and
`else` is optional. A value alone (`if matches(T, "x")`) holds unless it is 0. This is not a runtime branch: a condition on a state belongs
in `when`.

```
def NAME(P, Q)
    ...
end

call NAME(ARG, ARG)
```
A macro. A bare name that is not a number binds as a name, so a `def` can be told
which states to use; anything else binds as a number. Use `{p}` to build names from
a parameter:

```
def chain(p, n)
    state {p}_c[n + 1]
    ...
end
call chain(add, ADD)        # declares and defines add_c
```

## Token loops: the tokens of the model it is built for

A tokenizer joins characters as it likes: brackets as `((` or `})`, hexadecimal as `xDE`
or `ADB`, a word as ` strawberry`. A program that works on characters has to know what
every such token holds, and which tokens there are is the model's business, not the
program's. So a program says what *shape* of token it reads, and the compiler finds the
tokens of that shape in the vocabulary of the model the program is built for
(`entail adapter --tokenizer`, `entail graft --host`, and a server loading an adapter).
One program then serves every model, with no table written for any of them.

```
for token T matching "PATTERN" [longest first] [at I]
    ...
end
```
The body once for each token whose whole text `PATTERN` matches (a .NET regular expression).
`{T}` in a string or a name is the token's text, `T_1`, `T_2` … the text of each group
(`T_name` for a named group, empty for one that took no part) and `I` the token's place in
the order, from 0. The order is the shortest first, and by character code among tokens of one
length, or with `longest first` the longest first. Inside a pattern `{NAME}` is a constant
(number or text, and a text may itself name others), so a pattern can be written once:

```
const BRACKETS = "( ?)([`\q']?)([()\[\]\{}]{1,{K}})([`\q'?.,:;! \n]*)"
for token T matching "{BRACKETS}"
    token "{T}" means isB = 1, bn = len(T_3)
    for j in 1 to len(T_3)
        if find("([\{", T_3, j - 1)
            token "{T}" means o[j] = 1, to[j] = find("([\{", T_3, j - 1)
        else
            token "{T}" means c[j] = 1, tc[j] = find(")]}", T_3, j - 1)
        end
    end
end
```
A `{` that is not a name in braces (`{1,5}`) is left to the pattern, and `\{` is a literal
brace. A token declared again means more, so a body may say a token's lanes over several
`token` statements.

```
only matching "PATTERN", "PATTERN" when LANE
forbid matching "PATTERN" when LANE
```
`only` or `forbid` over every token one of the patterns matches.

The functions read a text: a quoted one, or `T`, a group or a text constant by name.

| Function | Value |
|---|---|
| `len(T)` | how many characters |
| `code(T, i)` | the code of character `i`, from 0; `-1` is the last |
| `find(S, T, i)` | where character `i` of `T` stands in `S`, from 1; 0 if it is not there |
| `hex(T)`, `hex(T, i)` | `T` read as hexadecimal digits, or its character `i` as one |
| `matches(T, P)` | 1 if pattern `P` matches all of `T`, else 0 |
| `count(P)` | how many tokens of the vocabulary `P` matches (to size a state) |

A `when` item may stand for several, one for each value of a variable, which is what a
condition on each character of a token needs:

```
entail tk[I] when gAny, for j in 0 to len(T) - 1: ch[j * 96 + code(T, j) - 31]
```

The vocabulary is the model's own pieces read as text: a byte-level piece as its bytes in
UTF-8, a SentencePiece one with `▁` as a blank, a byte-fallback piece (`<0x41>`) as the
character it stands for. The single printable characters are always in it, so with no model
(`entail run`, an empty model of characters) a loop still runs over those. Added tokens
(`<|im_start|>` and the like) are not: name those one by one.

## Attention

```
attend back K
    DEST <- EXPR
    DEST <- EXPR
end
```
One attention head. Each destination receives the value its expression has at the
token `K` places back, where `K` is a constant. The body may use `for` and `if`.

```
attend back by POINTER
    DEST <- EXPR
end
```
The same, with a computed distance. `POINTER` is a one-index state: if `POINTER[c]`
is set, the head looks `c` tokens back. At most one element may be set. If none is,
the head reads a blend of the context, so gate whatever consumes its result.

## Consequences

Each `entail` adds to its target. Several statements on one state sum, so exclusive
conditions read as "or", and a value under exclusive conditions as a case analysis.

```
entail Y when E >= C              # Y += 1 if the whole number E reaches C
entail Y when F, not G, E == C    # Y += 1 if every condition holds
entail Y = V when F, G            # Y += V if every condition holds
entail Y = V                      # Y += V, unconditionally
```

`V` is any linear form. A `when` list is a conjunction, and each item is one of:

| Item | Requires |
|---|---|
| `F`, `not F` | a form that is exactly 0 or 1 |
| `E >= C`, `E <= C`, `E > C`, `E < C` | a whole-number form `E` |
| `E == C` | a whole-number form `E` |

An `entail` with a value and no `when` adds the value unconditionally. It is rarely
needed, since `let` does the same thing for free.

A threshold inside a longer list costs one extra layer, because it needs a lane of
its own to be gated on. The same threshold asked twice shares that lane. A lone
threshold compiles directly, so to save depth in a chain, prefer
`entail fit when rem - k*b >= 0` to adding a redundant condition.

Thresholds regenerate their input: their output is exactly 0 or 1 even if the input
is slightly off. A chain of them therefore cannot accumulate noise.

## Output

```
emit "TEXT" when LANE
emit end when LANE
```
When the lane is set, that token must come next. `emit end` says the answer is over.
In an empty model it is an end-of-sequence token. In a host, where text simply goes
on, it forbids the program's other output tokens at that position (except a blank)
and the host says what comes next.

Where no output lane is set, the program says nothing. In a host, this is what
leaves the model's own prediction untouched.

```
emit phrase "TEXT" when LANE
```
A text of any length, said token after token. `entail adapter` spells TEXT the way the partner's
tokenizer cuts it. When the lane is set, the phrase's first token must come next, and then each
of its other tokens in turn. While a phrase is under way it outranks everything else the program
would say. Once its last token is written the program is free again, so the model goes on from
the phrase in its own words. If the text leaves the phrase, because another adapter's token won,
the rest of the phrase is dropped, not resumed later. The phrase's own tokens are read like any
others, so a phrase that holds a line break counts as one.
[`checkpoint.entail.txt`](../scripts/entail/reasoning/checkpoint.entail.txt) uses a phrase to
start a summary line in the reasoning. Only the sparse adapter says a phrase. `entail run` says
it whole as one token, and `compile`, `graft` and `adapter --dense` refuse it. A state may still
be called `phrase`: the word starts a phrase only when a quoted text follows it.

```
only "TEXT", "TEXT" when LANE
forbid "TEXT", "TEXT" when LANE
```
A mask rules tokens out without choosing one, so the host still decides what to say.
With the lane set, `only` lowers every token in the vocabulary but those listed, and
`forbid` lowers those listed. A list may break after any comma. `compile` refuses a mask,
which has no predictions to narrow, and `entail run` ignores one, so test a mask in a
graft. See `json.entail.txt`, which uses them to keep a text valid while it is written.

```
prefer "TEXT" at P when LANE
prefer "TEXT" at K times prior when LANE
decide "TEXT" at K times prior when LANE
```
A decision taken on the host's own evidence. The program says where the decision is
and how much evidence it needs. The host's model says how likely TEXT is. With the lane
set, `prefer` says TEXT if the host gives it a probability of at least `P`, and otherwise
leaves the choice to the host. `decide` does the same, and below the threshold it also
rules TEXT out, so the threshold settles the decision both ways.

`times prior` makes the threshold relative. The prior is the probability the host gives
TEXT at the same place in the same conversation with the latest message's content
replaced by "N/A". So `at 2 times prior` reads "if the latest message at least doubles
the model's inclination to say TEXT". The host measures the prior with one more prefill
of the blanked prompt, for ChatML templates (`ChatPrior` in `Amql.Inference`). It does
this only when an adapter asks for it. Without a prior, a relative `prefer` is silent.

Both forms need a host's probabilities, so both run only as adapters. `compile` and
`graft` refuse them, and `entail run` ignores them. A state may still be called
`prefer` or `decide`: the statement needs a quoted token after the word.
[`call-when-likely.entail.txt`](../scripts/entail/toolcall/call-when-likely.entail.txt)
uses `decide` for the tool-call decision. See
[entail-strategies.md](entail-strategies.md#calling-on-the-models-own-evidence).

```
vote "TEXT" by EXPRESSION
```
A soft output, for programs that describe a model before they replace it. Votes for
one token add up, and the token with the highest positive score is said, as a softmax
would choose. An `emit` that fires comes first. `entail decompile` writes votes, the
interpreter runs them, and `compile` and `graft` refuse them: a vote is what is left to
be refined into `emit`.

## Rules the compiler enforces

- **A state is written, then read.** Once anything has read a state it is closed,
  and writing to it again is an error. So a program is a dataflow graph, written
  in order, and it cannot contain a cycle.
- **States are declared.** Using an undeclared state, or an index outside its
  dimensions, is an error, reported with its line.
- **Forms stay linear.** See [Expressions](#expressions).

There are no layers in the language. The compiler places each statement at the
earliest layer its inputs allow, and depth follows from the longest chain of
dependencies. Attention at a layer runs before that layer's neurons.

## Compilation at a glance

| You write | You get |
|---|---|
| `token` | values in an embedding row |
| `state` | a residual dimension, for as long as the lane is live |
| `let`, `const`, `for`, `if`, `def`, `sum` | nothing |
| `attend back` | one query head, sharing a constant key and a value table |
| `E >= C`, `E <= C` and so on | two neurons |
| `E == C` | four neurons |
| a `when` list, or a value | two neurons, plus any thresholds it needs |
| `emit`, tied head (host) | one column of the embedding |
| `emit`, untied head (empty model) | one entry of an output row |
| `only`, `forbid` (host) | one column of the embedding, negative in the rows ruled out |

## Limits a program must respect

The compiler checks the structural limits. The numeric ones are the author's to
keep, and `entail run` will not reveal a breach, because the interpreter uses
doubles: test the compiled model too.

| Limit | Value |
|---|---|
| Heads per layer | 8 (4 per KV group); extra heads move to a later layer |
| Distinct values one KV group reads in a layer | 256 |
| Neurons per layer | 3584 by default (`--neurons-per-layer`); extra ones move later. A graft also spends neurons clearing dead lanes, so a program this wide needs a lower figure: `logic.entail.txt` uses 3200 |
| Largest whole number in a threshold | below 131072, for 24-bit exactness at gain 128 |
| Sum of squares of all raw lanes at one position | about 65536 × ballast dimensions |
| `scale` | a power of two |
| A `token` value in a graft | exact in bf16, so whole numbers up to 256 |

A host's embedding is bf16, so a larger value has to arrive in parts and be joined by a
`let`: see `lfh` and `lfl` in `chemistry.entail.txt`. Keep coefficients to values a float holds exactly. The two ramps of a threshold only
cancel exactly if they do, which is why the carry chain in the mathematics program
compares eight places at a time.

## Seeing further than a window

`attend back K` sees one fixed place, so a window costs a head per token. To carry a fact
over a long text, let each token combine with what lies 1 back, then 2, 4, 8 and so on.
Nine steps cover 512 tokens, with one head each. `json.entail.txt` does this for sums, such
as depth, and for "the latest value written", such as what stands open at each depth. A
marker that clears what came before makes the result start where a text starts.

## Reading a text of any length: `carry`

```
carry DEST from SOURCE
```
`DEST` starts every token holding `SOURCE`'s final value after the previous token, and
0 at the start of the text. Both are declared states, one element each; use `for` for
arrays. `DEST` may still be added to like any state, so a register that is kept, or
replaced, reads:

```
state best, last_best
carry last_best from best
entail best = last_best                                       # keep
entail best = val - last_best when hit, val - last_best >= 1  # or raise
```

A program built this way is a fold: each token updates a fixed set of lanes from the
ones before it, so it reads 64 bytes or 8 MB in the same memory.
[`scan.entail.txt`](../scripts/entail/scan.entail.txt) answers a question asked at the
start of a text from records anywhere in it, holding 2,640 bytes of state.

A fixed-depth transformer cannot do this: a lane's value at one token would have to be
read at the bottom of the next after it was written at the top. So `compile`, `graft`
and `adapter --dense` refuse a carry, while `entail run`, the sparse adapter and
`entail run --file`, which streams a text of any size, run one. In a model the same
operation is a recurrent layer, such as the Gated DeltaNet layers that make up 18 of
Qwen 3.5's 24: a decay of 1 keeps a value, and the delta rule replaces the value stored
under a key.

Since nothing but doubles runs a fold, a program with a `carry` or a `repeat` is compiled
for doubles: gated values at twice the gate level and thresholds at gain 1, which keeps a
whole number exact through a gate, and a comparison exact, up to 2^52. (The gain of 4
elsewhere is a noise margin for 32-bit weights, and costs two bits of that range.)

[`calculator.entail.txt`](../scripts/entail/calculator.entail.txt) is a fold of this
kind: a calculator's registers (the sum, the term, the pending operator and sign, a
stack of four open brackets) carried from token to token, so it answers
`3 * (2 + (4 - 1) * 5) - -2 =` or the fifth sum in a list where
`mathematics.entail.txt`, which looks back over a window, reads only the last two
numbers. Two of its devices are worth copying. A product of two held values is not
linear, so one value is taken apart into decimal digits by thresholds and each digit
gates the other value at its place; division is the same staircase run as long division.
And a tokenizer that joins marks (`((`, `))`, `)*(`) is met by running the machine's
step up to three times per token, as a `def` called with the state names before and
after.

It also shows why a program beside a model should `prefer` rather than `emit` where the
model may have a plan of its own. A model writing `3 * 6 - 14 =` often means to go on
`18 - 14 = 4`; told `4` there, it carries on mid-thought with `4 * 6 - 14`. So each token
of the answer is a preference, said only if the model gives it some probability itself:
the right digit of a sum the model is unsure of has that, and the answer in place of a
planned step does not. The program reads back what was actually written, goes on only
while it is the answer, and otherwise treats it as the start of the next expression.

[`calendar.entail.txt`](../scripts/entail/calendar.entail.txt) does the same for dates,
where the question and the answer are further apart. A date is read wherever it stands,
and what it implies (its weekday, its ISO week, the days to the date before it, the date
some days on) is kept in carried registers. The offer is tied to the text by one rule:
it stands while nothing but words has been written since the date, and any digit, month
or weekday the model writes of its own accord ends it. So a reply that is only
`Saturday`, or a sentence `June 6, 1959 fell on a`, gets the right day, and working that
begins `Step 1` or `January has 31 days` is left to the model. How low the probability
may be was measured, not guessed: where the model named the wrong weekday in a short
answer, the right one had between 0.1% and 30%, and where it was right, never under 2%.

[`programmer.entail.txt`](../scripts/entail/programmer.entail.txt) is the calculator for
the arithmetic that stands next to code: numbers in decimal, `0x` hexadecimal and `0b`
binary, the operators `& | ^ << >> ~` with `+ - *` and `%`, `N bytes after ADDRESS`, sizes
in `KiB`/`MiB`/`GiB`, the sum or XOR of a list of bytes, and one number asked for in
another base. Three things in it are worth copying. A tokenizer joins hexadecimal letters
as it pleases (`xDE`, `ADB`, ` FF`), so a [token loop](#token-loops-the-tokens-of-the-model-it-is-built-for)
finds every such token in the model's vocabulary, each with its length and value, and two
more offer the joined tokens: a model
that has written one letter gives the next letter no probability at all, because its
tokenizer would have joined them. A reply that starts with a number may be the question
written out again, so the first digit of the expression's first and last number is kept,
and only a number that starts otherwise is completed whatever the model thinks of each
digit. And anything not read exactly poisons the expression around it (an operator with
nothing to work on, a bracket that closes nothing, a `/`, a `0` with a word joined to
it), because the tail of a longer expression is itself a well-formed sum with a wrong
answer.

The same program does the arithmetic of GF(2^n), n up to 8, and that part is circuits, not
tables: the field's polynomial is an input like any other, read as `0x11B`, as
`x^8 + x^4 + x^3 + x + 1` or from the word AES. In a field `+` is XOR and a product is a
carry-less one, an AND a partial product and a parity a column. It is reduced by the rows
`x^k mod P`, each made from the one before by a shift and, where the degree bit comes up, an
XOR with P. Squaring is the even rows, the square root is n - 1 squarings and the inverse the
product of those squares (a^(2^n - 2)); both are checked by working back (the root squared,
the inverse times a), which is also what refuses a polynomial that makes no field. An
operation may come before its field or its polynomial (`0x57 * 0x83 mod 0x11B in GF(2^8)`),
so one that could be a field's is kept in a register until one arrives, or a few dozen tokens
pass. A larger field costs a wider circuit, not a longer table.

[`boolean.entail.txt`](../scripts/entail/boolean.entail.txt) reads a Boolean function as
its truth table, 4 to 256 bits into a shift register, and runs two butterflies over it. The
Walsh-Hadamard transform is sums and differences, which are linear, so all n stages are
`let`s and cost no neurons at all: each W(a) is one linear form over the table. Only what is
not linear costs anything: the largest |W(a)|, a tournament of comparisons n + 1 deep, for the
nonlinearity, and picking out the W(a) that was asked for. The Möbius transform is the same
butterfly over GF(2), one neuron an XOR, n layers for the algebraic normal form, and the
algebraic degree is read off its coefficients. A table shorter than the vector sits at the
bottom with zeros above it, and since a stage only hands values upward, the bottom of the
result is the transform of the smaller function: one circuit serves every n. The circuits read
a copy of the table that is zero except on the token that ends a table or names an `a`, so
they are at rest everywhere else and the adapter does not run them.

[`brackets.entail.txt`](../scripts/entail/brackets.entail.txt) is a stack machine: a run of
`( ) [ ] { }` pushes and pops the kinds of bracket on a stack 48 deep, and when the run ends
three things are kept, whether it was balanced, how deep it went and the stack itself, which
read from the top is what would close the string. The question's words pick one. A tokenizer
joins brackets (`((`, `)]}`, `}).`), and joins them to letters (`(a`, `[i`, `(self`), so the
machine takes up to five steps a token and a token loop says what each such token in the
model's vocabulary holds; letters, digits and `_` with no blank before them carry a run on,
so `(a[b{c` and `f(x[i]{key` are strings. Three rules keep it honest: a question that turns
the sense round (`unbalanced`, `invalid`, `not`) is left to the model, so is a text with two
strings in it, and a short piece with letters left open or wrong counts as a string of its
own, so code that blanks and commas cut (`foo(bar(1), [2, 3])`) is left alone too.

[`reverse.entail.txt`](../scripts/entail/reverse.entail.txt) writes a string backwards, and
shows what a program needs to work on characters when the model works in tokens. A token
loop gives it the spelling of every token of printable characters, some 120,000 for a large
tokenizer, as embedding rows: its length and its characters, last first. The string is a stack of characters with the last read
at the bottom cell, so a token pushes all its characters in one step and the stack read from
the top is the answer. The other direction matters as much. A model writes a string in the
tokens its tokenizer would cut it into and gives a lone letter next to no probability where
two letters make a token, so the program offers every token of two to four letters that
spells the next characters, the longest first, and a lone character after them; whichever the
model would have cut is the one that passes. It reads back what was written by comparing a
token's characters with the top of the stack as one number in base 128, six characters at a
time, so a token of any length is taken if it is right. Once a reply has begun with the
string's first characters the rest is asked for at a probability of 1e-200: the answer is
finished whatever the model thinks, which is what a reversal needs, because the model's own
next token is confidently wrong. A request is answered once: when the reply has said the whole
string the program is silent for the rest of it (an answer found while thinking is still said
in the reply), the string is given up when another's turn begins, and also when its answer is
read in the message itself, as in a conversation written out in one message. The table is written by nobody: the compiler expands the
loop over the vocabulary of the model the adapter is built for, in about a second and a half.

Ask the question before the text where you can. A fold that knows the question keeps one
answer. Asked afterwards, it has to keep the answer to every question it might be asked:
[`scan-index.entail.txt`](../scripts/entail/scan-index.entail.txt) keeps one register per
key, and with open questions that becomes the whole text, which is what attention keeps.

## Matching the text against itself: `repeat`

```
repeat DEST over N [times K] [within SCOPE]
forbid repeat N when LANE
```
`repeat` sets `DEST` to 1 at a token when the `N` tokens ending there have already been
written, in the same order, at least `K` times (1 by default) earlier in the text, and to 0
otherwise. `forbid repeat` is a mask: with `LANE` set, the token that followed the latest
earlier run of the last `N` tokens may not come next, so a text that has begun to copy
itself cannot go on copying. `N` and `K` are whole numbers from 1 to 4096.

With `within SCOPE`, only runs written at tokens where `SCOPE` is set count. Tokens outside it
take their place in the text but are neither matched nor remembered. `SCOPE` is read as the
token arrives, so it is a lane a token sets or one carried from the token before (`last_thinking`,
not `thinking`). A program's repeats share one record of the text, so they all name the same
scope or none. Without it, an agent's reasoning that quotes a file it has read three times
matches the file in the results, and stop-circling took that for circling and closed the
reasoning in the middle of the model's plan.

This is what an induction head computes, a match of the recent tokens against all those
before them. It is how a program notices that a model is going round in circles, which no
fixed-offset head can see. `K` separates the two kinds of repetition: quoting the question,
or restating a line once, is seen once or twice, while a loop comes round again and again.
[`stop-circling.entail.txt`](../scripts/entail/reasoning/stop-circling.entail.txt) closes a
reasoning block when the last 16 tokens have been written three times before inside it; see
[entail-reasoning.md](entail-reasoning.md).

Like `carry`, it reads the text token by token, so `entail run`, `entail run --file` and
the sparse adapter run it, and `compile`, `graft` and `adapter --dense` refuse it. Its memory
is not fixed: it keeps one id and one table entry per token for each run length named.

## Counting within a lane, and acting at a line break

No primitive is needed for "every N tokens of reasoning, at the next line break". A count that
restarts is a carry gated by the lane, and a line break is a token fact:

```
state since, last_since, last_mark, mark
carry last_since from since
carry last_mark from mark
entail since = last_since + 1 when thinking, not last_mark    # restarts after each mark
entail mark when since >= N, newline, thinking                # fires at the first break after N
emit phrase "{NOTE}" when mark
```

`since` keeps counting while it waits for the break, so the threshold holds until a break
comes. The mark resets it on the next token, which is the phrase's first token.
[`checkpoint.entail.txt`](../scripts/entail/reasoning/checkpoint.entail.txt) is the whole program.

## The start of the text

A head can only look back as far as the text goes. Past the start it finds the first
token, and softmax with RoPE cannot tell where the text began from inside a run of
identical tokens. So a program should treat what it sees past the start as harmless.
In `mathematics.entail.txt`, a first token that is not a digit simply ends the window,
while a number that opens the text looks too long and nothing is entailed. That is why
the examples here start with a space.

## Running a program

```bash
amql-cli entail check program.entail.txt --context 32768
```
Compiles, reports the size, and proves every head's attention margin over the context.

```bash
amql-cli entail run program.entail.txt --expr " 12+34="
```
Runs the meaning with no weights, one character per token, feeding each output back.
`--tokenizer <dir>` splits the text as that model would, and `--cases <file>` answers
each case, with `--report <json>` for the replies. This is the quick way to test a
program before grafting it. `--file <text>` streams a whole file through the program
in fixed memory, the rows its heads look back over and nothing more, and reports the
state it held: the way to run a `carry` program over megabytes.

```bash
amql-cli entail adapter program.entail.txt --tokenizer <partner-dir> --out adapter
```
Builds an adapter that runs beside a model without changing it. See
[entail-adapter.md](entail-adapter.md).

```bash
amql-cli entail compile program.entail.txt --out model
```
Writes a checkpoint for an empty model. Use `amql-cli encode` to make it a container.

```bash
amql-cli entail graft program.entail.txt --host qwen --out grafted
```
Writes a restructured copy of a Qwen3.5-family checkpoint.

```bash
amql-cli entail eval container --tokenizer dir --cases cases.jsonl --report out.json
```
Greedy-decodes JSONL cases of `{"category", "prompt", "answer"}`, with optional
`chat`, `first` and `max_tokens` fields. A case passes when the last number of the
reply (or the first, with `first`) equals `answer`. `--text <file>` also measures
next-token loss and records top-1 predictions, for comparing a model with its graft.
