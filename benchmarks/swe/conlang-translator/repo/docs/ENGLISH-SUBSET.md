# The English subset

The translator works on a small, fixed subset of English. `EnglishParser.Parse` reads a sentence of the
subset into a `Sentence` (`src/Ast.cs`) and throws `FormatException` for anything else; `EnglishWriter.Write`
writes a `Sentence` back. The subset is *canonical*: every `Sentence` has exactly one spelling, so
`Write(Parse(s))` is `s`, and `Write` is what `Translator.ToEnglish` must return. Both classes are finished
and are not part of the issue.

## Grammar

```
sentence    := statement | question
statement   := NP verb-group [NP] [evidential] "."
question    := auxiliary NP ["not"] base-verb [NP] [evidential] "?"
evidential  := ", reportedly" | ", apparently"

verb-group  := past-form | "did not" base-verb                      (past)
             | present-form | ("does" | "do") "not" base-verb       (present)
             | "will" ["not"] base-verb                              (future)
auxiliary   := "did" | "does" | "do" | "will"

NP          := pronoun
             | determiner [quantity] adjective* noun [relative]
determiner  := "the" | possessive-pronoun | possessor
possessor   := determiner [quantity] adjective* noun-with-'s        (no relative clause)
quantity    := "two" | a number from 3 to 215 in digits
relative    := "that" verb-group [NP]          (the head is the subject of the clause)
             | "that" NP verb-group             (the head is the object; the NP is the subject)
```

- The first letter of the sentence is a capital; everything else is lower case, except the pronoun `I`.
- A verb is followed by an object NP exactly when it is transitive in the lexicon.
- The present form is the third-person form (`sees`, `does`) when the subject is a singular noun, and the
  base form (`see`, `do`) otherwise (plural or dual nouns, numerals, and every pronoun). In a relative clause
  the subject is the head (first form) or the NP after "that" (second form).
- A noun is singular with no quantity and plural after a quantity; a plural noun with no quantity is a plain
  plural. The plural, past and third-person forms are in the lexicon (`EnglishPlural`, `EnglishPast`,
  `EnglishThird`).
- A possessor ends in `'s`, or in `'` alone when the noun form already ends in `s`: `the woman's`,
  `the 3 women's`, `the dogs'`, `my mother's friend's`.
- A relative clause belongs to the noun just before "that" (the head of the NP it ends), never to a
  possessor.
- No evidential means direct knowledge.

## Pronouns

| | subject | object | possessive |
|---|---|---|---|
| first singular | `I` | `me` | `my` |
| second | `you (singular)`, `you (dual)`, `you (plural)` | the same | `your (singular)`, `your (dual)`, `your (plural)` |
| first dual, with or without the listener | `we (dual inclusive)`, `we (dual exclusive)` | `us (dual inclusive)`, `us (dual exclusive)` | `our (dual inclusive)`, `our (dual exclusive)` |
| first plural, with or without the listener | `we (inclusive)`, `we (exclusive)` | `us (inclusive)`, `us (exclusive)` | `our (inclusive)`, `our (exclusive)` |

There are no third-person pronouns in the subset.

## The syntax tree

| English | tree |
|---|---|
| a pronoun | `NounPhrase.IsPronoun`, `Person`, `Number`. `Person.Inclusive` is the inclusive "we"; `Person.First` with `Dual` or `Plural` is the exclusive "we" |
| `the woman` / `the two women` / `the women` / `the 35 women` | `Number` `Singular` / `Dual` / `Plural` / `Plural` with `Numeral` 35 |
| adjectives | `Adjectives`, in the order written |
| `my`, `the king's` | `Possessor`: a pronoun phrase or a noun phrase |
| `that saw the dog` | `Relative` with `HeadIsSubject` true and `Other` the object (null for an intransitive verb) |
| `that the woman saw` | `Relative` with `HeadIsSubject` false and `Other` the subject |
| the sentence | `Subject`, `Verb` (base form), `Object`, `Tense`, `Negative`, `Evidential`, `Question` |

## Examples

```
The man sings.
The two old women did not see us (exclusive), reportedly.
Did the 35 old women see the 71 black dogs?
My mother's two small cats will not eat the wet fish, apparently.
The woman that the 3 dogs bit killed the wolf.
Will we (dual inclusive) not follow the wolf that bit our (exclusive) father's friend?
```
