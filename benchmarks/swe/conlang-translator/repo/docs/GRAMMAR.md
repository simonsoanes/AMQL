# Ormesh: reference grammar

Ormesh is a constructed language. This document is its complete description: every form the translator must
produce follows from the rules here and the roots in `src/Lexicon.cs`. Nothing else is needed, and nothing
may be guessed from other languages.

The rules are applied in a fixed order:

1. choose the words of the sentence and their order (sections 10 and 11);
2. for each word, list its morphemes in order (sections 5 to 9);
3. apply vowel harmony to the word (section 3);
4. apply the seven sandhi rules to the word, in their order (section 4).

Section 12 defines the two functions of the translator and their exact output. Section 13 has complete worked
sentences.

## 1. Sounds and spelling

Ormesh is written in lower-case ASCII letters. A written word is a sequence of *sounds*. Each sound is one
letter, except the seven digraphs, which are one sound each:

| | sounds |
|---|---|
| vowels | `a e i o u y` |
| voiceless stops | `p t k` |
| voiced stops | `b d g` |
| voiceless fricatives | `f s sh th kh` |
| voiced fricatives | `v z zh dh gh` |
| affricate (voiceless) | `ch` |
| sonorants | `m n l r j w` |

- The letter `h` is never a sound of its own: it only occurs as the second letter of a digraph
  (`sh zh th dh kh gh ch`), and a consonant letter followed by `h` is always a digraph. The letter `c` only
  occurs in `ch`. So a word splits into sounds in exactly one way: `zhaghgash` is `zh a gh g a sh`.
- `y` is a vowel. `j` and `w` are consonants (glides).
- *Obstruents* are the stops, the fricatives and `ch`. The voiceless/voiced pairs are
  `p/b`, `t/d`, `k/g`, `f/v`, `s/z`, `sh/zh`, `th/dh`, `kh/gh`. `ch` is voiceless and has no voiced partner.
- Every rule below works on sounds, never on letters: the last sound of `rekh` is `kh`, not `h`.

## 2. Morphemes and notation

A word is a sequence of morphemes: optional prefixes, one stem (a root from the lexicon, or one of its
irregular stems; a numeral is a compound of several roots), then suffixes. In this document:

- a prefix is written with a following hyphen (`nA-`), a suffix with a leading hyphen (`-Ad`), a clitic with
  `=` (`=mU`);
- the capital letters `A`, `O` and `U` inside prefixes, suffixes and the clitic are *harmonising vowels*;
  section 3 says which lower-case vowel each becomes. Lower-case vowels are written as they are. Roots and
  stems in the lexicon contain no harmonising vowels;
- a morpheme with no form ("zero") adds nothing to the word and is not a morpheme for the rules: the morphemes
  on either side of it are neighbours.

A *boundary* is the place between two neighbouring morphemes of the same word. The *lexicon form* of a root is
its underlying form; what is written is the result of the rules (the root `emed` "mother" alone is written
`emet`).

## 3. Vowel harmony

Vowels are *dark* (`a o u y`), *light* (`e`) or *transparent* (`i`).

| harmonising vowel | after a dark vowel | after a light vowel |
|---|---|---|
| `A` | `a` | `e` |
| `O` | `o` | `e` |
| `U` | `u` | `i` |

**Suffixes, the clitic, and the later members of a numeral compound.** Work from left to right through the
word. Each harmonising vowel looks at the nearest vowel to its left in the word, skipping every `i`: if that
vowel is `a`, `o`, `u` or `y` the harmonising vowel takes its dark value, if it is `e` its light value. If
there is no such vowel (everything to its left is `i` or a consonant) it takes its light value. Vowels that
have already been harmonised count as what they became, and a `U` that became `i` is skipped like any other
`i`. Vowels of prefixes count too.

- `zev` + `-Un` is `zev` + `in` (after `e`); `kun` + `-Un` is `kun` + `un`.
- `i` is transparent: `ogil` + `-Un` is `ogil` + `un` (the `i` is skipped, `o` decides), and `jid` + `-Un`
  is `jid` + `in` (no vowel but `i`: light).
- Fixed vowels in suffixes decide for what follows. `-ky` (negative) has a dark `y`: `zev` + `-ky` + `-Un`
  is `zev` + `ky` + `un`. `-she` (reported) has a light `e`: `kun` + `-she` + `-Ath` is `kun` + `she` + `eth`.
- `zev` + `-Ad` + `-ky` + `-Om` + `-Un` is `zev` + `ed` + `ky` + `om` + `un`.

**Prefixes.** Every harmonising vowel of every prefix of a word takes the value decided by the first vowel of
the stem that is not `i`: dark if it is `a`, `o`, `u` or `y`, light if it is `e`, and light if the stem has
no vowel other than `i`. The stem is the root or irregular stem actually used in the word.

- `nA-` + `zev` is `ne` + `zev`; `nA-` + `kun` is `na` + `kun`; `nA-` + `jid` is `ne` + `jid`;
  `nA-` + `ishu` is `na` + `ishu` (the first vowel that is not `i` is `u`).

Harmony is applied to the whole word before any sandhi rule.

## 4. Sandhi

After harmony, seven rules are applied to the word, in this order. Each rule is applied at every boundary of
the word (from left to right) before the next rule starts. Rules 1 to 6 look only at the last sound of the
morpheme on the left of a boundary (the *final*) and the first sound of the morpheme on the right (the
*initial*); rule 3 also looks at the sound before the final. A later rule sees the result of the earlier
ones. Rule 7 looks at the end of the word.

**Rule 1, hiatus.** If the final and the initial are both vowels, a glide is inserted between them: `j` when
the initial is `e` or `i`, `w` when it is `a`, `o`, `u` or `y`. Nothing else changes at that boundary.

- `upe` + `et` is `upejet`; `aro` + `ab` is `arowab` (rule 7 then gives `arowap`); `elu` + `i` is `eluji`;
  `neve` + `er` is `nevejer`; `ne` + `ine` + `es` is `nejinejes`.

**Rule 2, palatalisation.** If the initial is `i`, a final `t` or `k` becomes `ch`, a final `d`, `g` or `z`
becomes `zh`, and a final `s` becomes `sh`.

- `rit` + `i` is `richi`; `selit` + `ik` is `selichik`; `kez` + `i` is `kezhi`; `kes` + `in` is `keshin`;
  `mek` + `i` is `mechi`; `emed` + `in` is `emezhin`.

**Rule 3, lenition.** If the final is `p`, `t` or `k`, the sound before it in its morpheme is a vowel, and
the initial is a vowel, the final becomes `b`, `d` or `g`. A root marked `NoLenition` in the lexicon is never
changed by this rule (the mark concerns only that root itself in its lexicon form, and only this rule).

- `mat` + `at` is `madat`; `selit` + `ek` is `selidek`; `toruk` + `ar` is `torugar`.
- No vowel before the final: `gelt` + `es` is `geltes`; `mokt` + `ar` is `moktar`.
- `NoLenition`: `nup` + `ar` is `nupar`; `bot` + `ath` is `botath`.
- Rule 2 comes first, so `selit` + `ik` is `selichik`, not `selidik`.

**Rule 4, voicing assimilation.** If the final and the initial are both obstruents, the final takes the
voicing of the initial: it becomes its voiced partner before a voiced initial and its voiceless partner
before a voiceless initial (`ch` is voiceless). A final `ch` stays `ch`.

- `zev` + `ky` is `zefky`; `tezh` + `ky` is `teshky`; `rebed` + `ky` is `rebetky`; `gash` + `dhin` is
  `gazhdhin`; `mat` + `ky` is `matky` (nothing to do).

**Rule 5, nasal assimilation.** A final `n` becomes `m` when the initial is `p`, `b` or `m`.

**Rule 6, identical consonants.** If, after rules 4 and 5, the final and the initial are the same consonant:
a final stop becomes the fricative of the same voicing (`p` to `f`, `t` to `th`, `k` to `kh`, `b` to `v`,
`d` to `dh`, `g` to `gh`); any other final is deleted.

- `chak` + `ky` is `chakhky`; `zhak` + `gash` is `zhaggash` by rule 4, then `zhaghgash`.
- `zhivan` + `mu` is `zhivammu` by rule 5, then `zhivamu`.

**Rule 7, final devoicing.** If the last sound of the word is a voiced obstruent, it becomes its voiceless
partner. This applies to roots and suffixes alike, and only to the very end of the written word (so not to
the host of a clitic).

- `emed` is written `emet`, `tab` is `tap`, `ghyz` is `ghys`, `gozh` is `gosh`, `ludh` is `luth`, `urg` is
  `urk`; `zev` + `iv` is `zevif`; but `mezeg` + `eb` + `mi` is `mezegebmi`.

A longer example. `mat` "eat" + `-Ad` + `-At` + `-Uk`: harmony gives `mat` + `ad` + `at` + `uk`; rule 3
changes all three boundaries: `madaduk`. With `sut` "sleep" + `-Ad` + `-ith`: harmony `sut` + `ad` + `ith`;
rule 2 gives `sut` + `azh` + `ith`, rule 3 `sud` + `azh` + `ith`: `sudazhith`.

## 5. Nouns

Every noun root belongs to one of four *classes*, I to IV (`NounClass` 1 to 4 in the lexicon). The class
cannot be predicted from the meaning; always read it from the lexicon.

A noun is: **stem, number, possessor, case**, in that order.

**Number.** Singular: nothing. Dual: `-Uk`. Plural: `-Ar`.

- If the root has a `DualStem`, the dual is that stem with no number suffix; if it has a `PluralStem`, the
  plural is that stem with no number suffix. The other numbers of such a root are regular.
  `pam` "hand": dual `pavu`, plural `pam` + `-Ar`. `dhum` "person": dual `dhum` + `-Uk`, plural `kelv`.
- A noun counted by a numeral (section 8) is in its **singular** form. The phrase still counts as plural
  for everything that agrees with it (section 6).
- "two" is never a numeral word: it is the dual.

**Possessor.** A possessed noun carries the S-series marker (section 6) of its possessor, after the number
suffix and before the case suffix. See section 10 for the possessor phrase.

**Case.**

| case | suffix | use |
|---|---|---|
| bare | (none) | see section 9 |
| ergative | `-Ok` | see section 9 |
| accusative | `-Ab` | see section 9 |
| genitive | `-Ozh` | a possessor phrase |

Examples: `selit` + `-Ar` is `selider` "women"; `selit` + `-Uk` + `-Ok` is `selichigek` "two women
(ergative)"; `thuk` + `-Uk` is `thukuk` "two pots"; `pam` + `-Ar` + `-Un` + `-Ok` is `pamarunok` "my hands
(ergative)"; `tab` + `-Un` + `-Uk` + `-Ab` is `tabunugap` "our (dual exclusive) house (accusative)";
`pavu` + `-Ath` is `pavuwath` "your (singular) two hands".

## 6. Person, number and class markers

Verbs, participles and possessed nouns cross-reference a noun phrase or a pronoun with one of two series of
markers. What is cross-referenced has:

- a person: first, second, inclusive (first and second together: "we" including the listener; dual or plural
  only) or third. "We (exclusive)" is the first person in the dual or plural;
- a number: singular, dual or plural. A noun phrase with a numeral is plural; one with "two" is dual;
- for the third person, the class of the noun.

**S-series (suffixes).** A person marker followed by a number marker:

| person | marker | | number | marker |
|---|---|---|---|---|
| first | `-Un` | | singular | (none) |
| second | `-Ath` | | dual | `-Uk` |
| inclusive | `-Ol` | | plural | `-Ar` |
| third, class I | `-Os` | | | |
| third, class II | `-Ur` | | | |
| third, class III | `-At` | | | |
| third, class IV | `-Uv` | | | |

They are two morphemes: "we (exclusive)" is `-Un` + `-Ar`, "they two" of class III is `-At` + `-Uk`.

**P-series (prefixes).** A number marker followed by a person marker (number first), then the stem:

| number | marker | | person | marker |
|---|---|---|---|---|
| singular | (none) | | first | `nA-` |
| dual | `ki-` | | second | `thA-` |
| plural | `zhA-` | | inclusive | `lO-` |
| | | | third, class I | `sO-` |
| | | | third, class II | `rU-` |
| | | | third, class III | `tA-` |
| | | | third, class IV | `vU-` |

"We (exclusive)" is `zhA-` + `nA-`; "they two" of class I is `ki-` + `sO-`. With the stem `arg` and the
suffix `-Ur`: `ki-` + `sO-` + `arg` + `-Ur` is `kisowargur`.

## 7. Adjectives

An adjective is: **stem, class suffix, number**. It agrees with its noun in class and in the number of the
noun's *form* (so it has no number suffix when the noun is counted by a numeral, because the noun is then
singular in form). It takes no case and no possessor marker.

| class of the noun | suffix |
|---|---|
| I | `-On` |
| II | `-i` |
| III | `-A` |
| IV | `-Ogh` |

Number: singular nothing, dual `-Uk`, plural `-Ar` (after the class suffix).

If the adjective has a `ClassOneStem`, that stem replaces the root with class I nouns (the suffixes are still
added).

Examples: `gur` + `-i` is `guri` "big" (class II); `akra` + `-On` is `akrawon` "big" (class I);
`gur` + `-A` + `-Uk` is `gurawuk` (class III dual); `mor` + `-i` + `-Ar` is `moriwar` "old" (class II plural);
`rit` + `-On` + `-Ar` is `ridener` "small" (class I plural); `elu` + `-Ogh` is `eluwokh` "white" (class IV).

## 8. Numerals

Ormesh counts in base six. The numeral roots are the digits 1 to 5, 6 (`gash`) and 36 (`ruk`); see the
lexicon (`WordClass.Numeral`, `Value`). Numerals from 3 to 215 are used (1 is not expressed, 2 is the dual).

Write the number as `g*36 + s*6 + u` with `g`, `s` and `u` from 0 to 5. The numeral is **one word**, a
compound of these morphemes in this order (units first):

1. if `u` > 0: the digit root for `u`; and, if there is anything after it (`s` > 0 or `g` > 0), the linker
   `-Ul`;
2. if `s` > 0: the digit root for `s` unless `s` is 1, then `gash`;
3. if `g` > 0: the digit root for `g` unless `g` is 1, then `ruk`;
4. the class suffix of section 7 for the class of the counted noun.

Every root after the first, the linker and the class suffix are neighbours like any morphemes: harmony
applies to the linker and the class suffix (looking left), and all sandhi rules apply at every boundary of
the compound.

| number | morphemes | written (class) |
|---|---|---|
| 5 | `dhin` + class | `dhin` + `-A`: `dhine` (III) |
| 3 | `mev` + class | `meve` (III) |
| 11 = 6 + 5 | `dhin` `-Ul` `gash` | `dhinilgashon` (I) |
| 30 = 5*6 | `dhin` `gash` | `dhingashon` (I) |
| 35 = 5*6 + 5 | `dhin` `-Ul` `dhin` `gash` | `dhinildhingashi` (II) |
| 13 = 2*6 + 1 | `lu` `-Ul` `zhak` `gash` | `luwulzhaghgasha` (III) |
| 43 = 36 + 6 + 1 | `lu` `-Ul` `gash` `ruk` | `luwulgashrugokh` (IV) |
| 110 = 3*36 + 2 | `zhak` `-Ul` `mev` `ruk` | `zhagulmevruchi` (II) |
| 28 = 4*6 + 4 | `ob` `-Ul` `ob` `gash` | `obulobgashi` (II) |
| 108 = 3*36 | `mev` `ruk` | `mevrugon` (I) |
| 42 = 36 + 6 | `gash` `ruk` | `gashruchi` (II) |
| 72 = 2*36 | `zhak` `ruk` | `zhakruga` (III) |
| 214 = 5*36 + 5*6 + 4 | `ob` `-Ul` `dhin` `gash` `dhin` `ruk` | `obuldhingazhdhinrugokh` (IV) |

A numeral takes no number suffix and no case. The noun it counts is singular in form (section 5).

## 9. Verbs

A finite verb is one word:

**P-series prefix, stem, tense, negation, evidential, S-series suffix.**

**Stem.** The root, unless an irregular stem applies:

- if the verb is negated and the root has a `NegativeStem`, the stem is the `NegativeStem` (in every tense);
- otherwise, if the tense is past and the root has a `PastStem`, the stem is the `PastStem`;
- otherwise the root.

The tense and negation suffixes are added to irregular stems just as to roots.

**Tense.** Present: nothing. Past: `-Ad`. Future: `-Ush`.

**Negation.** Affirmative: nothing. Negative: `-ky`.

**Evidential.** Direct (the speaker's own knowledge; English has no marker): nothing. Reported
("reportedly"): `-she`. Inferred ("apparently"): `-Om`.

**Agreement and case: the split.** A verb with an object is *transitive* (`Transitive` in the lexicon); the
other verbs have only a subject. The case of the noun phrases and what the two agreement slots refer to
depend on the tense:

| | subject of an intransitive verb | subject of a transitive verb | object |
|---|---|---|---|
| **present and future**: case | bare | bare | accusative |
| **present and future**: agreement | S-series suffix | S-series suffix | P-series prefix |
| **past**: case | bare | ergative | bare |
| **past**: agreement | S-series suffix | P-series prefix | S-series suffix |

So in the present and future the suffix refers to the subject and the prefix to the object; in the past of a
transitive verb it is the other way round: the prefix refers to the subject and the suffix to the object.
An intransitive verb never has a prefix. A transitive verb always has both, whether its arguments are noun
phrases or pronouns.

Examples (`zev` "see", `selit` "woman" class I, `rekh` "dog" class II):

- "The woman sees the dog.": `selit rekhep rizeves`: `rekh` + `-Ab`; `rU-` + `zev` + `-Os`.
- "The woman saw the dog.": `selidek rekh sezevezhir`: `selit` + `-Ok`; `sO-` + `zev` + `-Ad` + `-Ur`
  (`sezev` + `ed` + `ir`, and rule 2 turns the `d` into `zh`).
- "I do not see you (singular), apparently.": `thA-` + `zev` + `-ky` + `-Om` + `-Un`: `thezefkywomun`.
- Irregular stems, `ol` "go" (`PastStem` `vesh`, `NegativeStem` `um`): "I go" `olun`; "I went"
  `vesh` + `-Ad` + `-Un`: `veshezhin`; "I do not go" `um` + `-ky` + `-Un`: `umkywun`; "I did not go"
  `um` + `-Ad` + `-ky` + `-Un`: `umatkywun` (the negative stem wins over the past stem).

## 10. Noun phrases, possession, relative clauses

**Pronouns are never words.** A pronoun that is the subject or object of a verb, the possessor of a noun, or
an argument inside a relative clause is expressed only by the marker that cross-references it. "We
(exclusive) did not see you (dual), reportedly." is the single word `zhenezevetkyshejethik`
(`zhA-` + `nA-` + `zev` + `-Ad` + `-ky` + `-she` + `-Ath` + `-Uk`).

**Order inside a noun phrase:**

1. the relative clause, if any;
2. the possessor phrase, if the possessor is a noun phrase;
3. the numeral, if any;
4. the adjectives, in the order they have in English;
5. the noun.

Only the noun carries the case of the phrase.

**Possession.** The possessed noun carries the S-series marker of the possessor (person, number, class). If
the possessor is a noun phrase, that phrase stands before the possessed noun's numeral and adjectives, and
its own noun is in the genitive. A possessor may itself be possessed. A possessor phrase never contains a
relative clause: a relative clause standing before a possessor phrase belongs to the possessed noun.

- "my dog": `rekh` + `-Un`: `rekhin`. "the dogs' house": `rekh` + `-Ar` + `-Ozh`, then `tab` + `-Ur` + `-Ar`:
  `rekheresh taburar`.
- "The hunter's hands broke the 13 red pots.": `zhivanosh pamarosok luwulzhaghgasha keze thuk
  zhetetezhededer`: `zhivan` + `-Ozh`; `pam` + `-Ar` + `-Os` + `-Ok` (plural, possessor of class I singular,
  ergative); the numeral, the adjective `kez` + `-A` and the noun `thuk` (singular form, bare);
  `zhA-` + `tA-` + `tezh` + `-Ad` + `-At` + `-Ar`.

**Relative clauses.** A relative clause stands before everything else in the noun phrase of its head and
ends in a *participle*. The clause has a verb, a tense, possibly a negation, and, if its verb is transitive,
one *other argument* besides the head: the object when the head is the clause's subject, the subject when
the head is the clause's object. The clause is:

1. the other argument, if it is a noun phrase (a full noun phrase with its own case; nothing if it is a
   pronoun);
2. the participle.

The participle is one word: **P-series prefix, stem, tense, negation, participle suffix.**

- The stem, tense and negation are exactly as for a finite verb (section 9), with the clause's own tense and
  negation. A participle has no evidential and no S-series suffix.
- The prefix is the P-series marker of the other argument, **whatever its role and whatever the tense**. An
  intransitive participle has no prefix.
- The participle suffix is `-ith` when the head is the subject of the clause, and `-Akh` when the head is
  the object of the clause.

The case of the other argument is the case it would have in a main clause of the clause's tense (the table
in section 9): an object is accusative in the present and future and bare in the past; a subject is bare in
the present and future and ergative in the past. The head noun takes the case of its role in the sentence
around it, not in the relative clause.

- "the woman that sees the dog": `rekhep rizevith selit` (`rekh` + `-Ab`; `rU-` + `zev` + `-ith`).
- "the woman that saw the dog": `rekh rizevezhith selit` (`rU-` + `zev` + `-Ad` + `-ith`).
- "the dog that the woman saw": `selidek sezevedekh rekh` (`selit` + `-Ok`; `sO-` + `zev` + `-Ad` + `-Akh`).
- "the dog that the woman sees": `selit sezevekh rekh`.
- "the dog that I will not follow": `nawargushkywakh rekh` (`nA-` + `arg` + `-Ush` + `-ky` + `-Akh`).
- "the dog that sleeps": `suchith rekh` (`sut` + `-ith`).

## 11. Sentences

**Order.** Subject phrase, object phrase, verb. The verb is always the last word. Pronoun arguments
contribute no word.

**Questions.** A yes/no question is the statement with the clitic `=mU` attached to the **first word** of the
sentence, whatever that word is (a noun, a numeral, an adjective, a participle, the first word of a relative
clause's other argument, or the verb itself when it is the only word). The clitic is written joined to its
host with nothing in between. It is the last morpheme of that word: it harmonises like a suffix, the sandhi
rules apply at its boundary like at any other, and rule 7 applies to the end of the word including the
clitic.

- "Does the hunter wait?": `zhivamu ebes` (`zhivan` + `=mU`). "Did my friend come?": `linimi dagados`
  (`lin` + `-Un` + `=mU`). "Did you (singular) sleep?": `sudadathmu`.

## 12. The translator

- `Translator.ToOrmesh(english)` takes a sentence of the English subset (`docs/ENGLISH-SUBSET.md`) and
  returns its Ormesh translation: the written words in order, separated by single spaces, lower case, with
  no punctuation and no space at either end. Each sentence of the subset has exactly one translation.
- `Translator.ToEnglish(ormesh)` takes such a translation and returns the English sentence: the one sentence
  `E` of the subset for which `ToOrmesh(E)` is the input, in the exact canonical spelling of
  `docs/ENGLISH-SUBSET.md` (what `EnglishWriter.Write` produces). It will only be called with Ormesh
  sentences that have exactly one such English sentence.

Things to keep in mind for `ToEnglish`: English "the" has no Ormesh word; pronouns must be recovered from
the markers; the tense decides which marker is the subject; a noun in singular form after a numeral is an
English plural.

## 13. Worked sentences

**"The two old women did not see us (exclusive), reportedly."** `moronuk selichigek kisezevetkyshejiner`

- Past and transitive: the subject is ergative and is cross-referenced by the prefix; the object (a
  pronoun, no word) by the suffix.
- `mor` + `-On` + `-Uk` (class I, dual): harmony `mor` `on` `uk`; no rule applies: `moronuk`.
- `selit` + `-Uk` + `-Ok`: harmony `selit` `ik` `ek` (`i` is skipped, `e` decides); rule 2: `selich` `ik`;
  rule 3: `ig` before `ek`: `selichigek`.
- `ki-` + `sO-` + `zev` + `-Ad` + `-ky` + `-she` + `-Un` + `-Ar`: harmony `ki` `se` `zev` `ed` `ky` `she` `in`
  `er`; rule 1: `she` `jin`; rule 4: `et` before `ky`: `kisezevetkyshejiner`.

**"Did the 35 old women see the 71 black dogs?"**
`dhinildhingashomu moron selidek dhinildhingashruchi nythi rekh zhesezevezhirer`

- `dhin` `-Ul` `dhin` `gash` + `-On` + `=mU` (first word): harmony `dhin` `il` `dhin` `gash` `on` `mu`; rule 5
  `om` before `mu`, rule 6 deletes it: `dhinildhingashomu`.
- `moron`: no number suffix, because the noun is singular in form. `selit` + `-Ok`: `selidek`.
- 71 = 36 + 5*6 + 5: `dhin` `-Ul` `dhin` `gash` `ruk` + `-i`: rule 2: `ruch` `i`.
- `nyth` + `-i`; `rekh` bare.
- `zhA-` + `sO-` + `zev` + `-Ad` + `-Ur` + `-Ar`: the prefix is the subject (class I, plural), the suffix the
  object (class II, plural): harmony `zhe` `se` `zev` `ed` `ir` `er`; rule 2: `ezh` before `ir`.

**"My mother's two small cats will not eat the wet fish, apparently."**
`emezhinesh richijik nupugos zhubi mezegep rumadushkywomuruk`

- Possessor phrase: `emed` + `-Un` + `-Ozh`: harmony `emed` `in` `ezh`; rule 2 `emezh` `in`; rule 7:
  `emezhinesh`.
- `rit` + `-i` + `-Uk`: harmony `rit` `i` `ik`; rule 1 `i` `jik`; rule 2 `rich` `i`: `richijik`.
- `nup` + `-Uk` + `-Os` (dual; possessor class I singular; bare because the tense is future): `nup` is
  `NoLenition`, the suffix `-Uk` is not: `nupugos`.
- `zhup` + `-i`: `zhubi`. `mezeg` + `-Ab`: `mezegep`.
- `rU-` + `mat` + `-Ush` + `-ky` + `-Om` + `-Ur` + `-Uk`: harmony `ru` `mat` `ush` `ky` `om` `ur` `uk`; rule 1
  `ky` `wom`; rule 3 `mad` `ush`: `rumadushkywomuruk`.

**"The woman that the 3 dogs bit killed the wolf."** `mevi rekhek zharuchagadakh selidek urk sodykhadur`

- The subject phrase is `selit` with a relative clause whose other argument, "the 3 dogs", is the clause's
  subject: past, so ergative (`rekh` + `-Ok`, singular form after the numeral `mev` + `-i`).
- Participle: `zhA-` + `rU-` (class II plural) + `chak` + `-Ad` + `-Akh`: `zharuchagadakh`.
- The head is the subject of a past transitive sentence: `selit` + `-Ok`. The object `urg` is bare: `urk`.
- `sO-` + `dykh` + `-Ad` + `-Ur`: `sodykhadur`.
