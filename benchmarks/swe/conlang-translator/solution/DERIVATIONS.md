# Hand derivations of hidden test sentences

Each sentence below was derived by hand from `docs/GRAMMAR.md` alone (morphemes, then harmony, then rules 1 to 7)
and compared with the string the reference implementation produced for the hidden tests. All agree.
`R1`..`R7` are the sandhi rules of section 4; `|` marks a boundary.

## 1. "You (plural) will not find us (dual exclusive), apparently." (PronounsAreOnlyMarkers)

- Future, transitive: the suffix is the subject (second plural), the prefix the object (first dual).
- `ki-` `nA-` `wele` `-Ush` `-ky` `-Om` `-Ath` `-Ar`.
- Harmony: stem `wele`, first vowel `e`: prefixes light: `ki` `ne`. `-Ush` after `e`: `ish`. `-Om` after `y`: `om`.
  `-Ath` after `o`: `ath`. `-Ar`: `ar`.
- R1: `wele|ish` gives `jish`; `ky|om` gives `wom`. R4: `ish|ky` both voiceless. Nothing else.
- `kinewelejishkywomathar`. Matches.

## 2. "The bad cats did not carry the two pots." (RootsThatDoNotLenite)

- Past, transitive: subject ergative and in the prefix; object bare and in the suffix.
- `vop` `-i` `-Ar` (class II, plural): `-Ar` skips `i`, sees `o`: `ar`. R1 `i|ar`: `war`. R3 at `vop|i` is blocked
  (`NoLenition`). `vopiwar`.
- `nup` `-Ar` `-Ok`: `nup` `ar` `ok`; R3 blocked at `nup|ar`. `nuparok`.
- `thuk` `-Uk`: `thuk` `uk`; R3 blocked. `thukuk`.
- `zhA-` `rU-` (class II plural) `bot` `-Ad` `-ky` `-At` `-Uk` (class III dual): harmony `zha` `ru` `bot` `ad` `ky`
  `at` `uk`. R1 `ky|at`: `wat`. R3: `bot|ad` blocked; `at|uk`: `ad`. R4 `ad|ky`: `at`.
- `zharubotatkywaduk`. Matches: `vopiwar nuparok thukuk zharubotatkywaduk`.

## 3. "The 100 small fishes swim, apparently." (NumeralsInBaseSix)

- 100 = 2*36 + 4*6 + 4: `ob` `-Ul` `ob` `gash` `zhak` `ruk` `-i` (class II).
- Harmony: `-Ul` after `o`: `ul`. R2 `ruk|i`: `ruch`. R4 `gash|zhak`: `gazh`. R6 `gazh|zhak`: the same consonant,
  not a stop: the final is deleted: `ga` `zhak`. `ob|gash` are both voiced: no change.
- `obulobgazhakruchi`.
- `rit` `-i` (no number: the noun is singular in form): R2: `richi`. `mezeg` bare: R7: `mezek`.
- `ghyz` `-Om` `-Ur` `-Ar` (class II plural): after `y`: `om`, `ur`, `ar`: `ghyzomurar`.
- Matches: `obulobgazhakruchi richi mezek ghyzomurar`.

## 4. "The 215 birds sing." (NumeralsInBaseSix)

- 215 = 5*36 + 5*6 + 5: `dhin` `-Ul` `dhin` `gash` `dhin` `ruk` `-i`.
- `-Ul` has only `i` to its left: `il`. R2 `ruk|i`: `ruch`. R4 `gash|dhin`: `gazh`. R5 does not apply (`n` before
  `g`, `r`, `i`).
- `dhinildhingazhdhinruchi`. `chiv` bare: R7: `chif`.
- `lir` `-Ur` `-Ar`: only `i` to the left of both: `ir`, `er`: `lirirer`.
- Matches: `dhinildhingazhdhinruchi chif lirirer`.

## 5. "The big white hunters see the two small red birds." (AdjectiveAgreement)

- Present: subject bare, object accusative; the prefix is the object, the suffix the subject.
- `akra` (class I stem of `gur`) `-On` `-Ar`: R1 `akra|on`: `won`: `akrawonar`. `elu` `-On` `-Ar`: `eluwonar`.
  `zhivan` `-Ar`: `zhivanar`.
- `rit` `-i` `-Uk`: `-Uk` has only `i` to its left: `ik`. R1 `i|ik`: `jik`. R2 `rit|i`: `rich`. `richijik`.
  `kez` `-i` `-Uk`: `kezhijik`.
- `chiv` `-Uk` `-Ab`: `ik`, `eb` (light: nothing but `i`). R3 `ik|eb`: `ig`. R7: `chivigep`.
- `ki-` `rU-` `zev` `-Os` `-Ar`: `ki` `ri` `zev` `es` `er`: `kirizeveser`.
- Matches: `akrawonar eluwonar zhivanar richijik kezhijik chivigep kirizeveser`.

## 6. "The river's song called the people's children." (NounPossessors)

- Past, transitive.
- `viri` `-Ozh`: only `i`: `ezh`. R1: `jezh`. R7: `virijesh`.
- `lejo` `-Uv` (possessor class IV singular) `-Ok`: `uv`, `ok`. R1 `lejo|uv`: `wuv`. `lejowuvok`.
- `kelv` (plural stem of `dhum`) `-Ozh`: `ezh`, R7: `kelvesh`.
- `nyk` `-Ar` `-Os` `-Ar` (possessor class I plural), bare: `ar` `os` `ar`. R3 `nyk|ar`: `nyg`. `nygarosar`.
- `vU-` (class IV singular: the song) `ishu` `-Ad` `-Os` `-Ar` (class I plural: the children): the first vowel of
  `ishu` that is not `i` is `u`: `vu`. `ad`, `os`, `ar`. R1 `vu|ishu`: `j`; `ishu|ad`: `w`. `vujishuwadosar`.
- Matches: `virijesh lejowuvok kelvesh nygarosar vujishuwadosar`.

## 7. "Will we (inclusive) not eat the meat?" (QuestionClitic)

- Future: the object is accusative and in the prefix; the subject (a pronoun) is the suffix.
- First word `dreb` `-Ab` `=mU`: `eb`, `mi` (after `e`). `m` is not an obstruent, so R4 does nothing; the `b` is
  not at the end of the word, so R7 does nothing. `drebebmi`.
- `vU-` `mat` `-Ush` `-ky` `-Ol` `-Ar`: `vu` `mat` `ush` `ky` `ol` `ar`. R1 `ky|ol`: `wol`. R3 `mat|ush`: `mad`.
  `vumadushkywolar`.
- Matches: `drebebmi vumadushkywolar`.

## 8. "The two bears will eat the fishes, reportedly." (EvidentialsAndNegation)

- `obak` `-Uk`: R3: `obaguk`. `mezeg` `-Ar` `-Ab`: `er`, `eb`, R7: `mezegerep`.
- `zhA-` `rU-` (class II plural: the fishes) `mat` `-Ush` `-she` `-Ur` `-Uk` (class II dual: the bears): harmony
  `zha` `ru` `mat` `ush` `she` `ir` `ik` (after the `e` of `-she`).
- R1 `she|ir`: `jir`. R3 `mat|ush`: `mad`. R6 `ush|she`: the same consonant `sh`, not a stop: the final is deleted:
  `u` `she`.
- `zharumadushejirik`. Matches: `obaguk mezegerep zharumadushejirik`.

## 9. "The two hunters that did not find the wet road followed the river that the old king feared." (RelativeClauseInsideErgativeArgument)

- Main clause past and transitive: the subject is ergative.
- Subject's relative clause: head is the clause's subject; the other argument, "the wet road", is the object of a
  past clause: bare. `zhup` `-A`: R3: `zhuba`. `aro`.
- Participle `tA-` (class III singular) `wele` `-Ad` `-ky` `-ith`: `te` `wele` `ed` `ky` `ith`. R1 `wele|ed`: `jed`;
  `ky|ith`: `jith`. R4 `ed|ky`: `et`. `tewelejetkyjith`.
- Head `zhivan` `-Uk` `-Ok`: `uk` `ok`, R3: `zhivanugok`.
- Object's relative clause: head is the clause's object; the other argument, "the old king", is the subject of a
  past clause: ergative. `mor` `-On`: `moron`. `akhy` `-Ok`: R1: `akhywok`.
- Participle `sO-` `jid` `-Ad` `-Akh`: the stem has no vowel but `i`: prefix light `se`; `-Ad` skips the `i` and
  sees the `e` of the prefix: `ed`; `ekh`. `sejidedekh`. Head `viri`, bare.
- Verb `ki-` `sO-` (class I dual) `arg` `-Ad` `-Uv` (class IV): `ki` `so` `arg` `ad` `uv`. R1 `so|arg`: `warg`. R7:
  `kisowargaduf`.
- Matches: `zhuba aro tewelejetkyjith zhivanugok moron akhywok sejidedekh viri kisowargaduf`.

## 10. "Did the hunter's 23 strong friends that came not break the door that you (plural) made, reportedly?" (QuestionsWithRelativeClauses)

- Subject phrase order: relative clause, possessor phrase, numeral, adjective, noun.
- Participle `dak` (past stem of `ine`) `-Ad` `-ith`, first word, so `=mU`: `dak` `ad` `ith` `mu` (skips `i`, sees
  `a`). R2 `ad|ith`: `azh`. R3 `dak|ad`: `dag`. `dagazhithmu`.
- `zhivan` `-Ozh`: R7: `zhivanosh`.
- 23 = 3*6 + 5: `dhin` `-Ul` `mev` `gash` `-On`: `il`, `on` (after `a`): `dhinilmevgashon`. `takh` `-On`: `takhon`.
- `lin` (singular form) `-Os` (possessor class I singular) `-Ok` (ergative): `es`, `ek`: `linesek`.
- Object's relative clause: the other argument is the pronoun "you (plural)": no word. Participle `zhA-` `thA-`
  `pury` `-Ad` `-Akh`: `zha` `tha` `pury` `ad` `akh`. R1 `pury|ad`: `wad`. `zhathapurywadakh`. Head `evik`, bare.
- Verb `zhA-` `sO-` (class I plural: a phrase with a numeral is plural) `tezh` `-Ad` `-ky` `-she` `-At`: `zhe` `se`
  `tezh` `ed` `ky` `she` `et`. R1 `she|et`: `jet`. R4 `ed|ky`: `et`. `zhesetezhetkyshejet`.
- Matches: `dagazhithmu zhivanosh dhinilmevgashon takhon linesek zhathapurywadakh evik zhesetezhetkyshejet`.

## 11. "The 35 hungry wolves that our (dual exclusive) enemy's two black dogs did not follow will not eat my father's 71 small fishes, apparently." (EverythingAtOnce)

- Main clause future: subject bare, object accusative; prefix = object, suffix = subject.
- Relative clause on the subject: head is the object; the other argument is the subject of a past clause: ergative.
  - `gozh` `-Un` `-Uk` `-Ozh`: `un` `uk` `ozh`. R3 `uk|ozh`: `ug`. R7: `gozhunugosh`.
  - `nyth` `-i` `-Uk`: `-Uk` skips `i`, sees `y`: `uk`. R1: `wuk`. `nythiwuk`.
  - `rekh` `-Uk` `-Os` `-Ok`: `ik` `es` `ek`. R2 does not touch `kh`. R3 `ik|es`: `ig`. `rekhigesek`.
  - Participle `ki-` `rU-` (class II dual) `arg` `-Ad` `-ky` `-Akh`: `ki` `ru` `arg` `ad` `ky` `akh`. R1 `ru|arg`:
    `warg`; `ky|akh`: `wakh`. R4: `at`. `kiruwargatkywakh`.
- 35: `dhin` `-Ul` `dhin` `gash` `-i`: `dhinildhingashi`. `mek` `-i`: R2: `mechi`. `urg`: R7: `urk`.
- `toruk` `-Un` `-Ozh`: R3 `toruk|un`: `torug`. R7: `torugunosh`.
- 71 = 36 + 5*6 + 5: `dhin` `-Ul` `dhin` `gash` `ruk` `-i`: R2: `dhinildhingashruchi`. `richi`.
- `mezeg` `-Os` `-Ab`: `es` `eb`, R7: `mezegesep`.
- Verb `zhA-` `rU-` `mat` `-Ush` `-ky` `-Om` `-Ur` `-Ar`: `zha` `ru` `mat` `ush` `ky` `om` `ur` `ar`. R1: `wom`. R3:
  `mad`. `zharumadushkywomurar`.
- Matches: `gozhunugosh nythiwuk rekhigesek kiruwargatkywakh dhinildhingashi mechi urk torugunosh
  dhinildhingashruchi richi mezegesep zharumadushkywomurar`.

## 12. "The 3 kings' mothers did not know the two wise children's names, apparently." (EverythingAtOnce)

- Past, transitive, negative: stem `thab`.
- `mev` `-On`: `meven`. `akhy` `-Ozh`: R1, R7: `akhywosh`.
- `emed` `-Ar` `-Os` `-Ar` (possessor plural, because of the numeral) `-Ok`: `er` `es` `er` `ek`: `emedereserek`.
- `jith` `-On` `-Uk`: only `i`: `en`; then `ik`: `jithenik`. `nyk` `-Uk` `-Ozh`: R3 twice, R7: `nygugosh`.
- `iz` `-Ar` `-Os` `-Uk` (possessor class I dual), bare: `er` `es` `ik`. R2 `es|ik`: `esh`. `izereshik`.
- Verb `zhA-` `sO-` `thab` `-Ad` `-ky` `-Om` `-Uv` `-Ar`: `zha` `so` `thab` `ad` `ky` `om` `uv` `ar`. R1: `wom`. R4:
  `at`. `zhasothabatkywomuvar`.
- Matches: `meven akhywosh emedereserek jithenik nygugosh izereshik zhasothabatkywomuvar`.

## 13. "The child did not know me." (IrregularVerbStems)

- `nyk` `-Ok`: R3: `nygok`. `sO-` `thab` `-Ad` `-ky` `-Un`: `so` `thab` `ad` `ky` `un`. R1: `wun`. R4: `at`.
- `nygok sothabatkywun`. Matches.

## 14. `zhathakunatkywomunar` to English (ReadsPronounsFromMarkers)

- Sounds: `zh a th a k u n a t k y w o m u n a r`.
- `zha` `tha`: P-series plural, second person. `kun`: "hear" (transitive). `at`: `-Ad` before `ky` (R4): past.
  `ky`: negative. `wom`: `-Om` after R1: inferred. `un` `ar`: S-series first person plural (exclusive).
- Past and transitive: the prefix is the subject, the suffix the object.
- "You (plural) did not hear us (exclusive), apparently." Matches.

## 15. `pavuwun dhine jekhethep zhatabotkywaduk` to English (ReadsPossessors)

- `pavu` (dual stem of `pam`) + `wun` (`-Un` after R1): "my two hands", bare.
- `dhin` + `e` (`-A`, class III): the numeral 5.
- `jekh` + `eth` (`-Ath`, possessor second singular) + `ep` (`-Ab` after R7): "your (singular) ... spear",
  accusative, singular in form after the numeral.
- `zha` `ta`: P-series, plural, third person class III (the 5 spears). `bot`: "carry". No tense suffix: present.
  `ky`: negative. `wad` `uk`: `-At` `-Uk` after R1 and R3: third person class III dual (the two hands).
- Present: the suffix is the subject, the prefix the object.
- "My two hands do not carry your (singular) 5 spears." Matches.
