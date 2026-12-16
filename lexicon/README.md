# The affective lexicon

A hand-built lexicon of Ancient Greek emotion words: 1,633 entries, 1,271 distinct
lemmas, 45 categories.

## Files

- `affective_lexicon.json`: `{category: {lemma: score}}`, the form the code reads.
- `affective_lexicon.csv`: the same data, one row per entry (`lemma, category, score`).

## Reading an entry

- **Lemma.** The dictionary headword, in lower case. Acute accents use the composed
  Unicode form (NFC), so compare against normalised text.
- **Category.** One of 45 English labels, from *admiration* to *worry*. The largest
  are *joy* (93 lemmas), *pain* (90) and *love* (73).
- **Score.** From −1.0 to +1.0. There are 808 positive and 825 negative entries and
  none at zero. The extremes are kept for what Greek culture held up as an ideal or
  condemned outright; ±0.9 and ±0.8 mark strong emotions that fall short of that.
  ὀδύνη, a piercing pain, is −1.0; ἄλγος, pain in general, is −0.9.

## Polysemy

A lemma can appear in several categories with different scores. 260 lemmas do, and
35 of them carry both a positive and a negative score.

| Lemma | Entries |
|---|---|
| αἰδώς | admiration +0.7 · moderation +0.6 · shame −0.6 |
| φόβος | fear −0.7 · wisdom +0.4 |
| πάθος | anxiety −0.6 · excitement +0.7 · pain −0.8 |
| θράσος | arrogance −0.7 · courage −0.3 |

The analysis keeps all of this: a lemma's score is the mean of its entries and its
profile is the list of its categories.

## Caveats

The lexicon is the work of one annotator and has not been validated by others. It
has no information about context, so it cannot tell which sense of a polysemous
lemma a passage uses.

Entries are matched against the lemmas of the corpus. 131 entries are adverbs in -ως
(κακῶς, ἡδέως): the treebanks and Stanza file an adverb under its adjective, so
these entries are not matched at present.

## Licence

Creative Commons Attribution 4.0 International. See `../LICENSE-DATA.md`.
