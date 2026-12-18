# Computational atlases of ancient affect

Lexicon-based sentiment analysis of Ancient Greek literature, genre by genre.

What does the emotional vocabulary of each Greek literary genre look like when it is
read at scale? This repository holds the code, the hand-built affective lexicon and
the results of a study that puts that question to a corpus of 30.8
million words, from Homer to the Byzantine historians.

The work started as the project for the Computational Linguistics course at the
University of Rome Tor Vergata (academic year 2024/25), under the title *Atlanti
computazionali del sentire antico. La letteratura greca riletta attraverso la
sentiment analysis*.

> **Status, December 2026: one more run to go.** These results come from a
> lemmatisation without Stanza's part-of-speech tagger, which the [Checks](#checks)
> show is worth adding, on the texts as downloaded and cleaned in 2025. Those texts
> turned out to have four faults (see [What changed](#what-changed-since-the-course-report),
> points 1, 6 and 7): the cleaning had deleted accented vowels from 21 of the 184 author
> files; where a source page left a paragraph open, the download took the text that
> followed it twice or more, so that about a third of the words of the 2025 texts
> repeat a stretch found earlier in the same file; Greek text written outside the
> paragraphs of a page was not taken; and the metrical codes of verse lines and the
> fragment labels were turned into pseudo-Greek words. The source site, poesialatina.it, went
> offline in late 2025, so the corpus is being built again from copies of its pages
> only, the Wayback Machine's and the site's own package of 2017
> (`atlas/archive_corpus.py --build raw`), which also leaves out editorial notes in
> Latin script (`fr.` had become φρ, lemmatised as φρίσσω). A review of the lemmas found
> that the tagger mislemmatises some frequent forms; their handling is being decided.
> The figures below will be replaced by those of the final run.

| | |
|---|---|
| **Corpus** | 30.8 million words · 184 author files · 22 literary genres · 8th century BCE to 12th century CE |
| **Lexicon** | 1,271 lemmas in 45 emotion categories, each scored from −1.0 to +1.0, compiled by hand |
| **Lemmatisation** | Stanza, preceded by a dictionary of 107,000 word forms from hand-annotated treebanks; on text it has not seen, it recognises 83% of the words whose lemma is in the lexicon |
| **Results** | 805,625 emotive occurrences; for every genre a mean score with its 95% confidence interval |

## Repository layout

| Path | Content |
|---|---|
| `atlas/` | The pipeline in four steps, `build_corpus.py`, `lemmatize.py`, `analyze.py`, `plots.py`; `archive_corpus.py`, which builds the corpus again from copies of the source pages (the Wayback Machine's, the site's package of 2017); three checks, `evaluate.py`, `audit.py` and `robustness.py`; and the helpers `cleaning.py`, `lexicon.py`, `treebanks.py` |
| `lexicon/` | The affective lexicon as JSON and CSV, with its own README |
| `corpus/` | `sources.csv`, the 1,993 source pages with author and genre; `genres.csv`, the English genre labels; a README on how the genres are named. The texts themselves are not in the repository |
| `results/` | Result tables (CSV), the record of the lemmatisation run, and figures |
| `notebooks/` | `final_run_2026.ipynb`, which runs every step on Google Colab with a GPU; and the original Colab notebook of 2025 that the pipeline was first written in |
| `tests/` | Checks of every step on small examples |

## Method

### 1. Corpus

The texts come from [poesialatina.it](http://www.poesialatina.it/), an open digital
library of Greek and Latin texts curated by Giuseppe Frappa. Authors whose works
survive in continuous form were preferred, because sentiment analysis needs context;
lyric poetry is included despite its fragmentary state because of its place in the
history of the expression of feeling.

Works are filed under 22 genres by function, form and intent rather than by a fixed
taxonomy, and a work that belongs to two traditions can be filed under both.
Plutarch's *Lives* are biography. Aristotle is split between philosophy (*Physics*,
*On the Soul*) and technical writing (*Poetics*, *Rhetoric*). Xenophon's
*Cyropaedia* is deliberately filed twice, under Philosophy and under Novel: it sets
out an ideal of rule and education through a fictionalised life of Cyrus that
anticipates the historical and philosophical novel, so its words count in both
genres. There is one text file per author and genre, which also suits stylometry and
topic modelling. [`corpus/README.md`](corpus/README.md) explains the English names of
the genres.

Cleaning (`atlas/cleaning.py`) lower-cases the text, removes brackets, line numbers
and critical signs, maps the Latin and Cyrillic look-alike letters left by OCR to
their Greek equivalents, brings the text to one Unicode normal form (NFC) and sets
punctuation off as separate tokens.

**Rebuilding from copies of the pages** (`atlas/archive_corpus.py --build raw`). The
site went offline before the texts could be downloaded again with the corrected
cleaning, so every author file is built again from copies of its pages only, with one
cleaning. For each page the script takes the Wayback Machine's copy (the one nearest to
18 November 2025, kept on the author's Drive in `data/pages/` with its date, so that the
corpus can be built again without the archive), or else the copy in the site's own
package of its Greek texts, published in October 2017 and kept by the Wayback Machine
(`testi.zip`, 1,901 pages). Of the copies of a page, the first that is the same version
as the 2025 text is used, else the closest one. The text of a page is read whole and
each piece once: every paragraph, as in 2025, but a paragraph that falls inside another
left open is no longer taken twice; and the Greek text outside the paragraphs, which
older pages keep in plain blocks and later pages in part as bare text, is taken in its
place, while headings, the catalogue fields of the page (author, title, edition, in
Latin), links and the centred headings of older pages are left out. Inside the paragraphs,
markup without any Greek letter gives way to a space: the metrical codes that the site puts
at the head of each line of lyric and dramatic verse, line numbers and notes in Latin; and
a paragraph without any Greek letter, such as a fragment label ("fr. 97"), is left out, and so
is a word in Latin script inside Greek text: references (fr. 366 K, FHG), Roman numerals and
sigla. A Greek word with a stray Latin look-alike letter keeps the cleaning's mapping to Greek.
A word divided between two lines of verse (βαρύ- / νοντ') is joined again. In papyri and
other damaged texts, a word that a lacuna cuts off or whose letters were not read is left out
(ἐπ[ before a gap, ]μον, τρ......), while a word restored by the editor is kept whole
(πο]ικιλόθρο[ν', δολ[όπλοκε). A page that writes
every final sigma as σ (in this corpus, Dionysius Thrax' *Ars grammatica* in the 2017
package) gets ς for it, except before an elision mark (ὅσ᾽ for ὅσα).

For the pages of which no copy of the site's page survives, the text comes from another
digital edition of the same work, where one is available, and is marked as such page by
page: Galen's from [First1KGreek](https://github.com/OpenGreekAndLatin/First1KGreek) (Kühn's
edition, 1821–1833; TEI files of the Open Greek and Latin Project) and three orations of
Aelius Aristides from [Perseus](https://github.com/PerseusDL/canonical-greekLit) (Dindorf's
edition, 1829), both CC BY-SA 4.0 and taken at a fixed commit (`corpus/other_editions.csv`,
which also records the book a page held). Headings and notes of these editions are left out,
and their apostrophes of elision are written as the site writes them ('). For about half of
Galen's works the poesialatina text was Kühn's too; for the others, the philosophical
treatises among them, it came from another edition or transcription, so the text now
differs in accents, punctuation and elisions. Thirteen of Galen's pages exist in neither collection and are left
out; two of the three orations of Aristides were missing from the 2025 texts as well.

The 2025 texts are not used as text: they serve to tell versions apart and to place each
page in its author file. Pages are compared in a form that ignores how the accents are
encoded, the vowels lost in 2025 and the spelling of the final sigma, by the share of
their 30-word blocks found in the 2025 file. A passage of the 2025 file that no copy
accounts for, mostly the pages of which no copy survives, is left out
(`--without-copy drop`, the setting of the final run) or kept as it was
(`--without-copy keep-2025`); either way it is listed. The reports are
`checks/raw_report.csv` (by file), `checks/raw_pages.csv` (by page: the copy used, its
date, the share of it found in the 2025 text, the words that were repeats in 2025 and
the words taken from outside the paragraphs) and `checks/raw_gaps.csv`; the text left
out is in `checks/raw_without_copy/`. An earlier mode of the same script
(`--build splice`) only corrected the 2025 texts where a copy reproduces them; it is
kept for comparison.

### 2. Lemmatisation

The cleaned texts are lemmatised with the Ancient Greek models of
[Stanza](https://stanfordnlp.github.io/stanza/) (version 1.15.1), in blocks
of 200 sentences to keep memory use flat. CLTK and greCy were tried first; Stanza was
the one that installed and loaded its models reliably in Colab. Three choices decide
how good the lemmas are, and `atlas/evaluate.py` measures each of them (see
[Checks](#checks)).

- **One encoding.** The text reaches Stanza in Unicode normal form NFC, the form of
  the treebank it was trained on.
- **Known forms first.** Stanza learnt its lemmas from a treebank of 160,000 words
  and is weak on forms it did not meet there. A dictionary is therefore consulted
  first: 107,000 word forms to which two hand-annotated treebanks, the Ancient Greek
  Dependency Treebank and Gorman's prose treebank, give the same lemma in at least
  95% of their occurrences. It resolved 77% of the words of the
  corpus; Stanza lemmatised the rest.
- **Part of speech.** Stanza can also tag the part of speech before lemmatising (`--with-pos`); this run did not use it.

### 3. Lexicon

The lexicon was not derived from an existing resource. Each lemma was chosen and
scored by hand from the dictionaries (Montanari's *Vocabolario della lingua greca*
and the TLG), across nouns, verbs, adjectives and adverbs.

- **Fine-grained categories.** 45 of them, with English labels: *melancholy*,
  *dejection* and *sadness* are kept apart.
- **Scores carry cultural weight, not only intensity.** φιλία (+1.0) ranks above
  ἔρως (+0.8) because it is a civic ideal; ἀνδρεία is +1.0 while θράσος, rashness,
  is −0.3 inside the same *courage* category.
- **Polysemy is kept, not resolved.** 260 lemmas sit in more than one category and 35
  of them have both positive and negative scores. αἰδώς is *admiration* (+0.7),
  *moderation* (+0.6) and *shame* (−0.6). Its score is the mean (+0.233) and its
  profile is the full list of categories.

See [`lexicon/README.md`](lexicon/README.md) for the format.

### 4. Analysis

`atlas/analyze.py` reads every genre twice:

- the **thermometer**: the mean lexicon score of all emotive lemmas found in the genre;
- the **map**: the 20 most frequent emotive lemmas of the genre, each with its
  emotional profile.

It also reports emotional density (emotive lemmas per 100 words) and the frequency
of every lemma and category in the whole corpus.

`atlas/robustness.py` then asks how much weight each genre score can bear. It gives
a 95% confidence interval, from 2,000 resamplings of blocks of about 1,000 words of
running text; an author-balanced mean, in which every author with at least 50
emotive occurrences counts the same; the range of the score when each author is left
out in turn; the single lemma that moves the score most; and the scores without the
most frequent lemmas of the corpus.

## Results

![Mean sentiment by literary genre](results/figures/mean_sentiment_by_genre.png)

| Genre | Authors | Words | Emotive lemmas | Per 100 words | Mean sentiment | 95% interval | Author-balanced |
|---|---:|---:|---:|---:|---:|:---:|---:|
| Choral lyric | 6 | 44,068 | 1,427 | 3.24 | +0.411 | +0.370 to +0.456 | +0.448 |
| Monody | 3 | 8,434 | 131 | 1.55 | +0.406 | +0.326 to +0.476 | +0.380 |
| Epistolography | 14 | 563,073 | 25,013 | 4.44 | +0.383 | +0.370 to +0.395 | +0.318 |
| Geography | 5 | 955,648 | 8,548 | 0.89 | +0.370 | +0.352 to +0.386 | +0.434 |
| Bucolic poetry | 3 | 23,718 | 782 | 3.30 | +0.316 | +0.202 to +0.426 | +0.213 |
| Gnomai and epigrams | 7 | 120,616 | 5,042 | 4.18 | +0.316 | +0.279 to +0.351 | +0.390 |
| Philosophy | 13 | 1,941,251 | 58,691 | 3.02 | +0.316 | +0.304 to +0.327 | +0.287 |
| Mythography and religion | 13 | 1,053,718 | 35,041 | 3.33 | +0.312 | +0.300 to +0.324 | +0.304 |
| Satire and parody | 5 | 312,779 | 13,159 | 4.21 | +0.307 | +0.290 to +0.324 | +0.336 |
| Biography and autobiography | 4 | 567,127 | 24,696 | 4.36 | +0.287 | +0.275 to +0.298 | +0.371 |
| Novel | 8 | 289,606 | 10,389 | 3.59 | +0.272 | +0.251 to +0.293 | +0.257 |
| Scholarship and miscellany | 14 | 13,284,829 | 328,107 | 2.47 | +0.265 | +0.260 to +0.269 | +0.238 |
| Historiography | 14 | 3,852,000 | 116,870 | 3.03 | +0.264 | +0.258 to +0.269 | +0.273 |
| Oratory | 19 | 1,745,163 | 64,265 | 3.68 | +0.244 | +0.235 to +0.253 | +0.246 |
| Comedy | 2 | 156,452 | 4,726 | 3.02 | +0.208 | +0.178 to +0.237 | +0.209 |
| Iambus | 4 | 9,283 | 213 | 2.29 | +0.199 | +0.108 to +0.286 | +0.202 |
| Scientific and technical writing | 22 | 4,995,291 | 76,556 | 1.53 | +0.196 | +0.188 to +0.205 | +0.248 |
| Elegy | 7 | 20,976 | 1,022 | 4.87 | +0.183 | +0.128 to +0.245 | +0.172 |
| Epic | 9 | 445,092 | 13,942 | 3.13 | +0.132 | +0.109 to +0.153 | +0.158 |
| Tragedy | 4 | 296,014 | 12,866 | 4.35 | +0.126 | +0.107 to +0.145 | +0.049 |
| Fable | 2 | 62,228 | 2,118 | 3.40 | +0.103 | +0.062 to +0.141 | +0.125 |
| Didactic epic | 6 | 72,149 | 2,021 | 2.80 | +0.085 | +0.023 to +0.144 | +0.085 |
| **Whole corpus** | **184** | **30,819,515** | **805,625** | **2.61** | | | |

What the figures show:

- **All genres score above zero.** The lexicon has about as many negative lemmas as
  positive ones (620 and 649), but the positive ones are the
  commoner words: they make up 70% of the occurrences found. The
  scores are best read against one another rather than against zero.
- **The order.** Choral lyric, monody, epistolography and geography stand at the top; epic, tragedy, fable and didactic epic at the bottom.
  Genres whose intervals overlap cannot be told apart. The intervals are widest for
  the short lyric genres (monody: 131 occurrences).
- **Common words with several senses.** δύναμις, κίνησις and φίλος make up 11% of all
  matches. All three are positive in the lexicon and are mostly used in senses it
  does not intend (see [Limitations](#limitations)). Without them every genre score
  falls, by 0.01 to 0.09, but the order of the genres hardly
  moves: Spearman's rank correlation with the full ranking is 0.95, and 0.97
  without the ten commonest lemmas.
- **Single authors.** Where authors differ, the author-balanced mean can depart from
  the genre mean. Bucolic poetry scores +0.316 as a whole and +0.213 when each author counts the same (Bion +0.209, Moschus +0.034, Theocritus +0.396). Biography and autobiography scores +0.287 as a whole and +0.371 when each author counts the same (Josephus +0.324, Plutarch +0.281, Porphyry +0.406, Xenophon +0.476).

![Emotional density by literary genre](results/figures/emotional_density_by_genre.png)

The tables are in `results/`: `genre_summary.csv`, `genre_robustness.csv`,
`author_summary.csv` (every author file), `top_lemmas_by_genre.csv`,
`emotive_lemma_frequencies.csv`, `category_frequencies.csv` and `corpus_stats.csv`
(words per author).

## Checks

A lexicon can only count the words whose lemma is right, so the lemmatiser is
checked in two ways.

**On text it has never seen** (`atlas/evaluate.py`). Fifteen files of Gorman's
treebank, 65,453 words from ten prose authors between Thucydides and Appian,
are kept out of the dictionary. Their text occurs in no other treebank, so Stanza was
not trained on it either. Each word is lemmatised and compared with the lemma the
treebank gives it; 1,966 of them have a lemma that is in the lexicon.
The configuration used for the results is in bold.

| Configuration | Correct lemmas | with ά έ ή ί ό ύ ώ ΐ ΰ | other words | Lexicon words recognised | Words wrongly matched to the lexicon |
|---|---:|---:|---:|---:|---:|
| As in 2025 (accents passed to Stanza as oxia) | 63.9% | 19.6% | 86.9% | 34.9% | 32 |
| NFC | 78.3% | 61.7% | 86.9% | 61.6% | 32 |
| NFC + part-of-speech tagger | 88.1% | 81.9% | 91.2% | 86.4% | 77 |
| **NFC + treebank dictionary** | **89.6%** | **81.6%** | **93.8%** | **83.0%** | **34** |
| NFC + treebank dictionary + part-of-speech tagger | 93.9% | 89.9% | 96.0% | 93.0% | 57 |

**On the corpus itself** (`atlas/audit.py`). The Perseus treebank that Stanza was
trained on says which lemma a form should get. The script lines the cleaned corpus
up with the lemmatised one, word by word, and counts how often they agree. This is
the check that found the fault of the September 2025 run:

| Words of the 2025 lemmatisation | Share | Stanza's lemma is the treebank's: forms it can look up | forms it has to work out | Lemmas with two accents |
|---|---:|---:|---:|---:|
| with one of ά έ ή ί ό ύ ώ ΐ ΰ | 31.8% | 17.2% | 10.8% | 65.6% |
| all other words | 68.2% | 99.5% | 39.9% | 0.1% |

Unicode has two code points for each of those nine letters: "tonos" (ά, U+03AC) and
"oxia" (ά, U+1F71). They look the same on screen. The source pages use the second,
Stanza was trained on the first, and a letter it has never seen derails the lemma:
τούτων came back as οἶύος instead of οὗτος, φιλίαν as φιλίάς instead of φιλία. In
the lemmatisation used here the treebank's lemma is given to 99.8% of the
words with one of those letters and 99.9% of the others, counting the forms
of the part of the treebank Stanza was trained on, and to 92.0% of the
forms that occur only in the parts it was not trained on
(`results/lemmatiser_audit.csv`).

## Limitations

These matter for how far the numbers can be trusted.

- **No context.** Lemmas are matched one by one: polysemy is averaged, not
  disambiguated, and negation is ignored. The three commonest matches show what this
  costs. δύναμις (35,697 occurrences) is *courage* in the lexicon, but in the
  corpus it is often the historians' word for armed forces and the philosophers' for
  potentiality.
  κίνησις (31,894) is *excitement*, but 75% of its
  occurrences come from Simplicius' commentaries on Aristotle, where it is physical
  motion. φίλος (21,434) is *love* (+1.0), but it is also "one's own" in epic
  and a political ally in prose.
- **One annotator.** Categories and scores are informed judgments by a single person
  and have not been validated by other annotators.
- **Lemmatiser errors carry over**, and unevenly. The dictionary resolved
  82% of the words of oratory and historiography but only
  32% to 51% of monody, iambus and choral lyric, whose dialect forms the
  treebanks hardly contain. The other words were left to Stanza.
- **Adverbs.** The lexicon has 131 adverbs in -ως as entries of their own (κακῶς,
  ἡδέως). The treebanks and Stanza file an adverb under its adjective, so these
  entries are not matched.
- **Uneven samples.** Monody yields 131 emotive occurrences,
  scholarship and miscellany 328,107. Two commentators, Eustathius and
  Simplicius, account for 32% of all words.
- **One source, one canon.** All texts come from a single digital library, genre
  assignment is interpretive, and the authors are almost all men: Sappho is the only
  woman with an author file of her own. In the 2025 texts her file held only the first fragments of the source page (780 words), without fr. 31, 44, 94 and 96; the corpus built again from copies takes the whole page.
- **Cleaning residue.** Speaker labels of plays and dialogues stay in the text as
  words. Latin-script words in the source pages are turned into Greek letters
  instead of being dropped, so editorial notes become pseudo-Greek words (`fr.`
  becomes φρ, which the tagger lemmatises as φρίσσω): the corpus built again leaves out
  fragment labels, markup without Greek and words in Latin script, but an editorial note
  written in Greek letters stays. The texts are those downloaded in 2025, so the vowels deleted then (see
  below) are still missing in the figures above.

## What changed since the course report

The September 2025 report was produced with the Colab notebook `notebooks/colab_pipeline_2025.ipynb`. Its
figures are kept in `results/course_report_2025/`, and the scripts reproduce them
exactly from the 2025 files (`analyze --no-unicode-normalization`). Since then:

1. **One encoding for the acute accent.** The two code points described under
   [Checks](#checks) went unnoticed at three points.
   - *Cleaning.* The filter that keeps Greek letters left out ά έ ή ί ΐ ΰ in their
     tonos form, so those letters were deleted wherever a source page used it: about
     71,000 words lost a vowel (ἀπεκρίθη became ἀπεκρθη), in 21 author files, most of
     them in Euclid (one word in fifteen), Galen and the New Testament. The filter is
     fixed, but the texts used here are still those of 2025. The site being offline,
     the corpus is built again from copies of the pages (`atlas/archive_corpus.py`,
     see [Corpus](#1-corpus)).
   - *Lemmatisation.* The oxia form is unknown to Stanza. The text is now converted
     before Stanza sees it.
   - *Matching.* The lexicon uses tonos and the 2025 lemmas mixed both, so an exact
     comparison missed every lemma written with an oxia, φόβος and φίλος among them.
     Lemma and lexicon are now compared in the same form.
2. **Better lemmas.** The lemmatiser now consults a dictionary of treebank forms first. On text it has not seen, the share of the lexicon's words it recognises rose from 35% in the 2025 configuration to 83%.
3. **More matches.** The number of emotive occurrences found rose from 229,419 in the
   report to 805,625, and every genre score moved: the four genres with a
   negative score in the report (epic, didactic epic, elegy and fable) now score
   above zero.
4. **Robustness figures.** Confidence intervals, author-balanced means and the
   other checks of `atlas/robustness.py` are new.
5. **Whole-corpus rankings.** Lemma and category frequencies are counted over all
   occurrences; the report derived them from each genre's top-20 list. Lemmas with
   the same count are ordered alphabetically, so the lists are the same on every run.
6. **Each piece of text once, and all of it.** The 2025 download took the text of
   every paragraph (`<p>`) of a page, including the paragraphs inside it. Where a page
   leaves a paragraph open, the paragraphs after it fall inside it, and their text was
   taken twice or more: 12.7 million of the 35.1 million words of the 2025 texts begin
   a 30-word stretch already met earlier in the same file. Diogenes Laertius' file has
   1.21 million words, with passages repeated 7 to 18 times; Polyaenus' 381,180 words
   are 72,989 once each piece is taken once. Greek text outside the paragraphs, on the
   other hand, was not taken at all. The corpus built again from copies takes every
   piece of text once (see [Corpus](#1-corpus)); `checks/raw_pages.csv` counts, page by
   page, the words that were repeats in 2025.
7. **Markup and lacunae.** The site puts a metrical code at the head of each line of lyric
   and dramatic verse; in 2025 it was taken with the line, and the cleaning turned its
   Latin letters into Greek ones glued to the first word: about 4,600 lines in 13 author
   files, Sophocles, Euripides and Aeschylus among them, lost their first word
   (κτείνω became λὶκτείνω). Fragment labels ("fr. 97") and references in Latin script
   ("fr. 366 K", "FHG") became pseudo-Greek words, φρ among them, which the tagger
   lemmatised as φρίσσω: 6,826 times in the 2025 texts. All are now left out, and so are the
   words that lacunae cut off in papyri (about 19,000 words, nearly all in the lyric
   fragments: 37% of Alcaeus' words, 28% of Sappho's); `checks/raw_pages.csv` counts them
   page by page. Words divided between two lines of verse, about 1,500 in tragedy, comedy
   and choral lyric, had become two pseudo-words each; they are joined again. Sappho's file, which in 2025 held 780 words of the first
   fragments, now holds the whole page of Lobel and Page's edition.

## Running it

The simplest way is Google Colab:
[open `notebooks/final_run_2026.ipynb`](https://colab.research.google.com/github/iolefassari/ancient-greek-sentiment-atlas/blob/main/notebooks/final_run_2026.ipynb),
choose a GPU runtime and run all cells. Its first cell chooses the texts: `TEXTS = "raw"` (the setting now)
builds them again from copies of the pages, the Wayback Machine's (those kept on the author's Google Drive by the
earlier run, which is not public: see [Data and licences](#data-and-licences)) and the site's package of 2017,
and `WITHOUT_COPY` says whether the passages of the 2025 texts that no copy accounts for are left out (`"drop"`)
or kept; `TEXTS = "archive"` corrects the 2025 texts where a copy reproduces them; `TEXTS = "2025"` takes the
2025 texts as they are; `TEXTS = "download"` downloads the pages again from poesialatina.it with the corrected
cleaning, when the site is online. The notebook keeps the texts and the lemmas on Google Drive, so a run
that is interrupted resumes where it stopped. On your own machine:

```bash
pip install -r requirements.txt

python -m atlas.build_corpus     # 1. downloads the 1,993 pages, one second apart
                                 #    (or atlas.archive_corpus --build raw: the corpus from copies of the pages)
python -m atlas.treebanks        #    builds the form-to-lemma dictionary (needs git)
python -m atlas.evaluate         #    check: compares the ways of lemmatising
python -m atlas.lemmatize --dictionary data/treebank/form_lemma.tsv
                                 # 2. the long step; a GPU helps
python -m atlas.audit            #    check: the lemmas against the treebank
python -m atlas.analyze          # 3. writes the tables to results/
python -m atlas.robustness       #    check: intervals and sensitivity
python -m atlas.plots            # 4. writes the figures to results/figures/

pytest                           # optional: run the tests
```

Each step takes `--help`. Everything downloaded or computed along the way goes to
`data/`, which is not tracked. `results/lemmatisation_info.json` and
`results/form_lemma_sources.json` record the Stanza version, its models and the
treebank commits used. To follow the 2025 procedure instead, run
`build_corpus --as-in-2025`, `lemmatize --no-unicode-normalization` without a
dictionary, and `analyze --no-unicode-normalization`.

## Data and licences

The Greek texts are **not redistributed** here. `corpus/sources.csv` records where
each one comes from, so the corpus can be rebuilt. poesialatina.it states no reuse
licence, so please keep the delay between requests and ask its curator before
sharing the downloaded texts. The other digital editions named in
`corpus/other_editions.csv` (Galen from First1KGreek, Aelius Aristides from Perseus) are
under CC BY-SA 4.0 and are downloaded, at a fixed commit, when the corpus is built. The
treebanks are downloaded when needed and are not redistributed either.

- Code: MIT licence, see [`LICENSE`](LICENSE).
- Lexicon and result tables: Creative Commons Attribution 4.0, see
  [`LICENSE-DATA.md`](LICENSE-DATA.md).

## How to cite

> Fassari, Iole. 2026. *Computational atlases of ancient affect: lexicon-based
> sentiment analysis of Ancient Greek literature by genre* (version 1.0).
> https://github.com/iolefassari/ancient-greek-sentiment-atlas

## References

- Bakagianni, J., K. Pouli, M. Gavriilidou and J. Pavlopoulos. 2024. A systematic
  survey of natural language processing for the Greek language. *Patterns*.
- Bamman, D. and G. Crane. 2011. The Ancient Greek and Latin Dependency Treebanks. In
  C. Sporleder, A. van den Bosch and K. Zervanou (eds), *Language Technology for
  Cultural Heritage*, 79–98. Springer.
- Gorman, V. B. 2020. Dependency treebanks of Ancient Greek prose. *Journal of Open
  Humanities Data* 6(1).
- Montanari, F. 2004. *Vocabolario della lingua greca*. Loescher.
- Qi, P., Y. Zhang, Y. Zhang, J. Bolton and C. D. Manning. 2020. Stanza: a Python
  natural language processing toolkit for many human languages. *ACL 2020 System
  Demonstrations*.
- Schmidt, T., J. Dangel and C. Wolff. 2021. SentText: a tool for lexicon-based
  sentiment analysis in digital humanities. *ISI 2021*, 156–172.
- Sommerschield, T., Y. Assael, J. Pavlopoulos, V. Stefanak, A. Senior, C. Dyer,
  J. Bodel, J. Prag, I. Androutsopoulos and N. de Freitas. 2023. Machine learning for
  ancient languages: a survey. *Computational Linguistics* 49(3), 703–747.
- *Thesaurus Linguae Graecae*. University of California, Irvine.
- *Universal Dependencies: Ancient Greek, Perseus treebank*.
  https://github.com/UniversalDependencies/UD_Ancient_Greek-Perseus

The works behind the English genre names are listed in
[`corpus/README.md`](corpus/README.md).
