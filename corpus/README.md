# The corpus: sources and genres

- `sources.csv` lists the 1,993 source pages: genre folder, author file, the page and
  its address. Reading it top to bottom gives the order in which the pages are joined.
- `genres.csv` gives the English label of each of the 22 genre folders.

The Greek texts are not in the repository (see *Data and licences* in the main
README).

## How works are assigned to genres

The classification is an interpretive act, argued in §2.5 of the course report: works
are filed by function, form and intent rather than by a fixed taxonomy, and a work
that belongs to two traditions may be filed under both. This is the case of
Xenophon's *Cyropaedia*, which is deliberately placed under Philosophy and under
Novel. `sources.csv` is the full record of every choice.

## The English labels

The folders keep the Italian names of the original project. Each English label is the
term in use for that genre in English-language classical scholarship; the third
column names a standard work that uses it. Five folders are groupings made for this
project and have no traditional name: their label is a plain translation and the
last column says what they hold.

| Folder | English label | The term as used in | What the folder holds, where the label alone does not say |
|---|---|---|---|
| Epica | Epic | Easterling & Knox 1985, ch. 4 | Narrative epic from Homer to Nonnus |
| Poesia epico-didascalica | Didactic epic | Kneebone 2024 | Hesiod, Aratus, Nicander, the two Oppians, the Orphic *Lithica*. All are in hexameters, and ancient critics counted such poems as *epos*; "didactic poetry" is the commoner modern name |
| Lirica corale | Choral lyric | Easterling & Knox 1985, chs 6 and 8 | |
| Lirica monodica - melica | Monody | Easterling & Knox 1985, ch. 7 | Solo song: Sappho, Alcaeus, Anacreon |
| Lirica monodica - elegie | Elegy | Easterling & Knox 1985, ch. 5 | |
| Lirica monodica - giambi | Iambus | Easterling & Knox 1985, ch. 5 | |
| Poesia bucolica | Bucolic poetry | Halperin 1983 | "Bucolic" is the ancient name of the genre; "pastoral" names the tradition that grew out of it |
| Tragedia | Tragedy | Easterling & Knox 1985, ch. 10 | |
| Commedia | Comedy | Easterling & Knox 1985, ch. 12 | |
| Storiografia | Historiography | Easterling & Knox 1985, ch. 13 | |
| Oratoria | Oratory | Easterling & Knox 1985, ch. 16 | |
| Filosofia | Philosophy | Easterling & Knox 1985, chs 9 and 19 | |
| Geografia | Geography | Easterling & Knox 1985, ch. 20 | |
| Epistolografia | Epistolography | Hodkinson 2017 | |
| Romanzo | Novel | Whitmarsh 2011 | |
| Favola | Fable | van Dijk 1997 | |
| Biografia e autobiografia | Biography and autobiography | Berkowitz & Squitier 1990 | The TLG Canon has one class, *Biogr.*, for both |
| Gnome e epigrammi | Gnomai and epigrams | project grouping | Maxims (Epicurus' *Principal Doctrines* and the Vatican collection) and epigrams (the *Greek Anthology*, Callimachus, Simonides) |
| Satira e parodia | Satire and parody | project grouping | Lucian's and Julian's satirical works, Herodas' mimiambs, the *Batrachomyomachia*. "Satire" is a modern descriptive label: Greek has no genre of that name |
| Mitografia e religione | Mythography and religion | project grouping; "mythography" as in Trzaskoma 2017 | Mythographers, hymns, Philo, Clement of Alexandria, the Gospels, Acts and Revelation, theological works of Julian and Porphyry |
| Prosa erudita e miscellanea | Scholarship and miscellany | project grouping; Dickey 2007, Oikonomopoulou 2017 | Commentaries (Eustathius, Simplicius, Galen, Porphyry), lexicography (Pollux), lives and doctrines of the philosophers (Diogenes Laertius), miscellanies (Athenaeus, Aelian), essays (Plutarch's *Moralia*, Lucian) |
| Scienza e tecnica | Scientific and technical writing | project grouping; Formisano & van der Eijk 2017 | Mathematics, astronomy, medicine, natural history, music theory, grammar and metre, tactics; Aristotle's logical and biological works, the *Poetics* and the *Rhetoric* |

### A note on the lyric folders

Italian handbooks group elegy, iambus and solo melic poetry as *lirica monodica*,
and the folder names follow them. English usage differs: *monody* is solo melic
poetry only, and elegy and iambus are named as genres of their own next to it, as in
the chapters of Easterling & Knox or in the subtitle of West 1993 ("the Greek iambic,
elegiac, and melic poets"). The English labels therefore drop the common heading.
The division of melic poetry into monodic and choral is itself a convention of the
handbooks (Davies 1988), kept here as in the report.

## References

- Berkowitz, L. and K. A. Squitier. 1990. *Thesaurus Linguae Graecae: Canon of Greek
  Authors and Works*. 3rd ed. Oxford University Press.
- Davies, M. 1988. Monody, choral lyric, and the tyranny of the hand-book. *Classical
  Quarterly* 38, 52–64.
- Dickey, E. 2007. *Ancient Greek Scholarship*. Oxford University Press.
- Easterling, P. E. and B. M. W. Knox (eds). 1985. *The Cambridge History of Classical
  Literature*, vol. 1: *Greek Literature*. Cambridge University Press.
- Formisano, M. and P. van der Eijk (eds). 2017. *Knowledge, Text and Practice in
  Ancient Technical Writing*. Cambridge University Press.
- Halperin, D. M. 1983. *Before Pastoral: Theocritus and the Ancient Tradition of
  Bucolic Poetry*. Yale University Press.
- Hodkinson, O. 2017. Epistolography. In D. S. Richter and W. A. Johnson (eds), *The
  Oxford Handbook of the Second Sophistic*. Oxford University Press.
- Kneebone, E. 2024. Didactic (and) epic. In E. Greensmith (ed.), *The Cambridge
  Companion to Ancient Greek Epic*, 58–78. Cambridge University Press.
- Oikonomopoulou, K. 2017. Miscellanies. In Richter and Johnson (eds), *The Oxford
  Handbook of the Second Sophistic*.
- Trzaskoma, S. 2017. Mythography. In Richter and Johnson (eds), *The Oxford Handbook
  of the Second Sophistic*.
- van Dijk, G.-J. 1997. *Αἶνοι, Λόγοι, Μῦθοι: Fables in Archaic, Classical, and
  Hellenistic Greek Literature*. Brill.
- West, M. L. 1993. *Greek Lyric Poetry: The Poems and Fragments of the Greek Iambic,
  Elegiac, and Melic Poets (excluding Pindar and Bacchylides) down to 450 BC*. Oxford
  University Press.
- Whitmarsh, T. 2011. *Narrative and Identity in the Ancient Greek Novel*. Cambridge
  University Press.
