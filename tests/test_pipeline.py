"""Small checks of every step of the pipeline. Run with `pytest`."""

import csv
import os
from collections import Counter
from types import SimpleNamespace

from atlas import analyze, audit, evaluate, lemmatize, robustness, treebanks
from atlas import build_corpus
from atlas.build_corpus import one_sentence_per_line
from atlas.cleaning import clean_text
from atlas.lexicon import build_maps, load_lexicon

LEXICON = os.path.join(os.path.dirname(__file__), "..", "lexicon", "affective_lexicon.json")

# The same word, ἀγάπη, with its acute accent stored in the two ways Unicode allows.
AGAPE_TONOS = "\u1f00\u03b3\u03ac\u03c0\u03b7"
AGAPE_OXIA = "\u1f00\u03b3\u1f71\u03c0\u03b7"


class FakeStanza:
    """Stands in for a Stanza pipeline: one sentence per line, every lemma is "λ"."""

    def __init__(self):
        self.received = []

    def __call__(self, text):
        self.received.append(text)
        sentences = [
            SimpleNamespace(words=[SimpleNamespace(text=token, lemma="λ") for token in line.split()])
            for line in text.split("\n") if line.strip()
        ]
        return SimpleNamespace(sentences=sentences)


def test_editorial_notation_is_removed():
    assert clean_text("Μῆνιν [ἄειδε] θεὰ 12 †") == "μῆνιν ἄειδε θεὰ"


def test_look_alike_letters_become_greek():
    assert clean_text("λόγοs") == "λόγος"  # Latin s at the end of a word -> final sigma
    assert clean_text("кαὶ") == "καὶ"  # Cyrillic к -> kappa


def test_an_accented_vowel_survives_in_either_encoding():
    assert AGAPE_TONOS != AGAPE_OXIA
    assert clean_text(AGAPE_TONOS) == clean_text(AGAPE_OXIA) == AGAPE_TONOS


def test_the_2025_cleaning_can_be_reproduced():
    # the 2025 character class dropped ά when it was stored as tonos and kept the oxia
    assert clean_text(AGAPE_TONOS, as_in_2025=True) == "\u1f00\u03b3\u03c0\u03b7"
    assert clean_text(AGAPE_OXIA, as_in_2025=True) == AGAPE_OXIA


def test_punctuation_becomes_separate_tokens():
    assert clean_text("καὶ νῦν;ἔφη.") == "καὶ νῦν ; ἔφη ."


def test_one_sentence_per_line():
    assert one_sentence_per_line("α . β . γ") == "α .\nβ .\nγ"


def test_lexicon_shape():
    lexicon = load_lexicon(LEXICON)
    assert len(lexicon) == 45
    scores = [score for lemmas in lexicon.values() for score in lemmas.values()]
    assert len(scores) == 1633
    assert min(scores) >= -1.0 and max(scores) <= 1.0


def test_polysemous_lemma_keeps_all_its_categories():
    scores, profiles = build_maps(load_lexicon(LEXICON))
    assert profiles["αἰδώς"] == ["admiration", "moderation", "shame"]
    assert round(scores["αἰδώς"], 3) == 0.233  # mean of +0.7, +0.6 and -0.6


def test_both_spellings_of_an_acute_accent_match_the_lexicon(tmp_path):
    scores, _ = build_maps(load_lexicon(LEXICON))
    tonos = "\u03c6\u03cc\u03b2\u03bf\u03c2"  # φόβος with U+03CC, as in the lexicon
    oxia = "\u03c6\u1f79\u03b2\u03bf\u03c2"  # φόβος with U+1F79, as in much of the corpus
    assert tonos in scores and oxia not in scores
    (tmp_path / "text.txt").write_text(f"{tonos} {oxia}", encoding="utf-8")

    assert analyze.count_emotive_lemmas(str(tmp_path), scores)[tonos] == 2
    assert analyze.count_emotive_lemmas(str(tmp_path), scores, normalize=False)[tonos] == 1


def test_analysis_on_a_tiny_corpus(tmp_path):
    clean = tmp_path / "clean" / "Tragedia"
    lemmatized = tmp_path / "lemmatized" / "Tragedia"
    clean.mkdir(parents=True)
    lemmatized.mkdir(parents=True)
    (clean / "Autore_pulito.txt").write_text("αἰδώς καὶ ἔρως καὶ αἰδώς .", encoding="utf-8")
    (lemmatized / "Autore_pulito.txt").write_text("αἰδώς καί ἔρως καί αἰδώς .", encoding="utf-8")

    out = tmp_path / "results"
    analyze.run(str(tmp_path / "clean"), str(tmp_path / "lemmatized"), LEXICON, str(out))

    with open(out / "genre_summary.csv", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    scores, _ = build_maps(load_lexicon(LEXICON))
    assert row["words"] == "5"
    assert row["emotive_lemmas"] == "3"
    assert float(row["emotional_density_pct"]) == 60.0
    expected = (2 * scores["αἰδώς"] + scores["ἔρως"]) / 3
    assert abs(float(row["mean_sentiment"]) - expected) < 1e-4


def test_words_are_counted_whole_in_either_encoding(tmp_path):
    genre = tmp_path / "Favola"
    genre.mkdir()
    (genre / "Autore.txt").write_text(f"{AGAPE_TONOS} καὶ {AGAPE_OXIA} .", encoding="utf-8")
    assert analyze.count_words(str(tmp_path)) == {"Favola": {"Autore": 3}}


def test_the_lemmatiser_receives_normalised_text(tmp_path):
    source = tmp_path / "text.txt"
    source.write_text(f"{AGAPE_OXIA} .\nκαὶ", encoding="utf-8")
    nlp = FakeStanza()
    text, words, looked_up = lemmatize.lemmatize_file(nlp, str(source))
    assert nlp.received == [f"{AGAPE_TONOS} .\n\nκαὶ"]  # a blank line between sentences
    assert (text, words, looked_up) == ("λ λ\nλ", 2, 0)


def test_a_form_in_the_dictionary_keeps_its_treebank_lemma(tmp_path):
    source = tmp_path / "text.txt"
    source.write_text("φιλίαν δὲ ξένην", encoding="utf-8")
    text, words, looked_up = lemmatize.lemmatize_file(
        FakeStanza(), str(source), dictionary={"φιλίαν": "φιλία", "δὲ": "δέ"})
    assert (text, words, looked_up) == ("φιλία δέ λ", 3, 2)


TREEBANK_XML = """<treebank><sentence id="1">
<word id="1" form="Φιλίαν" lemma="φιλία" postag="n-s---fa-"/>
<word id="2" form="δι᾽" lemma="διά1" postag="r--------"/>
<word id="3" form="," lemma="punc" postag="u--------"/>
<word id="4" form="λέγει" lemma="λέγω3" postag="v3spia---"/>
<word id="5" form="[0]" lemma="" postag="" insertion_id="0005e"/>
</sentence><sentence id="2">
<word id="1" form="λέγει" lemma="λέγω1" postag="v3spia---"/>
<word id="2" form="τι" lemma="τις" postag="p-s---na-"/>
<word id="3" form="τι" lemma="τίς" postag="p-s---na-"/>
</sentence></treebank>"""


def test_the_treebank_dictionary(tmp_path):
    path = tmp_path / "sample.xml"
    path.write_text(TREEBANK_XML, encoding="utf-8")
    first = next(treebanks.read_sentences(str(path)))
    assert first[1] == ("δι᾽", "διά", True)  # the homonym number is dropped
    assert first[2] == (",", "punc", False) and len(first) == 4  # no inserted word
    # forms are stored as the corpus writes them; a form with two lemmas is left out
    assert treebanks.form_lemma_dictionary([str(path)]) == {
        "φιλίαν": "φιλία", "δι": "διά", "λέγει": "λέγω",
    }


def test_a_test_file_shares_no_sentence_with_other_treebanks(tmp_path):
    def treebank(name, *sentences):
        words = "".join(
            "<sentence>" + "".join(
                f'<word id="{i}" form="{form}" lemma="{form}" postag="n-s---mn-"/>'
                for i, form in enumerate(sentence.split(), start=1)
            ) + "</sentence>"
            for sentence in sentences
        )
        path = tmp_path / name
        path.write_text(f"<treebank>{words}</treebank>", encoding="utf-8")
        return str(path)

    shared = "α β γ δ ε ζ"
    other = treebank("other.xml", shared)
    files = [
        treebank("a.xml", "η θ ι κ λ μ"),
        treebank("b.xml", shared, "ν ξ ο π ρ σ"),  # one sentence is also in `other`
    ]
    assert treebanks.held_out_split(files, [other], {}) == ([files[1]], [files[0]])


def test_alignment_recovers_after_a_split_token():
    words = [["α", "β"], ["γ"], ["δ", "ε"], ["ζ"], ["η"], ["θ"], ["ι"]]
    lemmas = [["α", "β"], ["γ", "x"], ["δ", "ε"], ["ζ"], ["η"], ["θ"], ["ι"]]
    assert audit.segments(["α", "β", ".", "γ"]) == [["α", "β"], ["γ"]]
    assert [pair[0] for pair in audit.align(words, lemmas)] == [
        ["α", "β"], ["δ", "ε"], ["ζ"], ["η"], ["θ"], ["ι"],
    ]


def test_lemmatiser_scores():
    sentences = [[("φιλίαν", "φιλία", True), (",", "punc", False), ("ἦλθε", "ἔρχομαι", True)]]
    lexicon_lemmas = {"φιλία", "θυμός"}
    wrong = evaluate.score(sentences, [["φιλίάς", ",", "θυμός"]], lexicon_lemmas)
    assert (wrong["words"], wrong["correct"], wrong["lexicon_found"]) == (2, 0, 0)
    assert wrong["lexicon_false_matches"] == 1  # ἦλθε taken for θυμός
    right = evaluate.score(sentences, [["φιλίάς", ",", "ἔρχομαι"]], lexicon_lemmas,
                           dictionary={"φιλίαν": "φιλία"})
    assert (right["correct"], right["lexicon_found"], right["looked_up"]) == (2, 1, 1)
    assert (right["doubly_encoded"], right["doubly_encoded_correct"]) == (1, 1)


def test_robustness_figures():
    scores = {"φίλος": 1.0, "φόβος": -1.0, "θυμός": -0.5}
    first = robustness.read_author_text("φίλος καὶ φίλος\nφόβος", scores, block_words=3)
    assert first == (Counter({"φίλος": 2, "φόβος": 1}), [(2.0, 2), (-1.0, 1)])
    authors = {
        "A": (Counter({"φίλος": 60}), [(1.0, 1)] * 60),
        "B": (Counter({"φόβος": 20, "θυμός": 40}), [(-1.0, 1)] * 20 + [(-0.5, 1)] * 40),
    }
    report = robustness.genre_report(authors, scores)
    assert report["mean"] == (60 - 20 - 20) / 120
    assert report["ci_low"] < report["mean"] < report["ci_high"]
    assert report["author_balanced_mean"] == (1.0 + (-40 / 60)) / 2
    assert (report["leave_one_out_min"], report["leave_one_out_max"]) == (-40 / 60, 1.0)
    assert report["most_influential_lemma"] == "φίλος"
    assert robustness.ranks([0.3, 0.1, 0.3]) == [2.5, 1.0, 2.5]
    assert round(robustness.spearman([1, 2, 3], [10, 30, 20]), 2) == 0.5


# ---- downloading ---------------------------------------------------------------------

PAGE = "<html><body><div class='testo'><p>Μῆνιν ἄειδε θεά.</p></div></body></html>"


class FakeSite:
    """Stands in for `requests.get`: each URL answers with the next item of its script,
    an HTTP status (with the page for 200) or an exception to raise; the last item repeats."""

    def __init__(self, scripts):
        self.scripts = {url: list(script) for url, script in scripts.items()}
        self.requests = []

    def get(self, url, headers=None, timeout=None):
        self.requests.append(url)
        script = self.scripts[url]
        answer = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(answer, Exception):
            raise answer
        response = build_corpus.requests.Response()
        response.status_code, response.url, response.reason = answer, url, "test"
        response._content = PAGE.encode("utf-8") if answer == 200 else b""
        return response


def corpus_run(tmp_path, monkeypatch, scripts, authors):
    site = FakeSite(scripts)
    monkeypatch.setattr(build_corpus.requests, "get", site.get)
    sources = tmp_path / "sources.csv"
    with open(sources, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["genre", "author", "source_folder", "page", "url"])
        for author, urls in authors.items():
            writer.writerows(["Epica", author, "x", "x", url] for url in urls)
    waits = []
    complete = build_corpus.build_corpus(str(sources), str(tmp_path / "clean"), delay=0,
                                         waits=(5, 15), sleep=waits.append)
    return complete, site, waits


def test_a_temporary_failure_is_tried_again(tmp_path, monkeypatch):
    error = build_corpus.requests.ConnectionError("reset")
    complete, site, waits = corpus_run(tmp_path, monkeypatch, {"u1": [503, error, 200]},
                                       {"Omero": ["u1"]})
    assert complete and site.requests == ["u1", "u1", "u1"]
    assert [wait for wait in waits if wait] == [5, 15]
    assert (tmp_path / "clean" / "Epica" / "Omero.txt").read_text(encoding="utf-8") == \
        "μῆνιν ἄειδε θεά ."


def test_an_author_with_a_failed_page_is_left_for_the_next_run(tmp_path, monkeypatch):
    scripts = {"u1": [200], "u2": [503], "u3": [200]}
    complete, _, _ = corpus_run(tmp_path, monkeypatch, scripts,
                                {"Omero": ["u1", "u2"], "Esiodo": ["u3"]})
    assert not complete
    assert not (tmp_path / "clean" / "Epica" / "Omero.txt").exists()
    assert (tmp_path / "clean" / "Epica" / "Esiodo.txt").exists()
    # next run: the site answers again, only the author left behind is downloaded
    complete, site, _ = corpus_run(tmp_path, monkeypatch, {**scripts, "u2": [200]},
                                   {"Omero": ["u1", "u2"], "Esiodo": ["u3"]})
    assert complete and site.requests == ["u1", "u2"]
    assert (tmp_path / "clean" / "Epica" / "Omero.txt").exists()


def test_a_missing_page_is_skipped_and_listed(tmp_path, monkeypatch):
    complete, _, _ = corpus_run(tmp_path, monkeypatch, {"u1": [200], "u2": [404]},
                                {"Omero": ["u1", "u2"]})
    assert complete
    assert (tmp_path / "clean" / "Epica" / "Omero.txt").exists()
    with open(tmp_path / "clean" / "missing_pages.csv", encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle)) == [["genre", "author", "url", "status"],
                                            ["Epica", "Omero", "u2", "404"]]


def test_the_run_stops_when_the_site_is_down(tmp_path, monkeypatch):
    error = build_corpus.requests.ConnectionError("down")
    urls = [f"u{i}" for i in range(8)]
    complete, site, _ = corpus_run(tmp_path, monkeypatch, {url: [error] for url in urls},
                                   {"Omero": urls[:3], "Esiodo": urls[3:]})
    assert not complete
    assert len(set(site.requests)) == build_corpus.MAX_FAILURES_IN_A_ROW
    assert not (tmp_path / "clean").exists() or not any((tmp_path / "clean").rglob("*.txt"))


def test_the_run_stops_when_every_page_is_missing(tmp_path, monkeypatch):
    # an offline or reorganised site answers "not found" for every page
    limit = build_corpus.MAX_MISSING_IN_A_ROW
    urls = [f"u{i}" for i in range(limit + 20)]
    complete, site, _ = corpus_run(tmp_path, monkeypatch, {url: [404] for url in urls},
                                   {"Omero": urls[:60], "Esiodo": urls[60:]})
    assert not complete
    assert len(site.requests) == limit
    assert not any((tmp_path / "clean").rglob("*.txt"))


def test_missing_pages_between_found_ones_do_not_stop_the_run(tmp_path, monkeypatch):
    limit = build_corpus.MAX_MISSING_IN_A_ROW
    missing = [f"m{i}" for i in range(2 * limit - 2)]
    scripts = {url: [404] for url in missing}
    scripts["found"] = [200]
    urls = missing[:limit - 1] + ["found"] + missing[limit - 1:]
    complete, site, _ = corpus_run(tmp_path, monkeypatch, scripts, {"Omero": urls})
    assert complete
    assert len(site.requests) == len(urls)
    assert (tmp_path / "clean" / "Epica" / "Omero.txt").exists()

