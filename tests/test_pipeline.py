"""Small checks of every step of the pipeline. Run with `pytest`."""

import csv
import os
import shutil
import zipfile
from collections import Counter
from types import SimpleNamespace

import pytest
from bs4 import BeautifulSoup

from atlas import analyze, audit, evaluate, lemmatize, robustness, treebanks
from atlas import archive_corpus, build_corpus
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
    an HTTP status (with the page for 200) or an exception to raise; the last item repeats.
    `pages` gives a URL a page of its own, `final` the URL it answers from (a redirect)."""

    def __init__(self, scripts, pages=None, final=None):
        self.scripts = {url: list(script) for url, script in scripts.items()}
        self.pages, self.final = pages or {}, final or {}
        self.requests = []

    def get(self, url, headers=None, timeout=None):
        self.requests.append(url)
        script = self.scripts[url]
        answer = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(answer, Exception):
            raise answer
        response = build_corpus.requests.Response()
        response.status_code, response.reason = answer, "test"
        response.url = self.final.get(url, url)
        page = self.pages.get(url, PAGE)
        response._content = page.encode("utf-8") if answer == 200 else b""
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



# ---- rebuilding from the archive ------------------------------------------------------

def html(*paragraphs):
    return "<html><body><div class='testo'>" + "".join(f"<p>{p}</p>" for p in paragraphs) + "</div></body></html>"


def archive_run(tmp_path, monkeypatch, authors, pages, texts_2025, scripts=None, final=None, **options):
    """`authors` = {author: [urls]} (all in one genre), `pages` = {url: html}, `texts_2025` =
    {author: text of the 2025 file}. Runs the rebuild against a fake archive."""
    archived = {archive_corpus.archive_url(url, "20251118"): page for url, page in pages.items()}
    scripts = {archive_corpus.archive_url(url, "20251118"): script for url, script in (scripts or {}).items()}
    for url in archived:
        scripts.setdefault(url, [200])
    site = FakeSite(scripts, archived, final)
    monkeypatch.setattr(build_corpus.requests, "get", site.get)
    sources = tmp_path / "sources.csv"
    with open(sources, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["genre", "author", "source_folder", "page", "url"])
        for author, urls in authors.items():
            writer.writerows(["Epica", author, author, url, url] for url in urls)
    old = tmp_path / "clean_2025" / "Epica"
    old.mkdir(parents=True, exist_ok=True)
    for author, text in texts_2025.items():
        (old / f"{author}_pulito.txt").write_text(text, encoding="utf-8")
    complete = archive_corpus.rebuild(str(sources), str(tmp_path / "clean_2025"), str(tmp_path / "clean"),
                                      "20251118", delay=0, sleep=lambda seconds: None, **options)
    return complete, site


def read_report(tmp_path, name=archive_corpus.REPORT):
    with open(tmp_path / "clean" / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


TONOS_PAGE = html("Λέγει ὁ ἄνθρωπος. Καὶ ἀπεκρίθη ὁ λόγος.")  # έ ί ό stored as tonos: έ ί lost in 2025
TONOS_2025 = one_sentence_per_line(clean_text("Λέγει ὁ ἄνθρωπος. Καὶ ἀπεκρίθη ὁ λόγος.", as_in_2025=True))
OXIA_TEXT = "Μῆνιν ἄειδε θε\u1f71. Οὐλομ\u1f73νην."  # acute accents as oxia: nothing was lost in 2025
OXIA_PAGE = html(OXIA_TEXT)
OXIA_2025 = one_sentence_per_line(clean_text(OXIA_TEXT, as_in_2025=True))


def test_the_2025_text_tells_which_files_lost_vowels():
    assert "λγει" in TONOS_2025 and "ἀπεκρθη" in TONOS_2025  # the damage of 2025
    assert "λόγος" in TONOS_2025 and archive_corpus.damaged_in_2025(TONOS_2025)  # ό survived, as tonos
    assert not archive_corpus.damaged_in_2025(OXIA_2025)


def test_a_damaged_file_is_rebuilt_and_an_intact_one_copied(tmp_path, monkeypatch):
    complete, site = archive_run(
        tmp_path, monkeypatch, {"Omero": ["u1"], "Esiodo": ["u2"]}, {"u1": TONOS_PAGE, "u2": OXIA_PAGE},
        {"Omero": TONOS_2025, "Esiodo": OXIA_2025},
        final={archive_corpus.archive_url("u1", "20251118"): "https://web.archive.org/web/20251120093000id_/u1"})
    assert complete
    assert site.requests == ["https://web.archive.org/web/20251118id_/u1"]  # only the damaged file
    rebuilt = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert rebuilt == "λέγει ὁ ἄνθρωπος .\nκαὶ ἀπεκρίθη ὁ λόγος ."
    assert (tmp_path / "clean" / "Epica" / "Esiodo_pulito.txt").read_text(encoding="utf-8") == OXIA_2025
    [row] = read_report(tmp_path)
    assert (row["file"], row["status"], row["pages_replaced"], row["words_changed"]) == \
        ("Omero_pulito.txt", "rebuilt", "1", "2")
    assert (row["captures_from"], row["captures_to"]) == ("20251120093000", "20251120093000")
    [page] = read_report(tmp_path, archive_corpus.PAGES)
    assert (page["status"], page["capture"], page["words_changed"]) == ("replaced", "20251120093000", "2")


def test_a_control_file_stays_byte_for_byte(tmp_path, monkeypatch):
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1"], "Esiodo": ["u2"]},
                                 {"u1": TONOS_PAGE, "u2": OXIA_PAGE},
                                 {"Omero": TONOS_2025, "Esiodo": OXIA_2025}, controls=1)
    assert complete and len(site.requests) == 2
    assert (tmp_path / "clean" / "Epica" / "Esiodo_pulito.txt").read_bytes() == OXIA_2025.encode("utf-8")
    rows = {row["file"]: row for row in read_report(tmp_path)}
    assert rows["Esiodo_pulito.txt"]["status"] == "unchanged"
    assert rows["Esiodo_pulito.txt"]["pages_unchanged"] == "1"


def test_a_missing_page_keeps_its_2025_text_in_place(tmp_path, monkeypatch):
    texts = ("Λέγει ὁ ἄνθρωπος.", "Οὐλομένην ὁ ἄνθρωπος.",
             "Καὶ ἀπεκρίθη ὁ λόγος" + " καὶ ἄλλος λόγος" * 7 + ".")  # long enough to be looked for
    first, middle, last = (html(text) for text in texts)
    text_2025 = one_sentence_per_line(" ".join(clean_text(text, as_in_2025=True) for text in texts))
    complete, _ = archive_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]},
                              {"u1": first, "u2": middle, "u3": last}, {"Omero": text_2025},
                              scripts={"u2": [404]})
    assert complete
    rebuilt = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    expected = one_sentence_per_line(" ".join(  # the middle page as in 2025, the others corrected
        [clean_text(texts[0]), clean_text(texts[1], as_in_2025=True), clean_text(texts[2])]))
    assert rebuilt == expected and "οὐλομνην" in rebuilt and "ἀπεκρίθη" in rebuilt
    [row] = read_report(tmp_path)
    assert (row["status"], row["pages_replaced"], row["pages_missing"]) == ("rebuilt in part", "2", "1")
    with open(tmp_path / "clean" / "missing_pages.csv", encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle))[1] == ["Epica", "Omero", "u2", "404"]


def test_a_page_that_changed_is_not_used(tmp_path, monkeypatch):
    changed = html("Λέγει ὁ θεός. Καὶ ἀπεκρίθη ὁ λόγος.")  # not the page the 2025 text came from
    complete, _ = archive_run(tmp_path, monkeypatch, {"Omero": ["u1"]}, {"u1": changed}, {"Omero": TONOS_2025})
    assert complete
    assert (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8") == TONOS_2025
    [row] = read_report(tmp_path)
    assert (row["status"], row["pages_not_found"], row["words_changed"]) == ("unchanged", "1", "0")
    candidate = (tmp_path / "clean_candidates" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert candidate == "# u1\nλέγει ὁ θεός .\nκαὶ ἀπεκρίθη ὁ λόγος .\n"


def test_a_short_page_is_used_only_where_the_2025_text_expects_it():
    tokens_2025 = "α β γ . δ ε .".split()
    short = html("δ ε.")
    page_text = archive_corpus.clean_paragraphs(build_corpus.page_paragraphs(short))
    assert page_text == ["δ ε ."]
    tokens, [record], _ = archive_corpus.rebuild_tokens(tokens_2025, [("u", build_corpus.page_paragraphs(short), "")])
    assert record[1] == "not found in the 2025 text" and tokens == tokens_2025
    tokens, [record], _ = archive_corpus.rebuild_tokens("δ ε . α β γ .".split(), [("u", build_corpus.page_paragraphs(short), "")])
    assert record[1] == "unchanged" and tokens == "δ ε . α β γ .".split()


def test_a_rebuilt_file_is_not_downloaded_again(tmp_path, monkeypatch):
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1"]}, {"u1": TONOS_PAGE}, {"Omero": TONOS_2025})
    assert complete and len(site.requests) == 1
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1"]}, {"u1": TONOS_PAGE}, {"Omero": TONOS_2025})
    assert complete and site.requests == []


def test_the_copy_served_is_told_by_the_header_or_the_url():
    assert archive_corpus.capture_of(("https://web.archive.org/web/20251120093000id_/u", "")) == "20251120093000"
    assert archive_corpus.capture_of(("https://web.archive.org/web/20251118id_/u",
                                      "Thu, 20 Nov 2025 09:30:00 GMT")) == "20251120093000"
    assert archive_corpus.capture_of(("http://www.poesialatina.it/x.html", "")) == ""  # the live site


def test_every_file_can_be_checked_and_the_pages_kept_for_next_time(tmp_path, monkeypatch):
    kept = tmp_path / "pages"
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1"], "Esiodo": ["u2"]},
                                 {"u1": TONOS_PAGE, "u2": OXIA_PAGE}, {"Omero": TONOS_2025, "Esiodo": OXIA_2025},
                                 select="all", keep_pages=str(kept))
    assert complete and len(site.requests) == 2  # both files, no controls needed
    rows = {row["file"]: row for row in read_report(tmp_path)}
    assert rows["Omero_pulito.txt"]["status"] == "rebuilt" and rows["Esiodo_pulito.txt"]["status"] == "unchanged"
    assert (kept / "Omero" / "u1.html").read_text(encoding="utf-8") == TONOS_PAGE
    with open(kept / archive_corpus.PAGES_INDEX, encoding="utf-8", newline="") as handle:
        index = {row["url"]: row for row in csv.DictReader(handle)}
    assert index["u1"]["file"] == os.path.join("Omero", "u1.html") and index["u1"]["capture"] == "20251118"
    assert int(index["u2"]["bytes"]) == len(OXIA_PAGE.encode("utf-8"))

    # the next run, with another cleaning or output folder, downloads nothing: a missing page included
    shutil.rmtree(tmp_path / "clean")
    authors = {"Omero": ["u1"], "Esiodo": ["u2", "u3"]}
    complete, site = archive_run(tmp_path, monkeypatch, authors, {"u1": TONOS_PAGE, "u2": OXIA_PAGE, "u3": OXIA_PAGE},
                                 {"Omero": TONOS_2025, "Esiodo": OXIA_2025}, scripts={"u3": [404]}, select="all",
                                 keep_pages=str(kept))
    assert complete and site.requests == ["https://web.archive.org/web/20251118id_/u3"]
    with open(kept / archive_corpus.PAGES_INDEX, encoding="utf-8", newline="") as handle:
        index = {row["url"]: row for row in csv.DictReader(handle)}
    assert index["u3"]["file"] == "" and index["u3"]["bytes"] == "0"
    shutil.rmtree(tmp_path / "clean")
    complete, site = archive_run(tmp_path, monkeypatch, authors, {"u1": TONOS_PAGE, "u2": OXIA_PAGE, "u3": OXIA_PAGE},
                                 {"Omero": TONOS_2025, "Esiodo": OXIA_2025}, scripts={"u3": [404]}, select="all",
                                 keep_pages=str(kept))
    assert complete and site.requests == ["https://web.archive.org/web/20251118id_/u3"]  # the missing one only
    rows = {row["file"]: row for row in read_report(tmp_path)}
    assert (rows["Esiodo_pulito.txt"]["status"], rows["Esiodo_pulito.txt"]["pages_missing"]) == ("unchanged", "1")
    assert rows["Omero_pulito.txt"]["status"] == "rebuilt" and rows["Omero_pulito.txt"]["captures_from"] == "20251118"
    assert (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8") == "λέγει ὁ ἄνθρωπος .\nκαὶ ἀπεκρίθη ὁ λόγος ."


def test_pages_are_kept_as_they_come_and_missing_ones_asked_for_again(tmp_path, monkeypatch):
    kept = tmp_path / "pages"
    texts = ("Λέγει ὁ ἄνθρωπος.", "Οὐλομένην ὁ ἄνθρωπος.", "Καὶ ἀπεκρίθη ὁ λόγος" + " καὶ ἄλλος λόγος" * 7 + ".")
    pages = {f"u{i}": html(text) for i, text in enumerate(texts, 1)}
    text_2025 = one_sentence_per_line(" ".join(clean_text(text, as_in_2025=True) for text in texts))
    down = build_corpus.requests.ConnectionError("down")
    # first run: page 2 is missing, page 3 gets no answer: the author is left for the next run
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, pages, {"Omero": text_2025},
                                 scripts={"u2": [404], "u3": [down]}, select="all", keep_pages=str(kept))
    assert not complete and not (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").exists()
    assert (kept / "Omero" / "u1.html").exists() and not (kept / "Omero" / "u3.html").exists()
    # second run: page 1 comes from the kept copy, page 2 is asked for once more, page 3 answers now
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, pages, {"Omero": text_2025},
                                 scripts={"u2": [404]}, select="all", keep_pages=str(kept))
    assert complete
    assert site.requests == [archive_corpus.archive_url("u2", "20251118"), archive_corpus.archive_url("u3", "20251118")]
    [row] = read_report(tmp_path)
    assert (row["status"], row["pages_replaced"], row["pages_missing"]) == ("rebuilt in part", "2", "1")
    # third run, the archive down: the missing page stays missing and nothing else is asked for
    shutil.rmtree(tmp_path / "clean")
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, pages, {"Omero": text_2025},
                                 scripts={"u1": [down], "u2": [down], "u3": [down]}, select="all", keep_pages=str(kept))
    assert complete and set(site.requests) == {archive_corpus.archive_url("u2", "20251118")}  # tried, with retries
    [row] = read_report(tmp_path)
    assert (row["status"], row["pages_missing"]) == ("rebuilt in part", "1")
    # a page missing before and found now is kept from then on
    shutil.rmtree(tmp_path / "clean")
    complete, site = archive_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, pages, {"Omero": text_2025},
                                 select="all", keep_pages=str(kept))
    assert complete and (kept / "Omero" / "u2.html").exists()
    assert site.requests == [archive_corpus.archive_url("u2", "20251118")]
    [row] = read_report(tmp_path)
    assert (row["status"], row["pages_replaced"], row["pages_missing"]) == ("rebuilt", "3", "0")
    with open(kept / archive_corpus.PAGES_INDEX, encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["url"] == "u2"]
    assert [row["file"] for row in rows] == ["", os.path.join("Omero", "u2.html")]


def test_restored_punctuation_is_not_counted_as_changed_words():
    old = "λέγει ὁ ἄνθρωπος . καὶ ἀπεκρθη .".split()
    new = "λέγει · ὁ ἄνθρωπος . καὶ ἀπεκρίθη .".split()  # the ano teleia back, one vowel back
    assert archive_corpus.count_changes(old, new) == (1, ["ἀπεκρθη -> ἀπεκρίθη"])
    assert archive_corpus.count_changes(old, "λέγει · ὁ ἄνθρωπος . καὶ ἀπεκρθη .".split()) == (0, [])


# ---- building from copies only --------------------------------------------------------

OPEN_P_PAGE = "<html><body><p>Ἄνδρα μοι ἔννεπε, Μοῦσα.\n<p>Ὃς μάλα πολλὰ πλάγχθη.</body></html>"


def test_each_piece_of_text_is_taken_once():
    # the first <p> is left open, so the second falls inside it: the 2025 notebook took it twice
    assert "".join(build_corpus.page_paragraphs(OPEN_P_PAGE)).count("πολλὰ") == 2
    pieces = build_corpus.page_text(OPEN_P_PAGE)
    assert all(inside for _, inside in pieces)
    assert "".join(text for text, _ in pieces).count("πολλὰ") == 1


def test_greek_text_outside_paragraphs_is_added_and_the_rest_left_out():
    page = ("<html><body><span id='Aut'>Libanius</span><h4>ΛΟΓΟΣ Α</h4><div id='Testo'>"
            "Ἀρχὴ λόγου<br>δευτέρα<p>Ἐν ἀρχῇ ἦν ὁ λόγος.</p><div align='center'>Μῦθοι.</div>"
            "<a href='x'>Indice delle opere</a><div>IX</div></div></body></html>")
    assert build_corpus.page_text(page) == [("Ἀρχὴ λόγου δευτέρα", False), ("Ἐν ἀρχῇ ἦν ὁ λόγος.", True)]


def test_paragraphs_inside_a_field_left_open_are_still_taken():
    page = "<html><body><span id='Tit'>Themistio<p>Ταῦτα ἐμοὶ δοκεῖ.</p></body></html>"
    assert build_corpus.page_text(page) == [("Ταῦτα ἐμοὶ δοκεῖ.", True)]


def test_a_page_without_an_answer_counts_as_missing_when_giving_up(monkeypatch):
    site = FakeSite({"u1": [200], "u2": [503]})
    monkeypatch.setattr(build_corpus.requests, "get", site.get)
    missing, kept = [], []
    pages = build_corpus.download_pages(["u1", "u2"], delay=0, missing=missing, waits=(1,),
                                        sleep=lambda seconds: None, give_up=True,
                                        keep=lambda url, answer: kept.append(url))
    assert [paragraphs is None for _, paragraphs, _ in pages] == [False, True]
    assert missing == [("u2", "no answer")] and kept == ["u1"]


def test_the_package_is_unpacked_safely_and_read_by_name(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("testi/Homerus/Ilias01.html", "<p>Μῆνιν</p>")
    archive_corpus.unpack_safely(str(good), str(tmp_path / "package"))
    package = archive_corpus.Package(str(tmp_path / "package"))
    assert package.get("homerus", "ILIAS01") == "<p>Μῆνιν</p>".encode("utf-8")
    assert package.get("Homerus", "Ilias02") is None
    (tmp_path / "package" / "testi" / "Aristoxenus").mkdir()
    (tmp_path / "package" / "testi" / "Aristoxenus" / "Elementa_rhythmica_(lib._2).html").write_text("x")
    package = archive_corpus.Package(str(tmp_path / "package"))  # a page the package names otherwise
    assert package.get("Aristoxenus", "Elementa_rhythmica02") == b"x"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../outside.html", "x")
    with pytest.raises(ValueError):
        archive_corpus.unpack_safely(str(bad), str(tmp_path / "elsewhere"))
    assert not (tmp_path / "outside.html").exists()


def raw_run(tmp_path, monkeypatch, authors, pages, texts_2025, package=None, **options):
    """`authors` = {author: [urls]}, `pages` = {url: html} kept by the archive, `package` =
    {url: html} in the 2017 package, `texts_2025` = {author: 2025 text}. Builds from copies."""
    scripts = {}
    for urls in authors.values():
        for url in urls:
            scripts[archive_corpus.archive_url(url, "20251118")] = [200] if url in pages else [404]
    archived = {archive_corpus.archive_url(url, "20251118"): page for url, page in pages.items()}
    site = FakeSite(scripts, archived)
    monkeypatch.setattr(build_corpus.requests, "get", site.get)
    sources = tmp_path / "sources.csv"
    with open(sources, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["genre", "author", "source_folder", "page", "url"])
        for author, urls in authors.items():
            writer.writerows(["Epica", author, author, url, url] for url in urls)
    old = tmp_path / "clean_2025" / "Epica"
    old.mkdir(parents=True, exist_ok=True)
    for author, text in texts_2025.items():
        (old / f"{author}_pulito.txt").write_text(text, encoding="utf-8")
    package_dir = tmp_path / "package"
    for url, page in (package or {}).items():
        author = next(name for name, urls in authors.items() if url in urls)
        path = package_dir / "testi" / author / f"{url}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
    complete = archive_corpus.build_raw(str(sources), str(tmp_path / "clean_2025"), str(tmp_path / "clean"),
                                        "20251118", package_dir=str(package_dir) if package else None,
                                        delay=0, sleep=lambda seconds: None, **options)
    return complete, site


T1 = "Λέγει ὁ ἄνθρωπος. Καὶ ἀπεκρίθη ὁ λόγος."  # έ ί lost in 2025
T2 = "Μῆνιν ἄειδε θεὰ ὦ ἄνερ."
T3 = "Οὐδὲν ὁ ποιητὴς λέγει."
OLD_LAYOUT = "<html><body><div id='Testo'><div align='justify'>" + T2 + "</div></div></body></html>"
TEXT_2025 = one_sentence_per_line(" ".join(clean_text(t, as_in_2025=True) for t in (T1, T2, T3)))


def test_a_file_is_built_from_copies_only(tmp_path, monkeypatch):
    complete, _ = raw_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, {"u1": html(T1)},
                          {"Omero": TEXT_2025}, package={"u2": OLD_LAYOUT})
    assert complete
    built = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert built == one_sentence_per_line(clean_text(T1) + " " + clean_text(T2))  # u3 has no copy
    pages = read_report(tmp_path, archive_corpus.RAW_PAGES)
    assert [(row["url"], row["status"], row["source"], row["used"]) for row in pages] == [
        ("u1", "same version", "archive", "yes"), ("u2", "same version", "2017", "yes"),
        ("u3", "no copy", "", "no")]
    gaps = read_report(tmp_path, archive_corpus.RAW_GAPS)
    assert [(row["after_page"], row["before_page"], row["kept"]) for row in gaps] == [("u2", "", "no")]
    left_out = (tmp_path / "clean_without_copy" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert clean_text(T3, as_in_2025=True).split()[0] in left_out
    report = read_report(tmp_path, archive_corpus.RAW_REPORT)[0]
    assert (report["from_archive"], report["from_2017"], report["no_copy"]) == ("1", "1", "1")


def test_the_2025_text_without_a_copy_can_be_kept(tmp_path, monkeypatch):
    raw_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2", "u3"]}, {"u1": html(T1)},
            {"Omero": TEXT_2025}, package={"u2": OLD_LAYOUT}, keep_2025=True)
    built = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert built == one_sentence_per_line(" ".join([clean_text(T1), clean_text(T2),
                                                    clean_text(T3, as_in_2025=True)]))
    assert not (tmp_path / "clean_without_copy").exists()


def test_text_repeated_in_2025_is_taken_once_and_counted(tmp_path, monkeypatch):
    text_2025 = one_sentence_per_line(" ".join(build_corpus.clean_paragraphs(
        build_corpus.page_paragraphs(OPEN_P_PAGE), as_in_2025=True)))
    raw_run(tmp_path, monkeypatch, {"Omero": ["u1"]}, {"u1": OPEN_P_PAGE}, {"Omero": text_2025})
    built = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert built.count("πολλὰ") == 1 and text_2025.count("πολλὰ") == 2
    page = read_report(tmp_path, archive_corpus.RAW_PAGES)[0]
    assert page["status"] == "same version" and int(page["words_repeated_in_2025"]) == 5  # ὃς μάλα πολλὰ πλάγχθη .


def test_a_newer_copy_is_kept_aside_when_the_2025_text_is_kept(tmp_path, monkeypatch):
    other = "Τὸ δὲ ἄλλο κείμενον ἐστὶν ἐντελῶς ἕτερον καὶ οὐδαμοῦ εὑρίσκεται."
    raw_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2"]}, {"u1": html(T1), "u2": html(other)},
            {"Omero": one_sentence_per_line(" ".join(clean_text(t, as_in_2025=True) for t in (T1, T2)))},
            keep_2025=True)
    built = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert "κείμενον" not in built and clean_text(T2, as_in_2025=True).split()[0] in built
    aside = (tmp_path / "clean_candidates" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert aside.startswith("# u2 (archive") and "κείμενον" in aside
    pages = read_report(tmp_path, archive_corpus.RAW_PAGES)
    assert [(row["status"], row["used"]) for row in pages] == [("same version", "yes"),
                                                              ("not in the 2025 text", "no")]


def test_versions_are_compared_not_encodings():
    text_2025 = clean_text("Λέγει ὁ ἄνθρωπος τοῖς φίλοις.", as_in_2025=True).split()  # έ ί lost in 2025
    older = html("Λ\u1f73γει ὁ ἄνθρωπος τοῖσ φίλοισ.")  # an older copy: acute as oxia, final sigma as σ
    copy = archive_corpus.Copy("2017", "20171021", older.encode("utf-8"))
    compared = archive_corpus.comparable(text_2025)
    assert copy.compare(archive_corpus.gram_hashes(compared), compared) == 1.0
    assert "τοῖσ" in copy.full  # only compared so: the text itself is not changed


def test_a_page_without_any_final_sigma_gets_it_but_not_before_an_elision():
    text = "Τοῖσ ποιηταῖσ ἔδοξεν, ὅσ\u1fbd ἔχουσιν. " * 12  # an old encoding: no ς anywhere
    copy = archive_corpus.Copy("2017", "20171021", html(text).encode("utf-8"))
    assert copy.final_sigma_written
    assert copy.full[:5] == ["τοῖς", "ποιηταῖς", "ἔδοξεν", ",", "ὅσ\u1fbd"]  # ὅσ᾽ is ὅσα elided
    mixed = html("Ὁ λόγος ἀνθρώπουσ " * 30)  # ς used: a σ at a word end is left as written
    assert not archive_corpus.Copy("2017", "20171021", mixed.encode("utf-8")).final_sigma_written


def test_a_file_without_any_copy_is_left_out_and_not_done_again(tmp_path, monkeypatch):
    authors = {"Omero": ["u1"], "Esiodo": ["u2"]}
    texts = {"Omero": TEXT_2025, "Esiodo": one_sentence_per_line(clean_text(T3, as_in_2025=True))}
    raw_run(tmp_path, monkeypatch, authors, {"u1": html(T1)}, texts)
    assert not (tmp_path / "clean" / "Epica" / "Esiodo_pulito.txt").exists()
    report = {row["file"]: row for row in read_report(tmp_path, archive_corpus.RAW_REPORT)}
    assert report["Esiodo_pulito.txt"]["words_now"] == "0" and report["Esiodo_pulito.txt"]["no_copy"] == "1"
    _, site = raw_run(tmp_path, monkeypatch, authors, {"u1": html(T1)}, texts)  # a second session
    assert site.requests == [] and len(read_report(tmp_path, archive_corpus.RAW_REPORT)) == 2


TEI_EDITION = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><title>Galen</title></teiHeader><text><body>
<div type="edition"><div type="textpart" subtype="book" n="1"><head>ΒΙΒΛΙΟΝ Α</head>
<p>Ἐν ἀρχῇ <note>Kühn I 1</note>ἦν ὁ λόγος, <lb/>καὶ μηδ’ ὅλως.</p></div>
<div type="textpart" subtype="book" n="2"><p>Δεύτερον βιβλίον.</p></div></div></body></text></TEI>"""


def test_the_text_of_another_edition_is_read_without_headings_and_notes():
    assert archive_corpus.tei_text(TEI_EDITION.encode("utf-8")) == \
        "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ μηδ’ ὅλως. Δεύτερον βιβλίον."
    assert archive_corpus.tei_text(TEI_EDITION.encode("utf-8"), "2") == "Δεύτερον βιβλίον."


def test_another_edition_is_used_only_where_no_copy_of_the_page_survives(tmp_path, monkeypatch):
    editions = {url: dict(url=url, collection="First1KGreek", repository="x/First1KGreek", commit="abc1234def",
                          path="data/tlg0057/tlg001/a.xml", part="1", edition="Kühn 1821-1833")
                for url in ("u1", "u2")}
    path = archive_corpus.edition_file(str(tmp_path / "editions"), editions["u1"])
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(TEI_EDITION)
    raw_run(tmp_path, monkeypatch, {"Omero": ["u1", "u2"]}, {"u1": html(T1)},
            {"Omero": one_sentence_per_line(" ".join(clean_text(t, as_in_2025=True) for t in (T1, T2)))},
            other_editions=editions, other_editions_dir=str(tmp_path / "editions"))
    built = (tmp_path / "clean" / "Epica" / "Omero_pulito.txt").read_text(encoding="utf-8")
    assert built == one_sentence_per_line(clean_text(T1) + " " + clean_text("Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ μηδ' ὅλως."))
    pages = read_report(tmp_path, archive_corpus.RAW_PAGES)
    assert [(row["source"], row["capture"], row["layout"]) for row in pages] == [
        ("archive", "20251118", "paragraphs"), ("First1KGreek", "Kühn 1821-1833, abc1234", "edition")]
    assert read_report(tmp_path, archive_corpus.RAW_REPORT)[0]["from_other_editions"] == "1"


def test_markup_without_greek_inside_a_paragraph_is_left_out():
    page = ("<html><body><div id='Testo'><p class='fr'>fr. 1</p>"
            "<p><span>\u00ab-\u00af2\u00b79;\u00bfD\u00c4\u00c6</span>πο]ικιλόθρο[ν' ἀθανάτ' Ἀφρόδιτα,</p>"
            "<p><i>   5</i><span>\u00a8,\u00b0\u00b4\u00bcACÄHÈL</span>ἀλλ]ὰ τυίδ' ἔλ[θ'</p>"
            "<p class='n1'>I</p><p>1-12 legi non possunt</p></div></body></html>")
    pieces = build_corpus.page_text(page)
    assert [text.split()[0] for text, _ in pieces] == ["πο]ικιλόθρο[ν'", "ἀλλ]ὰ"]  # no metrical code glued on
    words = " ".join(build_corpus.clean_paragraphs([text for text, _ in pieces])).split()
    assert words[0] == "ποικιλόθρον" and "φρ" not in words and "ι" not in words
    # the 2025 notebook took the codes and the labels: the reading as in 2025 keeps them
    as_2025 = build_corpus.text_pieces(BeautifulSoup(page, "html.parser").body, as_in_2025=True)
    assert len(as_2025) == 5 and as_2025[1][0].startswith("\u00ab-")


def test_words_cut_by_a_lacuna_are_left_out_and_restored_ones_kept():
    page = html("ἐπ[          ]μον καὶ πο]ικιλόθρο[ν' Ἀφρόδιτα τρ...... δολ[όπλοκε, λίσσομαι.")
    copy = archive_corpus.Copy("2017", "20171021", page.encode("utf-8"))
    assert copy.full == ["καὶ", "ποικιλόθρον", "ἀφρόδιτα", "δολόπλοκε", ",", "λίσσομαι", "."]
    assert copy.cut == 3
    for word, cut in (("ἄκρα.]", False), ("ἀ̣νθρω[π.........", True), ("]δώσην", True), ("Δ[ί]ος", False)):
        assert build_corpus.cut_by_lacuna(word) == cut, word


def test_latin_references_go_and_words_divided_between_lines_are_joined():
    page = html("ὡς Ἀριστοφάνης φησίν (fr. 217 K). καὶ λόγος xαὶ", "ἐπὶ βαρύ-", "νοντ' ἄλγεα")
    copy = archive_corpus.Copy("2017", "20171021", page.encode("utf-8"))
    assert "φρ" not in copy.full and "κ" not in copy.full
    assert copy.full[:6] == ["ὡς", "ἀριστοφάνης", "φησίν", ".", "καὶ", "λόγος"]
    assert "χαὶ" in copy.full  # a Greek word with a Latin look-alike letter is kept, in Greek
    assert "βαρύνοντ" in copy.full and "βαρύ" not in copy.full


def test_pages_known_to_be_missing_do_not_count_as_the_site_being_down(monkeypatch):
    # every page was found missing by an earlier run and is asked for once more: the answers
    # "not found" are expected and say nothing about the site, however many come in a row
    urls = [f"m{i}" for i in range(build_corpus.MAX_MISSING_IN_A_ROW + 20)]
    site = FakeSite({url: [404] for url in urls})
    monkeypatch.setattr(build_corpus.requests, "get", site.get)
    missing = []
    pages = build_corpus.download_pages(urls, delay=0, missing=missing, sleep=lambda seconds: None,
                                        saved=lambda url: ("", "", b""))
    assert len(pages) == len(urls) and all(paragraphs is None for _, paragraphs, _ in pages)
    assert len(missing) == len(urls)
