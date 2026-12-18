"""Step 1 - download the source pages and build the cleaned corpus.

`corpus/sources.csv` lists, for every author, the pages that hold the works and the
literary genre the author is filed under. The output has one folder per genre and
one text file per author, one sentence per line.

    python -m atlas.build_corpus --sources corpus/sources.csv --out data/clean

The script waits between requests and skips authors that are already done, so an
interrupted run can simply be started again. `--only` limits the run to some genres.

A page that fails for a temporary reason (no answer, a server error, "too many
requests") is tried twice more, after 5 and 15 seconds. If it still fails, the author
is not written, so that the next run tries the author again, and the script ends with
an error once the other authors are done. A page the site reports as missing is
skipped and listed in `missing_pages.csv` in the output folder.

The run stops early if the site seems to be down: after 5 pages in a row that could
not be downloaded, or 100 pages in a row that the site reports as missing (more than
any one author has), as happens when the site is offline or has moved its texts.
"""

import argparse
import csv
import os
import re
import time
from collections import defaultdict

import requests
from bs4 import BeautifulSoup, CData, Comment, Declaration, Doctype, NavigableString, ProcessingInstruction
from tqdm.auto import tqdm

from .cleaning import clean_text

GREEK_LETTER = re.compile(r"[α-ω]")
MAX_FAILURES_IN_A_ROW = 5
# Pages in a row reported as missing before the site is taken to be offline or moved: more
# than the pages of any one author (92, Diogenes Laertius), so one lost author does not stop it.
MAX_MISSING_IN_A_ROW = 100
TEMPORARY_STATUS = {429, 500, 502, 503, 504}  # worth asking again
RETRY_WAITS = (5, 15)  # seconds before the second and the third attempt
MISSING_PAGES = "missing_pages.csv"


class SourceUnreachable(Exception):
    """The source site failed to answer several requests in a row."""


class TemporaryFailure(Exception):
    """A page could not be downloaded, for a reason that may not last."""


def fetch(url, user_agent="Mozilla/5.0", timeout=20, waits=RETRY_WAITS, sleep=time.sleep):
    """Return the response for `url`, asking again after a temporary failure.

    Raises `TemporaryFailure` if every attempt failed for a temporary reason, and
    `requests.HTTPError` if the site answers that the page does not exist.
    """
    reason = ""
    for attempt in range(len(waits) + 1):
        if attempt:
            sleep(waits[attempt - 1])
        try:
            response = requests.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
        except requests.RequestException as error:
            reason = f"{type(error).__name__}"
            continue
        if response.status_code in TEMPORARY_STATUS:
            reason = f"HTTP {response.status_code}"
            continue
        response.raise_for_status()
        return response
    raise TemporaryFailure(f"{url}: {reason}")


def read_sources(csv_path):
    """Return {(genre, author): [url, ...]} in the order of the file."""
    sources = defaultdict(list)
    with open(csv_path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sources[(row["genre"], row["author"])].append(row["url"])
    return sources


def page_paragraphs(html):
    """The text of every paragraph of a source page, as the 2025 notebook took it."""
    soup = BeautifulSoup(html, "html.parser")
    container = soup.find("div", class_="testo") or soup.body
    return [paragraph.get_text() for paragraph in container.find_all("p")] if container else []


# The text of a page, each piece once, and what is left out outside the paragraphs
BLOCKS = {"body", "div", "center", "blockquote", "table", "tbody", "tr", "td", "th",
          "ul", "ol", "li", "dl", "dt", "dd", "pre", "form"}
NOT_TEXT = {"head", "title", "h1", "h2", "h3", "h4", "h5", "h6"}
CATALOGUE_FIELDS = {"Epoc", "GL", "Aut", "Tit", "Edit"}  # the page's record of author, work, edition
NOT_STRINGS = (Comment, Declaration, Doctype, ProcessingInstruction, CData)
REAL_GREEK = re.compile("[\u0370-\u03ff\u1f00-\u1fff]")
SHORT_HEADING = 12  # words: a centred block this short, outside the paragraphs, is a heading


# inline elements: inside a paragraph, one without any Greek letter is markup, not text
INLINE = {"span", "i", "b", "em", "strong", "sup", "sub", "small", "big", "font", "u", "a", "tt", "abbr",
          "cite", "q", "s", "strike"}


def text_pieces(root, as_in_2025=False):
    """The pieces of text under `root`, in order, each once: [(text, inside a paragraph)].

    Inside paragraphs (<p>) everything is taken, as the 2025 notebook took it, except, with
    the corrected reading (`as_in_2025=False`), what is not Greek text: an inline element
    without any Greek letter (the metrical codes that lyric and dramatic pages put at the
    head of a line, line numbers, notes in Latin) gives way to a space, and a paragraph
    without any Greek letter (fragment labels such as "fr. 97", Roman numerals, Latin notes)
    is left out. Outside the paragraphs only Greek text is taken: headings, the page's
    catalogue fields, links, centred lines of a few words and pieces without any Greek
    letter are left out.
    """
    runs = []  # [inside a paragraph, block, centred, [texts]]
    stack = [(child, root, False, False, False) for child in reversed(list(root.children))]
    while stack:
        node, block, centred, in_paragraph, left_out = stack.pop()
        if isinstance(node, NavigableString):
            if isinstance(node, NOT_STRINGS) or (left_out and not in_paragraph):
                continue
            if runs and runs[-1][1] is block and runs[-1][0] == in_paragraph:
                runs[-1][3].append(str(node))
            else:
                runs.append([in_paragraph, block, centred, [str(node)]])
            continue
        name = node.name
        if name in ("script", "style"):
            continue
        if name == "br":
            if runs and runs[-1][1] is block:
                runs[-1][3].append(" ")
            continue
        if name == "p":
            block, centred, in_paragraph, left_out = node, False, True, False
        elif not in_paragraph:
            if name in NOT_TEXT or name == "a" or node.get("id") in CATALOGUE_FIELDS:
                left_out = True
            elif name in BLOCKS:
                align = (node.get("align") or "").lower()
                block, centred = node, name == "center" or align == "center" or (centred and not align)
        elif not as_in_2025 and name in INLINE and not REAL_GREEK.search(node.get_text()):
            if runs and runs[-1][1] is block:
                runs[-1][3].append(" ")
            continue
        stack.extend((child, block, centred, in_paragraph, left_out)
                     for child in reversed(list(node.children)))
    pieces = []
    for in_paragraph, _, centred, texts in runs:
        text = "".join(texts)
        if in_paragraph:
            if as_in_2025 or REAL_GREEK.search(text):
                pieces.append((text, True))
        elif REAL_GREEK.search(text) and not (centred and len(text.split()) <= SHORT_HEADING):
            pieces.append((text, False))
    return pieces


def page_root(soup):
    return soup.find("div", class_="testo") or soup.body or soup


def page_text(html):
    """The text of a source page in order, each piece once: [(text, inside a paragraph)].

    All the text inside paragraphs (<p>) is taken, as the 2025 notebook took it, but
    once: where a page leaves a <p> open, the paragraphs after it fall inside it, and the
    2025 notebook took their text twice, with the paragraph that holds them and again by
    themselves. A line break (<br>) separates words. To the paragraphs is added, in its
    place in the page, the Greek text outside them: older pages, as in the site's package
    of 2017, keep their text in <div> blocks, and later pages keep part of it in bare text
    of the container. What is not Greek text is left out (see `text_pieces`).
    """
    return text_pieces(page_root(BeautifulSoup(html, "html.parser")))


def read_page(html):
    """A page read once: (its paragraphs as the 2025 notebook took them, its pieces with the
    corrected reading, its pieces each once but otherwise as the 2025 notebook took them)."""
    soup = BeautifulSoup(html, "html.parser")
    root = page_root(soup)
    try:
        container = soup.find("div", class_="testo") or soup.body
        paragraphs = [paragraph.get_text() for paragraph in container.find_all("p")] if container else []
        return paragraphs, text_pieces(root), text_pieces(root, as_in_2025=True)
    finally:
        soup.decompose()


# Papyri and other damaged texts, in the editions' notation: [ ] enclose what the editor restored,
# a bracket left open towards blank space or dots marks a lacuna, and dots stand for letters not
# read. A word that a lacuna cuts off, or that has letters not read, is not a word of the text.
OPEN_GAP_AFTER = re.compile(r"\[(?=[\s.\u2026]|$)")
UNREAD_LETTERS = re.compile(r"\w\.+\w|^[.\u2026]+\S|\w\.{2,}|[\[\]]\.|\.\[")


def cut_by_lacuna(word):
    """True if a word, in the editions' notation, is cut off by a lacuna or has letters not
    read: ἐπ[ followed by blank space, ]μον, μα.α, ..]ρος. A word restored by the editor, as
    πο]ικιλόθρο[ν' or δολ[όπλοκε, is whole; a full stop before a closing bracket, as at the
    end of a sentence that an editor brackets, is punctuation."""
    core = word.strip(",;·:!?»«\"'’()")
    if not REAL_GREEK.search(core):
        return False
    if core.startswith("]") or core.endswith("[") or OPEN_GAP_AFTER.search(core):
        return True
    for match in re.finditer(r"\]", core):  # a closing bracket after letters not read
        before = core[:match.start()]
        if before.endswith("..") or (before.endswith(".") and not re.search(r"\w\.$", before)):
            return True
    return bool(UNREAD_LETTERS.search(core.replace(".]", "]") if re.search(r"\w\.\]", core) else core))


def without_lacunae(text):
    """The text without the words that lacunae cut off or whose letters were not read."""
    return "\n".join(" ".join(word for word in line.split() if not cut_by_lacuna(word))
                     for line in text.split("\n"))


# Words in Latin script inside Greek text are editorial: references (fr. 366 K, FHG, ib.), Roman
# numerals, sigla. A Greek word with a stray Latin look-alike letter has Greek letters too, and
# keeps the cleaning's mapping of look-alikes to Greek.
LATIN_LETTER = re.compile("[A-Za-z]")
PUNCTUATION_AFTER_PARENTHESIS = re.compile(r"\)([.;·\u0387])$")


def without_latin_words(text):
    """The text without the words written in Latin script only (no Greek letter). A full stop
    or colon after the closing parenthesis of a reference, as in (fr. 366 K)., stays."""
    lines = []
    for line in text.split("\n"):
        kept = []
        for word in line.split():
            if REAL_GREEK.search(word) or not LATIN_LETTER.search(word):
                kept.append(word)
            else:
                end = PUNCTUATION_AFTER_PARENTHESIS.search(word)
                if end:
                    kept.append(end.group(1))
        lines.append(" ".join(kept))
    return "\n".join(lines)


DIVIDED = re.compile("[\u0370-\u03ff\u1f00-\u1fff\\]]-\\s*$")
CONTINUED = re.compile("^\\s*[\\[\\]]?[\u0370-\u03ff\u1f00-\u1fff]")
DIVIDED_INSIDE = re.compile("([\u0370-\u03ff\u1f00-\u1fff\\]])-\\s+(?=[\\[\\]]?[\u0370-\u03ff\u1f00-\u1fff])")


def join_divided_words(pieces):
    """Pieces with the words divided between two lines of verse joined again: a line that
    ends in βαρύ- and the next that begins with νοντ' give βαρύνοντ'."""
    out = []
    for text, inside in pieces:
        text = DIVIDED_INSIDE.sub(r"\1", text)
        if out and out[-1][1] == inside and DIVIDED.search(out[-1][0]) and CONTINUED.match(text):
            out[-1] = (out[-1][0].rstrip()[:-1] + text.lstrip(), inside)
        else:
            out.append((text, inside))
    return out


# A few pages, in older encodings, write every word-final sigma as σ (no ς anywhere)
WORD_END_SIGMA = re.compile("σ(?![\\w\u1fbd\u1fbf\u0384'\u2019\u02bc])")  # σ ending a word, not before an elision mark
MIN_WORD_END_SIGMAS = 20


def writes_no_final_sigma(text):
    """True if a page writes the word-final sigma as σ throughout: many σ at a word end and
    hardly any ς. A σ before an elision mark (ὅσ᾽ for ὅσα) is not at the end of its word."""
    ends = len(WORD_END_SIGMA.findall(text))
    return ends >= MIN_WORD_END_SIGMAS and text.count("ς") < 0.1 * ends


def write_final_sigma(text):
    """Write ς for every σ that ends a word (not before an elision mark)."""
    return WORD_END_SIGMA.sub("ς", text)


def clean_paragraphs(paragraphs, as_in_2025=False):
    """Clean the paragraphs of a page and keep those with Greek text, in order."""
    cleaned = [clean_text(paragraph, as_in_2025=as_in_2025) for paragraph in paragraphs]
    return [text for text in cleaned if GREEK_LETTER.search(text)]


def download_pages(urls, delay=1.0, user_agent="Mozilla/5.0", timeout=20, failures=None,
                   missing=None, waits=RETRY_WAITS, sleep=time.sleep, not_found=None, via=None,
                   saved=None, keep=None, give_up=False):
    """Download the pages of one author; return [(url, paragraphs, answer)] in order.

    `paragraphs` is None for a page the site reports as missing; `answer` is (the URL
    the page was finally served from, the Memento-Datetime header if any, the page as
    downloaded), which tells a web archive's copy apart from the live page. `via`, if
    given, maps a source URL to the URL actually requested (a copy of the page in a web
    archive). `saved`, if given, is called with each URL first and may return a page
    kept from an earlier run as (final URL, Memento-Datetime, bytes), used instead of
    downloading; empty bytes mean the earlier run found the page missing, and the page
    is asked for again, but counts as missing if the request gets no answer. `keep`, if
    given, is called with (url, answer) as soon as a page is downloaded or found
    missing, so that nothing is lost if a later page of the author fails. With
    `give_up`, a page that still gets no answer after the retries is returned as
    missing ("no answer"), and not kept as such, instead of leaving the author for a
    later run.

    `failures` counts the pages in a row that could not be downloaded, across authors
    (a one-item list, so that the count outlives the call); at `MAX_FAILURES_IN_A_ROW`
    the site is taken to be down and `SourceUnreachable` is raised. Otherwise a page
    that failed for a temporary reason raises `TemporaryFailure` once the author's other
    pages are done. A page the site reports as missing is skipped and appended to
    `missing` as (url, reason); `not_found` counts such pages in a row, across authors,
    and at `MAX_MISSING_IN_A_ROW` raises `SourceUnreachable` too.
    """
    failures = [0] if failures is None else failures
    not_found = [0] if not_found is None else not_found
    missing = [] if missing is None else missing
    pages = []
    failed = []
    for url in urls:
        kept = saved(url) if saved else None
        if kept is not None and kept[2]:
            pages.append((url, page_paragraphs(kept[2]), kept))
            continue
        missing_before = kept is not None  # found missing in an earlier run: asked for once more
        try:
            response = fetch(via(url) if via else url, user_agent, timeout, waits, sleep)
        except requests.HTTPError as error:
            print(f"  page not available: {url} ({error})")
            status = error.response.status_code if error.response is not None else error
            missing.append((url, str(status)))
            failures[0] = 0  # the site answered
            if not missing_before:  # a page already known to be missing says nothing about the site
                not_found[0] += 1
            if not_found[0] >= MAX_MISSING_IN_A_ROW:
                raise SourceUnreachable(
                    f"{not_found[0]} pages in a row are reported as missing, the last {url}: "
                    "the site may be offline or may have moved its texts") from error
            pages.append((url, None, ("", "", b"")))
            if keep:
                keep(url, ("", "", b""))
            sleep(delay)
            continue
        except TemporaryFailure as error:
            if missing_before:
                print(f"  no answer for {url}, missing in the earlier run: still counted as missing")
                missing.append((url, "missing in the earlier run; no answer now"))
                pages.append((url, None, kept))
                continue
            failures[0] += 1
            if failures[0] >= MAX_FAILURES_IN_A_ROW:
                raise SourceUnreachable(
                    f"{failures[0]} pages in a row could not be downloaded, the last {error}; "
                    "the site does not answer") from error
            if give_up:
                print(f"  no answer for {url}: counted as missing in this run ({error})")
                missing.append((url, "no answer"))
                pages.append((url, None, ("", "", b"")))
                continue
            print(f"  no answer for {url}, author left for the next run ({error})")
            failed.append(url)
            continue
        failures[0] = not_found[0] = 0
        answer = (response.url or "", response.headers.get("Memento-Datetime", ""), response.content)
        pages.append((url, page_paragraphs(response.content), answer))
        if keep:
            keep(url, answer)
        sleep(delay)  # be polite to the source server
    if failed:
        raise TemporaryFailure(f"{len(failed)} of {len(urls)} pages could not be downloaded")
    return pages


def scrape_author(urls, delay=1.0, user_agent="Mozilla/5.0", timeout=20, as_in_2025=False,
                  failures=None, missing=None, waits=RETRY_WAITS, sleep=time.sleep,
                  not_found=None):
    """Download every page of one author and return the cleaned text (see `download_pages`)."""
    pages = download_pages(urls, delay=delay, user_agent=user_agent, timeout=timeout,
                           failures=failures, missing=missing, waits=waits, sleep=sleep,
                           not_found=not_found)
    return " ".join(text for _, paragraphs, _ in pages if paragraphs is not None
                    for text in clean_paragraphs(paragraphs, as_in_2025))


def one_sentence_per_line(text):
    """Break the text after every full stop."""
    lines = text.replace(".", ".\n").split("\n")
    return "\n".join(line.strip() for line in lines if line.strip())


def record_missing(out_dir, genre, author, missing):
    """Append the pages the site reported as missing to `missing_pages.csv`."""
    path = os.path.join(out_dir, MISSING_PAGES)
    new_file = not os.path.exists(path)
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["genre", "author", "url", "status"])
        writer.writerows([genre, author, url, status] for url, status in missing)


def build_corpus(sources_csv, out_dir, delay=1.0, user_agent="Mozilla/5.0", only=None,
                 as_in_2025=False, waits=RETRY_WAITS, sleep=time.sleep):
    """Build the cleaned corpus; return False if some authors are still to be done."""
    sources = read_sources(sources_csv)
    if only:
        sources = {key: urls for key, urls in sources.items() if key[0] in only}
    failures, not_found = [0], [0]
    left = []
    for (genre, author), urls in tqdm(sources.items(), desc="Authors"):
        out_path = os.path.join(out_dir, genre, f"{author}.txt")
        if os.path.exists(out_path):
            continue

        print(f"{genre} | {author}: {len(urls)} pages")
        missing = []
        try:
            text = scrape_author(urls, delay=delay, user_agent=user_agent,
                                 as_in_2025=as_in_2025, failures=failures, missing=missing,
                                 waits=waits, sleep=sleep, not_found=not_found)
        except SourceUnreachable as error:
            print(f"\nThe run stopped: {error}. Nothing is lost: run the command again "
                  "later and it resumes from this author.")
            return False
        except TemporaryFailure as error:
            print(f"  {genre} | {author} not written: {error}")
            left.append(f"{genre} | {author}")
            continue
        if missing:
            record_missing(out_dir, genre, author, missing)
        if not text:
            print("  no Greek text found after cleaning")
            continue

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(one_sentence_per_line(text))
    if left:
        print(f"\n{len(left)} authors could not be downloaded completely: "
              + "; ".join(left) + ". Run the command again to try them once more.")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources", default="corpus/sources.csv")
    parser.add_argument("--out", default="data/clean")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--user-agent", default="Mozilla/5.0")
    parser.add_argument("--only", nargs="+", metavar="GENRE", help="genre folders to build")
    parser.add_argument(
        "--as-in-2025", action="store_true",
        help="clean the pages exactly as the September 2025 notebook did",
    )
    args = parser.parse_args()
    complete = build_corpus(args.sources, args.out, delay=args.delay, user_agent=args.user_agent,
                            only=args.only, as_in_2025=args.as_in_2025)
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()
