"""Step 1b - rebuild damaged author files from the Wayback Machine's copies of the pages.

The texts of September 2025 were cleaned with a filter that deleted the vowels
ά έ ή ί ΐ ΰ wherever a page stored them as "tonos" code points (see the README).
poesialatina.it went offline before the pages could be downloaded again, but the
Internet Archive's Wayback Machine (web.archive.org) holds copies of them. This step
downloads those copies for the damaged author files, cleans them with the corrected
cleaning, and checks every page against the text of 2025 before using it.

    python -m atlas.archive_corpus --texts-2025 data/clean_2025 --out data/clean_archive

Which files. `--select all` takes every author file, so that the whole corpus is
checked against the archive; `--select tonos` (the default) only those whose 2025 text
holds a tonos code point: the 2025 filter kept ό ύ ώ in that encoding while deleting
the other six vowels, so such a file comes from pages where vowels were lost. `--also`
adds files by name, and `--controls N` adds N files that were not damaged, as a check
of the procedure: for them nothing should change.

The check, page by page. Each archived page is cleaned twice, as in 2025 and with the
corrected cleaning. The page is used only if its text cleaned as in 2025 is found,
word for word, in the 2025 file; the corrected text then replaces that stretch. A
page whose copy is missing from the archive, or whose text of 2025 cannot be found
(the page had changed, or the 2025 download went differently), keeps its 2025 text.
A file in which nothing changes is copied byte for byte, so that its lemmas from the
earlier run can be reused; all other files are copied from the 2025 texts as they
are. The output folder is therefore a complete corpus.

Reports, in the output folder: `archive_report.csv` (one row per file rebuilt),
`archive_pages.csv` (one row per page, with the copy used), `missing_pages.csv`
(pages the archive does not hold). The corrected text of pages that could not be
checked is kept for inspection in a sibling folder `<out>_candidates`, and is not used.

With `--keep-pages FOLDER` every page is also saved as soon as it is downloaded, under
the path it had on the site (`<folder>/<source_folder>/<page>.html`, listed with its
copy's date in `<folder>/pages_index.csv`, where a page the archive does not hold is
listed without a file), and a later run reads the pages from there instead of
downloading them, asking again only for the pages that were missing: the corpus can
then be built again, with any cleaning, offline.
"""

import argparse
import collections
import csv
import difflib
import hashlib
import os
import re
import shutil
import time
import unicodedata
import zipfile
from email.utils import parsedate_to_datetime

from tqdm.auto import tqdm

from .analyze import author_name
from .build_corpus import (MISSING_PAGES, SourceUnreachable, TemporaryFailure, clean_paragraphs,
                           download_pages, fetch, one_sentence_per_line, page_paragraphs, page_text,
                           join_divided_words, read_page, read_sources, record_missing, without_lacunae,
                           without_latin_words, write_final_sigma, writes_no_final_sigma)

# id_ asks for the page as archived, without the Wayback Machine's own toolbar and links.
WAYBACK = "https://web.archive.org/web/{timestamp}id_/{url}"
CAPTURE = re.compile(r"/web/(\d{4,14})[a-z_]*/")
# ά έ ή ί ΐ ΰ ό ύ ώ as tonos code points; the 2025 filter deleted the first six
TONOS = re.compile("[\u03ac-\u03b0\u03cc-\u03ce]")
ARCHIVE_WAITS = (10, 30, 60)  # the archive is slower than the site was, and limits its rate
MIN_MATCH = 20  # a page shorter than this is used only where the 2025 text expects it
LONG_PAGE = 50000  # tokens; longer pages are compared position by position
REPORT = "archive_report.csv"
PAGES = "archive_pages.csv"
REPORT_COLUMNS = ["genre", "file", "status", "pages", "pages_replaced", "pages_unchanged",
                  "pages_missing", "pages_not_found", "captures_from", "captures_to", "words_2025",
                  "words_now", "words_changed", "examples"]  # words_changed leaves punctuation out
PAGE_COLUMNS = ["genre", "file", "url", "status", "capture", "words_old", "words_new",
                "words_changed"]


def archive_url(url, timestamp):
    return WAYBACK.format(timestamp=timestamp, url=url)


def capture_of(answer):
    """The date and time (YYYYMMDDhhmmss) of the copy the archive served.

    `answer` is (the URL the page was served from, the Memento-Datetime header): the header
    names the copy exactly; without it, the URL does, since the archive redirects a request
    to the copy it serves.
    """
    final_url, memento = answer[0], answer[1]
    if memento:
        try:
            return parsedate_to_datetime(memento).strftime("%Y%m%d%H%M%S")
        except (TypeError, ValueError):
            pass
    match = CAPTURE.search(final_url or "")
    return match.group(1) if match else ""


def damaged_in_2025(text):
    """True if the 2025 cleaning deleted vowels from this text (it came from tonos pages)."""
    return TONOS.search(text) is not None


def texts_in(folder):
    """The (genre, file name) pairs of the .txt files in the genre folders, sorted."""
    if not os.path.isdir(folder):
        return []
    return sorted((genre, name) for genre in os.listdir(folder)
                  if os.path.isdir(os.path.join(folder, genre))
                  for name in os.listdir(os.path.join(folder, genre)) if name.endswith(".txt"))


def read_text(folder, genre, name):
    with open(os.path.join(folder, genre, name), encoding="utf-8") as handle:
        return handle.read()


def select_files(texts_2025, sources, select="tonos", also=(), controls=0):
    """Return the (genre, file) pairs to rebuild, the controls last.

    `also` names files as "genre/author"; a control is a file that is not damaged and has
    a single source page (the largest ones first), so that the check costs little.
    """
    files = texts_in(texts_2025)
    by_author = {(genre, author_name(name)): (genre, name) for genre, name in files}
    chosen = []
    if select == "all":
        chosen = list(files)
    elif select == "tonos":
        chosen = [(genre, name) for genre, name in files
                  if damaged_in_2025(read_text(texts_2025, genre, name))]
    for item in also:
        genre, _, author = item.rpartition("/")
        if (genre, author) not in by_author:
            raise ValueError(f"--also {item!r}: no file of author {author!r} in genre {genre!r}")
        if by_author[genre, author] not in chosen:
            chosen.append(by_author[genre, author])
    if controls:
        candidates = [(genre, name) for genre, name in files if (genre, name) not in chosen
                      and len(sources.get((genre, author_name(name)), [])) == 1]
        candidates.sort(key=lambda key: -os.path.getsize(os.path.join(texts_2025, *key)))
        chosen.extend(candidates[:controls])
    return chosen


def find(tokens, part, start):
    """The first index at or after `start` where `part` occurs in `tokens`, else None."""
    if not part:
        return start
    first, length = part[0], len(part)
    prefix = min(8, length)  # a few words first: cheap to compare, and they rule out most places
    position = start
    while True:
        try:
            position = tokens.index(first, position)
        except ValueError:
            return None
        if tokens[position:position + prefix] == part[:prefix] and tokens[position:position + length] == part:
            return position
        position += 1


def same_letters(tokens, others):
    """True if two token lists differ at most in the encoding of their accents."""
    return len(tokens) == len(others) and all(
        unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b) for a, b in zip(tokens, others))


PUNCTUATION_TOKENS = {".", ",", ";", "\u00b7", "\u0387"}


def count_changes(old, new):
    """How many words differ between two token lists, and up to three examples.

    Punctuation tokens are left out (the corrected cleaning keeps the ano teleia, which
    the 2025 cleaning deleted, so they would hide the words). Accents are compared in
    the same encoding. Lists of equal length, and very long ones, are compared position
    by position (the repair of a vowel never moves a word); others with difflib.
    """
    old = [unicodedata.normalize("NFC", token) for token in old if token not in PUNCTUATION_TOKENS]
    new = [unicodedata.normalize("NFC", token) for token in new if token not in PUNCTUATION_TOKENS]
    if old == new:
        return 0, []
    examples = []
    if len(old) == len(new) or max(len(old), len(new)) > LONG_PAGE:
        changed = abs(len(old) - len(new))
        for a, b in zip(old, new):
            if a != b:
                changed += 1
                if len(examples) < 3:
                    examples.append(f"{a} -> {b}")
        return changed, examples
    changed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new).get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
        if len(examples) < 3:
            examples.append(f"{' '.join(old[i1:i2]) or '-'} -> {' '.join(new[j1:j2]) or '-'}")
    return changed, examples


def rebuild_tokens(tokens_2025, pages):
    """Replace, in the 2025 text, every page whose 2025 cleaning is found in it.

    `pages` holds (url, paragraphs or None, capture). Returns the new token list, one
    record per page, (url, status, capture, words old, words new, words changed), and
    up to three examples of changed words.
    """
    out, records, examples, position = [], [], [], 0
    for url, paragraphs, capture in pages:
        if paragraphs is None:
            records.append((url, "missing", capture, 0, 0, 0))
            continue
        old = " ".join(clean_paragraphs(paragraphs, as_in_2025=True)).split()
        new = " ".join(clean_paragraphs(paragraphs)).split()
        if not old:
            records.append((url, "no Greek text", capture, 0, len(new), 0))
            continue
        if tokens_2025[position:position + len(old)] == old:
            found = position
        elif len(old) >= MIN_MATCH:
            found = find(tokens_2025, old, position)
        else:
            found = None
        if found is None:
            records.append((url, "not found in the 2025 text", capture, len(old), len(new), 0))
            continue
        changed, found_examples = count_changes(old, new)
        examples.extend(found_examples[:3 - len(examples)])
        status = "unchanged" if same_letters(old, new) else "replaced"
        records.append((url, status, capture, len(old), len(new), changed))
        out.extend(tokens_2025[position:found])  # 2025 text no page accounted for
        out.extend(new)
        position = found + len(old)
    out.extend(tokens_2025[position:])
    return out, records, examples


# ---- building the corpus from copies of the pages only ------------------------------

GRAM = 30            # words in a block, for comparing a copy with the 2025 text
SAME_VERSION = 0.95  # share of a copy's blocks found in the 2025 text for "the same version"
RAW_REPORT = "raw_report.csv"
RAW_PAGES = "raw_pages.csv"
RAW_GAPS = "raw_gaps.csv"
RAW_REPORT_COLUMNS = ["genre", "file", "pages", "same_version", "different_version", "no_copy",
                      "from_archive", "from_2017", "from_other_editions", "words_2025", "words_now",
                      "words_outside_paragraphs", "words_repeated_in_2025", "words_cut_by_lacunae",
                      "words_2025_only", "words_2025_only_kept"]
RAW_PAGE_COLUMNS = ["genre", "file", "url", "status", "source", "capture", "layout", "words",
                    "words_outside_paragraphs", "words_repeated_in_2025", "words_cut_by_lacunae",
                    "share_in_2025", "used", "final_sigma_written", "other_copies"]
RAW_GAP_COLUMNS = ["genre", "file", "after_page", "before_page", "words", "kept", "begins"]


LOST_IN_2025 = re.compile("[\u03ac\u03ad\u03ae\u03af\u0390\u03b0]")  # ά έ ή ί ΐ ΰ as tonos
ELISION_MARKS = re.compile("[\u1fbd\u1fbf\u2019\u02bc']")


def comparable(tokens):
    """The tokens in a form that tells versions apart, not encodings: accents in one encoding
    (NFC), the six accented vowels that the 2025 cleaning lost removed on both sides, no elision
    mark, and a word-final σ written ς. Used only to compare and place pages, never written out."""
    out = []
    for token in tokens:
        token = ELISION_MARKS.sub("", LOST_IN_2025.sub("", unicodedata.normalize("NFC", token)))
        out.append(token[:-1] + "ς" if token.endswith("σ") else token)
    return out


def gram_hashes(tokens):
    """The 30-word blocks of a text, hashed, for fast look-up."""
    return {hash(tuple(tokens[i:i + GRAM])) for i in range(len(tokens) - GRAM + 1)}


def blocks_of(tokens):
    """A text's 30-word blocks one after the other, and one more ending with its last word."""
    blocks = [tokens[i:i + GRAM] for i in range(0, len(tokens) - GRAM + 1, GRAM)]
    if len(tokens) >= GRAM and len(tokens) % GRAM:
        blocks.append(tokens[-GRAM:])
    return blocks


def share_in(tokens, hashes, tokens_2025):
    """Share of a copy's 30-word blocks found in the 2025 text (a short copy: found or not)."""
    if not tokens:
        return 0.0
    if len(tokens) < GRAM:
        return 1.0 if find(tokens_2025, tokens, 0) is not None else 0.0
    blocks = blocks_of(tokens)
    return sum(1 for block in blocks if hash(tuple(block)) in hashes) / len(blocks)


class Copy:
    """One copy of a page, read: its text as the 2025 notebook would have taken it (in the form
    that compares versions), and its text in full, each piece once, with the corrected cleaning."""

    def __init__(self, source, capture, html=None, paragraphs=None, pieces=None):
        """A page of the site (`html`, with its `paragraphs` if already read), or the text of
        another digital edition of the same work (`pieces`: [(text, True)])."""
        self.source, self.capture, self.share = source, capture, 0.0
        if pieces is None:
            paragraphs, pieces, pieces_2025 = read_page(html)  # `paragraphs` given: the same, read again
        else:
            paragraphs, pieces_2025 = [], []  # not a page of the site: nothing the 2025 notebook took
        paragraphs_2025 = " ".join(clean_paragraphs(paragraphs, as_in_2025=True)).split()
        self.paragraphs_2025 = comparable(paragraphs_2025)
        self.final_sigma_written = writes_no_final_sigma(" ".join(text for text, _ in pieces))
        self.full_2025 = comparable(" ".join(clean_paragraphs([text for text, _ in pieces],
                                                              as_in_2025=True)).split())
        self.full, inside, outside, self.cut = [], 0, 0, 0
        for text, in_paragraph in join_divided_words(pieces):
            text = without_latin_words(text)  # references, Roman numerals and sigla in Latin script
            whole = len(text.split())
            text = without_lacunae(text)  # words that a lacuna cut off, or with letters not read
            self.cut += whole - len(text.split())
            if self.final_sigma_written:
                text = write_final_sigma(text)
            words = " ".join(clean_paragraphs([text])).split()
            self.full.extend(words)
            if in_paragraph:
                inside += len(words)
            else:
                outside += len(words)
        # "blocks": an older page without paragraphs; "mixed": paragraphs and text outside them, which
        # the 2025 notebook did not take (counted in `outside`)
        self.layout = ("edition" if not paragraphs and all(inside for _, inside in pieces) and html is None
                       else "blocks" if not inside else "mixed" if outside else "paragraphs")
        self.outside = outside if inside else 0
        once = " ".join(clean_paragraphs([text for text, inside in pieces_2025 if inside], as_in_2025=True)).split()
        self.repeated_2025 = max(0, len(paragraphs_2025) - len(once))

    def compare(self, hashes, tokens_2025):
        """How far this copy reproduces the 2025 text: the paragraphs the 2025 notebook would
        have taken, where the page has them, otherwise the whole page."""
        reference = self.paragraphs_2025 if self.paragraphs_2025 else self.full_2025
        self.share = share_in(reference, hashes, tokens_2025)
        return self.share


def choose_copy(copies, hashes, tokens_2025):
    """The first copy that is the same version as the 2025 text, else the closest one.

    `copies` may be a generator, so that a later source is read only when needed. Returns
    (the copy chosen or None, every copy read)."""
    best, read = None, []
    for copy in copies:
        read.append(copy)
        if not copy.full:
            continue
        if copy.compare(hashes, tokens_2025) >= SAME_VERSION:
            return copy, read
        if best is None or copy.share > best.share:
            best = copy
    return best, read


def locate(tokens_2025, copy, position, hashes=None):
    """Where the copy's text lies in the 2025 text, at or after `position`: (start, end), or
    None. Exactly, when the copy's text as the 2025 notebook would have taken it is found
    whole there (a short text only where the 2025 text expects it); otherwise between the
    first and the last of its 30-word blocks found there. `hashes`, the 30-word blocks of the
    2025 text (`gram_hashes`), spares the search for blocks that are not there at all."""
    tokens = copy.paragraphs_2025 or copy.full_2025
    if not tokens:
        return None
    if tokens_2025[position:position + len(tokens)] == tokens:
        return position, position + len(tokens)
    if len(tokens) >= MIN_MATCH and (hashes is None or copy.share >= 1.0):
        found = find(tokens_2025, tokens, position)  # found whole only if every block is there
        if found is not None:
            return found, found + len(tokens)
    present = [block for block in blocks_of(tokens) if hashes is None or hash(tuple(block)) in hashes]
    first = last = None
    for block in present[:40]:
        first = find(tokens_2025, block, position)
        if first is not None:
            break
    if first is None:
        return None
    for block in reversed(present[-40:]):
        last = find(tokens_2025, block, first)
        if last is not None:
            return first, last + GRAM
    return first, first + GRAM


def build_from_copies(tokens_2025, pages, keep_2025, compared_2025=None, hashes=None):
    """The text of an author file from copies of its pages only.

    `pages` holds (url, chosen Copy or None, every Copy read) in order. Text of the 2025
    file that no copy accounts for, which includes the pages that have no copy, is kept in
    place when `keep_2025`, and dropped otherwise; either way it is returned as a gap. A
    copy whose text cannot be placed in the 2025 text is used when the 2025 text is
    dropped; when it is kept, the copy is set aside instead, so that the same page is not
    there twice in two versions. `compared_2025` is the 2025 text in the form that compares
    versions (made here if not given). Returns the tokens, the page records, the gaps as
    (after url, before url, words) and the copies set aside as (url, Copy).
    """
    if compared_2025 is None:
        compared_2025 = comparable(tokens_2025)
    out, records, gaps, set_aside = [], [], [], []
    position, previous = 0, ""

    def gap(until, before):
        if until > position:
            words = tokens_2025[position:until]
            gaps.append((previous, before, words))
            if keep_2025:
                out.extend(words)

    for url, copy, read in pages:
        others = "; ".join(f"{other.source} {other.capture} {other.share:.3f}"
                           for other in read if other is not copy)
        if copy is None:
            records.append((url, "no copy", "", "", "", 0, 0, 0, 0, "", "no", "", others))
            continue
        place = locate(compared_2025, copy, position, hashes)
        if place is not None:
            gap(place[0], url)
            position = max(position, place[1])
            status = "same version" if copy.share >= SAME_VERSION else "different version"
        else:
            status = "not in the 2025 text"
        used = place is not None or not keep_2025
        if used:
            out.extend(copy.full)
            previous = url
        else:
            set_aside.append((url, copy))
        records.append((url, status, copy.source, copy.capture, copy.layout, len(copy.full),
                        copy.outside, copy.repeated_2025, copy.cut, round(copy.share, 3),
                        "yes" if used else "no", "yes" if copy.final_sigma_written else "no", others))
    gap(len(tokens_2025), "")
    return out, records, gaps, set_aside


PAGES_INDEX = "pages_index.csv"
INDEX_COLUMNS = ["url", "file", "capture", "final_url", "memento", "bytes", "sha256"]

# The site's own package of its Greek texts, published in October 2017 and kept by the
# Wayback Machine: the second source of the pages, after the archive's copies of them.
PACKAGE_URL = "http://www.poesialatina.it/_ns/Greek/testi.zip"
PACKAGE_TIMESTAMP = "20171021093602"
PACKAGE_CAPTURE = "20171021"


def unpack_safely(zip_path, folder):
    """Unpack a zip archive into `folder`, refusing paths that would leave it and links."""
    folder = os.path.realpath(folder)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = os.path.realpath(os.path.join(folder, info.filename))
            if not (target == folder or target.startswith(folder + os.sep)):
                raise ValueError(f"{zip_path}: {info.filename} would be unpacked outside {folder}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                continue  # a symbolic link: not unpacked
            archive.extract(info, folder)


def fetch_package(folder, user_agent="Mozilla/5.0", timeout=120, waits=ARCHIVE_WAITS, sleep=time.sleep):
    """Download the 2017 package from the Wayback Machine into `folder` and unpack it, once."""
    done = os.path.join(folder, "unpacked.txt")
    if os.path.exists(done):
        return
    os.makedirs(folder, exist_ok=True)
    zip_path = os.path.join(folder, "testi.zip")
    if not os.path.exists(zip_path):
        url = archive_url(PACKAGE_URL, PACKAGE_TIMESTAMP)
        print(f"Downloading the site's package of 2017: {url}")
        response = fetch(url, user_agent, timeout, waits, sleep)
        with open(zip_path + ".part", "wb") as handle:
            handle.write(response.content)
        os.replace(zip_path + ".part", zip_path)
    unpack_safely(zip_path, folder)
    with open(done, "w", encoding="utf-8") as handle:
        handle.write(f"{PACKAGE_URL} as archived on {PACKAGE_TIMESTAMP}\n")


# pages that the 2017 package names otherwise: (folder, page in the sources) -> page in the package
PACKAGE_NAMES = {("aristoxenus", "elementa_rhythmica02"): "Elementa_rhythmica_(lib._2)"}


class Package:
    """The pages of the 2017 package, by folder and page name (case ignored)."""

    def __init__(self, folder):
        root = os.path.join(folder, "testi")
        self.pages = {}
        if os.path.isdir(root):
            for sub in os.listdir(root):
                path = os.path.join(root, sub)
                if os.path.isdir(path):
                    for name in os.listdir(path):
                        stem, extension = os.path.splitext(name)
                        if extension.lower() in (".html", ".htm"):
                            self.pages[(sub.lower(), stem.lower())] = os.path.join(path, name)

    def get(self, source_folder, page):
        page = PACKAGE_NAMES.get((source_folder.lower(), page.lower()), page)
        path = self.pages.get((source_folder.lower(), page.lower()))
        if path is None:
            return None
        with open(path, "rb") as handle:
            return handle.read()


# Other digital editions of works of which no copy of the site's page survives (Galen from
# First1KGreek, Aelius Aristides from Perseus): `corpus/other_editions.csv` names, for each such
# page, the TEI file of the same work at a fixed commit and, if the page held one book, the book.
OTHER_EDITIONS = os.path.join("corpus", "other_editions.csv")
RAW_GITHUB = "https://raw.githubusercontent.com/{repository}/{commit}/{path}"
TEI = "{http://www.tei-c.org/ns/1.0}"
TEI_LEFT_OUT = {"head", "note", "bibl", "label", "ref", "gap", "teiHeader"}


def read_other_editions(path):
    """{url: row} of the table of other editions."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["url"]: row for row in csv.DictReader(handle)}


def edition_file(folder, row):
    return os.path.join(folder, row["repository"], row["commit"][:12], row["path"])


def fetch_other_editions(table, folder, user_agent="Mozilla/5.0", timeout=120, waits=ARCHIVE_WAITS,
                         sleep=time.sleep):
    """Download, once, every TEI file that the table names, at its commit."""
    for row in {edition_file(folder, row): row for row in table.values()}.values():
        target = edition_file(folder, row)
        if os.path.exists(target):
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        response = fetch(RAW_GITHUB.format(**row), user_agent, timeout, waits, sleep)
        with open(target + ".part", "wb") as handle:
            handle.write(response.content)
        os.replace(target + ".part", target)


def tei_text(xml, part=""):
    """The Greek text of a TEI edition (of one book, if `part` names it): every text node of the
    edition, with headings, notes, bibliographic references and gaps left out."""
    import xml.etree.ElementTree as ElementTree
    root = ElementTree.fromstring(xml)
    edition = next(div for div in root.iter(f"{TEI}div") if div.get("type") == "edition")
    if part:
        edition = next(div for div in edition.iter(f"{TEI}div")
                       if div.get("subtype") == "book" and div.get("n") == part)
    out = []
    stack = [(edition, False)]  # (node, its text done): no recursion, however deep the edition
    while stack:
        node, done = stack.pop()
        tag = node.tag.replace(TEI, "") if isinstance(node.tag, str) else ""
        if done:
            if node is not edition and node.tail:
                out.append(node.tail)
            continue
        if tag in TEI_LEFT_OUT:
            if node.tail:
                out.append(node.tail)
            continue
        if node.text:
            out.append(node.text)
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(list(node)))
    return " ".join(" ".join(out).split())


# the elision mark as the site writes it (the plain apostrophe, which the cleaning drops), for the
# apostrophes of other editions after a Greek letter
EDITION_APOSTROPHE = re.compile("(?<=[\u0370-\u03ff\u1f00-\u1fff])[\u2019\u02bc\u1fbd](?=\\s|$)")


def other_edition_copy(row, folder):
    """The text of the other edition that the table names for a page, as a Copy."""
    with open(edition_file(folder, row), "rb") as handle:
        text = tei_text(handle.read(), row.get("part", ""))
    text = EDITION_APOSTROPHE.sub("'", text)
    return Copy(row["collection"], f"{row['edition']}, {row['commit'][:7]}", pieces=[(text, True)])


def read_page_files(sources_csv):
    """{url: relative file path} for the kept pages: the page's path on the site."""
    files = {}
    with open(sources_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            files[row["url"]] = os.path.join(row["source_folder"], row["page"] + ".html")
    return files


class KeptPages:
    """The pages saved as downloaded, which a later run reads instead of downloading."""

    def __init__(self, folder, sources_csv):
        self.folder, self.files = folder, read_page_files(sources_csv)
        self.index = {}
        path = os.path.join(folder, PAGES_INDEX)
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as handle:
                self.index = {row["url"]: row for row in csv.DictReader(handle)}

    def get(self, url):
        """The kept page as (final URL, Memento-Datetime, bytes); empty bytes for a page the
        earlier run found missing; None for a page not kept."""
        row = self.index.get(url)
        if not row:
            return None
        if not row["file"]:
            return "", "", b""
        path = os.path.join(self.folder, row["file"])
        if not os.path.exists(path):
            return None
        with open(path, "rb") as handle:
            return row["final_url"], row["memento"], handle.read()

    def put(self, url, answer):
        """Keep a page as downloaded, or the fact that the archive does not hold it."""
        final_url, memento, content = answer
        if url in self.index and (self.index[url]["file"] or not content):
            return  # already kept, or still missing
        relative = ""
        if content:
            relative = self.files.get(url) or re.sub(r"[^\w.-]+", "_", url) + ".html"
            path = os.path.join(self.folder, relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".part", "wb") as handle:
                handle.write(content)
            os.replace(path + ".part", path)
        row = dict(url=url, file=relative, capture=capture_of(answer) if content else "", final_url=final_url,
                   memento=memento, bytes=len(content), sha256=hashlib.sha256(content).hexdigest() if content else "")
        write_rows(os.path.join(self.folder, PAGES_INDEX), INDEX_COLUMNS, [[row[c] for c in INDEX_COLUMNS]])
        self.index[url] = row


def write_rows(path, columns, rows):
    new_file = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(columns)
        writer.writerows(rows)


def copy_file(source, target):
    """Copy a text file; an interrupted copy is never taken for a whole one."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(source, target + ".part")
    os.replace(target + ".part", target)


def rebuild(sources_csv, texts_2025, out_dir, timestamp, select="tonos", also=(), controls=0,
            delay=2.0, user_agent="Mozilla/5.0", timeout=60, waits=ARCHIVE_WAITS, sleep=time.sleep,
            keep_pages=None):
    """Build the corpus in `out_dir`; return False if some files are still to be done."""
    sources = read_sources(sources_csv)
    files = texts_in(texts_2025)
    chosen = select_files(texts_2025, sources, select, also, controls)
    kept = KeptPages(keep_pages, sources_csv) if keep_pages else None
    for genre, name in files:
        if (genre, author_name(name)) not in sources:
            raise ValueError(f"{genre}/{name} is not in {sources_csv}")
    print(f"{len(chosen)} of {len(files)} files to rebuild from the archive, "
          f"{sum(len(sources[genre, author_name(name)]) for genre, name in chosen)} pages; "
          f"the others are copied from {texts_2025}")

    # the files that are not rebuilt, as they are
    for genre, name in files:
        if (genre, name) in chosen:
            continue
        source, target = os.path.join(texts_2025, genre, name), os.path.join(out_dir, genre, name)
        if not (os.path.exists(target) and os.path.getsize(target) == os.path.getsize(source)):
            copy_file(source, target)

    failures, not_found, left = [0], [0], []
    for genre, name in tqdm(chosen, desc="Files"):
        target = os.path.join(out_dir, genre, name)
        if os.path.exists(target):
            continue
        urls = sources[genre, author_name(name)]
        print(f"{genre} | {name}: {len(urls)} pages")
        missing = []
        try:
            pages = download_pages(urls, delay=delay, user_agent=user_agent, timeout=timeout,
                                   failures=failures, missing=missing, waits=waits, sleep=sleep,
                                   not_found=not_found, via=lambda url: archive_url(url, timestamp),
                                   saved=kept.get if kept else None, keep=kept.put if kept else None)
        except SourceUnreachable as error:
            print(f"\nThe run stopped: {error}. Nothing is lost: run the command again "
                  "later and it resumes from this file.")
            return False
        except TemporaryFailure as error:
            print(f"  {genre} | {name} not written: {error}")
            left.append(f"{genre} | {name}")
            continue
        if missing:
            record_missing(out_dir, genre, author_name(name), missing)

        text_2025 = read_text(texts_2025, genre, name)
        tokens_2025 = text_2025.split()
        pages = [(url, paragraphs, capture_of(answer)) for url, paragraphs, answer in pages]
        tokens, records, examples = rebuild_tokens(tokens_2025, pages)
        counts = {status: sum(1 for record in records if record[1] == status)
                  for status in ("replaced", "unchanged", "missing", "not found in the 2025 text")}
        if same_letters(tokens, tokens_2025):
            status = "unchanged"
            copy_file(os.path.join(texts_2025, genre, name), target)
        else:
            status = "rebuilt" if not counts["missing"] + counts["not found in the 2025 text"] \
                else "rebuilt in part"
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target + ".part", "w", encoding="utf-8") as handle:
                handle.write(one_sentence_per_line(" ".join(tokens)))
            os.replace(target + ".part", target)
        if counts["not found in the 2025 text"]:
            candidate = os.path.join(out_dir + "_candidates", genre, name)
            os.makedirs(os.path.dirname(candidate), exist_ok=True)
            with open(candidate, "w", encoding="utf-8") as handle:
                for (url, page_status, _, _, _, _), (_, paragraphs, _) in zip(records, pages):
                    if page_status == "not found in the 2025 text":
                        handle.write(f"# {url}\n")
                        handle.write(one_sentence_per_line(" ".join(clean_paragraphs(paragraphs))))
                        handle.write("\n")
        changed = sum(record[5] for record in records)
        captures = sorted(record[2] for record in records if record[2])
        write_rows(os.path.join(out_dir, PAGES), PAGE_COLUMNS,
                   [(genre, name, *record) for record in records])
        write_rows(os.path.join(out_dir, REPORT), REPORT_COLUMNS, [(
            genre, name, status, len(records), counts["replaced"], counts["unchanged"],
            counts["missing"], counts["not found in the 2025 text"],
            captures[0] if captures else "", captures[-1] if captures else "",
            len(tokens_2025), len(tokens), changed, " | ".join(examples))])
        print(f"  {status}: {counts['replaced']} pages replaced, {counts['unchanged']} unchanged, "
              f"{counts['missing']} missing, {counts['not found in the 2025 text']} not found; "
              f"{changed} words changed")
    if left:
        print(f"\n{len(left)} files could not be downloaded completely: " + "; ".join(left)
              + ". Run the command again to try them once more.")
        return False
    return True


def read_page_info(sources_csv):
    """{url: (source folder, page)} as listed in the sources."""
    with open(sources_csv, encoding="utf-8", newline="") as handle:
        return {row["url"]: (row["source_folder"], row["page"]) for row in csv.DictReader(handle)}


def build_raw(sources_csv, texts_2025, out_dir, timestamp, package_dir=None, keep_2025=False,
              delay=2.0, user_agent="Mozilla/5.0", timeout=60, waits=ARCHIVE_WAITS, sleep=time.sleep,
              keep_pages=None, other_editions=None, other_editions_dir=None):
    """Build every author file from copies of its pages only; return False if the run stopped.

    The copies are the Wayback Machine's (kept in `keep_pages`, downloaded when not kept yet)
    and, when `package_dir` is given, the site's package of 2017. For each page the first
    copy that is the same version as the 2025 text is used, else the closest one; its text
    is read whole, each piece once, and cleaned with the corrected cleaning. The 2025 text
    is only compared, to tell versions apart and to place the pages, except for the text
    that no copy accounts for (the pages without any copy above all): kept in place when
    `keep_2025`, left out otherwise. Either way it is listed in raw_gaps.csv, and when it is
    left out it is written to `<out_dir>_without_copy`; copies that differ from the 2025
    text so far that they cannot be placed in it go to `<out_dir>_candidates` when the 2025
    text is kept. A page of which no copy of the site's page survives is taken, where
    `other_editions` (a table, see `read_other_editions`) names one, from another digital
    edition of the same work, kept in `other_editions_dir`.
    """
    sources = read_sources(sources_csv)
    info = read_page_info(sources_csv)
    files = texts_in(texts_2025)
    for genre, name in files:
        if (genre, author_name(name)) not in sources:
            raise ValueError(f"{genre}/{name} is not in {sources_csv}")
    kept = KeptPages(keep_pages, sources_csv) if keep_pages else None
    package = Package(package_dir) if package_dir else None
    editions = other_editions or {}
    print(f"{len(files)} files from copies of their pages: the Wayback Machine's"
          + (f", then the site's package of 2017 ({len(package.pages)} pages)" if package else "")
          + (f", and for {len(editions)} pages of which no copy survives, other digital editions"
             if editions else "")
          + ("; the 2025 text without any copy is kept" if keep_2025
             else "; the 2025 text without any copy is left out"))

    def copies_of(url, paragraphs, answer):
        found = False
        if answer and answer[2]:
            found = True
            yield Copy("archive", capture_of(answer), answer[2], paragraphs)
        if package is not None:
            html = package.get(*info[url])
            if html is not None:
                found = True
                yield Copy("2017", PACKAGE_CAPTURE, html)
        if not found and url in editions:
            yield other_edition_copy(editions[url], other_editions_dir)

    # a file is done once its row is in the report (written last); a file left without any
    # text is not written at all: no copy of any of its pages survives
    done = {}
    report_path = os.path.join(out_dir, RAW_REPORT)
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8", newline="") as handle:
            done = {(row["genre"], row["file"]): int(row["words_now"]) for row in csv.DictReader(handle)}
    failures, not_found = [0], [0]
    for genre, name in tqdm(files, desc="Files"):
        target = os.path.join(out_dir, genre, name)
        if (genre, name) in done and (os.path.exists(target) or not done[genre, name]):
            continue
        urls = sources[genre, author_name(name)]
        missing = []
        try:
            pages = download_pages(urls, delay=delay, user_agent=user_agent, timeout=timeout,
                                   failures=failures, missing=missing, waits=waits, sleep=sleep,
                                   not_found=not_found, via=lambda url: archive_url(url, timestamp),
                                   saved=kept.get if kept else None, keep=kept.put if kept else None,
                                   give_up=True)
        except SourceUnreachable as error:
            print(f"\nThe run stopped: {error}. Nothing is lost: run the command again "
                  "later and it resumes from this file.")
            return False

        tokens_2025 = read_text(texts_2025, genre, name).split()
        compared_2025 = comparable(tokens_2025)
        hashes = gram_hashes(compared_2025)
        chosen = [(url, *choose_copy(copies_of(url, paragraphs, answer), hashes, compared_2025))
                  for url, paragraphs, answer in pages]
        tokens, records, gaps, set_aside = build_from_copies(tokens_2025, chosen, keep_2025, compared_2025, hashes)
        del hashes

        if not tokens:
            print(f"{genre} | {name}: no copy of any of its pages: left out of the corpus")
        elif same_letters(tokens, tokens_2025):
            copy_file(os.path.join(texts_2025, genre, name), target)  # the same words: lemmas reusable
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target + ".part", "w", encoding="utf-8") as handle:
                handle.write(one_sentence_per_line(" ".join(tokens)))
            os.replace(target + ".part", target)
        for folder, parts in ((out_dir + "_candidates", [(f"# {url} ({copy.source} {copy.capture}, "
                                                          f"share in 2025 {copy.share:.3f})", copy.full)
                                                         for url, copy in set_aside]),
                              (out_dir + "_without_copy", [] if keep_2025 else
                               [(f"# after {after or 'the start'}, before {before or 'the end'}", words)
                                for after, before, words in gaps])):
            if parts:
                path = os.path.join(folder, genre, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    for header, words in parts:
                        handle.write(header + "\n" + one_sentence_per_line(" ".join(words)) + "\n")
        if missing:
            record_missing(out_dir, genre, author_name(name), missing)

        count = collections.Counter(record[1] for record in records)
        used = collections.Counter(record[2] for record in records if record[10] == "yes")
        used["other editions"] = sum(n for source, n in used.items() if source not in ("archive", "2017"))
        gap_words = sum(len(words) for _, _, words in gaps)
        write_rows(os.path.join(out_dir, RAW_PAGES), RAW_PAGE_COLUMNS,
                   [(genre, name, *record) for record in records])
        if gaps:
            write_rows(os.path.join(out_dir, RAW_GAPS), RAW_GAP_COLUMNS,
                       [(genre, name, after, before, len(words), "yes" if keep_2025 else "no",
                         " ".join(words[:12])) for after, before, words in gaps])
        different = count["different version"] + count["not in the 2025 text"]
        write_rows(os.path.join(out_dir, RAW_REPORT), RAW_REPORT_COLUMNS, [(
            genre, name, len(records), count["same version"], different, count["no copy"],
            used["archive"], used["2017"], used["other editions"], len(tokens_2025), len(tokens),
            sum(record[6] for record in records), sum(record[7] for record in records),
            sum(record[8] for record in records), gap_words, gap_words if keep_2025 else 0)])
        print(f"{genre} | {name}: {count['same version']} pages the same version as in 2025, "
              f"{different} different, {count['no copy']} without a copy; "
              f"{gap_words} words of the 2025 text without a copy"
              + (" (kept)" if keep_2025 else " (left out)" if gap_words else ""))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources", default="corpus/sources.csv")
    parser.add_argument("--texts-2025", default="data/clean_2025", help="the texts as cleaned in 2025")
    parser.add_argument("--out", default="data/clean_archive")
    parser.add_argument("--timestamp", default="20251118",
                        help="the archive copy wanted, as YYYYMMDD[hhmmss]; the nearest one is served")
    parser.add_argument("--select", choices=["all", "tonos", "none"], default="tonos",
                        help="all: every file; tonos: the files whose 2025 text lost vowels (default); "
                             "none: only --also")
    parser.add_argument("--also", nargs="*", default=[], metavar="GENRE/AUTHOR",
                        help="files to rebuild as well, e.g. 'Lirica monodica - melica/Saffo'")
    parser.add_argument("--controls", type=int, default=0,
                        help="files that were not damaged, rebuilt as a check of the procedure")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between requests")
    parser.add_argument("--user-agent", default="Mozilla/5.0")
    parser.add_argument("--keep-pages", metavar="FOLDER",
                        help="save every page as downloaded here, and read it from here next time")
    parser.add_argument("--build", choices=["splice", "raw"], default="splice",
                        help="splice: correct the 2025 texts where a copy reproduces them (default); "
                             "raw: build every file from copies of its pages only")
    parser.add_argument("--package", metavar="FOLDER",
                        help="with --build raw: the site's package of 2017, downloaded here if missing")
    parser.add_argument("--other-editions", metavar="CSV", default=OTHER_EDITIONS,
                        help="with --build raw: other digital editions for pages of which no copy survives")
    parser.add_argument("--other-editions-dir", metavar="FOLDER", default=os.path.join("data", "other_editions"),
                        help="with --build raw: where the files of the other editions are downloaded")
    parser.add_argument("--without-copy", choices=["drop", "keep-2025"], default="drop",
                        help="with --build raw: the 2025 text that no copy accounts for is left out "
                             "(default) or kept in place")
    args = parser.parse_args()
    if args.build == "raw":
        if args.package:
            fetch_package(args.package, user_agent=args.user_agent)
        editions = read_other_editions(args.other_editions)
        if editions:
            fetch_other_editions(editions, args.other_editions_dir, user_agent=args.user_agent)
        complete = build_raw(args.sources, args.texts_2025, args.out, args.timestamp,
                             package_dir=args.package, keep_2025=args.without_copy == "keep-2025",
                             delay=args.delay, user_agent=args.user_agent, keep_pages=args.keep_pages,
                             other_editions=editions, other_editions_dir=args.other_editions_dir)
    else:
        complete = rebuild(args.sources, args.texts_2025, args.out, args.timestamp, select=args.select,
                           also=args.also, controls=args.controls, delay=args.delay,
                           user_agent=args.user_agent, keep_pages=args.keep_pages)
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()
