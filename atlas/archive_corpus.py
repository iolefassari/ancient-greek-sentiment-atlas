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
import csv
import difflib
import hashlib
import os
import re
import shutil
import time
import unicodedata
from email.utils import parsedate_to_datetime

from tqdm.auto import tqdm

from .analyze import author_name
from .build_corpus import (MISSING_PAGES, SourceUnreachable, TemporaryFailure, clean_paragraphs,
                           download_pages, one_sentence_per_line, read_sources, record_missing)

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
    position = start
    while True:
        try:
            position = tokens.index(first, position)
        except ValueError:
            return None
        if tokens[position:position + length] == part:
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


PAGES_INDEX = "pages_index.csv"
INDEX_COLUMNS = ["url", "file", "capture", "final_url", "memento", "bytes", "sha256"]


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
    args = parser.parse_args()
    complete = rebuild(args.sources, args.texts_2025, args.out, args.timestamp, select=args.select,
                       also=args.also, controls=args.controls, delay=args.delay,
                       user_agent=args.user_agent, keep_pages=args.keep_pages)
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()
