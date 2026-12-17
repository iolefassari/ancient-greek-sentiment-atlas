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
from bs4 import BeautifulSoup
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


def clean_paragraphs(paragraphs, as_in_2025=False):
    """Clean the paragraphs of a page and keep those with Greek text, in order."""
    cleaned = [clean_text(paragraph, as_in_2025=as_in_2025) for paragraph in paragraphs]
    return [text for text in cleaned if GREEK_LETTER.search(text)]


def download_pages(urls, delay=1.0, user_agent="Mozilla/5.0", timeout=20, failures=None,
                   missing=None, waits=RETRY_WAITS, sleep=time.sleep, not_found=None, via=None,
                   saved=None, keep=None):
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
    missing, so that nothing is lost if a later page of the author fails.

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
