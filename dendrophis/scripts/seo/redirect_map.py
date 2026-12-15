#!/usr/bin/env python3
"""Map old URLs to new URLs for a site migration, with fuzzy matching and review flags.

  redirect_map.py old-urls.txt new-urls.txt                     # CSV report to stdout
  redirect_map.py old.csv new.csv --format nginx -o redirects.conf
  redirect_map.py old.txt new.txt --format apache --min-confidence 0.8
  redirect_map.py old.txt new.txt --format vercel -o redirects.json
  redirect_map.py old.txt new.txt --format cloudflare-bulk --host www.example.com -o bulk.csv

Inputs are text files (one URL or path per line) or CSV files (a 'url'/'address'
column, otherwise the first column). Matching, in order:

  exact    same normalised path (case, trailing slash, index files, .html/.php)
  slug     same last path segment, unique in the new site
  fuzzy    best similarity of slug and path tokens above --threshold
  parent   nearest new URL that is an ancestor directory of the old path
  none     no candidate: decide manually (410, a hub page, or restore content)

Output formats: csv (report), json, nginx (map block), apache (Redirect 301),
netlify/cloudflare (_redirects), vercel (vercel.json "redirects"), cloudflare-bulk
(CSV for a Cloudflare Bulk Redirects list; relative URLs need --host). Server
formats include only rows at or above --min-confidence and never redirect a URL
to itself.

Exit status: 0 ok, 1 when --fail-on-unmatched and something is unmatched or
flagged for review, 2 input error. Python 3.9+ standard library only. No network.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from difflib import SequenceMatcher
from urllib.parse import unquote, urlsplit

STOP = {
    "a",
    "an",
    "and",
    "the",
    "of",
    "for",
    "to",
    "in",
    "on",
    "with",
    "or",
    "how",
    "what",
    "is",
    "your",
    "my",
    "html",
    "htm",
    "php",
    "asp",
    "aspx",
    "index",
    "www",
}
INDEX_FILES = ("index.html", "index.htm", "index.php", "default.aspx", "default.asp")
EXT = re.compile(r"\.(html?|php|aspx?|jsp|cfm)$", re.I)


def read_urls(path: str) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as fileHandle:
        fileText = fileHandle.read()
    lines = [line for line in fileText.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        return []
    if path.lower().endswith(".csv") or ("," in lines[0] and not lines[0].lower().startswith(("http", "/"))):
        csvRows = list(csv.reader(io.StringIO("\n".join(lines))))
        if csvRows[0] and csvRows[0][0].strip().lower().startswith(("http", "/")):
            columnIndex, bodyRows = 0, csvRows  # no header row
        else:
            headerNames = [headerName.strip().lower() for headerName in csvRows[0]]
            columnIndex = next(
                (
                    headerNames.index(columnName)
                    for columnName in ("url", "address", "loc", "old", "new", "path")
                    if columnName in headerNames
                ),
                0,
            )
            bodyRows = csvRows[1:]
        return [
            csvRow[columnIndex].strip()
            for csvRow in bodyRows
            if len(csvRow) > columnIndex and csvRow[columnIndex].strip()
        ]
    return [line.strip() for line in lines]


def path_of(url: str) -> str:
    urlParts = urlsplit(
        url
        if re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I)
        else "http://x" + ("" if url.startswith("/") else "/") + url
    )
    return urlParts.path or "/"


def norm_path(url: str) -> str:
    path = unquote(path_of(url)).lower()
    for indexFile in INDEX_FILES:
        if path.endswith("/" + indexFile):
            path = path[: -len(indexFile)]
    path = EXT.sub("", path)
    path = re.sub(r"/{2,}", "/", path)
    if len(path) > 1:
        path = path.rstrip("/")
    return path or "/"


def slug(url: str) -> str:
    normalizedPath = norm_path(url)
    return normalizedPath.rsplit("/", 1)[-1] if normalizedPath != "/" else ""


def tokens(sourceText: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9]+", sourceText.lower())
        if token and token not in STOP and not (token.isdigit() and len(token) <= 2)
    }


def similarity(old: str, new: str) -> float:
    oldSlug, newSlug = slug(old), slug(new)
    slugRatio = SequenceMatcher(None, oldSlug, newSlug).ratio() if oldSlug and newSlug else 0.0
    oldTokens, newTokens = tokens(norm_path(old)), tokens(norm_path(new))
    pathJaccard = len(oldTokens & newTokens) / len(oldTokens | newTokens) if oldTokens | newTokens else 0.0
    oldSlugTokens, newSlugTokens = tokens(oldSlug), tokens(newSlug)
    slugJaccard = (
        len(oldSlugTokens & newSlugTokens) / len(oldSlugTokens | newSlugTokens) if oldSlugTokens | newSlugTokens else 0.0
    )
    return round(0.4 * slugRatio + 0.35 * slugJaccard + 0.25 * pathJaccard, 3)


def build_map(oldUrls: list[str], newUrls: list[str], threshold: float, reviewMargin: float) -> list[dict]:
    byNormalizedPath: dict[str, str] = {}
    bySlug: dict[str, list[str]] = {}
    for newUrl in newUrls:
        byNormalizedPath.setdefault(norm_path(newUrl), newUrl)
        urlSlug = slug(newUrl)
        if urlSlug:
            bySlug.setdefault(urlSlug, []).append(newUrl)
    oldNormalizedPaths = {norm_path(oldUrl) for oldUrl in oldUrls}
    mappingRows = []
    for oldUrl in dict.fromkeys(oldUrls):
        normalizedPath = norm_path(oldUrl)
        row = {"old": oldUrl, "new": "", "method": "none", "confidence": 0.0, "review": True, "note": ""}
        if normalizedPath in byNormalizedPath:
            row.update(new=byNormalizedPath[normalizedPath], method="exact", confidence=1.0, review=False)
            if path_of(byNormalizedPath[normalizedPath]) == path_of(oldUrl):
                row["note"] = "same path - no redirect needed unless the host changes"
        elif slug(oldUrl) and len(bySlug.get(slug(oldUrl), [])) == 1:
            row.update(new=bySlug[slug(oldUrl)][0], method="slug", confidence=0.9, review=False)
        else:
            scoredCandidates = sorted(((similarity(oldUrl, newUrl), newUrl) for newUrl in newUrls), reverse=True)
            if scoredCandidates and scoredCandidates[0][0] >= threshold:
                bestCandidate, runnerUp = scoredCandidates[0], scoredCandidates[1] if len(scoredCandidates) > 1 else (0.0, "")
                isAmbiguous = runnerUp[0] >= bestCandidate[0] - reviewMargin
                row.update(
                    new=bestCandidate[1],
                    method="fuzzy",
                    confidence=bestCandidate[0],
                    review=isAmbiguous or bestCandidate[0] < threshold + 0.15,
                )
                if isAmbiguous:
                    row["note"] = f"close alternative: {runnerUp[1]} ({runnerUp[0]})"
            else:
                parentPath = normalizedPath
                while parentPath not in ("", "/"):
                    parentPath = parentPath.rsplit("/", 1)[0] or "/"
                    if parentPath in byNormalizedPath and parentPath != "/":
                        row.update(
                            new=byNormalizedPath[parentPath],
                            method="parent",
                            confidence=0.3,
                            review=True,
                            note="redirects to a parent section; check relevance or serve 410",
                        )
                        break
                if row["method"] == "none":
                    row["note"] = "no match: map manually, restore the content, or return 410"
                    if scoredCandidates:
                        row["note"] += f" (closest: {scoredCandidates[0][1]} {scoredCandidates[0][0]})"
        if row["new"] and norm_path(row["new"]) in oldNormalizedPaths and norm_path(row["new"]) != normalizedPath:
            row["note"] = (row["note"] + "; " if row["note"] else "") + "target is also an old URL - check for chains"
        mappingRows.append(row)
    return mappingRows


def target_for(url: str, keepHost: bool) -> str:
    """Path (plus query) of the target, or the full URL for cross-domain moves."""
    if keepHost and re.match(r"^https?://", url, re.I):
        return url
    query = urlsplit(url).query if re.match(r"^https?://", url, re.I) else ""
    return path_of(url) + (f"?{query}" if query else "")


FORMATS = ("csv", "json", "nginx", "apache", "netlify", "vercel", "cloudflare-bulk")
VERCEL_SPECIAL = re.compile(r"([:()*?+{}\\])")


def is_absolute(url: str) -> bool:
    return bool(re.match(r"^https?://", url, re.I))


def vercel_source(path: str) -> str:
    """Escape path-to-regexp syntax so the source matches literally."""
    return VERCEL_SPECIAL.sub(r"\\\1", path)


def bulk_source(url: str, host: str | None) -> str:
    """Cloudflare Bulk Redirects source: host + path, no scheme, no query string."""
    if is_absolute(url):
        urlParts = urlsplit(url)
        return urlParts.netloc.lower() + (urlParts.path or "/")
    if not host:
        raise ValueError("cloudflare-bulk needs --host for relative old URLs (e.g. --host www.example.com)")
    return host.lower() + path_of(url)


def bulk_target(url: str, host: str | None) -> str:
    """Cloudflare Bulk Redirects target: always an absolute URL."""
    if is_absolute(url):
        return url
    if not host:
        raise ValueError("cloudflare-bulk needs --host for relative new URLs (e.g. --host www.example.com)")
    return f"https://{host.lower()}" + target_for(url, False)


def render(mappingRows: list[dict], outputFormat: str, minConfidence: float, absoluteTargets: bool, host: str | None = None) -> str:
    if outputFormat == "json":
        return json.dumps(mappingRows, indent=2)
    if outputFormat == "csv":
        outputBuffer = io.StringIO()
        csvWriter = csv.writer(outputBuffer, lineterminator="\n")
        csvWriter.writerow(["old", "new", "method", "confidence", "review", "note"])
        for mappingRow in mappingRows:
            csvWriter.writerow(
                [
                    mappingRow["old"],
                    mappingRow["new"],
                    mappingRow["method"],
                    f"{mappingRow['confidence']:.2f}",
                    "yes" if mappingRow["review"] else "no",
                    mappingRow["note"],
                ]
            )
        return outputBuffer.getvalue()
    usableRows = [
        mappingRow
        for mappingRow in mappingRows
        if mappingRow["new"]
        and mappingRow["confidence"] >= minConfidence
        and path_of(mappingRow["old"]) != path_of(mappingRow["new"])
    ]
    lines = []
    if outputFormat == "nginx":
        lines.append("# Generated by redirect_map.py - review before deploying.")
        lines.append("# In the http {} block:")
        lines.append("map $uri $redirect_target {")
        lines.append('    default "";')
        for mappingRow in usableRows:
            lines.append(
                f"    {nginx_quote(path_of(mappingRow['old']))} "
                f"{nginx_quote(target_for(mappingRow['new'], absoluteTargets))};"
            )
        lines.append("}")
        lines.append("# In the server {} block:")
        lines.append("# if ($redirect_target) { return 301 $redirect_target; }")
    elif outputFormat == "apache":
        # RedirectMatch with an anchored pattern: plain "Redirect" is a prefix match, so
        # "Redirect /contact /contact/" would loop.
        lines.append("# Generated by redirect_map.py - review before deploying.")
        for mappingRow in usableRows:
            pattern = "^" + re.sub(r"([.+?*\[\]{}|\\^$])", r"\\\1", path_of(mappingRow["old"])) + "$"
            lines.append(
                f"RedirectMatch 301 {apache_quote(pattern)} "
                f"{apache_quote(target_for(mappingRow['new'], absoluteTargets))}"
            )
    elif outputFormat == "netlify":
        # Netlify normalises trailing slashes before matching and Cloudflare Pages handles
        # them itself, so a slash-only rule would loop; leave those to the platform.
        lines.append("# Generated by redirect_map.py - review before deploying.")
        for mappingRow in usableRows:
            sourceUrl, targetUrl = path_of(mappingRow["old"]), target_for(mappingRow["new"], absoluteTargets)
            if sourceUrl.rstrip("/") == targetUrl.rstrip("/"):
                lines.append(f"# skipped (trailing-slash only): {sourceUrl} -> {targetUrl}")
                continue
            lines.append(f"{sourceUrl.replace(' ', '%20')} {targetUrl.replace(' ', '%20')} 301")
    elif outputFormat == "vercel":
        # Vercel strips or adds trailing slashes itself (trailingSlash setting), so a
        # slash-only rule would loop; leave those to the platform like netlify.
        redirects = []
        for mappingRow in usableRows:
            sourceUrl, targetUrl = path_of(mappingRow["old"]), target_for(mappingRow["new"], absoluteTargets)
            if sourceUrl.rstrip("/") == targetUrl.rstrip("/"):
                continue
            redirects.append({"source": vercel_source(sourceUrl), "destination": targetUrl, "statusCode": 301})
        return json.dumps({"redirects": redirects}, indent=2) + "\n"
    elif outputFormat == "cloudflare-bulk":
        # No header row and no comments are allowed in the import file.
        outputBuffer = io.StringIO()
        csvWriter = csv.writer(outputBuffer, lineterminator="\n")
        seenSources = set()
        for mappingRow in usableRows:
            sourceUrl, targetUrl = bulk_source(mappingRow["old"], host), bulk_target(mappingRow["new"], host)
            if sourceUrl in seenSources or sourceUrl.rstrip("/") == re.sub(r"^https?://", "", targetUrl, flags=re.I).rstrip(
                "/"
            ):
                continue
            seenSources.add(sourceUrl)
            csvWriter.writerow([sourceUrl, targetUrl, 301])
        return outputBuffer.getvalue()
    return "\n".join(lines) + "\n"


def nginx_quote(textToQuote: str) -> str:
    return '"' + textToQuote.replace("\\", "\\\\").replace('"', '\\"') + '"'


def apache_quote(textToQuote: str) -> str:
    return f'"{textToQuote}"' if re.search(r"\s", textToQuote) else textToQuote


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an old->new 301 redirect map with fuzzy matching.",
        epilog="Exit codes: 0 ok, 1 unmatched/review rows with --fail-on-unmatched, 2 input error.",
    )
    parser.add_argument("old", help="file with old URLs (txt or csv)")
    parser.add_argument("new", help="file with new URLs (txt or csv)")
    parser.add_argument("--format", choices=FORMATS, default="csv")
    parser.add_argument("--threshold", type=float, default=0.55, help="minimum fuzzy similarity 0-1 (default 0.55)")
    parser.add_argument(
        "--review-margin",
        type=float,
        default=0.05,
        help="flag fuzzy matches whose runner-up is this close (default 0.05)",
    )
    parser.add_argument(
        "--min-confidence", type=float, default=0.7, help="lowest confidence written to server formats (default 0.7)"
    )
    parser.add_argument("--absolute-targets", action="store_true", help="keep scheme+host in targets (cross-domain moves)")
    parser.add_argument("--host", help="host for relative URLs in cloudflare-bulk output (e.g. www.example.com)")
    parser.add_argument("--fail-on-unmatched", action="store_true", help="exit 1 if any row is unmatched or needs review")
    parser.add_argument("-o", "--output", help="write to a file instead of stdout")
    parsedArgs = parser.parse_args(argv)
    try:
        oldUrls, newUrls = read_urls(parsedArgs.old), read_urls(parsedArgs.new)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not oldUrls or not newUrls:
        print("error: both URL lists must be non-empty", file=sys.stderr)
        return 2
    mappingRows = build_map(oldUrls, newUrls, parsedArgs.threshold, parsedArgs.review_margin)
    try:
        renderedOutput = render(
            mappingRows, parsedArgs.format, parsedArgs.min_confidence, parsedArgs.absolute_targets, parsedArgs.host
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if parsedArgs.output:
        with open(parsedArgs.output, "w", encoding="utf-8") as outputFileHandle:
            outputFileHandle.write(renderedOutput)
    else:
        sys.stdout.write(renderedOutput)
    methodCounts: dict[str, int] = {}
    for mappingRow in mappingRows:
        methodCounts[mappingRow["method"]] = methodCounts.get(mappingRow["method"], 0) + 1
    reviewCount = sum(1 for mappingRow in mappingRows if mappingRow["review"])
    print(
        f"{len(mappingRows)} old URLs: "
        + ", ".join(f"{methodName}={countValue}" for methodName, countValue in sorted(methodCounts.items()))
        + f"; needs review={reviewCount}",
        file=sys.stderr,
    )
    return 1 if parsedArgs.fail_on_unmatched and (reviewCount or methodCounts.get("none")) else 0


if __name__ == "__main__":
    sys.exit(main())