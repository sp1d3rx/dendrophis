#!/usr/bin/env python3
"""Technical SEO audit for a static site build or a crawler CSV export.

Two input modes, both offline:

  site_audit.py html DIR --base-url https://example.com [--clean-urls]
      Scan every *.html file in a build directory (Hugo, Jekyll, Astro, Next export,
      a wget mirror...). Checks indexability, canonicals, broken internal links,
      orphan pages, duplicate titles and click depth.

  site_audit.py csv crawl.csv
      Read a crawl export (Screaming Frog, Sitebulb, a custom crawler) with at least
      a URL and a status column. Checks status codes, redirect chains and loops,
      canonicals pointing at non-200 URLs, noindex and URL hygiene.

Exit status: 0 = no findings at or above --fail-on, 1 = findings, 2 = usage error.
Python 3.9+ standard library only. No network access.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict, deque
from html.parser import HTMLParser
from urllib.parse import unquote, urldefrag, urljoin, urlsplit, urlunsplit

SEVERITIES = ("error", "warning", "notice")
SEVERITY_RANK = {"error": 3, "warning": 2, "notice": 1}


class Finding:
    __slots__ = ("severity", "code", "url", "message")

    def __init__(self, severity: str, code: str, url: str, message: str) -> None:
        self.severity = severity
        self.code = code
        self.url = url
        self.message = message

    def as_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code, "url": self.url, "message": self.message}


# --------------------------------------------------------------------------- HTML parsing


class PageParser(HTMLParser):
    """Collect the handful of tags a technical audit needs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.titles: list[str] = []
        self.canonicals: list[str] = []
        self.robots: list[str] = []
        self.links: list[tuple[str, str]] = []  # (href, rel)
        self._isInTitle = False
        self._titleBuffer: list[str] = []

    def handle_starttag(self, tag: str, attributes: list) -> None:
        attributeMap = {attributeName.lower(): (attributeValue or "") for attributeName, attributeValue in attributes}
        if tag == "title":
            self._isInTitle = True
            self._titleBuffer = []
        elif tag == "meta":
            metaName = attributeMap.get("name", "").lower()
            if metaName in ("robots", "googlebot"):
                self.robots.append(attributeMap.get("content", "").lower())
        elif tag == "link":
            relValues = attributeMap.get("rel", "").lower().split()
            if "canonical" in relValues:
                self.canonicals.append(attributeMap.get("href", "").strip())
        elif tag == "a" and "href" in attributeMap:
            self.links.append((attributeMap["href"].strip(), attributeMap.get("rel", "").lower()))

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._isInTitle:
            self._isInTitle = False
            self.titles.append(" ".join("".join(self._titleBuffer).split()))

    def handle_data(self, textChunk: str) -> None:
        if self._isInTitle:
            self._titleBuffer.append(textChunk)


def robots_flags(values: list[str]) -> set[str]:
    flags: set[str] = set()
    for contentValue in values:
        for directive in contentValue.split(","):
            directive = directive.strip()
            if directive == "none":
                flags.update({"noindex", "nofollow"})
            elif directive:
                flags.add(directive)
    return flags


# --------------------------------------------------------------------------- URL helpers


def page_key(path: str) -> str:
    """Normalise a URL path so /a, /a/, /a.html and /a/index.html compare equal."""
    path = unquote(path or "/")
    if path.endswith("/index.html"):
        path = path[: -len("index.html")]
    elif path.endswith(".html"):
        path = path[: -len(".html")]
    if len(path) > 1:
        path = path.rstrip("/")
    return path or "/"


def file_to_url(relativePath: str, baseUrl: str, useCleanUrls: bool) -> str:
    relativePath = relativePath.replace(os.sep, "/")
    if relativePath == "index.html":
        path = "/"
    elif relativePath.endswith("/index.html"):
        path = "/" + relativePath[: -len("index.html")]
    elif useCleanUrls and relativePath.endswith(".html"):
        path = "/" + relativePath[: -len(".html")]
    else:
        path = "/" + relativePath
    return baseUrl.rstrip("/") + path


def strip_fragment(url: str) -> str:
    return urldefrag(url)[0]


def without_query(url: str) -> str:
    urlParts = urlsplit(url)
    return urlunsplit((urlParts.scheme, urlParts.netloc, urlParts.path, "", ""))


# --------------------------------------------------------------------------- html mode


def audit_html(rootDir: str, baseUrl: str, useCleanUrls: bool, max_depth: int) -> tuple[list[Finding], dict]:
    baseUrlParts = urlsplit(baseUrl)
    if baseUrlParts.scheme not in ("http", "https") or not baseUrlParts.netloc:
        raise ValueError("--base-url must be an absolute http(s) URL, e.g. https://example.com")
    host = baseUrlParts.netloc.lower()

    pages: dict[str, dict] = {}  # key -> info
    for dirpath, _dirEntries, filePaths in os.walk(rootDir):
        for fileName in sorted(filePaths):
            if not fileName.lower().endswith((".html", ".htm")):
                continue
            fullPath = os.path.join(dirpath, fileName)
            relativePath = os.path.relpath(fullPath, rootDir)
            url = file_to_url(relativePath, baseUrl, useCleanUrls)
            pageParser = PageParser()
            with open(fullPath, encoding="utf-8", errors="replace") as fileHandle:
                pageParser.feed(fileHandle.read())
            key = page_key(urlsplit(url).path)
            pages[key] = {"url": url, "file": relativePath, "p": pageParser, "flags": robots_flags(pageParser.robots)}

    findings: list[Finding] = []
    inlinks: dict[str, set[str]] = defaultdict(set)
    graph: dict[str, set[str]] = defaultdict(set)
    titles: dict[str, list[str]] = defaultdict(list)

    def internal_key(absoluteUrl: str) -> str | None:
        urlParts = urlsplit(absoluteUrl)
        if urlParts.scheme not in ("http", "https") or urlParts.netloc.lower() != host:
            return None
        return page_key(urlParts.path)

    def asset_exists(absoluteUrl: str) -> bool:
        relativePath = unquote(urlsplit(absoluteUrl).path).lstrip("/")
        candidate = os.path.normpath(os.path.join(rootDir, relativePath))
        if not candidate.startswith(os.path.normpath(rootDir)):
            return False
        return os.path.isfile(candidate) or os.path.isfile(os.path.join(candidate, "index.html"))

    for key, info in sorted(pages.items()):
        url, pageParser, flags = info["url"], info["p"], info["flags"]

        # Titles
        if not pageParser.titles or not pageParser.titles[0]:
            findings.append(Finding("error", "title-missing", url, "Page has no <title>."))
        else:
            if len(pageParser.titles) > 1:
                findings.append(Finding("warning", "title-multiple", url, f"{len(pageParser.titles)} <title> tags."))
            if "noindex" not in flags:
                titles[pageParser.titles[0].lower()].append(url)

        # Indexability
        if "noindex" in flags:
            findings.append(Finding("notice", "noindex", url, "Page is noindex (meta robots)."))
        if "nofollow" in flags:
            findings.append(
                Finding("warning", "nofollow-page", url, "Meta robots nofollow: links on this page are not followed.")
            )
        if (
            len(pageParser.robots) > 1
            and len({tuple(sorted(robots_flags([robotsValue]))) for robotsValue in pageParser.robots}) > 1
        ):
            findings.append(Finding("warning", "robots-conflict", url, f"Conflicting robots meta tags: {pageParser.robots}"))

        # Canonicals
        absoluteCanonical = None
        if not pageParser.canonicals:
            findings.append(Finding("warning", "canonical-missing", url, "No rel=canonical."))
        else:
            distinctCanonicals = {canonical for canonical in pageParser.canonicals}
            if len(distinctCanonicals) > 1:
                findings.append(
                    Finding(
                        "error",
                        "canonical-multiple",
                        url,
                        f"Multiple different canonicals {sorted(distinctCanonicals)}: Google may ignore all of them.",
                    )
                )
            rawCanonical = pageParser.canonicals[0]
            if not rawCanonical:
                findings.append(Finding("error", "canonical-empty", url, "rel=canonical with an empty href."))
            else:
                if not urlsplit(rawCanonical).scheme:
                    findings.append(
                        Finding(
                            "warning",
                            "canonical-relative",
                            url,
                            f"Canonical '{rawCanonical}' is relative; use an absolute URL.",
                        )
                    )
                absoluteCanonical = strip_fragment(urljoin(url, rawCanonical))
                canonicalKey = internal_key(absoluteCanonical)
                if canonicalKey is None:
                    findings.append(
                        Finding(
                            "warning",
                            "canonical-cross-domain",
                            url,
                            f"Canonical points to another host: {absoluteCanonical}",
                        )
                    )
                elif canonicalKey != key:
                    targetPage = pages.get(canonicalKey)
                    if targetPage is None:
                        findings.append(
                            Finding(
                                "error",
                                "canonical-target-missing",
                                url,
                                f"Canonical target {absoluteCanonical} does not exist in the build.",
                            )
                        )
                    else:
                        if "noindex" in targetPage["flags"]:
                            findings.append(
                                Finding(
                                    "error",
                                    "canonical-to-noindex",
                                    url,
                                    f"Canonical target {absoluteCanonical} is noindex.",
                                )
                            )
                        targetCanonicals = targetPage["p"].canonicals
                        if (
                            targetCanonicals
                            and internal_key(strip_fragment(urljoin(targetPage["url"], targetCanonicals[0])))
                            not in (canonicalKey, None)
                        ):
                            findings.append(
                                Finding(
                                    "warning",
                                    "canonical-chain",
                                    url,
                                    f"Canonical target {absoluteCanonical} canonicalises elsewhere ({targetCanonicals[0]}).",
                                )
                            )
                    if "noindex" in flags:
                        findings.append(
                            Finding(
                                "warning",
                                "noindex-and-canonical",
                                url,
                                "Page is noindex and canonicalises elsewhere: send one signal, not both.",
                            )
                        )
                elif (
                    absoluteCanonical != url
                    and without_query(absoluteCanonical).rstrip("/") == url.rstrip("/")
                    and absoluteCanonical.endswith("/") != url.endswith("/")
                ):
                    findings.append(
                        Finding(
                            "notice",
                            "canonical-slash-mismatch",
                            url,
                            f"Canonical {absoluteCanonical} differs from the served URL only by a trailing slash.",
                        )
                    )

        # Links
        hasFollowLinks = "nofollow" not in flags
        for href, relValue in pageParser.links:
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
                continue
            absoluteUrl = strip_fragment(urljoin(url, href))
            targetKey = internal_key(absoluteUrl)
            if targetKey is None:
                continue
            if targetKey in pages:
                if targetKey != key:
                    inlinks[targetKey].add(key)
                    if hasFollowLinks and "nofollow" not in relValue:
                        graph[key].add(targetKey)
                if urlsplit(absoluteUrl).scheme != baseUrlParts.scheme:
                    findings.append(
                        Finding(
                            "warning",
                            "link-scheme-mismatch",
                            url,
                            f"Internal link uses {urlsplit(absoluteUrl).scheme}: {href}",
                        )
                    )
            elif not asset_exists(absoluteUrl):
                findings.append(
                    Finding("error", "broken-internal-link", url, f"Link to {absoluteUrl} has no matching page or file.")
                )

    for titleText, titleUrls in titles.items():
        if len(titleUrls) > 1:
            for duplicateUrl in titleUrls:
                findings.append(
                    Finding(
                        "warning",
                        "title-duplicate",
                        duplicateUrl,
                        f"Title '{titleText[:70]}' is shared by {len(titleUrls)} indexable pages.",
                    )
                )

    home = "/"
    depth: dict[str, int] = {}
    if home in pages:
        depth[home] = 0
        queue = deque([home])
        while queue:
            currentKey = queue.popleft()
            for neighborKey in graph.get(currentKey, ()):
                if neighborKey not in depth:
                    depth[neighborKey] = depth[currentKey] + 1
                    queue.append(neighborKey)
    else:
        findings.append(
            Finding(
                "warning", "homepage-missing", baseUrl, "No index.html at the build root; click depth not computed."
            )
        )

    for key, info in sorted(pages.items()):
        if key == home or "noindex" in info["flags"]:
            continue
        if not inlinks.get(key):
            findings.append(Finding("warning", "orphan-page", info["url"], "No internal links point to this page."))
        elif home in pages and key not in depth:
            findings.append(
                Finding(
                    "warning",
                    "unreachable-from-home",
                    info["url"],
                    "Linked only from pages that cannot be reached from the homepage via followed links.",
                )
            )
        elif depth.get(key, 0) > max_depth:
            findings.append(
                Finding(
                    "notice",
                    "deep-page",
                    info["url"],
                    f"Click depth {depth[key]} from the homepage (limit {max_depth}).",
                )
            )

    stats = {
        "pages": len(pages),
        "indexable": sum(1 for pageInfo in pages.values() if "noindex" not in pageInfo["flags"]),
        "max_click_depth": max(depth.values()) if depth else None,
    }
    return findings, stats


# --------------------------------------------------------------------------- csv mode

COLUMN_ALIASES = {
    "url": ("url", "address", "page", "loc"),
    "status": ("status", "status code", "status_code", "http status", "response code"),
    "canonical": ("canonical", "canonical link element 1", "canonical_url", "canonical url"),
    "meta_robots": ("meta robots", "meta_robots", "meta robots 1", "robots"),
    "x_robots": ("x-robots-tag", "x_robots_tag", "x-robots-tag 1", "x robots tag"),
    "redirect": ("redirect", "redirect url", "redirect_url", "location", "redirect target", "redirect uri"),
}


def map_columns(header: list[str]) -> dict[str, str]:
    headerByName = {headerName.strip().lower(): headerName for headerName in header}
    columnMap = {}
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in headerByName:
                columnMap[field] = headerByName[alias]
                break
    return columnMap


def audit_csv(path: str, max_chain: int) -> tuple[list[Finding], dict]:
    with open(path, newline="", encoding="utf-8-sig") as fileHandle:
        reader = csv.DictReader(fileHandle)
        columnMap = map_columns(reader.fieldnames or [])
        if "url" not in columnMap or "status" not in columnMap:
            raise ValueError(f"CSV needs a URL column and a status column; found {reader.fieldnames}")
        rows = list(reader)

    def get(row: dict, field: str) -> str:
        columnName = columnMap.get(field)
        return (row.get(columnName) or "").strip() if columnName else ""

    records: dict[str, dict] = {}
    for row in rows:
        url = get(row, "url")
        if not url:
            continue
        try:
            status = int(float(get(row, "status") or 0))
        except ValueError:
            status = 0
        records[url] = {
            "status": status,
            "canonical": get(row, "canonical"),
            "robots": robots_flags([get(row, "meta_robots"), get(row, "x_robots")]),
            "redirect": get(row, "redirect"),
        }

    findings: list[Finding] = []
    seenNormalizedKeys: dict[str, str] = {}
    schemes: set[str] = set()

    for url, record in records.items():
        statusCode = record["status"]
        parts = urlsplit(url)
        schemes.add(parts.scheme)
        if statusCode == 0:
            findings.append(Finding("error", "no-response", url, "No status code (timeout, DNS or connection error)."))
        elif statusCode >= 500:
            findings.append(Finding("error", "server-error", url, f"HTTP {statusCode}."))
        elif statusCode >= 400:
            findings.append(Finding("error", "client-error", url, f"HTTP {statusCode}."))
        elif 300 <= statusCode < 400:
            if statusCode in (302, 303, 307):
                findings.append(
                    Finding(
                        "warning",
                        "temporary-redirect",
                        url,
                        f"HTTP {statusCode} temporary redirect; use 301/308 for permanent moves.",
                    )
                )
            if not record["redirect"]:
                findings.append(
                    Finding("warning", "redirect-no-target", url, f"HTTP {statusCode} without a redirect target in the export.")
                )
            else:
                chain = [url]
                currentUrl = urljoin(url, record["redirect"])
                hasLoop = False
                while (
                    currentUrl in records
                    and 300 <= records[currentUrl]["status"] < 400
                    and records[currentUrl]["redirect"]
                ):
                    if currentUrl in chain:
                        hasLoop = True
                        break
                    chain.append(currentUrl)
                    currentUrl = urljoin(currentUrl, records[currentUrl]["redirect"])
                    if len(chain) > 20:
                        break
                if hasLoop or currentUrl in chain:
                    findings.append(
                        Finding("error", "redirect-loop", url, "Redirect loop: " + " -> ".join(chain + [currentUrl]))
                    )
                elif len(chain) > max_chain:
                    findings.append(
                        Finding("warning", "redirect-chain", url, f"{len(chain)} hops: " + " -> ".join(chain + [currentUrl]))
                    )
                elif currentUrl in records and records[currentUrl]["status"] >= 400:
                    findings.append(
                        Finding(
                            "error",
                            "redirect-to-error",
                            url,
                            f"Redirects to {currentUrl} which returns {records[currentUrl]['status']}.",
                        )
                    )

        if 200 <= statusCode < 300:
            if "noindex" in record["robots"]:
                findings.append(Finding("notice", "noindex", url, "200 page marked noindex (meta or X-Robots-Tag)."))
            canonicalValue = record["canonical"]
            if canonicalValue:
                absoluteCanonical = urljoin(url, canonicalValue)
                targetRecord = records.get(absoluteCanonical)
                if absoluteCanonical != url and targetRecord is not None:
                    targetStatus = targetRecord["status"]
                    if 300 <= targetStatus < 400:
                        findings.append(
                            Finding(
                                "error", "canonical-to-redirect", url, f"Canonical {absoluteCanonical} redirects ({targetStatus})."
                            )
                        )
                    elif targetStatus >= 400 or targetStatus == 0:
                        findings.append(
                            Finding(
                                "error",
                                "canonical-to-error",
                                url,
                                f"Canonical {absoluteCanonical} returns {targetStatus or 'no response'}.",
                            )
                        )
                    elif "noindex" in targetRecord["robots"]:
                        findings.append(
                            Finding("error", "canonical-to-noindex", url, f"Canonical {absoluteCanonical} is noindex.")
                        )
                if "noindex" in record["robots"] and absoluteCanonical != url:
                    findings.append(
                        Finding(
                            "warning",
                            "noindex-and-canonical",
                            url,
                            "noindex plus a canonical to another URL sends mixed signals.",
                        )
                    )
            elif "noindex" not in record["robots"]:
                findings.append(Finding("warning", "canonical-missing", url, "Indexable page without a canonical."))

            if parts.path != parts.path.lower() and re.search(r"[A-Z]", parts.path):
                findings.append(Finding("notice", "uppercase-url", url, "URL path contains uppercase letters."))
            if parts.query and re.search(r"(^|&)(utm_[a-z]+|gclid|fbclid|sessionid|sid)=", parts.query, re.I):
                findings.append(
                    Finding(
                        "warning", "tracking-parameter-url", url, "Crawled URL carries tracking/session parameters."
                    )
                )
            normalizedKeyParts = (parts.netloc.lower(), parts.path.lower().rstrip("/") or "/", parts.query)
            normalizedKey = "|".join(normalizedKeyParts)
            if normalizedKey in seenNormalizedKeys and seenNormalizedKeys[normalizedKey] != url:
                findings.append(
                    Finding(
                        "warning",
                        "duplicate-url-variant",
                        url,
                        f"Same page as {seenNormalizedKeys[normalizedKey]} apart from case or trailing slash.",
                    )
                )
            else:
                seenNormalizedKeys[normalizedKey] = url

    if {"http", "https"} <= schemes:
        httpSuccessUrls = [
            insecureUrl
            for insecureUrl, record in records.items()
            if insecureUrl.startswith("http://") and 200 <= record["status"] < 300
        ]
        for insecureUrl in httpSuccessUrls[:50]:
            findings.append(
                Finding("error", "http-page-served", insecureUrl, "HTTP (not HTTPS) URL returns 200; redirect it to HTTPS.")
            )

    counts: dict[str, int] = defaultdict(int)
    for record in records.values():
        counts[f"{record['status'] // 100}xx" if record["status"] else "no-response"] += 1
    stats = {"urls": len(records), "status_classes": dict(sorted(counts.items()))}
    return findings, stats


# --------------------------------------------------------------------------- output


def render_text(findings: list[Finding], stats: dict) -> str:
    lines = ["Technical SEO audit", "=" * 19, ""]
    lines.append("Stats: " + ", ".join(f"{statName}={statValue}" for statName, statValue in stats.items()))
    bySeverity = defaultdict(list)
    for finding in findings:
        bySeverity[finding.severity].append(finding)
    lines.append("Findings: " + ", ".join(f"{severity}={len(bySeverity[severity])}" for severity in SEVERITIES))
    for severityLevel in SEVERITIES:
        if not bySeverity[severityLevel]:
            continue
        lines.append("")
        lines.append(f"[{severityLevel.upper()}]")
        for finding in sorted(bySeverity[severityLevel], key=lambda finding: (finding.code, finding.url)):
            lines.append(f"  {finding.code:<26} {finding.url}")
            lines.append(f"  {'':<26} {finding.message}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline technical SEO audit of a static build directory or a crawl CSV export.",
        epilog="Exit codes: 0 clean, 1 findings at or above --fail-on, 2 usage or input error.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    htmlSub = subparsers.add_parser("html", help="audit a directory of built HTML files")
    htmlSub.add_argument("directory")
    htmlSub.add_argument("--base-url", required=True, help="production origin, e.g. https://example.com")
    htmlSub.add_argument("--clean-urls", action="store_true", help="about.html is served as /about")
    htmlSub.add_argument("--max-depth", type=int, default=3, help="click depth that triggers a notice (default 3)")
    csvSub = subparsers.add_parser("csv", help="audit a crawler CSV export")
    csvSub.add_argument("csv_file")
    csvSub.add_argument("--max-chain", type=int, default=1, help="redirect hops allowed before a warning (default 1)")
    for subParser in (htmlSub, csvSub):
        subParser.add_argument("--json", action="store_true", help="print machine-readable JSON")
        subParser.add_argument("--fail-on", choices=("error", "warning", "notice", "never"), default="error")
    return parser


def main(argv: list[str] | None = None) -> int:
    parsedArgs = build_parser().parse_args(argv)
    try:
        if parsedArgs.mode == "html":
            if not os.path.isdir(parsedArgs.directory):
                raise ValueError(f"not a directory: {parsedArgs.directory}")
            findings, stats = audit_html(parsedArgs.directory, parsedArgs.base_url, parsedArgs.clean_urls, parsedArgs.max_depth)
        else:
            findings, stats = audit_csv(parsedArgs.csv_file, parsedArgs.max_chain)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if parsedArgs.json:
        print(json.dumps({"stats": stats, "findings": [finding.as_dict() for finding in findings]}, indent=2))
    else:
        print(render_text(findings, stats))

    if parsedArgs.fail_on == "never":
        return 0
    threshold = SEVERITY_RANK[parsedArgs.fail_on]
    return 1 if any(SEVERITY_RANK[finding.severity] >= threshold for finding in findings) else 0


if __name__ == "__main__":
    sys.exit(main())