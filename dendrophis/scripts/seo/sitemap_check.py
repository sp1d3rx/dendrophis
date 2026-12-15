#!/usr/bin/env python3
"""Validate an XML sitemap or sitemap index from a local file (.xml or .xml.gz).

  sitemap_check.py sitemap.xml
  sitemap_check.py sitemap.xml.gz --base-url https://example.com
  sitemap_check.py sitemap.xml --robots robots.txt          # flag URLs robots.txt blocks
  sitemap_check.py sitemap.xml --exclude-list noindex.txt   # flag URLs that must not be listed

Checks the sitemaps.org protocol (namespace, <loc>, 50,000 URL / 50 MB limits,
W3C datetime <lastmod>, priority range), Google-specific advice (lastmod quality,
ignored changefreq/priority), duplicates, host/scheme consistency, and optional
cross-checks against robots.txt and a list of noindex/redirected URLs.

Exit status: 0 = no errors, 1 = errors (or warnings with --strict), 2 = input error.
Python 3.9+ standard library only. No network access: child sitemaps of an index
are listed, not fetched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robots_check import Robots  # noqa: E402

NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
XHTML = "http://www.w3.org/1999/xhtml"
MAX_URLS = 50_000
MAX_BYTES = 50 * 1024 * 1024
W3C_DATETIME = re.compile(r"^\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2}))?)?)?$")


def read_text(path: str, encoding: str = "utf-8", errors: str = "strict") -> str:
    with open(path, encoding=encoding, errors=errors) as fileHandle:
        return fileHandle.read()


def parse_lastmod(rawLastmod: str) -> dt.datetime | None:
    lastmodText = rawLastmod.strip()
    if not W3C_DATETIME.match(lastmodText):
        return None
    if len(lastmodText) == 4:
        return dt.datetime(int(lastmodText), 1, 1, tzinfo=dt.timezone.utc)
    if len(lastmodText) == 7:
        return dt.datetime(int(lastmodText[:4]), int(lastmodText[5:7]), 1, tzinfo=dt.timezone.utc)
    if len(lastmodText) == 10:
        return dt.datetime.strptime(lastmodText, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    lastmodText = lastmodText.replace("Z", "+00:00")
    if re.search(r"T\d{2}:\d{2}[+-]", lastmodText):
        lastmodText = lastmodText[:16] + ":00" + lastmodText[16:]
    try:
        parsed = dt.datetime.fromisoformat(re.sub(r"\.\d+", "", lastmodText))
    except ValueError:
        return None
    return parsed


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as fileHandle:
        fileBytes = fileHandle.read(MAX_BYTES * 4 + 1)
    if fileBytes[:2] == b"\x1f\x8b":
        fileBytes = gzip.decompress(fileBytes)
    return fileBytes


def check(
    sitemapBytes: bytes,
    baseUrl: str = "",
    robots: Robots | None = None,
    userAgent: str = "Googlebot",
    excludedUrls: set[str] | None = None,
    now: dt.datetime | None = None,
) -> dict:
    issueList: list[dict] = []

    def addIssue(severity: str, message: str, url: str = "") -> None:
        issueList.append({"severity": severity, "url": url, "message": message})

    now = now or dt.datetime.now(dt.timezone.utc)
    report: dict = {"type": None, "count": 0, "bytes": len(sitemapBytes), "issues": issueList, "children": []}
    if len(sitemapBytes) > MAX_BYTES:
        addIssue("error", f"Uncompressed size {len(sitemapBytes)} bytes exceeds the 50 MB (52,428,800 bytes) limit.")
    headText = sitemapBytes[:2048].decode("utf-8", errors="replace")
    if "<!DOCTYPE" in headText.upper():
        addIssue("error", "Sitemap contains a DOCTYPE; refusing to parse (sitemaps must not declare one).")
        return report
    try:
        root = ET.fromstring(sitemapBytes)
    except ET.ParseError as exc:
        addIssue("error", f"Not well-formed XML: {exc}. Escape & as &amp; inside <loc>.")
        return report

    rootTag = root.tag
    namespace, _, localName = rootTag[1:].partition("}") if rootTag.startswith("{") else ("", "", rootTag)
    if localName not in ("urlset", "sitemapindex"):
        addIssue("error", f"Root element is <{localName}>; expected <urlset> or <sitemapindex>.")
        return report
    report["type"] = localName
    if namespace != NS:
        addIssue("error", f"Root namespace is '{namespace or '(none)'}'; expected {NS}.")
    qualify = (lambda tagName: f"{{{namespace}}}{tagName}") if namespace else (lambda tagName: tagName)

    entries = root.findall(qualify("url") if localName == "urlset" else qualify("sitemap"))
    report["count"] = len(entries)
    if len(entries) > MAX_URLS:
        addIssue(
            "error",
            f"{len(entries)} entries exceed the 50,000 per-file limit; split into several sitemaps plus an index.",
        )
    if not entries:
        addIssue("warning", "Sitemap has no entries.")

    baseUrlParts = urlsplit(baseUrl) if baseUrl else None
    hosts: Counter = Counter()
    schemes: Counter = Counter()
    seenCounts: Counter = Counter()
    lastmods: list[str] = []
    hreflangEntryCount = 0
    hasChangefreq = hasPriority = False

    for entry in entries:
        locElement = entry.find(qualify("loc"))
        locationUrl = (locElement.text or "").strip() if locElement is not None else ""
        if not locationUrl:
            addIssue("error", "Entry without <loc>.")
            continue
        seenCounts[locationUrl] += 1
        urlParts = urlsplit(locationUrl)
        if urlParts.scheme not in ("http", "https") or not urlParts.netloc:
            addIssue("error", "<loc> must be an absolute http(s) URL.", locationUrl)
            continue
        if len(locationUrl) > 2048:
            addIssue("error", "<loc> is longer than 2,048 characters.", locationUrl)
        if re.search(r"\s", locationUrl):
            addIssue("error", "<loc> contains whitespace; percent-encode it.", locationUrl)
        if "#" in locationUrl:
            addIssue("warning", "<loc> contains a #fragment; fragments are ignored.", locationUrl)
        if re.search(r"[?&](utm_[a-z]+|gclid|fbclid|sessionid|sid)=", locationUrl, re.I):
            addIssue("warning", "<loc> carries tracking/session parameters; list the canonical URL.", locationUrl)
        hosts[urlParts.netloc.lower()] += 1
        schemes[urlParts.scheme] += 1
        if baseUrlParts and (
            urlParts.netloc.lower() != baseUrlParts.netloc.lower() or urlParts.scheme != baseUrlParts.scheme
        ):
            addIssue(
                "error",
                f"URL is not under {baseUrl}; sitemaps may only list URLs of their own host (and scheme).",
                locationUrl,
            )

        lastmodElement = entry.find(qualify("lastmod"))
        if lastmodElement is not None and (lastmodElement.text or "").strip():
            lastmodText = lastmodElement.text.strip()
            parsedLastmod = parse_lastmod(lastmodText)
            if parsedLastmod is None:
                addIssue(
                    "error",
                    f"<lastmod> '{lastmodText}' is not a W3C datetime (YYYY-MM-DD or YYYY-MM-DDThh:mm:ss+hh:mm).",
                    locationUrl,
                )
            else:
                lastmods.append(lastmodText)
                if parsedLastmod.tzinfo is None:
                    parsedLastmod = parsedLastmod.replace(tzinfo=dt.timezone.utc)
                if parsedLastmod > now + dt.timedelta(days=1):
                    addIssue("warning", f"<lastmod> {lastmodText} is in the future.", locationUrl)
        if localName == "urlset":
            if entry.find(qualify("changefreq")) is not None:
                hasChangefreq = True
            priorityElement = entry.find(qualify("priority"))
            if priorityElement is not None:
                hasPriority = True
                try:
                    priorityValue = float((priorityElement.text or "").strip())
                    if not 0.0 <= priorityValue <= 1.0:
                        addIssue("error", f"<priority> {priorityValue} is outside 0.0-1.0.", locationUrl)
                except ValueError:
                    addIssue("error", f"<priority> '{priorityElement.text}' is not a number.", locationUrl)
            links = entry.findall(f"{{{XHTML}}}link")
            if links:
                hreflangEntryCount += 1
                for link in links:
                    href = link.get("href", "")
                    if link.get("rel") != "alternate" or not link.get("hreflang"):
                        addIssue("error", 'xhtml:link needs rel="alternate" and an hreflang attribute.', locationUrl)
                    if not href.startswith(("http://", "https://")):
                        addIssue("error", f"xhtml:link href '{href}' must be absolute.", locationUrl)
        else:
            report["children"].append(locationUrl)
            if locationUrl.lower().endswith((".xml", ".xml.gz")) is False and "sitemap" not in locationUrl.lower():
                addIssue("notice", "Child sitemap URL does not look like a sitemap file.", locationUrl)

        if robots is not None and localName == "urlset":
            robotsResult = robots.check(locationUrl, userAgent)
            if not robotsResult["allowed"]:
                addIssue(
                    "error",
                    f"Listed URL is blocked by robots.txt ({robotsResult['rule']}, line {robotsResult['line']}).",
                    locationUrl,
                )
        if excludedUrls and locationUrl in excludedUrls:
            addIssue(
                "error", "Listed URL is in the exclude list (noindex, redirected, canonicalised or removed).", locationUrl
            )

    for locationUrl, duplicateCount in seenCounts.items():
        if duplicateCount > 1:
            addIssue("warning", f"Listed {duplicateCount} times.", locationUrl)
    if len(hosts) > 1:
        addIssue("error", f"URLs span several hosts: {dict(hosts)}.")
    if len(schemes) > 1:
        addIssue("warning", f"Mixed schemes: {dict(schemes)}; list only the canonical (normally https) URLs.")
    if len(lastmods) >= 5 and len(set(lastmods)) == 1:
        addIssue(
            "warning",
            f"All {len(lastmods)} <lastmod> values are identical ({lastmods[0]}); Google ignores lastmod it cannot trust. Use the real content modification date.",
        )
    if entries and not lastmods:
        addIssue("notice", "No <lastmod> values; add accurate ones to help recrawl scheduling.")
    if hasChangefreq or hasPriority:
        addIssue("notice", "<changefreq>/<priority> are ignored by Google; harmless but optional.")
    report["hreflang_entries"] = hreflangEntryCount
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a local XML sitemap / sitemap index.",
        epilog="Exit codes: 0 ok, 1 errors (or warnings with --strict), 2 input error.",
    )
    parser.add_argument("sitemap", help="sitemap file (.xml or .xml.gz)")
    parser.add_argument("--base-url", default="", help="expected scheme+host, e.g. https://example.com")
    parser.add_argument("--robots", default="", help="robots.txt file to cross-check listed URLs against")
    parser.add_argument("--user-agent", default="Googlebot", help="crawler for the robots cross-check")
    parser.add_argument("--exclude-list", default="", help="file with one URL per line that must NOT be in the sitemap")
    parser.add_argument("--now", default="", help="reference date for future-lastmod checks (YYYY-MM-DD; default today)")
    parser.add_argument("--strict", action="store_true", help="warnings also fail")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)
    try:
        sitemapBytes = read_bytes(parsedArgs.sitemap)
        robots = Robots(read_text(parsedArgs.robots, errors="replace")) if parsedArgs.robots else None
        excludedUrls = None
        if parsedArgs.exclude_list:
            with open(parsedArgs.exclude_list, encoding="utf-8") as fileHandle:
                excludedUrls = {line.strip() for line in fileHandle if line.strip() and not line.startswith("#")}
        now = dt.datetime.strptime(parsedArgs.now, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc) if parsedArgs.now else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    checkResult = check(sitemapBytes, parsedArgs.base_url, robots, parsedArgs.user_agent, excludedUrls, now)
    if parsedArgs.json:
        print(json.dumps(checkResult, indent=2))
    else:
        print(
            f"{parsedArgs.sitemap}: <{checkResult['type'] or '?'}> with {checkResult['count']} entries, "
            f"{checkResult['bytes']} bytes uncompressed"
        )
        if checkResult.get("hreflang_entries"):
            print(f"  {checkResult['hreflang_entries']} entries carry hreflang annotations")
        for child in checkResult["children"]:
            print(f"  child sitemap: {child}")
        severityOrder = {"error": 0, "warning": 1, "notice": 2}
        for issue in sorted(checkResult["issues"], key=lambda issueDict: severityOrder[issueDict["severity"]]):
            print(
                f"  {issue['severity'].upper():<8} {issue['url'] + ': ' if issue['url'] else ''}{issue['message']}"
            )
        if not checkResult["issues"]:
            print("  OK - no issues")
    failSeverities = {"error", "warning"} if parsedArgs.strict else {"error"}
    return 1 if any(issue["severity"] in failSeverities for issue in checkResult["issues"]) else 0


if __name__ == "__main__":
    sys.exit(main())