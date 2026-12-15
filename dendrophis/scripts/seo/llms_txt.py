#!/usr/bin/env python3
"""Build or validate an llms.txt file (https://llmstxt.org) from local inputs.

Build:
  llms_txt.py build --name "Example" --summary "One-line summary." \\
      --sitemap sitemap.xml --section "Docs=/docs/" --section "Blog=/blog/" \\
      --optional Blog -o llms.txt
  llms_txt.py build --name "Example" --pages pages.csv        # url,title,description[,section]
  llms_txt.py build --name "Example" --html-dir public/ --base-url https://example.com

Validate:
  llms_txt.py validate llms.txt

The build step groups URLs into H2 sections by path prefix, uses <title>/meta
descriptions when HTML or a pages file is given, drops pagination/tag/feed URLs by
default, and puts sections passed to --optional under "## Optional".

Exit status: build 0; validate 0 = valid, 1 = errors (or warnings with --strict);
2 = input error. Python 3.9+ standard library only. No network access.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import urlsplit

DEFAULT_EXCLUDES = [
    r"/page/\d+/?$",
    r"/tag/",
    r"/tags/",
    r"/author/",
    r"/feed/?$",
    r"/wp-json/",
    r"\?",
    r"/cart/?$",
    r"/checkout/?$",
    r"/my-account/?",
    r"/login/?$",
    r"/search/?$",
]
LINK_ITEM = re.compile(r"^\s*[-*+]\s+\[(?P<name>[^\]]+)\]\((?P<url>[^)\s]+)\)(?P<rest>.*)$")


def read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as fileHandle:
        return fileHandle.read()


def read_text(path: str, encoding: str = "utf-8", errors: str = "strict") -> str:
    with open(path, encoding=encoding, errors=errors) as fileHandle:
        return fileHandle.read()


class MetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.description = ""
        self.hasNoindex = False
        self._isInTitle = False
        self._titleBuffer: list[str] = []

    def handle_starttag(self, tag: str, attributes: list) -> None:
        attributeMap = {attributeName.lower(): (attributeValue or "") for attributeName, attributeValue in attributes}
        if tag == "title" and not self.title:
            self._isInTitle = True
        elif tag == "meta":
            metaName = attributeMap.get("name", "").lower()
            if metaName == "description" and not self.description:
                self.description = " ".join(attributeMap.get("content", "").split())
            elif metaName == "robots" and "noindex" in attributeMap.get("content", "").lower():
                self.hasNoindex = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._isInTitle:
            self._isInTitle = False
            self.title = " ".join("".join(self._titleBuffer).split())

    def handle_data(self, textChunk: str) -> None:
        if self._isInTitle:
            self._titleBuffer.append(textChunk)


def title_from_url(url: str) -> str:
    path = urlsplit(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] if path else ""
    slug = re.sub(r"\.(html?|php|aspx?)$", "", slug)
    if not slug:
        return "Home"
    words = re.split(r"[-_]+", slug)
    return " ".join(word.capitalize() if not word.isupper() else word for word in words if word)


def clean_title(title: str, siteName: str) -> str:
    # Drop a trailing " | Site" or " - Site" brand suffix.
    if siteName:
        title = re.sub(rf"\s*[|\-–—:·]\s*{re.escape(siteName)}\s*$", "", title, flags=re.I)
    return title.strip() or siteName


def load_sitemap(path: str) -> list[dict]:
    sitemapBytes = read_file_bytes(path)
    if b"<!DOCTYPE" in sitemapBytes[:2048].upper():
        raise ValueError("sitemap declares a DOCTYPE; refusing to parse")
    xmlRoot = ET.fromstring(sitemapBytes)
    namespace = xmlRoot.tag[1:].split("}")[0] if xmlRoot.tag.startswith("{") else ""
    qualify = (lambda tagName: f"{{{namespace}}}{tagName}") if namespace else (lambda tagName: tagName)
    if xmlRoot.tag.endswith("sitemapindex"):
        raise ValueError("this is a sitemap index; pass one of its child sitemaps (or several --sitemap files)")
    return [
        {"url": (urlElement.findtext(qualify("loc")) or "").strip(), "title": "", "description": ""}
        for urlElement in xmlRoot.findall(qualify("url"))
        if (urlElement.findtext(qualify("loc")) or "").strip()
    ]


def load_pages(path: str) -> list[dict]:
    if path.endswith(".json"):
        pageData = json.loads(read_text(path))
        if isinstance(pageData, dict):
            pageData = pageData.get("pages", [])
        return [
            {
                "url": pageDict["url"],
                "title": pageDict.get("title", ""),
                "description": pageDict.get("description", ""),
                "section": pageDict.get("section", ""),
            }
            for pageDict in pageData
        ]
    with open(path, newline="", encoding="utf-8-sig") as fileHandle:
        rows = list(csv.DictReader(fileHandle))
    if rows and "url" not in {keyName.lower() for keyName in rows[0]}:
        raise ValueError("pages CSV needs a 'url' column (optional: title, description, section)")
    pageList = []
    for csvRow in rows:
        csvRow = {keyName.lower().strip(): (keyValue or "").strip() for keyName, keyValue in csvRow.items()}
        if csvRow.get("url"):
            pageList.append(
                {
                    "url": csvRow["url"],
                    "title": csvRow.get("title", ""),
                    "description": csvRow.get("description", ""),
                    "section": csvRow.get("section", ""),
                }
            )
    return pageList


def load_html(rootDir: str, baseUrl: str) -> list[dict]:
    pageList = []
    for dirpath, _dirEntries, filePaths in os.walk(rootDir):
        for fileName in sorted(filePaths):
            if not fileName.endswith(".html"):
                continue
            fullPath = os.path.join(dirpath, fileName)
            relativePath = os.path.relpath(fullPath, rootDir).replace(os.sep, "/")
            path = (
                "/"
                if relativePath == "index.html"
                else "/" + (relativePath[: -len("index.html")] if relativePath.endswith("/index.html") else relativePath)
            )
            metaParser = MetaParser()
            with open(fullPath, encoding="utf-8", errors="replace") as fileHandle:
                metaParser.feed(fileHandle.read())
            if metaParser.hasNoindex:
                continue
            pageList.append(
                {"url": baseUrl.rstrip("/") + path, "title": metaParser.title, "description": metaParser.description, "section": ""}
            )
    return pageList


def build(
    pages: list[dict],
    name: str,
    summary: str,
    details: str,
    sections: list[tuple[str, str]],
    optional: set[str],
    excludes: list[str],
    defaultSection: str,
) -> str:
    excludePatterns = [re.compile(excludePattern) for excludePattern in excludes]
    seen = set()
    grouped: dict[str, list[dict]] = {}
    order = [sectionName for sectionName, _ in sections]
    for page in pages:
        url = page["url"]
        if url in seen or any(excludePattern.search(url) for excludePattern in excludePatterns):
            continue
        seen.add(url)
        section = page.get("section") or ""
        if not section:
            path = urlsplit(url).path or "/"
            bestPrefix = ""
            for sectionName, prefix in sections:
                if path.startswith(prefix) and len(prefix) > len(bestPrefix):
                    bestPrefix, section = prefix, sectionName
        section = section or defaultSection
        if section not in order:
            order.append(section)
        grouped.setdefault(section, []).append(page)

    lines = [f"# {name}", ""]
    if summary:
        lines += [f"> {summary.strip()}", ""]
    if details:
        lines += [details.strip(), ""]
    ordered = [sectionName for sectionName in order if sectionName in grouped and sectionName not in optional] + [
        sectionName for sectionName in order if sectionName in grouped and sectionName in optional
    ]
    hasWrittenOptional = False
    for sectionName in ordered:
        if sectionName in optional:
            if not hasWrittenOptional:
                lines += ["## Optional", ""]
                hasWrittenOptional = True
        else:
            lines += [f"## {sectionName}", ""]
        for page in sorted(grouped[sectionName], key=lambda pageDict: (urlsplit(pageDict["url"]).path.count("/"), pageDict["url"])):
            title = (
                clean_title(page.get("title") or title_from_url(page["url"]), name).replace("[", "(").replace("]", ")")
            )
            description = (page.get("description") or "").strip()
            lines.append(f"- [{title}]({page['url']})" + (f": {description}" if description else ""))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def validate(fileText: str) -> list[dict]:
    issueList: list[dict] = []

    def addIssue(severity: str, lineNumber: int, message: str) -> None:
        issueList.append({"severity": severity, "line": lineNumber, "message": message})

    lines = fileText.lstrip("\ufeff").splitlines()
    content = [(lineIndex + 1, lineText) for lineIndex, lineText in enumerate(lines) if lineText.strip()]
    if not content:
        addIssue("error", 0, "File is empty.")
        return issueList
    firstLineNumber, firstLine = content[0]
    if not re.match(r"^# \S", firstLine):
        addIssue("error", firstLineNumber, "The first line must be an H1 with the site or project name ('# Name').")
    h1LineNumbers = [lineNumber for lineNumber, lineText in content if re.match(r"^# ", lineText)]
    if len(h1LineNumbers) > 1:
        addIssue("error", h1LineNumbers[1], "Only one H1 is allowed.")
    if len(content) < 2 or not content[1][1].startswith(">"):
        addIssue("warning", firstLineNumber + 1, "No blockquote summary after the H1 ('> one or two sentences').")
    currentSection = None
    sectionLinkCounts: dict[str, int] = {}
    urlFirstLines: dict[str, int] = {}
    for lineNumber, lineText in content[1:]:
        if re.match(r"^#{3,6} ", lineText):
            addIssue("warning", lineNumber, "Only H1 and H2 headings are part of the format; use H2 for file-list sections.")
            continue
        if lineText.startswith("## "):
            currentSection = lineText[3:].strip()
            if currentSection in sectionLinkCounts:
                addIssue("warning", lineNumber, f"Section '{currentSection}' appears twice.")
            sectionLinkCounts.setdefault(currentSection, 0)
            continue
        if currentSection is None:
            continue  # prose and lists before the first H2 are free-form
        linkMatch = LINK_ITEM.match(lineText)
        if not linkMatch:
            if re.match(r"^\s*[-*+]\s", lineText):
                addIssue(
                    "error",
                    lineNumber,
                    "List item in a file-list section must start with a Markdown link: '- [name](url): notes'.",
                )
            else:
                addIssue("warning", lineNumber, "Prose inside an H2 file-list section; move it above the first H2.")
            continue
        sectionLinkCounts[currentSection] += 1
        url, notesText = linkMatch.group("url"), linkMatch.group("rest").strip()
        if notesText and not notesText.startswith(":"):
            addIssue("warning", lineNumber, "Notes after the link should be introduced with ': '.")
        if not re.match(r"^https?://", url):
            addIssue("warning", lineNumber, f"URL '{url}' is relative; absolute URLs are safest for agents.")
        if url in urlFirstLines:
            addIssue("warning", lineNumber, f"URL also listed on line {urlFirstLines[url]}.")
        urlFirstLines.setdefault(url, lineNumber)
    for sectionName, linkCount in sectionLinkCounts.items():
        if linkCount == 0:
            addIssue("warning", 0, f"Section '{sectionName}' has no links.")
    if not sectionLinkCounts:
        addIssue("notice", 0, "No H2 file-list sections; agents get no links to follow.")
    size = len(fileText.encode("utf-8"))
    if size > 100_000:
        addIssue("warning", 0, f"File is {size} bytes; keep llms.txt concise and move long content to linked .md pages.")
    return issueList


def parse_section(sectionSpec: str) -> tuple[str, str]:
    if "=" not in sectionSpec:
        raise argparse.ArgumentTypeError("use NAME=/path/prefix/")
    name, prefix = sectionSpec.split("=", 1)
    if not prefix.startswith("/"):
        prefix = "/" + prefix
    return name.strip(), prefix.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or validate llms.txt (llmstxt.org).",
        epilog="Exit codes: 0 ok, 1 validation errors, 2 input error.",
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    buildParser = subparsers.add_parser("build", help="generate llms.txt from a sitemap, a pages CSV/JSON or an HTML build")
    sourceGroup = buildParser.add_mutually_exclusive_group(required=True)
    sourceGroup.add_argument("--sitemap", action="append", help="local sitemap.xml (repeatable)")
    sourceGroup.add_argument("--pages", help="CSV or JSON with url,title,description[,section]")
    sourceGroup.add_argument("--html-dir", help="directory of built HTML (needs --base-url)")
    buildParser.add_argument("--base-url", default="", help="origin for --html-dir")
    buildParser.add_argument("--name", required=True, help="site or project name (the H1)")
    buildParser.add_argument("--summary", default="", help="one or two sentence summary (blockquote)")
    buildParser.add_argument("--details", default="", help="optional paragraph(s) shown before the sections")
    buildParser.add_argument(
        "--section",
        action="append",
        type=parse_section,
        default=[],
        metavar="NAME=/prefix/",
        help="map a path prefix to a section, in output order",
    )
    buildParser.add_argument("--default-section", default="Pages", help="section for URLs no prefix matches (default Pages)")
    buildParser.add_argument(
        "--optional", action="append", default=[], metavar="NAME", help="section to place under '## Optional'"
    )
    buildParser.add_argument(
        "--exclude", action="append", default=[], metavar="REGEX", help="drop URLs matching REGEX (repeatable)"
    )
    buildParser.add_argument(
        "--no-default-excludes", action="store_true", help="keep pagination, tag, author, feed, cart... URLs"
    )
    buildParser.add_argument("-o", "--output", help="write to file instead of stdout")
    validateParser = subparsers.add_parser("validate", help="check an llms.txt file against the format")
    validateParser.add_argument("file", help="llms.txt path ('-' for stdin)")
    validateParser.add_argument("--strict", action="store_true", help="warnings also fail")
    validateParser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)

    if parsedArgs.cmd == "validate":
        try:
            fileText = sys.stdin.read() if parsedArgs.file == "-" else read_text(parsedArgs.file)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        issues = validate(fileText)
        if parsedArgs.json:
            print(json.dumps({"issues": issues}, indent=2))
        else:
            for issueDict in issues:
                locationLabel = f"line {issueDict['line']}" if issueDict["line"] else "file"
                print(f"{issueDict['severity'].upper():<8} {locationLabel}: {issueDict['message']}")
            if not issues:
                print("OK - valid llms.txt")
        failSeverities = {"error", "warning"} if parsedArgs.strict else {"error"}
        return 1 if any(issueDict["severity"] in failSeverities for issueDict in issues) else 0

    try:
        if parsedArgs.sitemap:
            pages = [
                sitemapEntry
                for sitemapFile in parsedArgs.sitemap
                for sitemapEntry in load_sitemap(sitemapFile)
            ]
        elif parsedArgs.pages:
            pages = load_pages(parsedArgs.pages)
        else:
            if not parsedArgs.base_url:
                parser.error("--html-dir needs --base-url")
            pages = load_html(parsedArgs.html_dir, parsedArgs.base_url)
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    excludes = list(parsedArgs.exclude) + ([] if parsedArgs.no_default_excludes else DEFAULT_EXCLUDES)
    renderedOutput = build(
        pages,
        parsedArgs.name,
        parsedArgs.summary,
        parsedArgs.details,
        parsedArgs.section,
        set(parsedArgs.optional),
        excludes,
        parsedArgs.default_section,
    )
    if parsedArgs.output:
        with open(parsedArgs.output, "w", encoding="utf-8") as outputFileHandle:
            outputFileHandle.write(renderedOutput)
        print(f"wrote {parsedArgs.output} ({renderedOutput.count(chr(10) + '- [')} links)", file=sys.stderr)
    else:
        sys.stdout.write(renderedOutput)
    return 0


if __name__ == "__main__":
    sys.exit(main())