#!/usr/bin/env python3
"""Score the on-page SEO of one HTML document (0-100) and list concrete fixes.

  onpage_review.py page.html [--keyword "running shoes"] [--url https://example.com/p]
  onpage_review.py - < page.html
  onpage_review.py https://example.com/page --fetch      # network is opt-in

Checks title, meta description, H1 and heading outline, canonical, robots, lang,
viewport, image alt text, internal/external links, word count, Open Graph,
structured data and mixed content (http:// scripts, styles, frames and media on an
https page), plus keyword placement when --keyword is given.

Exit status: 0 = score >= --min-score, 1 = below, 2 = usage or input error.
Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

TITLE_MIN, TITLE_MAX = 30, 60
DESC_MIN, DESC_MAX = 70, 160
MIN_WORDS = 300
SKIP_TEXT = {"script", "style", "noscript", "template", "svg"}
# Subresources a browser loads; active ones are blocked as mixed content, passive ones
# are auto-upgraded or flagged "Not secure".
ACTIVE_TAGS = {"script", "iframe", "frame", "object", "embed"}
PASSIVE_TAGS = {"img", "source", "video", "audio", "track"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class OnPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lang = ""
        self.titles: list[str] = []
        self.descriptions: list[str] = []
        self.robots: list[str] = []
        self.canonicals: list[str] = []
        self.hasViewport = False
        self.og: dict[str, str] = {}
        self.twitter: dict[str, str] = {}
        self.headings: list[tuple[int, str]] = []
        self.images: list[dict] = []
        self.links: list[dict] = []
        self.jsonldBlockCount = 0
        self.resources: list[tuple[str, str]] = []  # (kind, absolute or relative URL)
        self.textParts: list[str] = []
        self._tagStack: list[str] = []
        self._captureTag: str | None = None
        self._captureBuffer: list[str] = []
        self._activeLink: dict | None = None
        self._isInJsonld = False

    def handle_starttag(self, tag: str, attributes: list) -> None:
        attributeMap = {attributeName.lower(): (attributeValue or "") for attributeName, attributeValue in attributes}
        if tag == "html":
            self.lang = attributeMap.get("lang", "").strip()
        elif tag == "meta":
            metaName = attributeMap.get("name", "").lower()
            metaProperty = attributeMap.get("property", "").lower()
            contentValue = attributeMap.get("content", "").strip()
            if metaName == "description":
                self.descriptions.append(contentValue)
            elif metaName in ("robots", "googlebot"):
                self.robots.append(contentValue.lower())
            elif metaName == "viewport":
                self.hasViewport = True
            elif metaProperty.startswith("og:"):
                self.og.setdefault(metaProperty, contentValue)
            elif metaName.startswith("twitter:"):
                self.twitter.setdefault(metaName, contentValue)
        elif tag == "link" and "canonical" in attributeMap.get("rel", "").lower().split():
            self.canonicals.append(attributeMap.get("href", "").strip())
        elif tag == "img":
            self.images.append(
                {"src": attributeMap.get("src", ""), "alt": attributeMap.get("alt"), "has_alt": "alt" in attributeMap}
            )
        elif tag == "script" and attributeMap.get("type", "").lower() == "application/ld+json":
            self.jsonldBlockCount += 1
        self._collect_resources(tag, attributeMap)
        if tag in ("title", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._captureTag = tag
            self._captureBuffer = []
        if tag == "a":
            self._activeLink = {"href": attributeMap.get("href", "").strip(), "rel": attributeMap.get("rel", "").lower(), "text": []}
        if tag not in VOID:
            self._tagStack.append(tag)

    def _collect_resources(self, tag: str, attributeMap: dict) -> None:
        relValues = attributeMap.get("rel", "").lower().split()
        if tag in ACTIVE_TAGS:
            resourceSrc = attributeMap.get("src") or attributeMap.get("data") or ""
            if resourceSrc:
                self.resources.append(("active", resourceSrc.strip()))
        elif tag == "link" and ("stylesheet" in relValues or "modulepreload" in relValues):
            self.resources.append(("active", attributeMap.get("href", "").strip()))
        elif tag in PASSIVE_TAGS:
            for key in ("src", "poster"):
                if attributeMap.get(key):
                    self.resources.append(("passive", attributeMap[key].strip()))
            for candidate in attributeMap.get("srcset", "").split(","):
                firstSrcUrl = candidate.strip().split(" ")[0]
                if firstSrcUrl:
                    self.resources.append(("passive", firstSrcUrl))

    def handle_startendtag(self, tag: str, attributes: list) -> None:
        self.handle_starttag(tag, attributes)
        if tag not in VOID and self._tagStack and self._tagStack[-1] == tag:
            self._tagStack.pop()

    def handle_endtag(self, tag: str) -> None:
        if tag == self._captureTag:
            capturedText = " ".join("".join(self._captureBuffer).split())
            if tag == "title":
                self.titles.append(capturedText)
            else:
                self.headings.append((int(tag[1]), capturedText))
            self._captureTag = None
        if tag == "a" and self._activeLink is not None:
            self._activeLink["text"] = " ".join(" ".join(self._activeLink["text"]).split())
            self.links.append(self._activeLink)
            self._activeLink = None
        if tag in self._tagStack:
            while self._tagStack:
                if self._tagStack.pop() == tag:
                    break

    def handle_data(self, textChunk: str) -> None:
        if self._captureTag:
            self._captureBuffer.append(textChunk)
        if self._activeLink is not None:
            self._activeLink["text"].append(textChunk)
        if any(openTag in SKIP_TEXT for openTag in self._tagStack) or "head" in self._tagStack:
            return
        if self._captureTag == "title":
            return
        self.textParts.append(textChunk)


def words(sourceText: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", sourceText.lower())


def contains_phrase(haystack: str, phrase: str) -> bool:
    haystackWords, phraseWords = words(haystack), words(phrase)
    if not phraseWords:
        return False
    phraseLength = len(phraseWords)
    return any(
        haystackWords[startIndex : startIndex + phraseLength] == phraseWords for startIndex in range(len(haystackWords) - phraseLength + 1)
    )


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, checkId: str, weight: int, status: str, message: str, fix: str = "") -> None:
        self.checks.append({"id": checkId, "weight": weight, "status": status, "message": message, "fix": fix})

    def score(self) -> int:
        total = sum(checkDict["weight"] for checkDict in self.checks)
        if not total:
            return 0
        earnedWeight = sum(
            checkDict["weight"] * {"pass": 1.0, "warn": 0.5}.get(checkDict["status"], 0.0) for checkDict in self.checks
        )
        return round(100 * earnedWeight / total)


def review(htmlText: str, url: str = "", keyword: str = "") -> dict:
    pageParser = OnPageParser()
    pageParser.feed(htmlText)
    pageParser.close()
    report = Report()

    # Title
    if not pageParser.titles or not pageParser.titles[0]:
        report.add(
            "title", 10, "fail", "No <title>.", "Add a unique title of 30-60 characters that leads with the main topic."
        )
    else:
        titleText = pageParser.titles[0]
        titleLength = len(titleText)
        if len(pageParser.titles) > 1:
            report.add("title", 10, "warn", f"{len(pageParser.titles)} <title> tags; the first is used.", "Keep exactly one <title>.")
        elif titleLength < TITLE_MIN:
            report.add(
                "title",
                10,
                "warn",
                f"Title is {titleLength} chars (<{TITLE_MIN}): '{titleText}'.",
                "Expand with the primary topic and a differentiator.",
            )
        elif titleLength > TITLE_MAX:
            report.add(
                "title",
                10,
                "warn",
                f"Title is {titleLength} chars (>{TITLE_MAX}) and may be truncated: '{titleText}'.",
                "Move the key phrase to the front and trim.",
            )
        else:
            report.add("title", 10, "pass", f"Title length {titleLength}: '{titleText}'.")

    # Meta description
    if not pageParser.descriptions or not pageParser.descriptions[0]:
        report.add(
            "meta-description",
            6,
            "fail",
            "No meta description.",
            "Write a 70-160 character summary that answers the query and invites the click.",
        )
    else:
        metaDescriptionText = pageParser.descriptions[0]
        metaDescriptionLength = len(metaDescriptionText)
        if len(pageParser.descriptions) > 1:
            report.add("meta-description", 6, "warn", f"{len(pageParser.descriptions)} meta descriptions.", "Keep one.")
        elif metaDescriptionLength < DESC_MIN or metaDescriptionLength > DESC_MAX:
            report.add(
                "meta-description",
                6,
                "warn",
                f"Meta description is {metaDescriptionLength} chars (aim for {DESC_MIN}-{DESC_MAX}).",
                "Rewrite to 70-160 characters.",
            )
        else:
            report.add("meta-description", 6, "pass", f"Meta description length {metaDescriptionLength}.")

    # H1
    h1Headings = [headingText for headingLevel, headingText in pageParser.headings if headingLevel == 1]
    if not h1Headings:
        report.add("h1", 8, "fail", "No <h1>.", "Add one H1 that states the page topic.")
    elif len(h1Headings) > 1:
        report.add("h1", 8, "warn", f"{len(h1Headings)} H1 elements: {h1Headings[:3]}.", "Use a single H1; demote the others to H2.")
    elif not h1Headings[0]:
        report.add("h1", 8, "fail", "The H1 is empty (image without alt text or blank).", "Put the topic in the H1 as text.")
    else:
        report.add("h1", 8, "pass", f"One H1: '{h1Headings[0]}'.")
    if (
        pageParser.titles
        and h1Headings
        and pageParser.titles[0]
        and h1Headings[0]
        and pageParser.titles[0].strip().lower() == h1Headings[0].strip().lower()
    ):
        report.add(
            "title-h1-distinct",
            2,
            "warn",
            "Title and H1 are identical.",
            "Fine for many pages; consider a click-focused title and a descriptive H1.",
        )

    # Heading outline
    skippedLevels = []
    previousHeadingLevel = 0
    for headingLevel, headingText in pageParser.headings:
        if previousHeadingLevel and headingLevel > previousHeadingLevel + 1:
            skippedLevels.append(f"H{previousHeadingLevel} -> H{headingLevel} ('{headingText[:40]}')")
        previousHeadingLevel = headingLevel
    emptyHeadingCount = sum(1 for _headingLevel, headingText in pageParser.headings if not headingText)
    if skippedLevels or emptyHeadingCount:
        messageParts = []
        if skippedLevels:
            messageParts.append("skipped levels: " + "; ".join(skippedLevels[:5]))
        if emptyHeadingCount:
            messageParts.append(f"{emptyHeadingCount} empty heading(s)")
        report.add(
            "heading-outline",
            4,
            "warn",
            ", ".join(messageParts) + ".",
            "Nest headings in order (H2 under H1, H3 under H2) and remove empty ones.",
        )
    elif len([1 for headingLevel, _ in pageParser.headings if headingLevel == 2]) == 0:
        report.add(
            "heading-outline",
            4,
            "warn",
            "No H2 subheadings.",
            "Break the content into H2 sections that match sub-questions.",
        )
    else:
        report.add("heading-outline", 4, "pass", f"{len(pageParser.headings)} headings, no skipped levels.")

    # Canonical
    pageUrl = url
    if not pageParser.canonicals:
        report.add(
            "canonical", 6, "fail", "No rel=canonical.", 'Add <link rel="canonical" href="<absolute preferred URL>">'
        )
    elif len(set(pageParser.canonicals)) > 1:
        report.add("canonical", 6, "fail", f"Conflicting canonicals: {sorted(set(pageParser.canonicals))}.", "Keep one canonical.")
    else:
        canonicalUrl = pageParser.canonicals[0]
        if not urlsplit(canonicalUrl).scheme:
            report.add("canonical", 6, "warn", f"Canonical '{canonicalUrl}' is relative.", "Use an absolute URL.")
        elif url and canonicalUrl.rstrip("/") != url.rstrip("/"):
            report.add(
                "canonical",
                6,
                "warn",
                f"Canonical points elsewhere: {canonicalUrl}.",
                "Expected if this is a duplicate; otherwise make it self-referencing.",
            )
        else:
            report.add("canonical", 6, "pass", f"Canonical {canonicalUrl}.")
        if not pageUrl and urlsplit(canonicalUrl).scheme:
            pageUrl = canonicalUrl

    # Mixed content (only when the page is known to be https)
    if urlsplit(pageUrl).scheme == "https":
        insecureResources = {"active": [], "passive": []}
        for resourceKind, resourceSrc in pageParser.resources:
            if resourceSrc.lower().startswith("http://") and resourceSrc not in insecureResources[resourceKind]:
                insecureResources[resourceKind].append(resourceSrc)
        if insecureResources["active"]:
            report.add(
                "mixed-content",
                4,
                "fail",
                f"{len(insecureResources['active'])} script/style/frame URL(s) over http:// are blocked on https: "
                f"{insecureResources['active'][:3]}.",
                "Serve them over https:// (or a relative URL); blocked scripts and styles break the page.",
            )
        elif insecureResources["passive"]:
            report.add(
                "mixed-content",
                4,
                "warn",
                f"{len(insecureResources['passive'])} image/media URL(s) over http://: {insecureResources['passive'][:3]}.",
                "Change them to https://; browsers upgrade or flag them and the page loses its secure padlock.",
            )
        else:
            report.add("mixed-content", 4, "pass", "No http:// subresources on this https page.")

    # Robots
    robotsContent = ",".join(pageParser.robots)
    if "noindex" in robotsContent or "none" in robotsContent:
        report.add("indexable", 10, "fail", f"Page is noindex ({robotsContent}).", "Remove noindex if this page should rank.")
    else:
        report.add("indexable", 10, "pass", "No noindex directive in the HTML.")

    # lang + viewport
    report.add(
        "lang",
        2,
        "pass" if pageParser.lang else "fail",
        f"<html lang> = '{pageParser.lang}'." if pageParser.lang else "No lang attribute on <html>.",
        "" if pageParser.lang else 'Add lang, e.g. <html lang="en">',
    )
    report.add(
        "viewport",
        3,
        "pass" if pageParser.hasViewport else "fail",
        "Viewport meta present." if pageParser.hasViewport else "No viewport meta: page is not mobile-friendly.",
        "" if pageParser.hasViewport else 'Add <meta name="viewport" content="width=device-width, initial-scale=1">',
    )

    # Content length
    bodyText = " ".join(pageParser.textParts)
    wordCount = len(words(bodyText))
    if wordCount >= MIN_WORDS:
        report.add("word-count", 6, "pass", f"{wordCount} words of body text.")
    elif wordCount >= MIN_WORDS // 2:
        report.add(
            "word-count",
            6,
            "warn",
            f"{wordCount} words of body text.",
            "Thin for most informational queries; cover the sub-questions searchers have.",
        )
    else:
        report.add(
            "word-count",
            6,
            "fail",
            f"Only {wordCount} words of body text.",
            "Add substantive, unique content (or noindex if it is a utility page).",
        )

    # Images
    contentImages = [imageDict for imageDict in pageParser.images if not imageDict["src"].startswith("data:")]
    imagesMissingAlt = [imageDict["src"] for imageDict in contentImages if not imageDict["has_alt"]]
    if not contentImages:
        report.add("image-alt", 4, "warn", "No images.", "Consider a relevant image or diagram with descriptive alt text.")
    elif imagesMissingAlt:
        report.add(
            "image-alt",
            4,
            "fail" if len(imagesMissingAlt) * 2 > len(contentImages) else "warn",
            f"{len(imagesMissingAlt)}/{len(contentImages)} images lack an alt attribute: {imagesMissingAlt[:3]}.",
            'Describe informative images; use alt="" for decorative ones.',
        )
    else:
        report.add("image-alt", 4, "pass", f"All {len(contentImages)} images have alt attributes.")

    # Links
    host = urlsplit(pageUrl).netloc.lower() if pageUrl else ""
    internalLinks, externalLinks, genericAnchors = [], [], []
    for link in pageParser.links:
        href = link["href"]
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absoluteUrl = urljoin(pageUrl or "https://invalid.invalid/", href)
        linkHost = urlsplit(absoluteUrl).netloc.lower()
        if linkHost in (host, "invalid.invalid") or not urlsplit(href).netloc:
            internalLinks.append(link)
        else:
            externalLinks.append(link)
        if link["text"].lower() in ("click here", "here", "read more", "more", "this", "link", "learn more"):
            genericAnchors.append(link["text"])
    if len(internalLinks) >= 3:
        report.add("internal-links", 6, "pass", f"{len(internalLinks)} internal links.")
    elif internalLinks:
        report.add(
            "internal-links",
            6,
            "warn",
            f"Only {len(internalLinks)} internal link(s).",
            "Link to 3+ related pages with descriptive anchors.",
        )
    else:
        report.add("internal-links", 6, "fail", "No internal links.", "Link to related pages and a parent hub.")
    if genericAnchors:
        report.add(
            "anchor-text",
            3,
            "warn",
            f"Generic anchor text: {sorted(set(genericAnchors))}.",
            "Use anchors that describe the target page.",
        )
    else:
        report.add("anchor-text", 3, "pass", "No generic anchors found.")
    report.add(
        "external-links",
        1,
        "pass" if externalLinks else "warn",
        f"{len(externalLinks)} external links.",
        "" if externalLinks else "Cite authoritative sources where it helps the reader.",
    )

    # Social + structured data
    missingOgProperties = [
        ogProperty for ogProperty in ("og:title", "og:description", "og:image") if not pageParser.og.get(ogProperty)
    ]
    report.add(
        "open-graph",
        3,
        "pass" if not missingOgProperties else "warn",
        "Open Graph complete." if not missingOgProperties else f"Missing {missingOgProperties}.",
        "" if not missingOgProperties else "Add og:title, og:description and og:image (1200x630).",
    )
    report.add(
        "structured-data",
        3,
        "pass" if pageParser.jsonldBlockCount else "warn",
        f"{pageParser.jsonldBlockCount} JSON-LD block(s)." if pageParser.jsonldBlockCount else "No JSON-LD structured data.",
        "" if pageParser.jsonldBlockCount else "Add schema that matches the page type (see the schema-markup skill).",
    )

    # Keyword
    keywordInfo = {}
    if keyword:
        title = pageParser.titles[0] if pageParser.titles else ""
        descriptionText = pageParser.descriptions[0] if pageParser.descriptions else ""
        first100 = " ".join(words(bodyText)[:100])
        h2Text = " ".join(headingText for headingLevel, headingText in pageParser.headings if headingLevel == 2)
        slug = urlsplit(pageUrl).path.replace("-", " ").replace("_", " ").replace("/", " ") if pageUrl else ""
        bodyWords = words(bodyText)
        keywordWords = words(keyword)
        occurrences = (
            sum(
                1
                for windowStart in range(len(bodyWords) - len(keywordWords) + 1)
                if bodyWords[windowStart : windowStart + len(keywordWords)] == keywordWords
            )
            if keywordWords
            else 0
        )
        density = round(100 * occurrences * len(keywordWords) / len(bodyWords), 2) if bodyWords else 0.0
        placements = {
            "title": contains_phrase(title, keyword),
            "h1": any(contains_phrase(headingText, keyword) for headingText in h1Headings),
            "first_100_words": contains_phrase(first100, keyword),
            "meta_description": contains_phrase(descriptionText, keyword),
            "h2": contains_phrase(h2Text, keyword),
            "url": contains_phrase(slug, keyword) if slug else None,
        }
        keywordInfo = {"keyword": keyword, "placements": placements, "occurrences": occurrences, "density_percent": density}
        for place, weight in (("title", 6), ("h1", 4), ("first_100_words", 3), ("meta_description", 2)):
            isFound = placements[place]
            report.add(
                f"keyword-{place.replace('_', '-')}",
                weight,
                "pass" if isFound else "fail",
                f"Keyword {'found' if isFound else 'not found'} in {place.replace('_', ' ')}.",
                "" if isFound else f"Work '{keyword}' (or a close variant) into the {place.replace('_', ' ')} naturally.",
            )
        if density > 3.0:
            report.add(
                "keyword-stuffing",
                3,
                "warn",
                f"Keyword density {density}% looks stuffed.",
                "Use synonyms and related entities instead of repeating the phrase.",
            )

    return {
        "url": pageUrl,
        "score": report.score(),
        "checks": report.checks,
        "facts": {
            "title": pageParser.titles[0] if pageParser.titles else None,
            "meta_description": pageParser.descriptions[0] if pageParser.descriptions else None,
            "h1": h1Headings,
            "outline": [
                f"{'  ' * (headingLevel - 1)}H{headingLevel} {headingText}"
                for headingLevel, headingText in pageParser.headings
            ],
            "word_count": wordCount,
            "internal_links": len(internalLinks),
            "external_links": len(externalLinks),
            "images": len(contentImages),
        },
        "keyword": keywordInfo or None,
    }


def render_text(reviewOutput: dict) -> str:
    outputLines = [
        f"On-page SEO score: {reviewOutput['score']}/100" + (f"  ({reviewOutput['url']})" if reviewOutput["url"] else ""),
        "",
    ]
    icons = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    statusOrder = {"fail": 0, "warn": 1, "pass": 2}
    for checkDict in sorted(reviewOutput["checks"], key=lambda checkDict: (statusOrder[checkDict["status"]], -checkDict["weight"])):
        outputLines.append(f"[{icons[checkDict['status']]}] {checkDict['id']:<22} {checkDict['message']}")
        if checkDict["fix"] and checkDict["status"] != "pass":
            outputLines.append(f"       {'':<22} fix: {checkDict['fix']}")
    outputLines.append("")
    outputLines.append("Heading outline:")
    outputLines.extend("  " + line for line in reviewOutput["facts"]["outline"] or ["(none)"])
    return "\n".join(outputLines)


def read_source(source: str, allowFetch: bool) -> tuple[str, str]:
    if source == "-":
        return sys.stdin.read(), ""
    if re.match(r"^https?://", source, re.I):
        if not allowFetch:
            raise ValueError("source is a URL: pass --fetch to allow one HTTP GET, or save the page and pass the file")
        request = urllib.request.Request(source, headers={"User-Agent": "seo-audit-skills/0.1 (+on-page-seo-review)"})
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310 - opt-in, http(s) only
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read(5_000_000).decode(charset, errors="replace"), response.geturl()
    with open(source, encoding="utf-8", errors="replace") as fileHandle:
        return fileHandle.read(), ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score on-page SEO of an HTML file (or a URL with --fetch).",
        epilog="Exit codes: 0 score >= --min-score, 1 below, 2 error.",
    )
    parser.add_argument("source", help="HTML file, '-' for stdin, or an http(s) URL together with --fetch")
    parser.add_argument("--keyword", default="", help="primary keyword/phrase to check placement for")
    parser.add_argument("--url", default="", help="the page's public URL (classifies links, checks the canonical)")
    parser.add_argument("--fetch", action="store_true", help="allow one HTTP GET when source is a URL")
    parser.add_argument("--min-score", type=int, default=70, help="exit 1 below this score (default 70)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)
    try:
        htmlText, fetchedUrl = read_source(parsedArgs.source, parsedArgs.fetch)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    reviewOutput = review(htmlText, url=parsedArgs.url or fetchedUrl, keyword=parsedArgs.keyword)
    print(json.dumps(reviewOutput, indent=2, ensure_ascii=False) if parsedArgs.json else render_text(reviewOutput))
    return 0 if reviewOutput["score"] >= parsedArgs.min_score else 1


if __name__ == "__main__":
    sys.exit(main())