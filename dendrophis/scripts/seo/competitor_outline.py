#!/usr/bin/env python3
"""Compare saved competitor pages and extract what a content brief needs.

  competitor_outline.py rank1.html rank2.html rank3.html
  competitor_outline.py rank*.html --ours draft.html --min-docs 2 --json

For each page: title, H1-H3 outline, word count, question headings and FAQ
questions. Across pages: terms and phrases (1-3 words) used by at least
--min-docs pages, recurring subtopics (similar H2/H3 headings), the median word
count, and - with --ours - the terms and subtopics your page is missing.

Save pages with your browser ("Save page as... HTML only") or curl; this script
never fetches anything. Exit status: 0 ok, 2 input error.
Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter
from difflib import SequenceMatcher
from html.parser import HTMLParser

STOP = set(
    """
    a about above after again against all also am an and any are as at back be because been before
    being below best between both but by can could did do does doing down during each even every few
    first for from further get got had has have having he her here hers him his how i if in into is
    it its itself just let like lot lots made make many matter matters may me might more most much
    must my need new no nor not now of off on once one only or other our ours out over own really
    same see she should so some still such than that the their them then there these they thing
    things this those through to too two under until up use used using very was way ways we well
    were what when where which while who whom why will with would you your yours
    """.split()
)
SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer", "header", "aside", "form"}


class OutlineParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.headings: list[tuple[int, str]] = []
        self.textChunks: list[str] = []
        self.jsonld: list[str] = []
        self._tagStack: list[str] = []
        self._captureTag: str | None = None
        self._captureBuffer: list[str] = []
        self._isInJsonld = False
        self._jsonldBuffer: list[str] = []

    def handle_starttag(self, tag: str, attributes: list) -> None:
        if tag in ("title", "h1", "h2", "h3"):
            self._captureTag, self._captureBuffer = tag, []
        if tag == "script" and dict(attributes).get("type", "").lower() == "application/ld+json":
            self._isInJsonld = True
            self._jsonldBuffer = []
        if tag not in ("meta", "link", "img", "br", "hr", "input", "source"):
            self._tagStack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._captureTag:
            capturedText = " ".join("".join(self._captureBuffer).split())
            if tag == "title":
                self.title = self.title or capturedText
            elif capturedText:
                self.headings.append((int(tag[1]), capturedText))
            self._captureTag = None
        if tag == "script" and self._isInJsonld:
            self._isInJsonld = False
            self.jsonld.append("".join(self._jsonldBuffer))
        if tag in self._tagStack:
            while self._tagStack and self._tagStack.pop() != tag:
                pass

    def handle_data(self, textChunk: str) -> None:
        if self._isInJsonld:
            self._jsonldBuffer.append(textChunk)
            return
        if self._captureTag:
            self._captureBuffer.append(textChunk)
        if "head" in self._tagStack or any(openTag in SKIP for openTag in self._tagStack):
            return
        self.textChunks.append(textChunk)


def tokens(sourceText: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9'+-]*[a-z0-9]|[a-z0-9]", sourceText.lower())


def ngrams(words: list[str], gramSize: int) -> set[str]:
    ngramSet = set()
    for startIndex in range(len(words) - gramSize + 1):
        gram = words[startIndex : startIndex + gramSize]
        if gram[0] in STOP or gram[-1] in STOP or all(word.isdigit() for word in gram):
            continue
        if gramSize == 3 and gram[1] in ("and", "or"):
            continue  # "x and y" is a list, not a phrase
        if gramSize == 1 and (len(gram[0]) < 3 or gram[0] in STOP):
            continue
        ngramSet.add(" ".join(gram))
    return ngramSet


def faq_questions(blocks: list[str]) -> list[str]:
    questionList = []

    def walk(node) -> None:
        if isinstance(node, dict):
            nodeType = node.get("@type")
            if nodeType == "Question" or (isinstance(nodeType, list) and "Question" in nodeType):
                if isinstance(node.get("name"), str):
                    questionList.append(node["name"].strip())
            for childNode in node.values():
                walk(childNode)
        elif isinstance(node, list):
            for childNode in node:
                walk(childNode)

    for jsonldBlock in blocks:
        try:
            walk(json.loads(jsonldBlock))
        except json.JSONDecodeError:
            continue
    return questionList


def analyse_page(path: str) -> dict:
    with open(path, encoding="utf-8", errors="replace") as fileHandle:
        outlineParser = OutlineParser()
        outlineParser.feed(fileHandle.read())
    bodyText = " ".join(outlineParser.textChunks)
    words = tokens(bodyText)
    terms = set()
    for gramSize in (1, 2, 3):
        terms |= ngrams(words, gramSize)
    questions = [
        headingText
        for _headingLevel, headingText in outlineParser.headings
        if headingText.endswith("?")
        or re.match(r"(?i)^(how|what|why|when|where|which|who|can|is|are|do|does|should)\b", headingText)
    ]
    return {
        "file": os.path.basename(path),
        "title": outlineParser.title,
        "h1": [headingText for headingLevel, headingText in outlineParser.headings if headingLevel == 1],
        "outline": [
            {"level": headingLevel, "text": headingText} for headingLevel, headingText in outlineParser.headings
        ],
        "word_count": len(words),
        "questions": questions,
        "faq_schema_questions": faq_questions(outlineParser.jsonld),
        "_terms": terms,
        "_counts": Counter(word for word in words if word not in STOP and len(word) > 2),
    }


def norm_heading(headingText: str) -> str:
    headingText = re.sub(r"^\s*(\d+[.)]|step \d+:?)\s*", "", headingText.lower())
    return " ".join(word for word in tokens(headingText) if word not in STOP)


def subtopics(pages: list[dict], minDocs: int, threshold: float = 0.6) -> list[dict]:
    groups: list[dict] = []
    for page in pages:
        for outlineItem in page["outline"]:
            if outlineItem["level"] not in (2, 3):
                continue
            normalizedHeading = norm_heading(outlineItem["text"])
            if not normalizedHeading:
                continue
            for group in groups:
                if (
                    SequenceMatcher(None, normalizedHeading, group["key"]).ratio() >= threshold
                    or (
                        set(normalizedHeading.split())
                        and set(normalizedHeading.split()) == set(group["key"].split())
                    )
                ):
                    group["docs"].add(page["file"])
                    group["examples"].append(outlineItem["text"])
                    break
            else:
                groups.append({"key": normalizedHeading, "docs": {page["file"]}, "examples": [outlineItem["text"]]})
    subtopicList = [
        {
            "subtopic": group["examples"][0],
            "pages": len(group["docs"]),
            "variants": sorted(set(group["examples"]))[:4],
            "_key": group["key"],
        }
        for group in groups
        if len(group["docs"]) >= minDocs
    ]
    return sorted(subtopicList, key=lambda group: -group["pages"])


def compare(paths: list[str], ours: str | None, minDocs: int, maxTerms: int) -> dict:
    parsedPages = [analyse_page(path) for path in paths]
    pageCount = len(parsedPages)
    minDocs = max(1, min(minDocs, pageCount))
    docFrequency: Counter = Counter()
    for parsedPage in parsedPages:
        docFrequency.update(parsedPage["_terms"])
    totalCounts: Counter = Counter()
    for parsedPage in parsedPages:
        totalCounts.update(parsedPage["_counts"])

    def term_score(term: str) -> float:
        termParts = term.split()
        frequency = sum(1 for parsedPage in parsedPages if term in parsedPage["_terms"])
        return frequency * (1.0 + 0.6 * (len(termParts) - 1))

    commonTerms = [term for term, docCount in docFrequency.items() if docCount >= minDocs]
    # Prefer phrases; drop a shorter term contained in a kept phrase with the same doc frequency.
    commonTerms.sort(key=lambda term: (-term_score(term), -totalCounts.get(term, 0), term))
    keptTerms: list[str] = []
    for term in commonTerms:
        if any(
            f" {term} " in f" {keptTerm} " and docFrequency[keptTerm] == docFrequency[term] for keptTerm in keptTerms
        ):
            continue
        keptTerms.append(term)
        if len(keptTerms) >= maxTerms:
            break
    topicList = subtopics(parsedPages, minDocs)
    comparisonReport = {
        "pages": [
            {fieldName: fieldValue for fieldName, fieldValue in parsedPage.items() if not fieldName.startswith("_")}
            for parsedPage in parsedPages
        ],
        "median_word_count": (
            int(statistics.median([parsedPage["word_count"] for parsedPage in parsedPages])) if parsedPages else 0
        ),
        "common_terms": [{"term": term, "pages": docFrequency[term]} for term in keptTerms],
        "common_subtopics": [
            {fieldName: fieldValue for fieldName, fieldValue in topicDict.items() if not fieldName.startswith("_")}
            for topicDict in topicList
        ],
        "questions": sorted(
            {
                question
                for parsedPage in parsedPages
                for question in parsedPage["questions"] + parsedPage["faq_schema_questions"]
            }
        ),
        "min_docs": minDocs,
    }
    if ours:
        minePage = analyse_page(ours)
        myHeadingKeys = [norm_heading(outlineItem["text"]) for outlineItem in minePage["outline"]]
        comparisonReport["ours"] = {
            "file": minePage["file"],
            "word_count": minePage["word_count"],
            "missing_terms": [
                termEntry["term"]
                for termEntry in comparisonReport["common_terms"]
                if termEntry["term"] not in minePage["_terms"]
            ],
            "missing_subtopics": [
                topicDict["subtopic"]
                for topicDict in topicList
                if not any(
                    SequenceMatcher(None, topicDict["_key"], headingKey).ratio() >= 0.6
                    for headingKey in myHeadingKeys
                    if headingKey
                )
            ],
        }
    return comparisonReport


def render_md(comparisonReport: dict) -> str:
    markdownLines = ["# Competitor outline analysis", ""]
    markdownLines.append(
        f"Pages analysed: {len(comparisonReport['pages'])}; median word count: {comparisonReport['median_word_count']}; terms/subtopics kept when used by >= {comparisonReport['min_docs']} pages."
    )
    markdownLines.append("")
    for pageDict in comparisonReport["pages"]:
        markdownLines.append(f"## {pageDict['file']} - {pageDict['word_count']} words")
        markdownLines.append(f"Title: {pageDict['title'] or '-'}")
        for outlineItem in pageDict["outline"]:
            markdownLines.append(f"{'  ' * (outlineItem['level'] - 1)}- H{outlineItem['level']} {outlineItem['text']}")
        markdownLines.append("")
    markdownLines.append("## Common subtopics")
    markdownLines.extend(
        [
            f"- {subtopicDict['subtopic']} ({subtopicDict['pages']} pages)"
            for subtopicDict in comparisonReport["common_subtopics"]
        ]
        or ["- (none shared)"]
    )
    markdownLines.append("")
    markdownLines.append("## Common terms and entities")
    markdownLines.append(
        ", ".join(f"{termDict['term']} ({termDict['pages']})" for termDict in comparisonReport["common_terms"])
        or "(none)"
    )
    markdownLines.append("")
    markdownLines.append("## Questions competitors answer")
    markdownLines.extend([f"- {question}" for question in comparisonReport["questions"]] or ["- (none found)"])
    if "ours" in comparisonReport:
        oursSection = comparisonReport["ours"]
        markdownLines += [
            "",
            f"## Gaps in {oursSection['file']} ({oursSection['word_count']} words)",
            "Missing subtopics:",
        ]
        markdownLines.extend([f"- {missingSubtopic}" for missingSubtopic in oursSection["missing_subtopics"]] or ["- none"])
        markdownLines.append("Missing terms: " + (", ".join(oursSection["missing_terms"]) or "none"))
    return "\n".join(markdownLines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract outlines, shared subtopics, terms and questions from saved competitor pages.",
        epilog="Exit codes: 0 ok, 2 input error.",
    )
    parser.add_argument("pages", nargs="+", help="saved competitor HTML files (top-ranking pages)")
    parser.add_argument("--ours", help="your page or draft (HTML) to find gaps in")
    parser.add_argument("--min-docs", type=int, default=2, help="pages that must use a term/subtopic (default 2)")
    parser.add_argument("--top", type=int, default=40, help="number of common terms to keep (default 40)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parsedArgs = parser.parse_args(argv)
    try:
        comparisonReport = compare(parsedArgs.pages, parsedArgs.ours, parsedArgs.min_docs, parsedArgs.top)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(comparisonReport, indent=2) if parsedArgs.json else render_md(comparisonReport))
    return 0


if __name__ == "__main__":
    sys.exit(main())