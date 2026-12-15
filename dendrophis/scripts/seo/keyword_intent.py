#!/usr/bin/env python3
"""Classify keywords by search intent and cluster them into topics (rule-based, offline).

  keyword_intent.py keywords.txt                    # one keyword per line
  keyword_intent.py keywords.csv --brand acme       # CSV with a keyword column (+ optional volume)
  keyword_intent.py --kw "best trail shoes" --kw "how to clean trail shoes"

Intent labels: informational, commercial, transactional, navigational, local.
Each keyword gets the modifiers that triggered the label, a suggested page type,
and a cluster id; clusters group keywords that share their core terms.

The rules are a fast first pass. Confirm the intent of money keywords by looking
at the live results page (what ranks is the real intent).
Exit status: 0 ok, 2 input error. Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys

MODIFIERS = {
    "transactional": [
        "buy",
        "order",
        "purchase",
        "price",
        "prices",
        "pricing",
        "cost",
        "cheap",
        "cheapest",
        "deal",
        "deals",
        "discount",
        "coupon",
        "promo",
        "sale",
        "for sale",
        "shop",
        "subscribe",
        "download",
        "free trial",
        "quote",
        "hire",
        "booking",
        "rent",
    ],
    "commercial": [
        "best",
        "top",
        "review",
        "reviews",
        "vs",
        "versus",
        "compare",
        "comparison",
        "alternative",
        "alternatives",
        "rated",
        "recommended",
        "which",
        "worth it",
        "pros and cons",
    ],
    "local": ["near me", "nearby", "open now", "in my area", "directions", "hours"],
    "navigational": [
        "login",
        "log in",
        "sign in",
        "signin",
        "dashboard",
        "official site",
        "contact",
        "customer service",
        "phone number",
    ],
    "informational": [
        "how",
        "what",
        "why",
        "when",
        "where",
        "who",
        "guide",
        "tutorial",
        "tips",
        "ideas",
        "examples",
        "meaning",
        "definition",
        "define",
        "learn",
        "steps",
        "checklist",
        "template",
        "is",
        "are",
        "can",
        "does",
        "do",
        "should",
        "ways",
        "benefits",
        "history",
        "explained",
    ],
}
PRIORITY = ["local", "navigational", "transactional", "commercial", "informational"]
PAGE_TYPE = {
    "informational": "guide / how-to article, FAQ or glossary entry",
    "commercial": "comparison, 'best X' list or in-depth review",
    "transactional": "product, category or pricing page",
    "navigational": "brand page (homepage, login, support) - usually not a content target",
    "local": "location / service-area page with NAP and map",
}
STOP = set(
    """
    a an and are at be best can do does for how in is me my near of on or our the to top versus vs
    what when where which who why with without your
    """.split()
)


def normalise(keywordText: str) -> str:
    return " ".join(re.findall(r"[\w'+.-]+", keywordText.lower()))


def has(phrase: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text) is not None


def classify(keyword: str, brands: list[str]) -> dict:
    normalizedText = normalise(keyword)
    hits: dict[str, list[str]] = {}
    for intent, modifierList in MODIFIERS.items():
        foundModifiers = [modifier for modifier in modifierList if has(modifier, normalizedText)]
        if foundModifiers:
            hits[intent] = foundModifiers
    for brand in brands:
        if brand and has(brand.lower(), normalizedText):
            hits.setdefault("navigational", []).append(f"brand:{brand}")
    if "navigational" in hits and any(hit.startswith("brand:") for hit in hits["navigational"]):
        # "acme vs globex" or "acme price" are not pure navigation.
        if "commercial" in hits or "transactional" in hits or "informational" in hits:
            hits["navigational"] = [hit for hit in hits["navigational"] if not hit.startswith("brand:")] or []
            if not hits["navigational"]:
                del hits["navigational"]
    if normalizedText.endswith("?") or (
        normalizedText.split() and normalizedText.split()[0] in {"how", "what", "why", "is", "can", "does"}
    ):
        hits.setdefault("informational", [])
    primaryIntent = next((candidateIntent for candidateIntent in PRIORITY if candidateIntent in hits), None)
    if primaryIntent is None:
        # Bare head terms ("trail running shoes") usually show mixed, product-led results.
        primaryIntent = "commercial"
        confidence = "low"
    else:
        confidence = "high" if len(hits) == 1 else "medium"
    return {
        "keyword": keyword,
        "intent": primaryIntent,
        "secondary": [
            candidateIntent
            for candidateIntent in PRIORITY
            if candidateIntent in hits and candidateIntent != primaryIntent
        ],
        "modifiers": sorted({modifier for modifierList in hits.values() for modifier in modifierList}),
        "confidence": confidence,
        "page_type": PAGE_TYPE[primaryIntent],
    }


def core_terms(keyword: str) -> frozenset:
    words = [word for word in normalise(keyword).split() if word not in STOP]
    singleWordModifiers = {
        modifier for modifierList in MODIFIERS.values() for modifier in modifierList if " " not in modifier
    }
    coreTermList = [word.rstrip("s") if len(word) > 3 else word for word in words if word not in singleWordModifiers]
    return frozenset(coreTermList or words)


def cluster(keywordRows: list[dict], threshold: float) -> None:
    # One cluster = one page candidate, so keywords only cluster with the same intent.
    clusters: list[tuple[frozenset, int, str]] = []
    for keywordRow in sorted(keywordRows, key=lambda keywordRow: -(keywordRow.get("volume") or 0)):
        terms = core_terms(keywordRow["keyword"])
        bestClusterId, bestScore = None, 0.0
        for clusterTerms, clusterId, clusterIntent in clusters:
            if clusterIntent != keywordRow["intent"]:
                continue
            overlapCount = len(terms & clusterTerms)
            similarityScore = overlapCount / len(terms | clusterTerms) if terms | clusterTerms else 0
            if similarityScore > bestScore:
                bestClusterId, bestScore = clusterId, similarityScore
        if bestClusterId is not None and bestScore >= threshold:
            keywordRow["cluster"] = bestClusterId
        else:
            newClusterId = len(clusters) + 1
            clusters.append((terms, newClusterId, keywordRow["intent"]))
            keywordRow["cluster"] = newClusterId
    clusterHeads = {}
    for keywordRow in sorted(
        keywordRows, key=lambda keywordRow: (-(keywordRow.get("volume") or 0), len(keywordRow["keyword"]))
    ):
        clusterHeads.setdefault(keywordRow["cluster"], keywordRow["keyword"])
    for keywordRow in keywordRows:
        keywordRow["cluster_head"] = clusterHeads[keywordRow["cluster"]]


def read_keywords(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fileHandle:
        fileText = fileHandle.read()
    if path.endswith(".csv") or ("," in fileText.splitlines()[0] if fileText.strip() else False):
        reader = csv.DictReader(fileText.splitlines())
        columnLookup = {columnName.lower().strip(): columnName for columnName in reader.fieldnames or []}
        keywordColumn = (
            columnLookup.get("keyword")
            or columnLookup.get("query")
            or columnLookup.get("keywords")
            or (reader.fieldnames or [None])[0]
        )
        volumeColumn = (
            columnLookup.get("volume") or columnLookup.get("search volume") or columnLookup.get("impressions")
        )
        keywordRows = []
        for row in reader:
            keywordText = (row.get(keywordColumn) or "").strip()
            if not keywordText:
                continue
            volume = None
            if volumeColumn and row.get(volumeColumn):
                try:
                    volume = int(float(row[volumeColumn].replace(",", "")))
                except ValueError:
                    volume = None
            keywordRows.append({"keyword": keywordText, "volume": volume})
        return keywordRows
    return [
        {"keyword": line.strip(), "volume": None}
        for line in fileText.splitlines()
        if line.strip() and not line.startswith("#")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rule-based search-intent classification and keyword clustering.",
        epilog="Exit codes: 0 ok, 2 input error.",
    )
    parser.add_argument("file", nargs="?", help="text file (one keyword per line) or CSV with a keyword column")
    parser.add_argument("--kw", action="append", default=[], help="keyword (repeatable)")
    parser.add_argument("--brand", action="append", default=[], help="brand name(s) that signal navigational intent")
    parser.add_argument("--threshold", type=float, default=0.5, help="cluster similarity 0-1 (default 0.5)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)
    try:
        keywordRows = read_keywords(parsedArgs.file) if parsedArgs.file else []
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    keywordRows += [{"keyword": inlineKeyword, "volume": None} for inlineKeyword in parsedArgs.kw]
    if not keywordRows:
        parser.error("no keywords given")
    classificationResults = []
    for keywordRow in keywordRows:
        classification = classify(keywordRow["keyword"], parsedArgs.brand)
        classification["volume"] = keywordRow["volume"]
        classificationResults.append(classification)
    cluster(classificationResults, parsedArgs.threshold)
    if parsedArgs.json:
        print(json.dumps(classificationResults, indent=2))
        return 0
    rowsByCluster: dict[int, list[dict]] = {}
    for classification in classificationResults:
        rowsByCluster.setdefault(classification["cluster"], []).append(classification)
    for clusterId, clusterRows in sorted(rowsByCluster.items()):
        print(f"Cluster {clusterId}: {clusterRows[0]['cluster_head']}  [{clusterRows[0]['intent']} -> {clusterRows[0]['page_type']}]")
        for rowInCluster in clusterRows:
            volumeCell = f"{rowInCluster['volume']:>7}" if rowInCluster["volume"] is not None else "      -"
            modifierList = ",".join(rowInCluster["modifiers"]) or "-"
            print(f"  {volumeCell}  {rowInCluster['intent']:<13} {rowInCluster['confidence']:<6} {rowInCluster['keyword']}  (modifiers: {modifierList})")
        if any(rowInCluster["confidence"] == "low" for rowInCluster in clusterRows):
            print("  note: low-confidence intent - check what ranks on the results page")
    return 0


if __name__ == "__main__":
    sys.exit(main())