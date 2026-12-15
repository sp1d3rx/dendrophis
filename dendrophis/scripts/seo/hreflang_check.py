#!/usr/bin/env python3
"""Audit hreflang annotations offline: codes, return links, self-references, canonicals.

Input (pick one):
  hreflang_check.py --html-dir build/ --base-url https://example.com [--clean-urls]
  hreflang_check.py --sitemap sitemap.xml          # <xhtml:link rel="alternate" hreflang=...>
  hreflang_check.py --csv annotations.csv          # columns: url,hreflang,href

Checks: valid ISO 639-1 language + optional ISO 15924 script + ISO 3166-1 alpha-2
region (or x-default), absolute URLs, self-reference, reciprocal (return) links,
one URL per code, consistent clusters, hreflang to non-canonical or missing pages,
and <html lang> agreement.

Exit status: 0 = no errors, 1 = errors (or warnings with --strict), 2 = input error.
Python 3.9+ standard library only. No network access.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

LANGS = set(
    """
    aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co cr cs cu cv cy da de
    dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia
    id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo
    lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl
    ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta te tg th ti tk
    tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za zh zu
    """.split()
)
REGIONS = set(
    """
    AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS
    BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ EC EE
    EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM
    HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC
    LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA
    NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS RU RW
    SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO
    TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW
    """.split()
)
# Country codes and withdrawn ISO codes often used by mistake as language codes.
LANG_FIXES = {
    "jp": "ja",
    "cn": "zh",
    "cz": "cs",
    "dk": "da",
    "gr": "el",
    "iw": "he",
    "in": "id",
    "ji": "yi",
    "ua": "uk",
    "vn": "vi",
    "al": "sq",
    "rs": "sr",
}
# Valid but rare languages whose code is usually a country code typed by mistake.
SUSPICIOUS = {
    "kr": "Kanuri (Korean is 'ko')",
    "se": "Northern Sami (Swedish is 'sv')",
    "br": "Breton (Brazilian Portuguese is 'pt-BR')",
    "my": "Burmese (Malay is 'ms', Malaysia is '-MY')",
    "si": "Sinhala (Slovenian is 'sl')",
    "ee": "Ewe (Estonian is 'et')",
}
REGION_FIXES = {
    "UK": "GB",
    "EN": "US or GB",
    "EU": "(no EU region; list countries)",
    "LA": "(LA is Laos)",
    "419": "a specific country (Google does not support UN M.49 codes such as 419)",
}


def read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as fileHandle:
        return fileHandle.read()


def check_code(code: str) -> tuple[str, str]:
    """Return (severity, message) where severity is '' for a valid code."""
    trimmedCode = code.strip()
    if trimmedCode.lower() == "x-default":
        return "", ""
    parts = trimmedCode.replace("_", "-").split("-")
    if "_" in trimmedCode:
        return "error", f"'{code}' uses an underscore; use a hyphen ({trimmedCode.replace('_', '-')})."
    language = parts[0].lower()
    if language in LANG_FIXES:
        return (
            "error",
            f"'{code}': '{language}' is not an ISO 639-1 language (country or withdrawn code); did you mean '{LANG_FIXES[language]}'?",
        )
    if len(parts) == 1 and parts[0].upper() in REGIONS and language not in LANGS:
        return (
            "error",
            f"'{code}' looks like a region only; hreflang needs a language first (e.g. en-{parts[0].upper()}).",
        )
    if language not in LANGS:
        if len(language) == 3 and language.isalpha():
            return (
                "warning",
                f"'{code}': 3-letter language code; Google expects ISO 639-1 (2 letters) where one exists.",
            )
        return "error", f"'{code}': unknown ISO 639-1 language '{language}'."
    rest = parts[1:]
    if rest and len(rest[0]) == 4 and rest[0].isalpha():
        rest = rest[1:]  # script subtag such as Hant
    if len(rest) > 1:
        return "error", f"'{code}': too many subtags; use language[-Script][-REGION]."
    if rest:
        region = rest[0].upper()
        if region in REGION_FIXES:
            return "error", f"'{code}': '{rest[0]}' is not a valid region; use {REGION_FIXES[region]}."
        if region not in REGIONS:
            return "error", f"'{code}': unknown ISO 3166-1 alpha-2 region '{rest[0]}'."
    if language in SUSPICIOUS:
        return "warning", f"'{code}': '{language}' is {SUSPICIOUS[language]}; check this is intended."
    return "", ""


class HreflangParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lang = ""
        self.canonical = ""
        self.alternates: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attributes: list) -> None:
        attributeMap = {attributeName.lower(): (attributeValue or "") for attributeName, attributeValue in attributes}
        if tag == "html":
            self.lang = attributeMap.get("lang", "")
        elif tag == "link":
            relValues = attributeMap.get("rel", "").lower().split()
            if "canonical" in relValues and not self.canonical:
                self.canonical = attributeMap.get("href", "").strip()
            elif "alternate" in relValues and "hreflang" in attributeMap:
                self.alternates.append((attributeMap["hreflang"].strip(), attributeMap.get("href", "").strip()))


def norm(url: str) -> str:
    urlParts = urlsplit(url)
    path = urlParts.path or "/"
    return f"{urlParts.scheme.lower()}://{urlParts.netloc.lower()}{path}" + (
        f"?{urlParts.query}" if urlParts.query else ""
    )


def file_to_url(relativePath: str, baseUrl: str, useCleanUrls: bool) -> str:
    relativePath = relativePath.replace(os.sep, "/")
    if relativePath == "index.html":
        path = "/"
    elif relativePath.endswith("/index.html"):
        path = "/" + relativePath[: -len("index.html")]
    elif useCleanUrls and relativePath.endswith(".html"):
        path = "/" + relativePath[:-5]
    else:
        path = "/" + relativePath
    return baseUrl.rstrip("/") + path


def load_html(rootDir: str, baseUrl: str, useCleanUrls: bool) -> dict:
    pages = {}
    for dirpath, _dirEntries, filePaths in os.walk(rootDir):
        for fileName in sorted(filePaths):
            if not fileName.endswith((".html", ".htm")):
                continue
            fullPath = os.path.join(dirpath, fileName)
            url = file_to_url(os.path.relpath(fullPath, rootDir), baseUrl, useCleanUrls)
            hreflangParser = HreflangParser()
            with open(fullPath, encoding="utf-8", errors="replace") as fileHandle:
                hreflangParser.feed(fileHandle.read())
            pages[norm(url)] = {
                "url": url,
                "lang": hreflangParser.lang,
                "canonical": norm(urljoin(url, hreflangParser.canonical)) if hreflangParser.canonical else None,
                "alternates": [(hreflangCode, hrefUrl) for hreflangCode, hrefUrl in hreflangParser.alternates],
            }
    return pages


def load_sitemap(path: str) -> dict:
    sitemapBytes = read_file_bytes(path)
    if b"<!DOCTYPE" in sitemapBytes[:2048].upper():
        raise ValueError("sitemap declares a DOCTYPE; refusing to parse")
    xmlRoot = ET.fromstring(sitemapBytes)
    namespace = xmlRoot.tag[1:].split("}")[0] if xmlRoot.tag.startswith("{") else ""
    qualify = (lambda tagName: f"{{{namespace}}}{tagName}") if namespace else (lambda tagName: tagName)
    pages = {}
    for urlElement in xmlRoot.findall(qualify("url")):
        loc = (urlElement.findtext(qualify("loc")) or "").strip()
        if not loc:
            continue
        alternateList = [
            (link.get("hreflang", ""), link.get("href", ""))
            for link in urlElement.findall("{http://www.w3.org/1999/xhtml}link")
            if link.get("rel") == "alternate"
        ]
        pages[norm(loc)] = {"url": loc, "lang": None, "canonical": None, "alternates": alternateList}
    return pages


def load_csv(path: str) -> dict:
    pages: dict = {}
    with open(path, newline="", encoding="utf-8-sig") as fileHandle:
        reader = csv.DictReader(fileHandle)
        columnLookup = {columnName.lower().strip(): columnName for columnName in reader.fieldnames or []}
        missingColumns = [requiredColumn for requiredColumn in ("url", "hreflang", "href") if requiredColumn not in columnLookup]
        if missingColumns:
            raise ValueError(f"CSV is missing columns {missingColumns}; expected url,hreflang,href")
        for row in reader:
            url = (row[columnLookup["url"]] or "").strip()
            if not url:
                continue
            page = pages.setdefault(norm(url), {"url": url, "lang": None, "canonical": None, "alternates": []})
            page["alternates"].append(
                ((row[columnLookup["hreflang"]] or "").strip(), (row[columnLookup["href"]] or "").strip())
            )
    return pages


def audit(pages: dict) -> list[dict]:
    issueList: list[dict] = []

    def addIssue(severity: str, url: str, message: str) -> None:
        issueList.append({"severity": severity, "url": url, "message": message})

    annotated = {key: page for key, page in pages.items() if page["alternates"]}
    resolved: dict[str, dict[str, str]] = {}
    display: dict[str, str] = {}
    for key, page in annotated.items():
        url = page["url"]
        codes: dict[str, str] = {}
        for code, href in page["alternates"]:
            if not href:
                addIssue("error", url, f"hreflang='{code}' has an empty href.")
                continue
            if not urlsplit(href).scheme:
                addIssue("error", url, f"hreflang='{code}' href '{href}' is relative; Google requires absolute URLs.")
            severity, message = check_code(code)
            if severity:
                addIssue(severity, url, message)
            target = norm(urljoin(url, href))
            lowercasedCode = code.lower()
            if lowercasedCode in codes and codes[lowercasedCode] != target:
                addIssue("error", url, f"hreflang='{code}' points to two URLs: {codes[lowercasedCode]} and {target}.")
            codes.setdefault(lowercasedCode, target)
            display.setdefault(lowercasedCode, code)
        resolved[key] = codes
        if key not in codes.values():
            addIssue("warning", url, "No self-referencing hreflang; each page should list itself.")
        if "x-default" not in codes:
            addIssue("notice", url, "No x-default; add one for users whose language you do not target.")
        if page.get("canonical") and page["canonical"] != key:
            addIssue(
                "error",
                url,
                f"Page has hreflang but canonicalises to {page['canonical']}; hreflang belongs on canonical URLs only.",
            )
        if page.get("lang") is not None:
            selfCodes = [
                lowerCode for lowerCode, targetUrl in codes.items() if targetUrl == key and lowerCode != "x-default"
            ]
            if (
                page["lang"]
                and selfCodes
                and not any(page["lang"].lower().split("-")[0] == selfCode.split("-")[0] for selfCode in selfCodes)
            ):
                addIssue("warning", url, f"<html lang='{page['lang']}'> disagrees with its own hreflang {selfCodes}.")

    for key, codes in resolved.items():
        url = pages[key]["url"]
        for lowercasedCode, target in codes.items():
            code = display.get(lowercasedCode, lowercasedCode)
            if target == key:
                continue
            if target not in pages:
                addIssue(
                    "warning",
                    url,
                    f"hreflang='{code}' target {target} is not in the dataset (missing page or not crawled).",
                )
                continue
            targetPage = pages[target]
            if targetPage.get("canonical") and targetPage["canonical"] != target:
                addIssue(
                    "error", url, f"hreflang='{code}' points to {target}, which canonicalises to {targetPage['canonical']}."
                )
            backLinks = resolved.get(target, {})
            if key not in backLinks.values():
                addIssue("error", url, f"No return link: {target} (hreflang='{code}') does not link back to this page.")

    # Cluster consistency: pages that reference each other should carry the same set.
    seen: set[str] = set()
    for key, codes in resolved.items():
        if key in seen:
            continue
        cluster = {memberUrl for memberUrl in codes.values() if memberUrl in resolved} | {key}
        seen |= cluster
        clusterSets = {clusterMember: frozenset(resolved[clusterMember].items()) for clusterMember in cluster}
        if len(set(clusterSets.values())) > 1:
            addIssue(
                "warning",
                pages[key]["url"],
                f"Cluster of {len(cluster)} pages has inconsistent annotation sets; generate hreflang from one shared mapping.",
            )
    return issueList


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline hreflang audit for HTML builds, sitemaps or CSV exports.",
        epilog="Exit codes: 0 ok, 1 errors (or warnings with --strict), 2 input error.",
    )
    sourceGroup = parser.add_mutually_exclusive_group(required=True)
    sourceGroup.add_argument("--html-dir", help="directory of built HTML files (needs --base-url)")
    sourceGroup.add_argument("--sitemap", help="XML sitemap with xhtml:link annotations")
    sourceGroup.add_argument("--csv", help="CSV with url,hreflang,href columns")
    sourceGroup.add_argument("--code", action="append", help="just validate hreflang code(s), e.g. --code en-UK")
    parser.add_argument("--base-url", default="", help="production origin for --html-dir")
    parser.add_argument("--clean-urls", action="store_true", help="page.html is served as /page")
    parser.add_argument("--strict", action="store_true", help="warnings also fail")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)

    if parsedArgs.code:
        codeResults = []
        for codeValue in parsedArgs.code:
            severity, message = check_code(codeValue)
            codeResults.append({"code": codeValue, "valid": severity != "error", "severity": severity or "ok", "message": message})
        if parsedArgs.json:
            print(json.dumps(codeResults, indent=2))
        else:
            for codeResult in codeResults:
                print(f"{codeResult['code']:<12} {codeResult['severity'].upper():<8} {codeResult['message']}")
        return 1 if any(not codeResult["valid"] for codeResult in codeResults) else 0

    try:
        if parsedArgs.html_dir:
            if not parsedArgs.base_url:
                parser.error("--html-dir needs --base-url")
            pages = load_html(parsedArgs.html_dir, parsedArgs.base_url, parsedArgs.clean_urls)
        elif parsedArgs.sitemap:
            pages = load_sitemap(parsedArgs.sitemap)
        else:
            pages = load_csv(parsedArgs.csv)
    except (OSError, ValueError, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    issues = audit(pages)
    annotated = sum(1 for pageDict in pages.values() if pageDict["alternates"])
    if parsedArgs.json:
        print(json.dumps({"pages": len(pages), "annotated_pages": annotated, "issues": issues}, indent=2))
    else:
        print(f"hreflang audit: {len(pages)} pages, {annotated} with annotations")
        grouped = defaultdict(list)
        for issueDict in issues:
            grouped[issueDict["severity"]].append(issueDict)
        for severityLevel in ("error", "warning", "notice"):
            for issueDict in grouped[severityLevel]:
                print(f"  {severityLevel.upper():<8} {issueDict['url']}: {issueDict['message']}")
        if not issues:
            print("  OK - no issues")
    failSeverities = {"error", "warning"} if parsedArgs.strict else {"error"}
    return 1 if any(issueDict["severity"] in failSeverities for issueDict in issues) else 0


if __name__ == "__main__":
    sys.exit(main())