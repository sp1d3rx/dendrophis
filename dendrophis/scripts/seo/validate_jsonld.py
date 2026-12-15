#!/usr/bin/env python3
"""Validate schema.org JSON-LD against Google rich-result property rules.

  validate_jsonld.py page.html [more.html ...]       # extracts <script type="application/ld+json">
  validate_jsonld.py product.json                     # a .json / .jsonld file
  validate_jsonld.py - < snippet.json                 # stdin (JSON or HTML)
  validate_jsonld.py --list-types

Checks every typed node, including nested ones (offers, author, address, @graph):
required properties (error), recommended properties (warning), value formats
(ISO 8601 dates, absolute URLs, ISO 4217 currency, numeric price and rating),
@context, and known rich-result caveats.

This is an offline pre-flight check, not a replacement for Google's Rich Results Test.
Exit status: 0 = no errors (or no warnings with --strict), 1 = problems, 2 = input error.
Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser

# Each rule: required = list of alternatives ("a|b" means one of a or b),
# recommended = same syntax. "note" is printed once per type when present.
ARTICLE = {
    "required": [],
    "recommended": ["headline", "image", "datePublished", "dateModified", "author"],
}
LOCAL_BUSINESS = {
    "required": ["name", "address"],
    "recommended": ["telephone", "url", "openingHoursSpecification|openingHours", "geo", "image", "priceRange"],
}
RULES: dict[str, dict] = {
    "Article": ARTICLE,
    "NewsArticle": ARTICLE,
    "BlogPosting": ARTICLE,
    "TechArticle": ARTICLE,
    "Product": {
        "required": ["name", "offers|review|aggregateRating"],
        "recommended": ["image", "description", "sku|gtin|gtin8|gtin12|gtin13|gtin14|mpn", "brand"],
    },
    "Offer": {
        "required": ["price|priceSpecification", "priceCurrency|priceSpecification"],
        "recommended": ["availability", "url", "priceValidUntil", "itemCondition"],
    },
    "AggregateOffer": {"required": ["lowPrice", "priceCurrency"], "recommended": ["highPrice", "offerCount"]},
    "AggregateRating": {"required": ["ratingValue", "ratingCount|reviewCount"], "recommended": []},
    "Review": {"required": ["author", "reviewRating"], "recommended": ["datePublished"]},
    "Rating": {"required": ["ratingValue"], "recommended": ["bestRating", "worstRating"]},
    "FAQPage": {
        "required": ["mainEntity"],
        "recommended": [],
        "note": "Google shows FAQ rich results only for well-known government and health sites (since Aug 2023); the markup is still valid.",
    },
    "Question": {"required": ["name", "acceptedAnswer|suggestedAnswer"], "recommended": []},
    "Answer": {"required": ["text"], "recommended": []},
    "LocalBusiness": LOCAL_BUSINESS,
    "PostalAddress": {
        "required": [],
        "recommended": ["streetAddress", "addressLocality", "postalCode", "addressCountry"],
    },
    "GeoCoordinates": {"required": ["latitude", "longitude"], "recommended": []},
    "Organization": {"required": ["name"], "recommended": ["url", "logo", "sameAs"]},
    "Person": {"required": ["name"], "recommended": ["url|sameAs"]},
    "WebSite": {"required": ["name", "url"], "recommended": ["alternateName"]},
    "BreadcrumbList": {"required": ["itemListElement"], "recommended": []},
    "ListItem": {"required": ["position"], "recommended": []},
    "Event": {
        "required": ["name", "startDate", "location"],
        "recommended": [
            "endDate",
            "eventStatus",
            "eventAttendanceMode",
            "image",
            "description",
            "offers",
            "organizer",
            "performer",
        ],
    },
    "VideoObject": {
        "required": ["name", "thumbnailUrl", "uploadDate"],
        "recommended": ["description", "contentUrl|embedUrl", "duration"],
    },
    "ImageObject": {"required": ["contentUrl|url"], "recommended": []},
    "HowTo": {
        "required": ["name", "step"],
        "recommended": [],
        "note": "Google retired HowTo rich results in 2023; keep the markup only if other consumers use it.",
    },
}
# Nested nodes (author, publisher, brand...) are only checked for required properties,
# except these types, which normally live nested and whose recommendations matter.
NESTED_RECOMMENDED = {"Offer", "AggregateOffer", "PostalAddress", "Review", "Event"}
# Common LocalBusiness / Organization subtypes mapped to their parent rule.
LOCAL_SUBTYPES = """
    AutoRepair AutomotiveBusiness Bakery BarOrPub BeautySalon CafeOrCoffeeShop ChildCare Dentist
    DryCleaningOrLaundry Electrician EmergencyService EntertainmentBusiness FinancialService
    FoodEstablishment GeneralContractor GroceryStore HairSalon HealthAndBeautyBusiness
    HomeAndConstructionBusiness Hotel HousePainter HVACBusiness LegalService Locksmith
    LodgingBusiness MedicalBusiness MovingCompany Notary Physician Plumber ProfessionalService
    RealEstateAgent Restaurant RoofingContractor SportsActivityLocation Store TravelAgency
    VeterinaryCare AccountingService Attorney ClothingStore ElectronicsStore FurnitureStore
    HardwareStore Optician Pharmacy
""".split()
ORG_SUBTYPES = """
    Corporation EducationalOrganization NGO OnlineStore OnlineBusiness NewsMediaOrganization
""".split()
for _subtype in LOCAL_SUBTYPES:
    RULES.setdefault(_subtype, LOCAL_BUSINESS)
for _subtype in ORG_SUBTYPES:
    RULES.setdefault(_subtype, RULES["Organization"])

DATE_PROPS = {
    "datePublished",
    "dateModified",
    "dateCreated",
    "uploadDate",
    "startDate",
    "endDate",
    "validFrom",
    "validThrough",
    "priceValidUntil",
}
URL_PROPS = {"url", "logo", "thumbnailUrl", "contentUrl", "embedUrl", "sameAs", "item", "image", "mainEntityOfPage"}
NUMERIC_PROPS = {
    "price",
    "lowPrice",
    "highPrice",
    "ratingValue",
    "bestRating",
    "worstRating",
    "ratingCount",
    "reviewCount",
    "latitude",
    "longitude",
    "position",
}
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$")
ISO_DURATION = re.compile(r"^P(?!$)(\d+Y)?(\d+M)?(\d+W)?(\d+D)?(T(?=\d)(\d+H)?(\d+M)?(\d+(\.\d+)?S)?)?$")
AVAILABILITY = {
    "InStock",
    "OutOfStock",
    "PreOrder",
    "BackOrder",
    "Discontinued",
    "InStoreOnly",
    "LimitedAvailability",
    "OnlineOnly",
    "PreSale",
    "SoldOut",
    "Reserved",
    "MadeToOrder",
}


def read_text(path: str, encoding: str = "utf-8", errors: str = "strict") -> str:
    with open(path, encoding=encoding, errors=errors) as fileHandle:
        return fileHandle.read()


class JsonLdExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.blocks: list[str] = []
        self._isInJsonLd = False
        self._blockBuffer: list[str] = []

    def handle_starttag(self, tag: str, attributes: list) -> None:
        if tag == "script" and dict(attributes).get("type", "").strip().lower() == "application/ld+json":
            self._isInJsonLd = True
            self._blockBuffer = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._isInJsonLd:
            self._isInJsonLd = False
            self.blocks.append("".join(self._blockBuffer))

    def handle_data(self, textChunk: str) -> None:
        if self._isInJsonLd:
            self._blockBuffer.append(textChunk)


def types_of(node: dict) -> list[str]:
    typeValue = node.get("@type")
    if isinstance(typeValue, str):
        typeValue = [typeValue]
    if not isinstance(typeValue, list):
        return []
    return [
        str(typeItem).replace("https://schema.org/", "").replace("http://schema.org/", "") for typeItem in typeValue
    ]


def has_value(node: dict, propertyName: str) -> bool:
    propertyValue = node.get(propertyName)
    if propertyValue is None:
        return False
    if isinstance(propertyValue, str):
        return bool(propertyValue.strip())
    if isinstance(propertyValue, (list, dict)):
        return bool(propertyValue)
    return True


class Validator:
    def __init__(self) -> None:
        self.issues: list[dict] = []
        self.entities: list[dict] = []
        self._notedTypes: set[str] = set()

    def add(self, severity: str, path: str, message: str) -> None:
        self.issues.append({"severity": severity, "path": path, "message": message})

    def check_root(self, rootData, path: str) -> None:
        items = rootData if isinstance(rootData, list) else [rootData]
        for itemIndex, item in enumerate(items):
            itemPath = f"{path}[{itemIndex}]" if isinstance(rootData, list) else path
            if not isinstance(item, dict):
                self.add("error", itemPath, "Top-level JSON-LD value must be an object or an array of objects.")
                continue
            contextValue = item.get("@context")
            contextJson = json.dumps(contextValue) if contextValue is not None else ""
            if "schema.org" not in contextJson:
                self.add("error", itemPath, 'Missing or non-schema.org @context (use "https://schema.org").')
            if "@graph" in item:
                graph = item["@graph"]
                if not isinstance(graph, list):
                    self.add("error", itemPath, "@graph must be an array.")
                    continue
                for graphIndex, graphNode in enumerate(graph):
                    self.check_node(graphNode, f"{itemPath}.@graph[{graphIndex}]", isTopLevel=True)
            else:
                self.check_node(item, itemPath, isTopLevel=True)

    def check_node(self, node, path: str, isTopLevel: bool = False, parentProp: str = "") -> None:
        if not isinstance(node, dict):
            return
        typeList = types_of(node)
        if not typeList:
            if isTopLevel and "@id" not in node:
                self.add("error", path, "Node has no @type.")
        label = "/".join(typeList) or "(untyped)"
        pathLabel = f"{path} {label}" if typeList else path
        if typeList:
            self.entities.append({"path": path, "types": typeList})
        isReferenceOnly = set(node) <= {"@id", "@type"} and "@id" in node
        for schemaType in typeList:
            rule = RULES.get(schemaType)
            if not rule or isReferenceOnly:
                continue
            for alternative in rule["required"]:
                if not any(has_value(node, candidateProperty) for candidateProperty in alternative.split("|")):
                    self.add("error", pathLabel, f"Missing required property: {alternative.replace('|', ' or ')}.")
            if isTopLevel or schemaType in NESTED_RECOMMENDED:
                for alternative in rule["recommended"]:
                    if not any(has_value(node, candidateProperty) for candidateProperty in alternative.split("|")):
                        self.add("warning", pathLabel, f"Missing recommended property: {alternative.replace('|', ' or ')}.")
            if rule.get("note") and schemaType not in self._notedTypes:
                self._notedTypes.add(schemaType)
                self.add("notice", pathLabel, rule["note"])
            self.type_specific(schemaType, node, pathLabel, isTopLevel, parentProp)
        self.check_formats(node, pathLabel)
        for propertyName, rawPropertyValue in node.items():
            if propertyName.startswith("@"):
                continue
            propertyValues = rawPropertyValue if isinstance(rawPropertyValue, list) else [rawPropertyValue]
            for valueIndex, propertyValue in enumerate(propertyValues):
                if isinstance(propertyValue, dict):
                    subPath = f"{path}.{propertyName}" + (f"[{valueIndex}]" if isinstance(rawPropertyValue, list) else "")
                    self.check_node(propertyValue, subPath, parentProp=propertyName)

    def type_specific(self, schemaType: str, node: dict, pathLabel: str, isTopLevel: bool, parentProp: str) -> None:
        if schemaType in ("Review", "AggregateRating") and isTopLevel and not has_value(node, "itemReviewed"):
            self.add("error", pathLabel, f"Standalone {schemaType} needs itemReviewed (or nest it inside the item it rates).")
        if schemaType == "FAQPage":
            for mainEntityItem in (
                node.get("mainEntity") if isinstance(node.get("mainEntity"), list) else [node.get("mainEntity")]
            ):
                if isinstance(mainEntityItem, dict) and "Question" not in types_of(mainEntityItem):
                    self.add("error", pathLabel, "Every FAQPage mainEntity item must be a Question.")
        if schemaType == "BreadcrumbList":
            items = node.get("itemListElement")
            items = items if isinstance(items, list) else [items]
            positions = []
            for itemIndex, listItem in enumerate(items):
                if not isinstance(listItem, dict):
                    continue
                positions.append(listItem.get("position"))
                isLastItem = itemIndex == len(items) - 1
                if not isLastItem and not has_value(listItem, "item"):
                    self.add(
                        "error",
                        f"{pathLabel}.itemListElement[{itemIndex}]",
                        "ListItem needs item (URL) unless it is the last crumb.",
                    )
                if not has_value(listItem, "name") and not (
                    isinstance(listItem.get("item"), dict) and has_value(listItem["item"], "name")
                ):
                    self.add("error", f"{pathLabel}.itemListElement[{itemIndex}]", "ListItem needs a name.")
            try:
                if [int(positionValue) for positionValue in positions] != list(range(1, len(positions) + 1)):
                    self.add("warning", pathLabel, f"Breadcrumb positions should be 1..n in order, got {positions}.")
            except (TypeError, ValueError):
                self.add("error", pathLabel, f"Breadcrumb positions must be integers, got {positions}.")
        if schemaType in ("Offer", "AggregateOffer"):
            currencyCode = node.get("priceCurrency")
            if isinstance(currencyCode, str) and not re.fullmatch(r"[A-Z]{3}", currencyCode):
                self.add(
                    "error", pathLabel, f"priceCurrency '{currencyCode}' must be a 3-letter ISO 4217 code such as USD."
                )
            availabilityValue = node.get("availability")
            if isinstance(availabilityValue, str):
                availabilityName = availabilityValue.rsplit("/", 1)[-1]
                if availabilityName not in AVAILABILITY:
                    self.add(
                        "error", pathLabel, f"availability '{availabilityValue}' is not a schema.org ItemAvailability value."
                    )
                elif not availabilityValue.startswith(("https://schema.org/", "http://schema.org/")):
                    self.add("warning", pathLabel, f"Write availability as a full URL: https://schema.org/{availabilityName}.")
        if schemaType in ("Article", "NewsArticle", "BlogPosting", "TechArticle"):
            author = node.get("author")
            for authorValue in author if isinstance(author, list) else [author]:
                if isinstance(authorValue, str):
                    self.add(
                        "warning",
                        pathLabel,
                        "author is a plain string; use a Person or Organization object with name and url.",
                    )
        if schemaType == "AggregateRating":
            try:
                ratingValueNumber = float(node.get("ratingValue"))
                bestRatingValue = float(node.get("bestRating", 5))
                worstRatingValue = float(node.get("worstRating", 1))
                if not worstRatingValue <= ratingValueNumber <= bestRatingValue:
                    self.add(
                        "error",
                        pathLabel,
                        f"ratingValue {ratingValueNumber} is outside {worstRatingValue}-{bestRatingValue} (set bestRating/worstRating if your scale differs).",
                    )
            except (TypeError, ValueError):
                pass
            for countProperty in ("ratingCount", "reviewCount"):
                countValue = node.get(countProperty)
                if countValue is not None:
                    try:
                        if int(float(countValue)) <= 0:
                            self.add("error", pathLabel, f"{countProperty} must be a positive number.")
                    except (TypeError, ValueError):
                        pass
        if schemaType == "Event":
            attendanceMode = node.get("eventAttendanceMode", "")
            locationValue = node.get("location")
            locationList = locationValue if isinstance(locationValue, list) else [locationValue]
            if isinstance(attendanceMode, str) and attendanceMode.endswith("OnlineEventAttendanceMode"):
                if not any(
                    isinstance(locationItem, dict) and "VirtualLocation" in types_of(locationItem)
                    for locationItem in locationList
                ):
                    self.add("error", pathLabel, "Online events need a VirtualLocation with a url.")
            for locationItem in locationList:
                if (
                    isinstance(locationItem, dict)
                    and "Place" in types_of(locationItem)
                    and not has_value(locationItem, "address")
                ):
                    self.add("error", pathLabel, "Event Place needs an address.")
        if schemaType == "VideoObject" and isinstance(node.get("duration"), str) and not ISO_DURATION.match(node["duration"]):
            self.add("error", pathLabel, f"duration '{node['duration']}' is not ISO 8601 (e.g. PT1M33S).")

    def check_formats(self, node: dict, pathLabel: str) -> None:
        for propertyName, rawPropertyValue in node.items():
            propertyValues = rawPropertyValue if isinstance(rawPropertyValue, list) else [rawPropertyValue]
            for propertyValue in propertyValues:
                if (
                    propertyName in DATE_PROPS
                    and isinstance(propertyValue, str)
                    and not ISO_DATE.match(propertyValue.strip())
                ):
                    self.add(
                        "error",
                        pathLabel,
                        f"{propertyName} '{propertyValue}' is not ISO 8601 (YYYY-MM-DD or YYYY-MM-DDThh:mm:ss+hh:mm).",
                    )
                if (
                    propertyName in URL_PROPS
                    and isinstance(propertyValue, str)
                    and propertyValue
                    and not re.match(r"^https?://", propertyValue)
                ):
                    self.add("warning", pathLabel, f"{propertyName} '{propertyValue}' should be an absolute http(s) URL.")
                if propertyName in NUMERIC_PROPS and isinstance(propertyValue, str):
                    try:
                        float(propertyValue)
                    except ValueError:
                        self.add(
                            "error",
                            pathLabel,
                            f"{propertyName} '{propertyValue}' must be a number without currency symbols or thousands separators.",
                        )
                if propertyName == "price" and isinstance(propertyValue, (int, float)) and propertyValue < 0:
                    self.add("error", pathLabel, "price is negative.")


def load_blocks(source: str, text: str) -> list[tuple[str, str]]:
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return [(source, text)]
    extractor = JsonLdExtractor()
    extractor.feed(text)
    return [(f"{source}#jsonld{blockIndex + 1}", blockText) for blockIndex, blockText in enumerate(extractor.blocks)]


def validate_text(source: str, text: str) -> dict:
    validator = Validator()
    blocks = load_blocks(source, text)
    if not blocks:
        validator.add("warning", source, "No JSON-LD blocks found.")
    for blockName, blockText in blocks:
        try:
            blockData = json.loads(blockText)
        except json.JSONDecodeError as exc:
            validator.add("error", blockName, f"Invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}.")
            continue
        validator.check_root(blockData, blockName)
    return {"source": source, "blocks": len(blocks), "entities": validator.entities, "issues": validator.issues}


def render_text(results: list[dict]) -> str:
    outputLines = []
    for fileReport in results:
        types = sorted({typeName for entity in fileReport["entities"] for typeName in entity["types"]})
        outputLines.append(f"{fileReport['source']}: {fileReport['blocks']} block(s); types: {', '.join(types) or '-'}")
        if not fileReport["issues"]:
            outputLines.append("  OK - no issues")
        for severityLevel in ("error", "warning", "notice"):
            for issueDict in fileReport["issues"]:
                if issueDict["severity"] == severityLevel:
                    outputLines.append(f"  {severityLevel.upper():<8} {issueDict['path']}: {issueDict['message']}")
        outputLines.append("")
    return "\n".join(outputLines).rstrip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline JSON-LD validator for Google rich-result property rules.",
        epilog="Exit codes: 0 ok, 1 errors (or warnings with --strict), 2 input error.",
    )
    parser.add_argument("files", nargs="*", help="HTML, .json or .jsonld files; '-' for stdin")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--strict", action="store_true", help="treat warnings as failures")
    parser.add_argument("--list-types", action="store_true", help="print the supported types and their rules")
    parsedArgs = parser.parse_args(argv)
    if parsedArgs.list_types:
        baseRules = {
            typeName: ruleDict
            for typeName, ruleDict in RULES.items()
            if typeName not in LOCAL_SUBTYPES and typeName not in ORG_SUBTYPES
        }
        if parsedArgs.json:
            print(json.dumps(baseRules, indent=2))
        else:
            for typeName, ruleDict in baseRules.items():
                print(
                    f"{typeName}\n  required:    {', '.join(ruleDict['required']) or '-'}\n  recommended: {', '.join(ruleDict['recommended']) or '-'}"
                )
            print(f"\nLocalBusiness subtypes: {', '.join(LOCAL_SUBTYPES)}")
        return 0
    if not parsedArgs.files:
        parser.error("give at least one file (or --list-types)")
    results = []
    for filePath in parsedArgs.files:
        try:
            fileText = sys.stdin.read() if filePath == "-" else read_text(filePath, encoding="utf-8-sig")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        results.append(validate_text("stdin" if filePath == "-" else filePath, fileText))
    print(json.dumps(results, indent=2) if parsedArgs.json else render_text(results))
    failSeverities = {"error", "warning"} if parsedArgs.strict else {"error"}
    return 1 if any(
        issueDict["severity"] in failSeverities for resultDict in results for issueDict in resultDict["issues"]
    ) else 0


if __name__ == "__main__":
    sys.exit(main())