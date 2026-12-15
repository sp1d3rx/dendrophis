#!/usr/bin/env python3
"""Turn Lighthouse / PageSpeed Insights / CrUX JSON into a prioritised Core Web Vitals fix list.

  cwv_triage.py lighthouse-report.json            # `lighthouse URL --output=json`
  cwv_triage.py psi.json                          # PageSpeed Insights API v5 response
  cwv_triage.py crux.json                         # CrUX API queryRecord response
  cwv_triage.py lh.json --crux crux.json --top 8 --json

Rates each metric with the official thresholds (LCP, INP, CLS from field data;
LCP, CLS, TBT, FCP, Speed Index from lab data), then ranks Lighthouse audits and
insights by estimated metric savings, weighting metrics that fail in the field.

Exit status: 0 = nothing at or above --fail-on, 1 = a metric is rated at or
above --fail-on, 2 = input error. Python 3.9+ standard library only. No network.
"""

from __future__ import annotations

import argparse
import json
import sys

# metric -> (good upper bound, poor lower bound, unit)
THRESHOLDS = {
    "LCP": (2500, 4000, "ms"),
    "INP": (200, 500, "ms"),
    "CLS": (0.1, 0.25, ""),
    "FCP": (1800, 3000, "ms"),
    "TTFB": (800, 1800, "ms"),
    "TBT": (200, 600, "ms"),
    "SI": (3400, 5800, "ms"),
}
CORE = ("LCP", "INP", "CLS")
LAB_AUDITS = {
    "largest-contentful-paint": "LCP",
    "cumulative-layout-shift": "CLS",
    "total-blocking-time": "TBT",
    "first-contentful-paint": "FCP",
    "speed-index": "SI",
    "interaction-to-next-paint": "INP",
}
CRUX_KEYS = {
    "largest_contentful_paint": "LCP",
    "interaction_to_next_paint": "INP",
    "cumulative_layout_shift": "CLS",
    "first_contentful_paint": "FCP",
    "experimental_time_to_first_byte": "TTFB",
    "time_to_first_byte": "TTFB",
}
PSI_KEYS = {
    "LARGEST_CONTENTFUL_PAINT_MS": "LCP",
    "INTERACTION_TO_NEXT_PAINT": "INP",
    "CUMULATIVE_LAYOUT_SHIFT_SCORE": "CLS",
    "FIRST_CONTENTFUL_PAINT_MS": "FCP",
    "EXPERIMENTAL_TIME_TO_FIRST_BYTE": "TTFB",
}
# Which metric an audit mostly moves when Lighthouse gives no metricSavings.
AUDIT_METRIC = {
    "render-blocking-resources": "LCP",
    "render-blocking-insight": "LCP",
    "server-response-time": "LCP",
    "document-latency-insight": "LCP",
    "redirects": "LCP",
    "uses-rel-preconnect": "LCP",
    "prioritize-lcp-image": "LCP",
    "lcp-lazy-loaded": "LCP",
    "lcp-discovery-insight": "LCP",
    "lcp-phases-insight": "LCP",
    "lcp-breakdown-insight": "LCP",
    "uses-responsive-images": "LCP",
    "offscreen-images": "LCP",
    "modern-image-formats": "LCP",
    "uses-optimized-images": "LCP",
    "image-delivery-insight": "LCP",
    "efficient-animated-content": "LCP",
    "uses-text-compression": "LCP",
    "unused-css-rules": "LCP",
    "unminified-css": "LCP",
    "font-display": "FCP",
    "font-display-insight": "FCP",
    "network-dependency-tree-insight": "LCP",
    "unused-javascript": "TBT",
    "unminified-javascript": "TBT",
    "legacy-javascript": "TBT",
    "legacy-javascript-insight": "TBT",
    "duplicated-javascript": "TBT",
    "duplicated-javascript-insight": "TBT",
    "bootup-time": "TBT",
    "mainthread-work-breakdown": "TBT",
    "third-party-summary": "TBT",
    "third-parties-insight": "TBT",
    "long-tasks": "TBT",
    "dom-size": "TBT",
    "dom-size-insight": "TBT",
    "forced-reflow-insight": "INP",
    "inp-breakdown-insight": "INP",
    "interaction-to-next-paint-insight": "INP",
    "layout-shifts": "CLS",
    "layout-shift-elements": "CLS",
    "cls-culprits-insight": "CLS",
    "unsized-images": "CLS",
    "non-composited-animations": "CLS",
    "uses-long-cache-ttl": "LCP",
    "cache-insight": "LCP",
    "total-byte-weight": "LCP",
}
FIX_HINTS = {
    "LCP": "Make the LCP resource discoverable in the HTML, preload/fetchpriority=high it, never lazy-load it, cut TTFB and render-blocking CSS/JS.",
    "INP": "Break up long tasks, defer non-critical JS, yield to the main thread in event handlers, avoid layout thrashing.",
    "CLS": "Reserve space: width/height on images and embeds, min-height for ads and late content, font-display with matched fallbacks.",
    "TBT": "Ship less JavaScript: remove unused code, split bundles, delay third parties, move work off the main thread.",
    "FCP": "Inline critical CSS, remove render-blocking resources, speed up the server response.",
    "TTFB": "Cache HTML at the edge/CDN, reduce redirects, optimise backend queries.",
    "SI": "Improve FCP and LCP; paint meaningful content early.",
}
DIAGNOSTIC_DETAILS = (
    "largest-contentful-paint-element",
    "layout-shift-elements",
    "layout-shifts",
    "lcp-lazy-loaded",
    "lcp-phases-insight",
    "lcp-breakdown-insight",
    "cls-culprits-insight",
)


def rate(metric: str, metricValue: float) -> str:
    goodLimit, poorLimit, _ = THRESHOLDS[metric]
    if metricValue <= goodLimit:
        return "good"
    if metricValue > poorLimit:
        return "poor"
    return "needs-improvement"


def fmt(metric: str, metricValue: float | None) -> str:
    if metricValue is None:
        return "-"
    if metric == "CLS":
        return f"{metricValue:.3f}"
    return f"{metricValue / 1000:.2f} s" if metricValue >= 1000 else f"{round(metricValue)} ms"


def parse_crux(record: dict) -> dict:
    fieldMetrics = {}
    for key, metric in CRUX_KEYS.items():
        metricData = record.get("metrics", {}).get(key)
        if not metricData:
            continue
        p75Value = metricData.get("percentiles", {}).get("p75")
        if p75Value is None:
            continue
        fieldMetrics[metric] = float(p75Value)
    return fieldMetrics


def parse_psi_field(loadingExperience: dict) -> dict:
    fieldMetrics = {}
    for key, metric in PSI_KEYS.items():
        metricData = loadingExperience.get("metrics", {}).get(key)
        if metricData and metricData.get("percentile") is not None:
            percentileValue = float(metricData["percentile"])
            fieldMetrics[metric] = percentileValue / 100 if metric == "CLS" else percentileValue
    return fieldMetrics


def parse_lighthouse(lighthouseReport: dict, top: int, field: dict) -> dict:
    audits = lighthouseReport.get("audits", {})
    labMetrics = {}
    for auditId, metric in LAB_AUDITS.items():
        auditDict = audits.get(auditId)
        if auditDict and auditDict.get("numericValue") is not None:
            labMetrics[metric] = float(auditDict["numericValue"])

    failingFieldMetrics = {metric for metric, metricValue in field.items() if metric in THRESHOLDS and rate(metric, metricValue) != "good"}
    failingLabMetrics = {metric for metric, metricValue in labMetrics.items() if rate(metric, metricValue) != "good"}
    opportunities = []
    for auditId, auditDict in audits.items():
        if auditId in LAB_AUDITS or not isinstance(auditDict, dict):
            continue
        score = auditDict.get("score")
        displayMode = auditDict.get("scoreDisplayMode", "")
        if displayMode in ("notApplicable", "manual", "informative") and not auditDict.get("metricSavings"):
            continue
        if score is not None and score >= 0.9:
            continue
        details = auditDict.get("details") or {}
        savings = dict(auditDict.get("metricSavings") or {})
        savingsMs = details.get("overallSavingsMs")
        if not savings and savingsMs:
            savings = {AUDIT_METRIC.get(auditId, "LCP"): savingsMs}
        savings = {metric: metricValue for metric, metricValue in savings.items() if metric in THRESHOLDS and metricValue}
        if not savings and auditId not in AUDIT_METRIC:
            continue
        impact = 0.0
        for metric, metricValue in savings.items():
            # Normalise by the "poor" boundary so ms and unitless CLS are comparable,
            # then weight metrics that already fail (field data counts most).
            poorLimit = THRESHOLDS[metric][1]
            weight = 3.0 if metric in failingFieldMetrics else 2.0 if metric in failingLabMetrics else 1.0
            if metric in CORE:
                weight *= 1.5
            impact += weight * float(metricValue) / poorLimit
        if not savings:
            impact = 0.05 * (1 - (score or 0))
        metrics = sorted(savings) or [AUDIT_METRIC[auditId]]
        opportunities.append(
            {
                "id": auditId,
                "title": auditDict.get("title", auditId),
                "display": auditDict.get("displayValue", ""),
                "score": score,
                "metrics": metrics,
                "savings": {metric: round(metricValue, 3) if metric == "CLS" else round(metricValue) for metric, metricValue in savings.items()},
                "bytes": details.get("overallSavingsBytes"),
                "impact": round(impact, 3),
                "items": [summarise_item(detailItem) for detailItem in (details.get("items") or [])[:3]],
            }
        )
    opportunities.sort(key=lambda opportunityDict: opportunityDict["impact"], reverse=True)

    diagnostics = {}
    for auditId in DIAGNOSTIC_DETAILS:
        auditDict = audits.get(auditId)
        if auditDict and (auditDict.get("details") or {}).get("items"):
            diagnostics[auditId] = [summarise_item(detailItem) for detailItem in auditDict["details"]["items"][:3]]

    performanceScore = (lighthouseReport.get("categories", {}).get("performance") or {}).get("score")
    return {
        "url": lighthouseReport.get("finalDisplayedUrl") or lighthouseReport.get("finalUrl") or lighthouseReport.get("requestedUrl"),
        "lighthouse_version": lighthouseReport.get("lighthouseVersion"),
        "form_factor": (lighthouseReport.get("configSettings") or {}).get("formFactor"),
        "performance_score": None if performanceScore is None else round(performanceScore * 100),
        "lab": labMetrics,
        "opportunities": opportunities[:top],
        "diagnostics": diagnostics,
    }


def summarise_item(item) -> str:
    if not isinstance(item, dict):
        return str(item)[:160]
    node = item.get("node") if isinstance(item.get("node"), dict) else None
    if node:
        return (node.get("snippet") or node.get("selector") or node.get("nodeLabel") or "")[:160]
    if "items" in item and isinstance(item["items"], list) and item["items"]:
        return summarise_item(item["items"][0])
    for key in ("url", "source", "label", "phase", "groupLabel", "entity"):
        fieldValue = item.get(key)
        if isinstance(fieldValue, str) and fieldValue:
            extra = item.get("wastedMs") or item.get("timing") or item.get("duration")
            return f"{fieldValue[:140]}" + (f" ({round(extra)} ms)" if isinstance(extra, (int, float)) else "")
        if isinstance(fieldValue, dict) and (fieldValue.get("text") or fieldValue.get("url")):
            return str(fieldValue.get("text") or fieldValue.get("url"))[:160]
    return json.dumps(item)[:160]


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fileHandle:
        return json.load(fileHandle)


def analyse(reportDoc: dict, cruxDoc: dict | None, top: int) -> dict:
    field: dict = {}
    fieldSource = None
    lighthouseReport = None
    if "record" in reportDoc:
        field, fieldSource = parse_crux(reportDoc["record"]), "crux"
    elif "lighthouseResult" in reportDoc:
        lighthouseReport = reportDoc["lighthouseResult"]
        loadingExperience = reportDoc.get("loadingExperience") or {}
        if loadingExperience.get("metrics") and loadingExperience.get("origin_fallback") is not True:
            field, fieldSource = parse_psi_field(loadingExperience), "psi-url"
        elif (reportDoc.get("originLoadingExperience") or {}).get("metrics"):
            field, fieldSource = parse_psi_field(reportDoc["originLoadingExperience"]), "psi-origin"
    elif "audits" in reportDoc:
        lighthouseReport = reportDoc
    else:
        raise ValueError("unrecognised JSON: expected a Lighthouse report, a PSI v5 response or a CrUX record")
    if cruxDoc is not None:
        if "record" not in cruxDoc:
            raise ValueError("--crux file is not a CrUX API response (no 'record')")
        field, fieldSource = parse_crux(cruxDoc["record"]), "crux"

    triageReport = {"field_source": fieldSource, "field": {}, "lab": {}, "opportunities": [], "diagnostics": {}}
    for metric, metricValue in field.items():
        triageReport["field"][metric] = {"value": metricValue, "rating": rate(metric, metricValue), "display": fmt(metric, metricValue)}
    if lighthouseReport is not None:
        lighthouseAnalysis = parse_lighthouse(lighthouseReport, top, field)
        triageReport.update(
            {
                fieldName: lighthouseAnalysis[fieldName]
                for fieldName in (
                    "url",
                    "lighthouse_version",
                    "form_factor",
                    "performance_score",
                    "opportunities",
                    "diagnostics",
                )
            }
        )
        triageReport["lab"] = {
            metric: {"value": metricValue, "rating": rate(metric, metricValue), "display": fmt(metric, metricValue)}
            for metric, metricValue in lighthouseAnalysis["lab"].items()
        }
    elif "record" in reportDoc:
        recordKey = reportDoc["record"].get("key", {})
        triageReport["url"] = recordKey.get("url") or recordKey.get("origin")
        triageReport["form_factor"] = recordKey.get("formFactor")

    cwvSource = triageReport["field"] if triageReport["field"] else triageReport["lab"]
    core = {metric: cwvSource[metric]["rating"] for metric in CORE if metric in cwvSource}
    if not triageReport["field"] and "TBT" in triageReport["lab"] and "INP" not in core:
        core["INP (TBT proxy)"] = triageReport["lab"]["TBT"]["rating"]
    triageReport["core_web_vitals"] = core
    triageReport["assessment"] = (
        "pass"
        if core and all(ratingValue == "good" for ratingValue in core.values()) and triageReport["field"]
        else ("fail" if any(ratingValue != "good" for ratingValue in core.values()) else "unknown")
    )
    triageReport["next_steps"] = [
        FIX_HINTS[metric.split()[0]] for metric, ratingValue in core.items() if ratingValue != "good"
    ]
    return triageReport


def render_text(triageReport: dict) -> str:
    outputLines = [f"Core Web Vitals triage: {triageReport.get('url') or '(unknown URL)'}"]
    meta = []
    if triageReport.get("form_factor"):
        meta.append(triageReport["form_factor"])
    if triageReport.get("lighthouse_version"):
        meta.append(f"Lighthouse {triageReport['lighthouse_version']}")
    if triageReport.get("performance_score") is not None:
        meta.append(f"performance score {triageReport['performance_score']}")
    if meta:
        outputLines.append("  " + ", ".join(meta))
    outputLines.append("")
    if triageReport["field"]:
        outputLines.append(f"Field data (p75, {triageReport['field_source']}) - this is what Google uses:")
        for metric, metricData in triageReport["field"].items():
            outputLines.append(f"  {metric:<5} {metricData['display']:>9}  {metricData['rating']}")
    else:
        outputLines.append("Field data: none. Lab data cannot confirm a pass; check CrUX/Search Console when traffic allows.")
    if triageReport["lab"]:
        outputLines.append("Lab data (Lighthouse, one run):")
        for metric, metricData in triageReport["lab"].items():
            outputLines.append(f"  {metric:<5} {metricData['display']:>9}  {metricData['rating']}")
    outputLines.append("")
    outputLines.append(
        f"Assessment: {triageReport['assessment'].upper()}  "
        + ", ".join(f"{metric}={rating}" for metric, rating in triageReport["core_web_vitals"].items())
    )
    if triageReport["opportunities"]:
        outputLines.append("")
        outputLines.append("Prioritised fixes (highest estimated impact first):")
        for opportunityNumber, opportunity in enumerate(triageReport["opportunities"], 1):
            savingsText = (
                ", ".join(f"{metric} -{fmt(metric, metricValue)}" for metric, metricValue in opportunity["savings"].items())
                or "no estimate"
            )
            outputLines.append(
                f"  {opportunityNumber:>2}. [{'/'.join(opportunity['metrics'])}] {opportunity['title']} ({opportunity['id']}) - {savingsText}"
                + (f"; {opportunity['display']}" if opportunity["display"] else "")
            )
            for item in opportunity["items"]:
                outputLines.append(f"        - {item}")
    if triageReport["diagnostics"]:
        outputLines.append("")
        outputLines.append("Diagnostics:")
        for auditId, diagnosticItems in triageReport["diagnostics"].items():
            outputLines.append(f"  {auditId}:")
            outputLines.extend(f"    - {diagnosticLine}" for diagnosticLine in diagnosticItems)
    if triageReport["next_steps"]:
        outputLines.append("")
        outputLines.append("Where to start:")
        outputLines.extend(f"  - {nextStep}" for nextStep in triageReport["next_steps"])
    return "\n".join(outputLines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prioritise Core Web Vitals fixes from Lighthouse, PSI or CrUX JSON.",
        epilog="Exit codes: 0 ok, 1 a core metric rated at/above --fail-on, 2 input error.",
    )
    parser.add_argument("report", help="Lighthouse JSON, PSI v5 JSON or CrUX API JSON")
    parser.add_argument("--crux", help="optional CrUX API JSON to use as field data")
    parser.add_argument("--top", type=int, default=10, help="number of fixes to list (default 10)")
    parser.add_argument("--fail-on", choices=("poor", "needs-improvement", "never"), default="poor")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)
    try:
        reportDoc = load(parsedArgs.report)
        cruxDoc = load(parsedArgs.crux) if parsedArgs.crux else None
        triageReport = analyse(reportDoc, cruxDoc, parsedArgs.top)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(triageReport, indent=2) if parsedArgs.json else render_text(triageReport))
    if parsedArgs.fail_on == "never":
        return 0
    failingRatings = {"poor"} if parsedArgs.fail_on == "poor" else {"poor", "needs-improvement"}
    return 1 if any(ratingValue in failingRatings for ratingValue in triageReport["core_web_vitals"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())