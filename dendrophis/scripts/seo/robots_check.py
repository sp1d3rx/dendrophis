#!/usr/bin/env python3
"""Lint a robots.txt file and test URLs against it the way Google does (RFC 9309).

  robots_check.py robots.txt
  robots_check.py robots.txt --test /checkout/ --test "/search?q=shoes" --user-agent Googlebot
  robots_check.py robots.txt --expect-allowed / --expect-allowed /blog/ --expect-blocked /cart/

Matching follows Google's documented behaviour: the most specific user-agent group
wins (groups with the same agent are merged, '*' is the fallback), the longest
matching rule wins, and allow wins a tie. '*' and '$' wildcards are supported.

Because a named group replaces the '*' group entirely, the linter warns when a
crawler-specific group (e.g. Googlebot) silently drops Disallow rules that the
'*' group has, which is a common reason private paths end up crawled.

Exit status: 0 = no errors and all expectations met, 1 = otherwise, 2 = input error.
Python 3.9+ standard library only. Reads a local file; no network access.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from urllib.parse import quote, unquote, urlsplit

MAX_BYTES = 500 * 1024  # Google ignores content after 500 KiB
KNOWN = {"user-agent", "allow", "disallow", "sitemap"}
IGNORED_BY_GOOGLE = {
    "crawl-delay",
    "host",
    "clean-param",
    "request-rate",
    "visit-time",
    "noindex",
    "nofollow",
    "noarchive",
}


def read_text(path: str, encoding: str = "utf-8", errors: str = "strict") -> str:
    with open(path, encoding=encoding, errors=errors) as fileHandle:
        return fileHandle.read()


class Rule:
    __slots__ = ("isAllow", "pattern", "line", "_re")

    def __init__(self, isAllow: bool, pattern: str, line: int) -> None:
        self.isAllow = isAllow
        self.pattern = pattern
        self.line = line
        self._re = compile_pattern(pattern)

    def matches(self, path: str) -> bool:
        return bool(self._re.match(path))


def normalise_path(path: str) -> str:
    # Percent-encode consistently so /caf%C3%A9 and /café compare equal.
    return quote(unquote(path), safe="/?&=*$:@!,;+%-._~")


def compile_pattern(pattern: str) -> re.Pattern:
    patternText = normalise_path(pattern)
    isAnchored = patternText.endswith("$")
    if isAnchored:
        patternText = patternText[:-1]
    regexSource = "".join(".*" if character == "*" else re.escape(character) for character in patternText)
    return re.compile(regexSource + ("$" if isAnchored else ""))


class Robots:
    def __init__(self, robotsText: str) -> None:
        self.groups: list[tuple[list[str], list[Rule]]] = []
        self.sitemaps: list[tuple[str, int]] = []
        self.agentLines: dict[str, int] = {}
        self.issues: list[dict] = []
        self.size = len(robotsText.encode("utf-8"))
        self._parse(robotsText)

    def _issue(self, severity: str, line: int, message: str) -> None:
        self.issues.append({"severity": severity, "line": line, "message": message})

    def _parse(self, robotsText: str) -> None:
        if self.size > MAX_BYTES:
            self._issue("error", 0, f"File is {self.size} bytes; Google ignores everything after 500 KiB.")
        robotsText = robotsText.lstrip("\ufeff")
        currentAgents: list[str] = []
        currentRules: list[Rule] = []
        isPreviousAgentLine = False
        for lineNumber, rawLine in enumerate(robotsText.splitlines(), start=1):
            lineText = rawLine.split("#", 1)[0].strip()
            if not lineText:
                continue
            if ":" not in lineText:
                self._issue("error", lineNumber, f"Line has no ':' separator: '{rawLine.strip()}'.")
                continue
            directive, directiveValue = lineText.split(":", 1)
            directive = directive.strip().lower()
            directiveValue = directiveValue.strip()
            if directive in ("useragent", "user agent"):
                self._issue("warning", lineNumber, f"Misspelt directive '{directive}'; use 'User-agent'.")
                directive = "user-agent"
            if directive in ("dissallow", "disalow", "dissalow"):
                self._issue("warning", lineNumber, f"Misspelt directive '{directive}'; use 'Disallow'.")
                directive = "disallow"
            if directive == "user-agent":
                if not isPreviousAgentLine:
                    if currentAgents:
                        self.groups.append((currentAgents, currentRules))
                    currentAgents, currentRules = [], []
                currentAgents.append(directiveValue.lower())
                self.agentLines.setdefault(directiveValue.lower(), lineNumber)
                isPreviousAgentLine = True
                continue
            isPreviousAgentLine = False
            if directive in ("allow", "disallow"):
                if not currentAgents:
                    self._issue("error", lineNumber, f"'{directive}' before any User-agent line is ignored.")
                    continue
                if directiveValue == "":
                    continue  # empty disallow/allow = no rule
                if not directiveValue.startswith(("/", "*")):
                    self._issue(
                        "warning",
                        lineNumber,
                        f"Path '{directiveValue}' should start with '/'; Google treats it as '/{directiveValue}'.",
                    )
                    directiveValue = "/" + directiveValue
                currentRules.append(Rule(directive == "allow", directiveValue, lineNumber))
                if directive == "disallow" and re.search(
                    r"\.(css|js)(\$|$)|/(wp-includes|assets|static|_next|js|css)/", directiveValue, re.I
                ):
                    self._issue(
                        "warning",
                        lineNumber,
                        f"'Disallow: {directiveValue}' may block CSS/JS that Google needs to render pages.",
                    )
            elif directive == "sitemap":
                if not re.match(r"^https?://", directiveValue, re.I):
                    self._issue("error", lineNumber, f"Sitemap URL must be absolute: '{directiveValue}'.")
                self.sitemaps.append((directiveValue, lineNumber))
            elif directive in IGNORED_BY_GOOGLE:
                self._issue("notice", lineNumber, f"'{directive}' is not supported by Google and is ignored.")
            else:
                self._issue("warning", lineNumber, f"Unknown directive '{directive}'.")
        if currentAgents:
            self.groups.append((currentAgents, currentRules))

        for agentList, ruleList in self.groups:
            if (
                "*" in agentList
                and any(not rule.isAllow and rule.pattern == "/" for rule in ruleList)
                and not any(rule.isAllow for rule in ruleList)
            ):
                rootRuleLine = next(rule.line for rule in ruleList if rule.pattern == "/")
                self._issue(
                    "error",
                    rootRuleLine,
                    "'User-agent: *' + 'Disallow: /' blocks the whole site for every crawler.",
                )
        self._check_inheritance()
        if not self.groups:
            self._issue("notice", 0, "No user-agent groups: everything is allowed.")
        if not self.sitemaps:
            self._issue("notice", 0, "No Sitemap: line. Add one so crawlers find your XML sitemap.")

    def _check_inheritance(self) -> None:
        """Warn when a named group drops '*' Disallow rules (named groups do not inherit '*')."""
        starRules = [rule for agentList, ruleList in self.groups if "*" in agentList for rule in ruleList]
        if not starRules or any(not rule.isAllow and rule.pattern == "/" for rule in starRules):
            return  # no '*' rules, or '*' blocks everything on purpose (allow-listing bots)
        starDisallowPatterns = [rule.pattern for rule in starRules if not rule.isAllow]
        missingByAgent: dict[tuple[str, ...], list[str]] = {}
        for agent in self.agentLines:
            if agent == "*":
                continue
            ownDisallowPatterns = {
                rule.pattern
                for agentList, ruleList in self.groups
                if agent in agentList
                for rule in ruleList
                if not rule.isAllow
            }
            missingPatterns = tuple(
                pattern for pattern in dict.fromkeys(starDisallowPatterns) if pattern not in ownDisallowPatterns
            )
            if missingPatterns:
                missingByAgent.setdefault(missingPatterns, []).append(agent)
        for missingPatterns, agentList in missingByAgent.items():
            shownPatterns = ", ".join(missingPatterns[:3]) + (
                f" (+{len(missingPatterns) - 3} more)" if len(missingPatterns) > 3 else ""
            )
            agentNames = ", ".join(agentList)
            self._issue(
                "warning",
                min(self.agentLines[agentName] for agentName in agentList),
                f"Group for '{agentNames}' does not inherit 'User-agent: *' rules, so Disallow {shownPatterns} "
                "do not apply to it; repeat them in that group if they should.",
            )

    def rules_for(self, userAgent: str) -> tuple[str, list[Rule]]:
        agentToken = userAgent.lower().split("/")[0].strip()
        candidates = [agentToken]
        while "-" in agentToken:
            agentToken = agentToken.rsplit("-", 1)[0]
            candidates.append(agentToken)
        for candidate in candidates:
            mergedRules = [rule for agentList, ruleList in self.groups if candidate in agentList for rule in ruleList]
            if any(candidate in agentList for agentList, _ in self.groups):
                return candidate, mergedRules
        return "*", [rule for agentList, ruleList in self.groups if "*" in agentList for rule in ruleList]

    def check(self, urlOrPath: str, userAgent: str = "Googlebot") -> dict:
        parts = urlsplit(urlOrPath)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        path = normalise_path(path)
        group, ruleList = self.rules_for(userAgent)
        bestRule: Rule | None = None
        for rule in ruleList:
            if rule.matches(path):
                patternLength = len(normalise_path(rule.pattern))
                if (
                    bestRule is None
                    or patternLength > len(normalise_path(bestRule.pattern))
                    or (
                        patternLength == len(normalise_path(bestRule.pattern))
                        and rule.isAllow
                        and not bestRule.isAllow
                    )
                ):
                    bestRule = rule
        if path == "/robots.txt":
            bestRule = None
        isAllowed = True if bestRule is None else bestRule.isAllow
        return {
            "url": urlOrPath,
            "user_agent": userAgent,
            "group": group,
            "allowed": isAllowed,
            "rule": None if bestRule is None else f"{'Allow' if bestRule.isAllow else 'Disallow'}: {bestRule.pattern}",
            "line": None if bestRule is None else bestRule.line,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lint robots.txt and test URLs with Google's matching rules.",
        epilog="Exit codes: 0 ok, 1 errors or failed expectations, 2 input error.",
    )
    parser.add_argument("robots_file", help="path to robots.txt ('-' for stdin)")
    parser.add_argument(
        "--user-agent", default="Googlebot", help="crawler token for --test and --expect-* (default Googlebot)"
    )
    parser.add_argument(
        "--test", action="append", default=[], metavar="URL", help="report whether URL/path is allowed (repeatable)"
    )
    parser.add_argument("--expect-allowed", action="append", default=[], metavar="URL", help="fail if URL/path is blocked")
    parser.add_argument("--expect-blocked", action="append", default=[], metavar="URL", help="fail if URL/path is allowed")
    parser.add_argument("--strict", action="store_true", help="warnings also fail")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parsedArgs = parser.parse_args(argv)
    try:
        robotsText = sys.stdin.read() if parsedArgs.robots_file == "-" else read_text(parsedArgs.robots_file, errors="replace")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    robots = Robots(robotsText)
    testResults = [robots.check(testUrl, parsedArgs.user_agent) for testUrl in parsedArgs.test]
    expectations = []
    for testUrl in parsedArgs.expect_allowed:
        checkResult = robots.check(testUrl, parsedArgs.user_agent)
        expectations.append({**checkResult, "expected": "allowed", "ok": checkResult["allowed"]})
    for testUrl in parsedArgs.expect_blocked:
        checkResult = robots.check(testUrl, parsedArgs.user_agent)
        expectations.append({**checkResult, "expected": "blocked", "ok": not checkResult["allowed"]})

    if parsedArgs.json:
        print(
            json.dumps(
                {
                    "size_bytes": robots.size,
                    "groups": [
                        {
                            "user_agents": agentList,
                            "rules": [
                                f"{'Allow' if rule.isAllow else 'Disallow'}: {rule.pattern}" for rule in ruleList
                            ],
                        }
                        for agentList, ruleList in robots.groups
                    ],
                    "sitemaps": [sitemapUrl for sitemapUrl, _ in robots.sitemaps],
                    "issues": robots.issues,
                    "tests": testResults,
                    "expectations": expectations,
                },
                indent=2,
            )
        )
    else:
        print(
            f"robots.txt: {robots.size} bytes, {len(robots.groups)} group(s), {len(robots.sitemaps)} sitemap line(s)"
        )
        for sitemapUrl, _ in robots.sitemaps:
            print(f"  Sitemap: {sitemapUrl}")
        for issue in sorted(
            robots.issues, key=lambda issueDict: ("error", "warning", "notice").index(issueDict["severity"])
        ):
            locationLabel = f"line {issue['line']}" if issue["line"] else "file"
            print(f"  {issue['severity'].upper():<8} {locationLabel}: {issue['message']}")
        for testResult in testResults:
            verdictLabel = "ALLOWED" if testResult["allowed"] else "BLOCKED"
            print(
                f"  {verdictLabel:<8} {testResult['url']}  [{testResult['user_agent']} -> group '{testResult['group']}'{', ' + testResult['rule'] + ' (line ' + str(testResult['line']) + ')' if testResult['rule'] else ''}]"
            )
        for expectation in expectations:
            statusMark = "OK  " if expectation["ok"] else "FAIL"
            print(
                f"  {statusMark} expected {expectation['expected']}: {expectation['url']}"
                + (f" (matched {expectation['rule']})" if expectation["rule"] else "")
            )

    failSeverities = {"error", "warning"} if parsedArgs.strict else {"error"}
    hasFailure = any(
        issue["severity"] in failSeverities for issue in robots.issues
    ) or any(not expectation["ok"] for expectation in expectations)
    return 1 if hasFailure else 0


if __name__ == "__main__":
    sys.exit(main())