---
name: seo-audit
aliases: [seo, meta-tags, open-graph, jsonld]
description: >
  SEO page and site audits: title/meta description lengths, Open Graph and Twitter cards,
  canonicals, robots.txt, sitemaps, JSON-LD structured data, Core Web Vitals triage,
  hreflang, migration redirect maps, and llms.txt. Backed by eleven offline stdlib-only
  CLIs in dendrophis/scripts/seo/ that produce the reproducible numbers.
---

# SEO Page & Site Audit

Audit pages and static sites for search visibility. The scripts produce reproducible
numbers; the prioritized judgement and the report stay with you.

## When to Use

- Page or site SEO audit: title, meta description, OG / Twitter cards, canonical, robots.txt, sitemap, structured data
- Writing or improving meta / OG tags for SERPs and social previews
- "Why isn't this page indexing / ranking / previewing?"
- On-page scoring, JSON-LD validation, migration redirects, Core Web Vitals, hreflang, llms.txt

## Workflow

1. **Fetch raw HTML, record status + size.** Default curl user agents get 403 from WAFs — retry with a browser UA before concluding anything.
2. **Extract head signals**: title, description, robots, canonical, hreflang, OG set, twitter:card, JSON-LD, generator.
3. **JS-rendered site?** curl sees the pre-JS shell — audit the rendered DOM; search engines render JS.
4. **Site down (5xx) or blocked?** Wayback with the `id_` timestamp suffix returns original bytes. Audit from real bytes, never from snippets alone.
5. **Count characters with a tool, never mentally.** Rules in the table below.
6. **Verify after editing**: reload and confirm the tags parse in the DOM. Meta-only edits need a parse check, not screenshots.

## Head Tag Rules

| Tag | Rule |
| --- | --- |
| title | ≤60 chars |
| meta description | 120–160 chars |
| og:title | matches `<title>` |
| og:description | ≤160 chars and a *distinct* social hook (templated CMSs duplicate the SERP description) |
| og:image | 1200×630 (or @2x 2400×1260), absolute URL, ≤1MB |
| twitter:card | summary_large_image |
| canonical | absolute URL, self-referencing on the preferred URL |
| robots meta | noindex only when intentional |

## Structured Data Quick Rules

`validate_jsonld.py` enforces these. "Required" items are errors when missing;
"recommended" are warnings. `a | b` means either property satisfies the rule.

| Type | Required | Recommended |
| --- | --- | --- |
| Article, NewsArticle, BlogPosting, TechArticle | - | headline, image, datePublished, dateModified, author |
| Product | name; offers \| review \| aggregateRating | image, description, sku \| gtin* \| mpn, brand |
| Offer | price \| priceSpecification; priceCurrency \| priceSpecification | availability, url, priceValidUntil, itemCondition |
| AggregateOffer | lowPrice, priceCurrency | highPrice, offerCount |
| AggregateRating | ratingValue; ratingCount \| reviewCount | - |
| Review | author, reviewRating | datePublished; no self-serving reviews on your own business pages |
| FAQPage | mainEntity (Question items) | - |
| LocalBusiness (+ subtypes) | name, address | telephone, url, openingHours, geo, image, priceRange |
| Organization | name | url, logo (≥112×112, crawlable), sameAs |
| Person | name | url \| sameAs |
| WebSite | name, url | alternateName; homepage only |
| BreadcrumbList | itemListElement | positions 1..n; each ListItem needs name + item (except last) |
| Event | name, startDate, location | endDate, eventStatus, image, description, offers, organizer; online events need VirtualLocation |
| VideoObject | name, thumbnailUrl, uploadDate | description, contentUrl \| embedUrl, duration (ISO 8601) |

Format checks (all types): ISO 8601 dates → error; absolute http(s) URLs → warning;
numeric price/rating/lat/long/position → error; ISO 4217 priceCurrency → error;
`@context` contains schema.org → error; valid JSON → error.

Policy: markup describes content visible on the page; structured data never guarantees
a rich result. Rules consolidated from saizul/seo-audit-skills (MIT).

## Scripts — `{{scripts_dir}}/seo/`

Eleven stdlib-only CLIs, offline except `onpage_review.py --fetch`. Run from any
working directory: `python3 {{scripts_dir}}/seo/<name>.py [args]`. `--json` where shown gives
machine-readable output. Source: [saizul/seo-audit-skills](https://github.com/saizul/seo-audit-skills)
(MIT — LICENSE in that directory). `sitemap_check.py` imports `robots_check.py` — keep
both together.

| Script | Invocation | Purpose |
| --- | --- | --- |
| onpage_review.py | `page.html [--url URL] [--keyword KW] [--fetch URL] [--json]` | Score one page 0–100 with per-check fixes |
| validate_jsonld.py | `file.html [more.html …] [--strict] [--json]` | schema.org JSON-LD vs Google rich-result rules |
| robots_check.py | `robots.txt [--user-agent UA] [--test /path …] [--json]` | Lint robots.txt, test URLs the way Google does (RFC 9309) |
| sitemap_check.py | `sitemap.xml [--base-url URL] [--robots robots.txt] [--json]` | Validate XML sitemap or index; cross-check robots |
| site_audit.py | `DIR [--base-url URL] [--json]` or `crawl.csv [--json]` | Canonicals, statuses, redirect chains/loops, broken links, orphans, click depth |
| redirect_map.py | `old.csv new.csv [--format csv] [--json]` | Fuzzy old→new URL mapping with review flags |
| hreflang_check.py | `--html-dir DIR [--sitemap sitemap.xml] [--json]` | Language codes, return links, self-references, canonical consistency |
| cwv_triage.py | `report.json [--crux crux.json] [--json]` | Prioritized Core Web Vitals fixes from Lighthouse/PSI/CrUX |
| llms_txt.py | `[--html-dir DIR] [--base-url URL] [--json]` | Build or validate llms.txt (AI-search readiness) |
| keyword_intent.py | `keywords.csv [--json]` | Rule-based intent classification + topic clustering |
| competitor_outline.py | `pages/ [--ours our.html] [--json]` | Compare saved competitor pages for content briefs |

## Reporting

Prioritized fix list (impact × effort). Every finding carries evidence: actual tag text,
status code, byte size. State what is verified versus inferred.

## Pitfalls

- og:image / og:url / canonical need absolute hosted URLs. Unhosted: ship the rest and comment the URL-dependent tags with TODOs — a fake URL produces a broken preview, which is worse than no tag.
- OG image generated from a page: hide UI chrome (nav, counters, progress) before screenshotting; deviceScaleFactor=2 yields 2400×1260; verify dimensions with `sips -g pixelWidth -g pixelHeight`.
- CMS artifacts worth flagging: stale og:image (years old), og:title ≠ `<title>`, duplicate google-site-verification tags, `X-UA-Compatible` fossils, Yoast robots boilerplate on single pages.
- Vision models report clipped content as MISSING content — measure in the DOM before "fixing" absent elements.
- Third-party SEO packs: read the SKILL.md and any scripts before activating; prefer offline / no-API-key packs over connector-dependent ones.