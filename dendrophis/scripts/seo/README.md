# SEO audit CLIs

Eleven stdlib-only, offline Python CLIs for SEO audits: page head tags, on-page scoring,
JSON-LD validation, robots.txt, sitemaps, site/crawl technical audits, redirect maps,
hreflang, Core Web Vitals triage, llms.txt, keyword intent, competitor outlines.

- Source: [saizul/seo-audit-skills](https://github.com/saizul/seo-audit-skills) (MIT — see `LICENSE`)
- Restyled to house py-style conventions; behaviour verified against the upstream pytest
  suite (189 passed) before import.
- `sitemap_check.py` imports `robots_check.py` — both must stay in this directory together.
- Used by the `seo-audit` skill (`dendrophis/skills/seo-audit.md`). Run from the repo root:
  `python3 dendrophis/scripts/seo/onpage_review.py page.html`