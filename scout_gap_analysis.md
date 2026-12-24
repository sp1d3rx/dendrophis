# Scout Gap Analysis Report

## Summary
The scout module is robust and well-integrated into the Dendrophis primer system. It handles large projects through chunking and ensures data consistency using content hashing. The primary gap is the lack of structural analysis for non-Python files.

## Detected Gaps
* **Limited language support for structural analysis**
  - Scout only provides structural metadata (classes, methods) for Python files. All other languages fall back to raw text slicing.
  - Source: `dendrophis/subagents/handlers/scout.py` (around line 710)
* **Implicit dependency on JSON extraction logic**
  - The handler depends entirely on `_extract_json` to parse LLM responses. A failure here triggers a hard error without retry or fallback logic for malformed JSON.
  - Source: `dendrophis/subagents/handlers/scout.py` (around line 148)

## Verification List
- [x] **Chunking & Memory Management**: Successfully chunks file updates to stay under token limits and closes LLM clients.
- [x] **Error Handling**: Handles IO errors, empty responses, and malformed JSON.
- [x] **Concurrency Safety**: Supports cancellation of background re-indexing tasks via `cancel_scout_refresh`.
- [x] **Idempotency**: Only re-scouts changed files, using hashing to prevent redundant LLM calls.
