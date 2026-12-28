---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: 0.2.6
kind: changed
summary:
  Aligned Pocket model prompts with explicit bundle metadata and reused accepted
  token IDs for chunk inference
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0017
paths:
  - pocketsynth/bundle.py
  - pocketsynth/frontend.py
  - pocketsynth/runtime.py
  - tests/test_upstream_parity.py
  - tests/test_onnxvoice_boundary.py
  - README.md
  - docs/architecture.md
issues: []
prs: []
sources: []
contributors: []
breaking: false
internal: false
order: 2
---

Optional prompt settings preserve legacy behavior when absent. Explicit chunk rendering passes the validated accepted token sequence directly to inference; strict synthesis remains atomic.
