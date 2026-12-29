---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: 0.2.9
kind: added
summary:
  Added discovery and on-demand preparation of catalogued Kokoro voices with
  provider and source metadata
status: accepted
audience: null
scopes: []
source_refs:
  - git:9ac10936de01c59b0fe6b1b1aba7a977d1e167bd
paths:
  - .github/workflows/python-publish.yml
  - .github/workflows/tests.yml
  - README.md
  - pocketsynth/__init__.py
  - pocketsynth/_onnxvoice.py
  - pocketsynth/discovery.py
  - pocketsynth/runtime.py
  - pyproject.toml
  - tests/test_discovery.py
  - tests/test_onnxvoice_boundary.py
  - tests/test_package_boundary.py
  - tests/test_runtime_strict.py
  - tests/test_voice.py
issues: []
prs: []
sources:
  - git:9ac10936de01c59b0fe6b1b1aba7a977d1e167bd
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
