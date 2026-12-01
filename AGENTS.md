# GARDEN project contracts

- This repository's scope is inference only. The public entry is `python -B -m garden`.
- For the runtime contract, read `.agents/skills/garden-inference/SKILL.md`; it maps the resolver, stage owners, artifacts and validation boundaries. Read `README.md` for current release limitations.
- Original model state-dict names and the +Y-down GV convention are compatibility contracts. Do not modify research defaults while fixing packaging or path resolution.
- `inputs/checkpoints/` is the author-approved exception for local weights inside the checkout; it is excluded from Git. Runtime outputs, caches and native build products remain external.
- Bundled third-party files retain their original namespaces and license notices. Track migration changes in `provenance.json`; licensing status is documented in `THIRD_PARTY.md`.
