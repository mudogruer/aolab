# AOLAB development and research

- Read README.md, docs/ARCHITECTURE.md, docs/ROADMAP.md and docs/product-design/KNOWN_LIMITATIONS.md before architectural changes.
- Preserve public API contracts, immutable evidence and historical report digests. Version new report fields or use digest-bound sidecars.
- Keep provider calls inside the runtime gateway. Honor scoped authorization, transactional reservations and vault custody. Obtain explicit owner approval before paid inference.
- Keep synthetic measurements separate from real-provider evidence. Keep held-out inputs, expected answers and outcomes away from candidate generation and selection.
- Record negative, inconclusive and incomplete outcomes. Preserve original experimental results.
- Prefer small, modular, backward-compatible changes. Report the checks actually run, failures, assumptions and unresolved limitations.
- Use disposable fixture workspaces and stop fixture processes when checks finish.
- Never automatically merge, release or deploy.
