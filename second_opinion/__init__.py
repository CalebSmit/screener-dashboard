"""The second opinion: a display-only, filings-based second order of the published top 25.

Nothing in this package reaches a score, the published Rank, ``signals.json``, ``config.yaml``
or an engine module (plan/second-opinion/BUILD-SPEC.md, invariant I1). It is a package, not a
root module, so ``scripts/rehearse_publish.engine_modules()`` never counts it.

Milestone 1 holds the offline core only: cleaning and sectioning filing text, assembling the
evidence pack, and the quote, number and word checks. Nothing here calls SEC or a model.
"""
