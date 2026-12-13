# Changelog

## 1.0.0

- Added the DMF evaluator, DyMeG generator, external baseline adapters,
  paper protocols and CPU appendix audits.
- Added strict input validation with an explicit compatibility mode,
  categorical CSV overrides and separate support diagnostics.
- Matched paper controls for the copying audit and the 144 shifted CMS
  cases used in the ablation comparison.
- Added method coverage, agreement and aggregation reports, local plotting
  tools and a small offline checkpoint example.
- Included the [AAAI 2027 paper](paper/DMF-DyMeG.pdf), static figures and
  software citation metadata.

Use a fresh output directory when switching from a development build.
The pipeline checks the software version before resuming a run.
