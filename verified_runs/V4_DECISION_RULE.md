# Pre-registered selection rule for the PCA v4 candidates (written 25 Dec 2026, before any v4 result was seen)

Candidates (all inside PCA's scope; same masked evidence, same questions, same generators and decoding):
- pcav4a: developer answers from gpt-4.1 instead of gpt-4.1-mini.
- pcav4r: Stage 5 requirement refinement of the Q&A (ClarifyGPT-style), original answers.
- pcav4ar: both.

Selection, on the DEV split only (data/dev_repositories.txt, eligible tasks, 2 runs per candidate, 3 generators):
1. Highest pooled mean Pass@1 over the two runs.
2. It must beat the submitted design (`pca`, 3 runs) on dev; otherwise the submitted design stays.
3. Its pooled broken count (baseline pass -> PCA fail), averaged per run, must not exceed the submitted design's by more than 3.
4. If two candidates are within 1 pp, take the simpler one (a < r < ar).
The chosen design is then frozen and run 3 times on all tasks; the TEST split (25 repositories) is reported separately.
