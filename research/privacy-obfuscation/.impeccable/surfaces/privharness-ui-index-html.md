---
version: 1
slug: "privharness-ui-index-html"
primary_target: "privharness/ui/index.html"
related_targets: []
---

Scope: the local harness UI (`python -m privharness ui`). Mode: Operate.
Audience: dataset owners with no ML background, and the researcher running searches on SSH VMs.
Job: send in a dataset, watch it process, read the decision. Also demo with no VM (replay a saved run).

## Direction contract

THESIS: One line, three stations: dataset → processing → decision. The run page *is* that line, read left to right. Refuses the wordy proof sheet and the KPI dashboard: words live in tooltips and one step down, never on the surface.
OWN-WORLD: White ground, near-black ink, hairline rules. Two data hues do real jobs: violet = hidden (privacy), teal = kept (utility); green/amber/red only for verdict state; the pick is ringed in ink. System sans, tabular numerals. One authored icon set, 1.6 stroke, 20px grid.
STORY: Tile per dataset → open it → see what went in (keep/hide chips, counts), the stages lighting up and frames developing, then the pick large with hide/keep scores, the trade-off plot and the checks.
FIRST VIEWPORT: Home: grid of dataset tiles (pick frame, two scores, three-dot pipeline), "+" at top right. Run: three columns joined by a rail.
SIGNATURE: Frames develop from dark as their attacks finish; the rail fills toward the decision. The demo replays a real saved run on that same rail.
FORM: User-pinned brief ("clean, minimal, no text") overrode the roll. seed:b898cfe521d5701e. Code-led.
FINISH: Ends with a render check at desktop and phone widths.

## Unresolved

Frames show a drawn illustration because the harness does not save real previews yet.
