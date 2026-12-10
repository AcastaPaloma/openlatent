---
name: privharness
description: One line, three stations. A dataset goes in, the processing lights up, the decision is read at the end.
colors:
  bg: "oklch(98.6% .003 265)"
  surface: "#fff"
  sunk: "oklch(96.4% .004 265)"
  line: "oklch(91.5% .005 265)"
  line-2: "oklch(84% .006 265)"
  ink: "oklch(21% .012 265)"
  ink-2: "oklch(45% .012 265)"
  ink-3: "oklch(62% .01 265)"
  hide: "oklch(50% .2 292)"
  hide-soft: "oklch(95% .03 292)"
  keep: "oklch(52% .11 192)"
  keep-soft: "oklch(95.5% .025 192)"
  good: "oklch(60% .15 150)"
  mid: "oklch(74% .15 72)"
  bad: "oklch(55% .2 27)"
  bad-soft: "oklch(96.5% .022 27)"
  film: "oklch(18% .006 265)"
  bg-dark: "oklch(16.5% .008 265)"
  surface-dark: "oklch(20.5% .009 265)"
  sunk-dark: "oklch(24% .01 265)"
  line-dark: "oklch(28% .01 265)"
  line-2-dark: "oklch(36% .012 265)"
  ink-dark: "oklch(95% .005 265)"
  ink-2-dark: "oklch(76% .01 265)"
  ink-3-dark: "oklch(60% .01 265)"
  hide-dark: "oklch(72% .15 292)"
  hide-soft-dark: "oklch(28% .06 292)"
  keep-dark: "oklch(75% .1 192)"
  keep-soft-dark: "oklch(27% .04 192)"
  bad-soft-dark: "oklch(27% .06 27)"
  film-dark: "oklch(11% .005 265)"
typography:
  numeral:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: "2rem"
    fontWeight: 650
    lineHeight: 1
    letterSpacing: "-.03em"
    fontFeature: "\"tnum\""
  headline:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: "1.3rem"
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: "-.015em"
  title:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 650
    lineHeight: 1.3
    letterSpacing: "-.01em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: "14.5px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: ".82rem"
    fontWeight: 550
    lineHeight: 1.3
  caption:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: ".78rem"
    fontWeight: 600
    lineHeight: 1.2
    fontFeature: "\"tnum\""
  tooltip:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"Helvetica Neue\", Arial, sans-serif"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.35
  mono:
    fontFamily: "ui-monospace, \"SF Mono\", Menlo, Consolas, monospace"
    fontSize: ".9em"
    fontFeature: "\"tnum\""
rounded:
  tip: "6px"
  frame: "8px"
  badge: "9px"
  control: "10px"
  card: "12px"
  pill: "999px"
spacing:
  hair: "4px"
  xs: "6px"
  sm: "8px"
  md: "10px"
  ml: "14px"
  lg: "18px"
  xl: "24px"
  2xl: "32px"
  rail: "44px"
  section: "64px"
components:
  icon-button:
    backgroundColor: "transparent"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    size: "36px"
  icon-button-hover:
    backgroundColor: "{colors.sunk}"
    textColor: "{colors.ink}"
  icon-button-solid:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.bg}"
    rounded: "{rounded.control}"
    size: "36px"
  button:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "7px 16px"
    height: "38px"
  button-hover:
    backgroundColor: "{colors.sunk}"
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.bg}"
    rounded: "{rounded.control}"
    padding: "7px 16px"
    height: "38px"
  button-primary-hover:
    backgroundColor: "{colors.ink-2}"
  button-go:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.bg}"
    rounded: "{rounded.pill}"
    padding: "10px 22px"
    height: "48px"
  button-danger:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.bad}"
    rounded: "{rounded.control}"
    padding: "7px 16px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "7px 11px"
    height: "38px"
  tile:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.card}"
    padding: "10px 10px 12px"
  station-node:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink-3}"
    rounded: "{rounded.pill}"
    size: "40px"
  station-node-on:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.bg}"
  station-node-bad:
    backgroundColor: "{colors.bad-soft}"
    textColor: "{colors.bad}"
  step-node:
    backgroundColor: "{colors.sunk}"
    textColor: "{colors.ink-3}"
    rounded: "{rounded.pill}"
    size: "30px"
  step-node-done:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.bg}"
  frame:
    backgroundColor: "{colors.film}"
    rounded: "{rounded.frame}"
  chip:
    backgroundColor: "{colors.sunk}"
    textColor: "{colors.ink-2}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "0 11px 0 9px"
    height: "28px"
  chip-failed:
    backgroundColor: "{colors.bad-soft}"
    textColor: "{colors.bad}"
  chip-replay:
    backgroundColor: "{colors.hide-soft}"
    textColor: "{colors.hide}"
  target-chip-keep:
    backgroundColor: "{colors.keep-soft}"
    rounded: "{rounded.control}"
    padding: "9px 11px"
  target-chip-hide:
    backgroundColor: "{colors.hide-soft}"
    rounded: "{rounded.control}"
    padding: "9px 11px"
  badge:
    backgroundColor: "{colors.sunk}"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.badge}"
    size: "32px"
  badge-bad:
    backgroundColor: "{colors.bad-soft}"
    textColor: "{colors.bad}"
  option:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.card}"
    padding: "14px"
  pen:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.pill}"
    padding: "0 14px 0 11px"
    height: "38px"
  path-line:
    backgroundColor: "{colors.film}"
    typography: "{typography.mono}"
    rounded: "{rounded.card}"
    padding: "18px 16px"
---

# Design System: privharness

## Overview

**Creative North Star: "The Line"**

The whole interface is one line read left to right: dataset, processing, decision. On a run page that line is literal. Three station nodes sit on a hairline rail that fills in ink as the work moves forward. On the home page it shrinks to a three-dot pipeline under every dataset tile. The ground is white with near-black ink and hairline rules. Two data hues carry meaning and nothing else does: violet means hidden (privacy) and teal means kept (utility). Green, amber and red appear only for verdict and state.

The surface holds almost no words. Stations, stages, badges and scores are icons and numerals, and the words live in tooltips (`data-tip`) and in evidence drawers one step down. Density is low: big tabular numerals, generous gaps, and frames as the only imagery. The frames are drawn illustrations of each disguise applied to a scene, because the harness does not save real previews yet. They start dark and develop as their attacks finish. The demo replays a real saved run on the same rail.

Depth is mostly tonal: surface on a slightly tinted ground, sunk wells, hairline borders. Shadows are kept for things that float (tooltips, popovers, a lifted tile) and for the ink ring that marks the pick. The ring is a box-shadow, not a border.

**Key Characteristics:**
- Three stations joined by a rail, the same grammar at every scale (rail, stepper, pipe dots, wizard steps).
- Violet for hide and teal for keep, paired with the eye-off and eye icons wherever a score appears.
- Verdict colour (green, amber, red) is used only for state.
- One authored stroke icon set; words only in tooltips and drawers.
- Frames develop from dark; the pick is ringed in ink.
- Light and dark from one set of tokens through `prefers-color-scheme`.

## Colors

A cool, near-neutral ground (hue 265, chroma at or below .012) with two data hues and a three-step verdict scale.

### Primary
- **Ink** (`ink`): text, filled station nodes, completed rail and stepper segments, primary buttons, the pick ring, the pick badge. Dark mode inverts it to near-white, and solid controls swap to `bg` text.

### Secondary
- **Hidden Violet** (`hide`): the privacy score's icon, hide target chips (on `hide-soft`), the hide pen, the marked hide token, the "this disguise" mark and interval on evidence scales, the replay chip, focus outlines, text selection and the caret.
- **Kept Teal** (`keep`): the utility score's icon, keep target chips (on `keep-soft`), the keep pen and its marked token, the keeps axis on the plot.

### Tertiary
- **Verdict Green** (`good`): strong meter fill, ok ticks and badges, the plot's good zone at 10% mix.
- **Verdict Amber** (`mid`): moderate meter fill, warn badges and ticks, the live ping on a running tile, the active pipe dot, the running chip at 18% mix.
- **Verdict Red** (`bad`, on `bad-soft`): failure in every form: chips, badges, station node, error blocks, failed checks, danger buttons, a failed frame's cross.

### Neutral
- **Ground** (`bg`), **Surface** (`surface`), **Sunk** (`sunk`): page, cards and tiles, wells (chips, badges, notes, hover fills).
- **Hairline** (`line`) and **Rule** (`line-2`): the 1px borders on tiles and cards, empty rail and meter tracks, and the dashed pending outline. `line-2` is used for control borders and unfilled pipe dots.
- **Ink 2** (`ink-2`): secondary text, idle icon buttons.
- **Ink 3** (`ink-3`): idle station icons, axis marks, the frontier line and placeholder strokes.
- **Film** (`film`): the dark behind frames, the log block and the file-name path line. Text on film uses inline literals (about 88-92% lightness), not tokens.

### Named Rules
**The Two Hues Rule.** Violet always means hidden and teal always means kept. Neither is used for decoration, links or brand. Each one appears with its icon (eye-off for hide, eye for keep), so the meaning holds without colour.

**The Verdict-Only Rule.** Green, amber and red mark state (strong/moderate/weak, ok/warn/fail, live). They are never used as accents.

## Typography

**Body Font:** system sans (`-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, …`)
**Mono Font:** `ui-monospace, "SF Mono", Menlo, Consolas`, for hosts, paths, logs, metadata lines and JSON

**Character:** one neutral face in a tight weight band (500, 550, 600, 650) that leans on tabular numerals. Scores, counts, frame captions, tables and legends all set `font-variant-numeric: tabular-nums`.

### Hierarchy
- **Numeral** (650, 2rem, line-height 1, -.03em): the item count on the dataset station and the big hide/keep scores on the decision. This is the largest type in the system.
- **Headline** (650, 1.3rem, 1.2, -.015em): the page `h1` (run name).
- **Title** (650, 1rem, -.01em): `h2`, the pick's name. Wizard step titles drop to .92rem at 600 in `ink-2`.
- **Body** (400, 14.5px, 1.5): running text, capped at 64ch where it is prose.
- **Label** (550, .82rem): chips and buttons (buttons use 550 at body size). Field labels are 600 at .86rem.
- **Caption** (600, .78rem, tabular): the hide/keep numbers under each frame, coloured violet and teal.
- **Tooltip** (500, 12px, 1.35): ink-on-ground bubbles, no letter-spacing.

### Named Rules
**The Numerals Carry It Rule.** A result is a number, an icon and a meter, never a sentence. Numbers are always tabular.

## Layout

- **Container:** `main` is centred at a 1280px maximum, padded 32px 24px 96px (22px 16px 64px under 680px). A sticky top bar (10px 20px) sits on `bg` at 88% with a saturate(1.4) blur(10px) backdrop and a hairline bottom border.
- **Home:** an auto-fill grid of tiles at a 236px minimum with an 18px gap. Under 680px it becomes two columns with a 12px gap. The "+" add tile is the last cell.
- **Run:** three columns, `minmax(210px,.72fr) minmax(0,1.4fr) minmax(280px,1.1fr)`, with a 44px column gap so the rail link can bridge it (the link extends -36px past its column). At 1080px and below the layout is two columns, the decision spans the full row, and the second link is hidden. At 680px and below it is one column with no links.
- **Frames grid:** auto-fill at a 96px minimum with gaps of 14px 12px. On phones it is three fixed columns.
- **Evidence:** 64px below the flow, starting with a hairline top rule. Drawers are stacked with hairline separators.
- **Wizard:** a 900px maximum, a 40px node column plus content, and 34px between steps.
- **Rhythm:** 6, 8, 10, 14, 18 and 24px gaps do most of the work; 32, 44 and 64px separate regions.

## Elevation & Depth

The system is flat at rest. Depth comes from tone (`surface` on `bg`, `sunk` wells) and from 1px hairlines. Shadows appear only on things that float or respond to hover, and as the ring that marks selection.

### Shadow Vocabulary
- **Lift** (`box-shadow: 0 10px 28px -16px oklch(20% .02 265 / .45)`, with translateY(-2px)): a hovered tile.
- **Tooltip** (`0 4px 14px -6px oklch(0% 0 0 / .4)`).
- **Popover** (`0 16px 40px -16px oklch(0% 0 0 / .35)`): the "what this does not prove" panel.
- **Floating control** (`0 4px 12px -4px oklch(0% 0 0 / .45)`): the replay button over a tile's frame.
- **Ring** (`0 0 0 2px var(--bg), 0 0 0 4px var(--ink)`; the pick frame uses 3px/5px; a selected frame uses `ink-3`): the pick and the current selection.
- **Halo** (keyframe to `0 0 0 7px` ink at 7%): the active station node and active stepper node.

### Named Rules
**The Ring Rule.** The pick is marked by an ink ring offset by a ground-coloured gap and by a small ink check badge. Selection uses the same ring in `ink-3`. Fills and colour tints are not used to mark the pick.

## Shapes

Rounded rectangles in four sizes: cards, tiles, options, popovers and the path line are 12px; controls, chips-as-rows, notes and errors are 10px; badges are 9px; frames are 8px (the large pick frame is 12px). Pills (999px) are for chips, pens, file-browser buttons and the large "go" button. Nodes are circles: station 40px, stepper 30px, pick badge 22px, pipe dots 7px. Borders are 1px hairlines, 1.5px on nodes and dashed placeholders. Frames are 4:3 with `image-rendering: pixelated`. Rails and gaps are 2px bars with rounded ends.

The icons are one authored set (`P` in the script). Paths are drawn on a 24-unit viewBox, rendered at 20px (16px small), with a 1.6 stroke and round caps and joins. Large or empty-state icons thin to 1.2-1.3. The pick check and the failed cross thicken to 2.2-2.4. Only `play` is filled. The logo is the same line: two open circles, two dashes and a filled circle.

## Components

### Buttons
Quiet and solid. Most actions are icon buttons with a tooltip.
- **Icon button:** 36px square, 10px radius, transparent with `ink-2`. Hover and `aria-current` fill `sunk` in `ink`. The **solid** variant (ink fill) is the "+" send-in action. The **danger** variant turns `bad` with a `bad-soft` hover.
- **Button:** 38px minimum height, 7px 16px padding, 1px `line-2` border on `surface`, weight 550. Hover moves the border to `ink-3` and fills `sunk`. **Primary** is filled ink and goes to `ink-2` on hover. **Danger** has a red border and text. **Link** is underlined with no border. **Go** is a 48px pill at 1rem (Run demo).
- **Disabled:** opacity .4-.45 with `not-allowed`.

### Inputs / Fields
- **Style:** 38px, 7px 11px padding, 1px `line-2` border on `surface`, 10px radius. Textareas are mono at .85rem.
- **Focus:** a 2px violet outline at 0 offset, with the border turning violet. The global `:focus-visible` is a 2px violet outline at 2px offset.
- **Error:** a `bad-soft` block with `bad` text and an alert icon, 10px radius.

### Navigation
A sticky blurred bar: the logo, Datasets and Machines icon buttons (tooltips below), a spacer, and the solid "+" at the right. The current page uses `aria-current` and gets the sunk fill. The bar has no text labels.

### Dataset Tile
A surface card (12px, hairline) holding the pick frame, a row with the name (650, ellipsis) and the three-dot pipe, and a row with the hide and keep scores. An unfinished run shows its state icon and word instead. While running, the frame is undeveloped and pulses (safelight), and an amber live dot pings at the top left. Hover lifts the tile. A finished local run reveals a round replay button (always visible on phones). The add tile is dashed and centres a 30px "+".

### Pipe
Three 7px dots joined by 6px dashes. A dot is ink when done, half-filled when partly done, amber when active, red when failed, and a hollow `ink-3` ring when halted. It is the rail at tile scale.

### Station Rail and Nodes
Each run column opens with a 40px circular node holding the station icon (data, proc, decision). From it a 2px `line` link runs to the next column, with an ink fill whose width is the fraction of work done (transition .6s). Node states: idle (surface, `line-2` border, `ink-3`), **act** (ink border with a breathing halo), **on** (ink fill), **bad** (red on `bad-soft`). The wizard uses the same nodes, with a 2px vertical rail that turns ink when a step is done.

### Stepper
Seven 30px circles (one per stage icon) joined by 2px flexible gaps. **done** is ink fill, **active** is surface with an inset ink ring and the halo, **halted** is red on `bad-soft`, **skipped** is a hollow `line-2` ring. Under it, the current stage name (bold) and its mono detail sit on one quiet line.

### Frames
4:3 illustrations on `film`, 8px radius, in a grid. **Undeveloped** frames sit at brightness .3, contrast .8, saturate .4. **Active** frames (being attacked) pulse between that and .55 brightness (safelight). **Develop** runs once over 1.8s from dark to full when the attack finishes. **Failed** frames are grayscale at .4 with a red cross. Under each frame are the hide and keep numbers in violet and teal, or "ref" and "ctrl" for the controls. The pick carries the ink ring and a 22px ink check badge at the top right.

### Score with Meter
The eye-off (violet) or eye (teal) icon, a tabular number out of 100, and a 36x4px meter whose fill is green, amber or red by band. The large variant on the decision has a 22px icon, a 2rem numeral and a 96x6px meter. Phones hide the small meters. The tooltip carries the words ("Hides 82 of 100 · strong").

### Chips
- **Status chip:** a 28px pill on `sunk` in `ink-2`, with icon and word (.82rem, 550). Variants: running (amber 18% mix), failed (`bad-soft`/`bad`), finished (ink text), replay (`hide-soft`/`hide`).
- **Target chip:** a 10px-radius row on `keep-soft` or `hide-soft`, with the coloured eye or eye-off icon, the target name (600) and a right-aligned class count.

### Badges
32px squares at 9px radius on `sunk`, each holding an 18px icon: ok (green), warn (amber), bad (red on `bad-soft`). One badge is the summary of a `details` popover ("what this does not prove").

### Trade-off Plot
A 300x230 SVG, 360px maximum: hairline gridlines at 0, .5 and 1, a green 10% zone above .8/.8, a dashed `ink-3` frontier, and points coloured `line-2`, `ink-2` (frontier) or ink (pick, with a 9px ring). Points grow to r 6 on hover. Selection is a violet stroke. The axes are labelled with the eye and eye-off icons, not words. Every point is a focusable button.

### Evidence Drawers
`details` rows separated by hairlines. The summary is a 16px icon, a 600 `ink-2` title, and a CSS chevron that rotates over .2s. The body holds the loupe (frame with facts), interval scales with a violet "this" mark, tables, heatmaps, check lists and the film-dark log.

### Wizard Steps and Options
A vertical rail of station nodes (machine, data, run). Options are surface cards (12px, at least 100px tall) with a 24px icon, a bold name and a small `ink-3` line. Pressed is an ink border plus a 1px inset ink ring. A step that is not reachable yet sits at .4 opacity.

### Pens
The file-name marking tool. Pens are 38px pill radio buttons, each with a role icon (eye in teal for keep, eye-off in violet for hide, link, pin). The checked pen has an ink border and an inset ink ring. Pens mark tokens on a film-dark mono path line: unmarked tokens have a dashed underline, and marked tokens fill with teal or violet in white, or light grey for recording and scene.

### Motion
One easing, `cubic-bezier(.16, 1, .3, 1)`, for lifts, rail fill, develop and chevrons. Looping animations (safelight and halo at 2.4s, ping at 2s) keep their phase across re-renders through a negative `animation-delay`. Replay plays a saved run over 26s, with fixed time bands per stage. `prefers-reduced-motion` turns off every animation and transition.

## Do's and Don'ts

### Do:
- **Do** express progress as the line: station nodes, a 2px rail filled in ink, stepper circles, pipe dots.
- **Do** pair every privacy figure with eye-off in `hide` and every utility figure with eye in `keep`.
- **Do** put words in a tooltip or an evidence drawer and keep the surface to icons and tabular numerals.
- **Do** mark the pick with the ink ring (`0 0 0 2px var(--bg), 0 0 0 4px var(--ink)`) and the ink check badge.
- **Do** draw new icons into the one set: 24 viewBox, 1.6 stroke, round caps, rendered at 20px or 16px.
- **Do** let frames develop from dark (brightness .3) when their attack finishes, and pulse with safelight while it runs.

### Don't:
- **Don't** use violet or teal for anything other than hidden and kept.
- **Don't** use green, amber or red as decoration; they mark verdict and state only.
- **Don't** mark the pick with a fill or tint instead of the ring.
- **Don't** import a second icon set or use glyph characters as icons.
- **Don't** add shadows to surfaces at rest; only floating or hovered elements and the selection ring cast one.
