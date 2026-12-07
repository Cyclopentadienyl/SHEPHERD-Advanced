# Design brief

The shared taste behind the WebUI's rules, written for the 2026-11-22 UI sweep (the round README's §12) and kept for
every later change and its review. **The skill (`../SKILL.md`) wins on any conflict**; read this with it and with
`sources.md`. The owner asked that the work follow the logic of the great product designers (Jony Ive's work at Apple,
Dieter Rams' "less, but better", Apple's Human Interface Guidelines: clarity, deference, depth), and on 2026-11-23
that the aesthetic standard match Jony Ive's and the UI skills' standards in every arrangement, a stacked portrait
window included. Apply it as judgement, not decoration.

## The stance

1. **Simplicity is clarity, not emptiness.** Every element earns its place by helping the operator do the task in
   front of them. Remove what does not; never add ornament to make a screen look busy or "designed".
2. **The content leads; the interface defers.** Data, fields and the one next action are the subject. Chrome
   (borders, boxes, tints, icons) stays quiet so the content reads first. One container level per region.
3. **Honest and calm.** Say what is true now, in plain words, once. A refusal says the consequence and the next
   step; the engineering detail is one click away (Details ›), never a wall of text in the flow.
4. **Care in the details nobody asks for.** Edges align to one grid, spacing follows one scale, text sits on one
   left edge per panel, controls of one kind look and behave alike everywhere. Inconsistency reads as broken.
5. **Hierarchy by position, size and weight, not by volume.** One primary action per area, clearly first; secondary
   actions quieter; the eye should land on the right thing within a second (squint test).
6. **Built to be resized.** A layout is a set of relationships, not a picture of one window. Groups keep together
   and wrap as a whole; content defines size (intrinsic sizing, flex-basis, grid auto-fit/minmax, container
   queries), not fixed pixels tuned to one full-screen landscape window. The browser lays out first: wrapping and
   reflow come from CSS, and script measures only what CSS cannot express (skill §2, LR-E3). The arrangement is
   chosen by width (skill §1.1): side by side from 1280 × 720 CSS px where the panels fit; otherwise stacked, a
   portrait window or a landscape one too narrow for side by side, which reflows down to 320 CSS px wide (one column,
   more vertical scrolling, less density; the owner's LR-D6 of 2026-12-07). Side by side at or above its floor, and
   stacked at any width down to 320 px, nothing overlaps or covers, nothing is squeezed to a sliver, nothing is
   clipped and the page never scrolls sideways. A side-by-side window under 720 px tall is drawn as at the floor and
   the page scrolls.
7. **Nothing is lost, and nothing is a bar that cannot bend** (the owner's LR-D1 of 2026-12-07). Every value stays
   complete and copyable as it is, but a name, a date and its time, or a row of facts may wrap where its role allows;
   a row grows taller rather than a neighbour being squeezed to keep one line.

## In practice (this project)

- A label sits with its field; a field group sits apart from the actions. A long message never shares a row with
  fields or buttons: beside a dimmed control stands only its reason's short phrase or one need line (skill §9,
  R-WHY), and anything longer takes the full width under the group it explains (skill §2).
- Status: colour, shape and word together (skill §6). Quiet when normal. A warning says what it does to the task in
  front of the reader, then the next step; its technical cause is one click away; reminders that do not touch the
  task are one meaningful summary, never a bare count (skill §6, LR-D2).
- Messages that stay true, refuse something or must be seen by others are in the page; a toast only announces an
  event whose result is already on the page (skill §9a, proposed and open until Codex's review settles it).
- First use (nothing configured): each cause is said once per screen by the one notice, its GUI path as the link
  ("Choose one in Settings › Data locations"), the rest under Details ›; a control it dims has the notice's short
  phrase beside it ("Needs a workspaces folder", skill §9). Never the same paragraph repeated in every column.
- Words: front-loaded, sentence case, short sentences; technical names (environment variables, lock files, guide
  sections) only under Details or in a Ref line.
- Typography: three sizes and two weights (skill §2); one family; code in the monospace token; no text under 14 px.
- Motion and colour are functional only.

## How to judge your result

Look at your own screenshots at the skill's check sizes (§12) as a designer would: does each screen look calm,
aligned and obviously usable? If a screen needs explanation to look right, it is not done. A page may scroll; judge
it by three questions (the owner, 2026-11-24): can the reader see the next step, find all of the content and see the
focus? Nothing overlapping is not yet a good flow. The automated gate says a screen is usable, not that it is good:
its shape findings come to the owner as screenshots and diffs (skill §12), and a screen the owner called ugly,
cluttered or hard to find is not done because its buttons still work (the owner's LR-D4 of 2026-12-07). Judge it at
the standard test conditions too (zoom, 320 px reflow, larger text, text spacing, Chinese, long names): a screen that
reads well only in the served font at one window is not built to be resized.
