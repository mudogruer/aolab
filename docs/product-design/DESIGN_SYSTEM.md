# Research workstation design system (v2)

**Agent Optimizer Lab: a provider-agnostic AI research and optimization platform. Measure. Optimize. Validate.**

The principle is *simple by default, powerful when needed*. Each screen leads with one task and its primary action. Exact provenance, digests and rarely used limits stay one disclosure away; nothing that affects budget, authorization, security or evidence is hidden.

## Foundations

- **Surfaces.** A cool neutral canvas (`--canvas`), white panels (`--surface`), raised groups (`--raised`) and a dark navy navigation rail. Light and dark themes share every token. Dark values are defined beside the light ones in `styles.css`.
- **Color has meaning, never alone.**
  - Brand teal and mint mark primary actions, selection and confirmed success.
  - Amber (`--warn`) marks fixture mode, uncertain evidence and review.
  - Red (`--error`) marks refusals and errors.
  - Blue marks information.
  - Every colored state also has a text label, such as PASS, Failed, Synthetic fixture, Not stated or Deprecated.
- **Type.** System sans-serif for prose and controls; tabular figures for amounts, counts and latency. Eyebrows and summary labels use `font-variant-caps: all-small-caps`, not uppercase, so the accessible text keeps its real case.
- **Rhythm.** A 4/8 px scale, 16 px gaps (`--gap`), 12 px panel radius (`--radius`), 8 px control radius (`--radius-small`), and 36–40 px controls.
- **Identifiers.** Long record IDs are shortened in tables (`shortId`); the full ID stays in the `title` and the accessible name. Identifiers are derived from names where the user types a name (`slugify`), remain editable, are validated for collisions, and are labelled permanent once registered.

## Components

| Component | Use | Rules |
| --- | --- | --- |
| Hero (`.hero`) | Top of Overview and empty workspaces | One sentence of state and one primary action. Secondary actions follow. |
| KPI row (`.kpis`) | The few numbers that summarize a scope | Each KPI has a unit and a short definition. A missing value reads "Not stated" or "Unavailable", never 0. |
| Workspace tabs (`.tabs`, `role="tablist"`) | Pages with several workflows (the Optimizer) | A tab decides which panels exist on screen; hidden panels are not rendered as disabled clutter. Arrow keys move between tabs. |
| Callout (`.callout`, `.callout.warn`) | Remediation, guidance and important limits | One explanation and at most a few concrete actions. Never silently changes the project or bypasses permissions. |
| Executive summary (`.executive-summary`) | Top of an optimization report | What was tested, what changed, whether it improved, trade-offs, held-out status and the next step. Detailed tables and provenance follow below. |
| Compare bars (`.compare-bars`) | Baseline versus candidate per measure | Exact values are printed beside each bar. No relative change is shown when the baseline is 0. |
| Result card (`.result-card.pass` / `.fail`) | Evaluator preview | PASS or FAIL in words, the method, expected and actual values, and a table of the checks applied. |
| Method cards (`.method-option`) | Choosing an evaluator method | Native radio inputs with a plain-language label, a description and an example. Fields appear only when the method needs them. |
| Compact progress (`.progress-compact`) | Start a research project | "Step N of 12", "X of 12 complete" and a segmented track with `role="progressbar"`. The full checklist is in a closed disclosure. |
| Journey list (`.journey-list`) | Overview research journey | Done or To do as a text chip beside each step's link. |
| Drawer (`details.drawer`) | Advanced settings, raw provenance, digests | Closed by default. The summary names the content. |
| Chips and badges | Counts, lifecycle states and evidence labels | Text first. The evidence labels `synthetic-fixture`, `measured-provider` and `unverified` are always shown where a result appears. |

## Page patterns

- **Overview** is split. *Recent research* lists studies, optimizations and held-out evaluations. *Research journey* covers the setup steps, and *Application activity* covers runtime accounting and decision receipts. Research and application numbers are never added together.
- **Optimizer.** Tabs for AI-assisted optimization, Compare strategies, and History & reports. Settings are a short form, with the rest under Advanced. Preflight is a compact resource review and approval moves to History & reports, which follows the run.
- **Analytics.** The research overview is grouped per evidence kind. It shows runs, requests, measured cost, generation overhead and evaluation cost, development-versus-held-out accuracy, completed runs and models used. One completed run is enough to appear.
- **Experiment Memory.** One searchable research history with filters for type, outcome, evidence, model, strategy, and dataset with its split. Each entry opens its authoritative report. Legacy experiment records stay in their own panel.
- **Datasets.** Count chips, search and a split filter over the case table. Import auto-detects JSON, JSONL or CSV, offers a copyable example, and reports row and field issues without echoing content.
- **Evaluators.** Four steps: choose or create, configure the rule, test it against a manual sample or a published dataset case, then review and publish. Draft and published revisions carry distinct lifecycle badges. Digests stay under Inspect.

## States

- **Loading** keeps the page title and scope visible and announces progress.
- **Empty states** explain the next authorized action. If research exists, the page shows it instead of a generic empty message.
- **Errors** name the field, the row, or the preserved submission.
- **Success** names the durable record and the next action.
- **Unknown values** are labelled as unknown. Usage that was not reported is "Unavailable (usage not reported)", and uncertain reservations are "Not stated in the report".

## Accessibility and responsiveness

- Use native links, buttons, labels, radio groups and `details`. Keep a skip link and a visible 3 px focus ring. Move focus to the route heading on navigation.
- Tabs use `role="tablist"`/`tab`, `aria-selected` and arrow-key movement. Progress uses `role="progressbar"` with values.
- The rail is fixed on desktop. At narrower widths the grouped navigation sits behind a labelled control. Tables scroll inside their panel.
- The `--product` Chromium mode renders six views at 1440, 1024 and 430 px in both themes. It asserts that none overflows horizontally, that every visible button has a name, that exactly one optimizer tab is selected, that no secret is in browser storage, and that there were no console errors or failed requests.
