(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const projectPicker = byId("project");
  const signIn = byId("sign-in");
  const fields = {
    task: byId("receipt-task"),
    request: byId("receipt-id"),
    grant: byId("receipt-grant"),
    find: byId("find-receipt"),
  };
  const state = {key: "", info: null, projects: [], project: null, providerConnection: null, view: "overview", session: null, viewLoad: null, detailLoad: null, optimizerTab: null};
  const executionSubmissions = new Map();
  const jobSubmissions = new Map();
  const submissionEvents = new EventTarget();
  const titles = {
    overview: "Overview",
    setup: "Start a research project",
    projects: "Projects",
    providers: "Providers & Models",
    playground: "Playground",
    prompts: "Prompt Studio",
    datasets: "Datasets",
    evaluators: "Evaluators",
    evidence: "Experiment Memory",
    registry: "Execution Strategies",
    jobs: "Experiments",
    optimizer: "Optimizer",
    analytics: "Analytics",
    system: "Settings",
    decisions: "Decision Receipts",
    access: "Control Plane",
  };
  // One sentence per page: what you can do here.
  const purposes = {
    overview: "Where your research stands, what changed recently and what to do next.",
    setup: "Go from an empty workspace to a first study or optimization, one verified step at a time.",
    projects: "Project revisions define the tasks, strategies, models and limits your research may use.",
    providers: "Connect providers, verify models and pricing, and keep credentials in the host vault.",
    playground: "Run one authorized request and inspect exactly what happened.",
    prompts: "Write, preview and publish versioned system prompts.",
    datasets: "Author and import versioned cases, split into development and held-out evaluation.",
    evaluators: "Define how outputs are scored, test the rule, then publish it.",
    evidence: "Find any past study, optimization or held-out evaluation and open its report.",
    registry: "Bind a prompt to a model as an immutable, versioned execution strategy.",
    jobs: "Compare registered strategies on a development suite under an approved budget.",
    optimizer: "Let a generation model propose improvements, measure them, and confirm the best on held-out cases.",
    analytics: "Understand research outcomes, trade-offs and resource use across completed runs.",
    system: "Service health, installed capabilities and workstation preferences.",
    decisions: "Look up the receipt of a runtime execution.",
    access: "Review and issue runtime grants and inspect the audit trail.",
  };
  const navigation = byId("navigation");
  const navigationToggle = byId("nav-toggle");
  const narrowNavigation = window.matchMedia("(max-width: 850px)");
  const pageSize = 30;
  const plots = new WeakMap();
  const providerKinds = ["openai", "anthropic", "gemini", "mistral"];

  function element(tag, content = null, className = "") {
    const item = document.createElement(tag);
    if (content !== null) item.textContent = content;
    if (className) item.className = className;
    return item;
  }

  function append(parent, ...children) {
    parent.append(...children);
    return parent;
  }

  function button(label, onClick, className = "button small") {
    const control = element("button", label, className);
    control.type = "button";
    control.addEventListener("click", onClick);
    return control;
  }

  function panel(title, ...children) {
    return append(element("div", null, "panel"), element("h2", title), ...children);
  }

  function showStatus(target, message = "", error = false) {
    target.textContent = message;
    target.hidden = message === "";
    target.classList.toggle("error", error);
  }

  function display(value, missing = "Unknown") {
    return value === null || value === undefined || value === "" ? missing : String(value);
  }

  function number(value) {
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }

  // Exact decimal arithmetic for money and rates: 18 fractional digits in a
  // BigInt, so 0.1 + 0.2 is exactly 0.3 and serialization never rounds.
  const DECIMAL_DIGITS = 18;
  const DECIMAL_UNIT = 10n ** BigInt(DECIMAL_DIGITS);
  function parseDecimal(value) {
    const text = String(value ?? "").trim();
    const match = /^(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/.exec(text);
    if (!match) return null;
    const exponent = Number(match[3] ?? 0);
    const digits = match[1] + (match[2] ?? "");
    const shift = DECIMAL_DIGITS - (match[2] ?? "").length + exponent;
    if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 40) return null;
    if (shift >= 0) return BigInt(digits) * 10n ** BigInt(shift);
    const divisor = 10n ** BigInt(-shift);
    const scaled = BigInt(digits);
    return scaled % divisor === 0n ? scaled / divisor : null; // finer than 18 digits
  }
  function formatDecimal(scaled, minimumFraction = 0) {
    const whole = scaled / DECIMAL_UNIT;
    let fraction = (scaled % DECIMAL_UNIT).toString().padStart(DECIMAL_DIGITS, "0").replace(/0+$/, "");
    if (fraction.length < minimumFraction) fraction = fraction.padEnd(minimumFraction, "0");
    return whole.toString() + (fraction ? "." + fraction : "");
  }
  function multiplyDecimal(left, right) {
    const product = left * right;
    return product / DECIMAL_UNIT + (product % DECIMAL_UNIT ? 1n : 0n); // round up: conservative
  }
  function plainDecimal(value) {
    const parsed = parseDecimal(value);
    return parsed === null ? String(value) : formatDecimal(parsed);
  }
  function money(value) {
    return number(value) === null ? "Unknown" : "USD " + plainDecimal(value);
  }

  // Shared form controls. Every control keeps a visible label, unit and
  // field-specific message, and works with the keyboard.
  const localTimeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || "local time";
  function localInputValue(iso) {
    const date = new Date(iso ?? "");
    if (Number.isNaN(date.getTime())) return "";
    const pad = (item) => String(item).padStart(2, "0");
    return date.getFullYear() + "-" + pad(date.getMonth() + 1) + "-" + pad(date.getDate()) + "T" +
      pad(date.getHours()) + ":" + pad(date.getMinutes());
  }
  function controlMessage(node) {
    const message = element("span", "", "field-message");
    message.id = "field-message-" + Math.random().toString(36).slice(2);
    message.setAttribute("aria-live", "polite");
    node.setAttribute("aria-describedby", message.id);
    return message;
  }
  // A local date and time picker that stores UTC ISO text.
  function dateTimeField(label, {value = "", presets = [], onChange = () => {}, disabled = false} = {}) {
    const control = element("input");
    control.type = "datetime-local";
    control.disabled = disabled;
    control.value = localInputValue(value);
    const hint = element("span", "", "field-hint");
    const message = controlMessage(control);
    let iso = control.value ? new Date(control.value).toISOString() : "";
    function update() {
      const date = control.value ? new Date(control.value) : null;
      iso = date && !Number.isNaN(date.getTime()) ? date.toISOString() : "";
      hint.textContent = "Time zone: " + localTimeZone + (iso ? " · stored as UTC " + iso : "");
      control.setCustomValidity(control.value && !iso ? "Enter a valid date and time." : "");
      message.textContent = control.validationMessage;
      onChange(iso);
    }
    control.addEventListener("input", update);
    control.addEventListener("change", update);
    const shortcuts = presets.map(([text, offset]) => {
      const choice = button(text, () => {
        control.value = localInputValue(new Date(Date.now() + offset).toISOString());
        update();
      }, "button small");
      choice.disabled = disabled;
      return choice;
    });
    update();
    const node = append(element("label", null, "control-field"), document.createTextNode(label), control, hint,
      ...(shortcuts.length ? [append(element("span", null, "control-presets"), ...shortcuts)] : []), message);
    return {node, control, get value() { return iso; }, set(next) { control.value = localInputValue(next); update(); }};
  }
  // A nonnegative decimal input with exact steps; finer precision stays allowed.
  function decimalField(label, {value = "", unit = "USD", step = "0.10", placeholder = "0.00", onChange = () => {}, disabled = false, required = true} = {}) {
    const control = element("input");
    Object.assign(control, {type: "text", inputMode: "decimal", autocomplete: "off", spellcheck: false, placeholder, disabled});
    control.value = value;
    const message = controlMessage(control);
    const increment = parseDecimal(step);
    function valid() {
      const text = control.value.trim();
      if (!text) return required ? "Enter an amount, for example " + placeholder + "." : "";
      if (!/^\d+(\.\d{1,18})?$/.test(text)) return "Use a nonnegative decimal such as " + placeholder + ".";
      return "";
    }
    function update() {
      const problem = valid();
      control.setCustomValidity(problem);
      message.textContent = problem;
      onChange(problem ? null : control.value.trim());
    }
    function nudge(direction) {
      const current = parseDecimal(control.value.trim() || "0") ?? 0n;
      const next = current + BigInt(direction) * increment;
      control.value = formatDecimal(next < 0n ? 0n : next, 2);
      update();
    }
    control.addEventListener("input", update);
    control.addEventListener("keydown", (event) => {
      if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        nudge(event.key === "ArrowUp" ? 1 : -1);
      }
    });
    const down = button("−", () => nudge(-1), "button small stepper");
    const up = button("+", () => nudge(1), "button small stepper");
    down.setAttribute("aria-label", "Decrease " + label + " by " + step);
    up.setAttribute("aria-label", "Increase " + label + " by " + step);
    down.disabled = up.disabled = disabled;
    update();
    if (!control.value.trim()) message.textContent = "";
    const node = append(element("label", null, "control-field"), document.createTextNode(label),
      append(element("span", null, "control-row"), down, control, up, element("span", unit, "control-unit")), message);
    return {node, control, get value() { return valid() ? null : control.value.trim(); }};
  }
  // A whole-number input with a visible unit and bounds.
  function wholeField(label, {value = "", unit = "", min = 0, max = 10_000_000, placeholder = "", onChange = () => {}, disabled = false} = {}) {
    const control = element("input");
    Object.assign(control, {type: "number", min: String(min), max: String(max), step: "1", placeholder, disabled});
    control.value = value === null || value === undefined ? "" : String(value);
    const message = controlMessage(control);
    function valid() {
      const parsed = Number(control.value);
      if (control.value === "" || !Number.isSafeInteger(parsed)) return "Enter a whole number.";
      if (parsed < min || parsed > max) return "Enter a whole number from " + min.toLocaleString() + " to " + max.toLocaleString() + ".";
      return "";
    }
    function update() {
      const problem = valid();
      control.setCustomValidity(problem);
      message.textContent = control.value === "" && !problem ? "" : problem;
      onChange(problem ? null : Number(control.value));
    }
    control.addEventListener("input", update);
    update();
    message.textContent = "";
    const node = append(element("label", null, "control-field"), document.createTextNode(label),
      append(element("span", null, "control-row"), control, ...(unit ? [element("span", unit, "control-unit")] : [])), message);
    return {node, control, get value() { return valid() ? null : Number(control.value); }};
  }

  function latency(value) {
    const parsed = number(value);
    return parsed === null ? "Unknown" : parsed.toLocaleString(undefined, {maximumFractionDigits: 3}) + " ms";
  }

  function percent(value) {
    const parsed = number(value);
    return parsed === null ? "Unknown" : parsed.toLocaleString(undefined, {style: "percent", maximumFractionDigits: 1});
  }

  function dateTime(value) {
    const date = new Date(value ?? "");
    return Number.isNaN(date.getTime()) ? "Unknown" : date.toLocaleString();
  }

  function versioned(id, version) {
    if (version === null || version === undefined) return display(id);
    const revision = String(version);
    return display(id) + " " + (/^\d+$/.test(revision) ? "v" + revision : revision);
  }

  function scopeParams(project, extra = {}) {
    return {project_id: project.project_id, project_version: project.version, ...extra};
  }

  class ApiError extends Error {
    constructor(status, requestId, code, capacity, issues) {
      super("Dashboard request failed");
      this.status = status;
      this.requestId = /^[0-9a-f]{32}$/.test(requestId ?? "") ? requestId : "";
      this.code = /^[a-z0-9-]{1,100}$/.test(code ?? "") ? code : "";
      this.capacity = Array.isArray(capacity) ? capacity : [];
      // Row and field diagnostics; the server never includes dataset content.
      this.issues = Array.isArray(issues) ? issues.slice(0, 50).filter(item => item && typeof item === "object") : [];
    }
  }

  async function api(path, query = {}, {method = "GET", signal, key = state.key, body, rawJson} = {}) {
    const url = new URL(path, window.location.origin);
    const protectedRoute = url.pathname.startsWith("/v1/");
    if (url.origin !== window.location.origin || (!protectedRoute && !["/health", "/ready"].includes(url.pathname))) {
      throw new Error("Unexpected dashboard API URL");
    }
    for (const [name, value] of Object.entries(query)) {
      if (value !== null && value !== undefined && value !== "") url.searchParams.set(name, value);
    }
    const headers = {Accept: "application/json"};
    if (protectedRoute) {
      headers.Authorization = "Bearer " + key;
      if (method === "POST") headers["X-AOLAB-Capacity-Details"] = "1";
    }
    const wireBody = rawJson ?? (body === undefined ? undefined : JSON.stringify(body));
    if (wireBody !== undefined) headers["Content-Type"] = "application/json";
    const response = await fetch(url, {
      method,
      signal,
      mode: "same-origin",
      redirect: "error",
      credentials: "omit",
      cache: "no-store",
      headers,
      body: wireBody,
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      throw new ApiError(response.status, response.headers.get("X-Request-ID"), payload?.code, payload?.capacity, payload?.issues);
    }
    return response.json();
  }

  function errorMessage(error) {
    if (error.capacity?.length) {
      const limits = error.capacity.map(({scope, identity, resource, required, remaining}) => {
        const label = {requests: "requests", model_calls: "model calls", cost_usd: "USD"}[resource];
        return scope + " " + identity + " needs " + required + " " + label + "; " + remaining + " remaining";
      });
      return "Insufficient capacity. " + limits.join(". ") + ". Review the request or available limits before trying again.";
    }
    const messages = {
      400: "Check the request format.",
      401: "This workstation did not recognize the API key. Check that the key was issued for this dashboard and paste the full value, or ask the host operator for a current key.",
      403: "The request was refused by this API key's permissions or by a protected execution limit.",
      404: "No matching record is available in this scope.",
      409: "This action conflicts with the current record.",
      422: "Check the project, version, and identifiers you supplied.",
      503: "A service dependency is unavailable.",
    };
    const specific = {
      "api-key-expired": "This AOLAB API key has expired. Connect again with a current key for this workstation.",
      "api-key-revoked": "This AOLAB API key was revoked. Connect with a current key.",
      "runtime-strategy-ineligible": "This strategy's runtime eligibility changed. Refresh the project and review the current options.",
      "invalid-input": "The task input did not pass its installed contract.",
      "invalid-json": "The API requires valid JSON with unique keys and finite numbers.",
      "provider-reservation-over-budget": "One request's worst-case reservation is larger than the cost limit. Raise the cost limit; the reservation depends on the model's input bound and output limit, not on the input size.",
      "authorization-below-reservation": "The authorization's cost ceiling is below one request's worst-case reservation. Prepare an authorization with a higher ceiling.",
      "input-limit": "The input exceeds the model's declared input bound.",
      "authorization-refused": "No usable authorization covers this request. Review or prepare an authorization in Playground.",
      "dataset-import-invalid": "The import could not be read. Each case needs case_id, split (development or evaluation), input and expected; a CSV needs the header case_id,split,input,expected with JSON cell values. Inputs and case IDs must be unique.",
      "asset-draft-changed": "This draft changed since it was loaded. Reload the page and review the latest draft.",
      "study-development-case-limit": "A linked suite needs 1 to 32 development cases.",
      "study-evaluator-fields-incompatible": "This evaluator cannot score this task's output contract. For text answers use exact match, normalized match or the answer field.",
      "study-task-version-must-advance": "The linked suite must create a newer task revision.",
      "unsupported-adapter": "This host has not installed the adapter the project names.",
      "unsupported-contract": "This host has not installed the task's input or output contract.",
      "provider-project-not-registered": "Register the project before connecting a provider to it.",
    };
    const message = specific[error.code] ?? messages[error.status] ?? "Could not reach the API. Check connectivity and refresh.";
    const code = error.code && !specific[error.code] ? " (" + error.code + ")" : "";
    return message + code + (error.requestId ? " Request " + error.requestId + "." : "");
  }

  function empty(message) {
    return element("p", message, "empty");
  }

  function metadata(entries) {
    const list = element("dl", null, "metadata");
    for (const [label, value] of entries) {
      const definition = element("dd");
      if (value instanceof Node) definition.append(value);
      else definition.textContent = display(value);
      list.append(append(element("div"), element("dt", label), definition));
    }
    return list;
  }

  function list(values, noItems) {
    if (!values?.length) return empty(noItems);
    return append(element("ul", null, "compact-list"), ...values.map((item) => element("li", item)));
  }

  function badge(value) {
    const label = display(value);
    const tone = {
      pass: "good", empirical: "good", active: "good", completed: "good", settled: "good",
      fail: "bad", failed: "bad", revoked: "bad", rejected: "bad", "transmission blocked": "bad",
      inconclusive: "warn", interrupted: "warn", running: "running", queued: "running", uncertain: "warn", synthetic: "warn",
    }[label.toLowerCase()] ?? "";
    return element("span", label, ("badge " + tone).trim());
  }

  function table(labels, rows, noItems) {
    if (!rows.length) return empty(noItems);
    const heading = element("tr");
    for (const label of labels) {
      const cell = element("th", label);
      cell.scope = "col";
      heading.append(cell);
    }
    const body = element("tbody");
    for (const row of rows) {
      const tr = element("tr");
      for (const value of row) {
        const cell = element("td");
        if (value instanceof Node) cell.append(value);
        else cell.textContent = display(value);
        tr.append(cell);
      }
      body.append(tr);
    }
    return append(element("div", null, "table-wrap"), append(element("table"), append(element("thead"), heading), body));
  }

  function graph(title, values, formatter = display, fixedMax = null) {
    const chart = append(element("figure", null, "graph"), element("figcaption", title));
    const measured = values.map(([_, value]) => number(value)).filter((value) => value !== null);
    if (!measured.length) return append(chart, empty("No measurements."));
    const max = fixedMax ?? Math.max(...measured, 0.000000000001);
    for (const [name, value] of values) {
      const label = element("span", name);
      const parsed = number(value);
      const meter = parsed === null ? element("span", "—", "graph-empty") : element("progress");
      if (parsed !== null) {
        meter.max = max;
        meter.value = parsed;
        meter.setAttribute("aria-label", title + " for " + name);
      }
      chart.append(append(element("div", null, "bar-row"), label, meter, element("span", formatter(value))));
    }
    return chart;
  }

  // Workspace tabs: only the selected workflow is shown; the choice is remembered per browser session.
  // Flex layout drops whitespace between items, so a hidden separator keeps
  // copied and spoken text readable ("No recommendation. Synthetic …").
  // Dataset origin is not execution evidence; both are always labelled separately.
  function datasetOriginText(origin, source) {
    if (origin === "public-labelled" && source) return "Public labelled dataset · " + source.name + " · " + source.license + " · revision " + source.revision;
    if (origin === "synthetic-development") return "Fictional or synthetic development cases (attested)";
    return "No public source declared";
  }

  function headline(...parts) {
    const line = element("p", null, "headline");
    parts.forEach((part, index) => {
      if (index) line.append(element("span", ". ", "visually-hidden"));
      line.append(part);
    });
    return line;
  }

  function workspaceTabs(id, options, current, onChange) {
    const bar = element("div", null, "tabs");
    bar.setAttribute("role", "tablist");
    bar.id = id;
    const buttons = options.map(([key, label, hint]) => {
      const tab = append(element("button"), element("strong", label), ...(hint ? [element("small", hint)] : []));
      tab.type = "button";
      tab.dataset.tab = key;
      tab.setAttribute("role", "tab");
      tab.id = id + "-" + key;
      tab.addEventListener("click", () => select(key, true));
      tab.addEventListener("keydown", (event) => {
        const index = options.findIndex(([value]) => value === key);
        const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        event.preventDefault();
        select(options[(index + step + options.length) % options.length][0], true, true);
      });
      return tab;
    });
    function select(key, notify = false, focus = false) {
      for (const tab of buttons) {
        const selected = tab.dataset.tab === key;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        if (selected && focus) tab.focus();
      }
      bar.dataset.selected = key;
      try { sessionStorage.setItem("aolab-tab-" + id, key); } catch { /* storage unavailable */ }
      if (notify) onChange(key);
    }
    let initial = current;
    try { initial = sessionStorage.getItem("aolab-tab-" + id) ?? current; } catch { /* storage unavailable */ }
    if (!options.some(([key]) => key === initial)) initial = current;
    bar.append(...buttons);
    bar.select = select;
    select(initial);
    return bar;
  }

  function kpis(entries) {
    return append(element("dl", null, "kpis"), ...entries.map(([label, value, note]) => {
      const definition = element("dd");
      if (value instanceof Node) definition.append(value); else definition.textContent = display(value, "—");
      if (note) definition.append(element("small", note));
      return append(element("div", null, "kpi"), element("dt", label), definition);
    }));
  }

  function callout(text, actions = [], tone = "") {
    const box = append(element("div", null, ("callout " + tone).trim()), element("p", text));
    if (actions.length) box.append(append(element("div", null, "actions"), ...actions));
    return box;
  }

  // Baseline versus candidate on every measured dimension. Missing values stay
  // missing; a relative change is never computed against a zero baseline.
  const comparedMeasures = [
    ["Accuracy (cases passed)", "quality", "share", true], ["Reliability (valid output)", "reliability", "share", true],
    ["Input tokens", "input_tokens", "count", false], ["Output tokens", "output_tokens", "count", false],
    ["Total tokens", "total_tokens", "count", false], ["Cost", "cost_usd", "money", false], ["Mean latency", "latency_ms", "latency", false],
  ];
  function measureText(kind, value) {
    if (number(value) === null) return "Not observed";
    return kind === "share" ? percent(value) : kind === "money" ? money(value) : kind === "latency" ? latency(value) : Number(value).toLocaleString();
  }
  function measureChange(kind, left, right, higherIsBetter) {
    const delta = right - left;
    const absolute = kind === "share" ? signedNumber(delta * 100, 1) + " pts" : kind === "money" ? costDifference(String(left), String(right)) :
      kind === "latency" ? signedNumber(delta, Math.abs(delta) < 10 ? 3 : 0) + " ms" : signedNumber(delta, 0);
    const relative = left === 0 ? (right === 0 ? "" : "") : " (" + signedNumber(delta / Math.abs(left) * 100, 1) + "%)";
    const direction = delta === 0 ? "same" : (delta > 0) === higherIsBetter ? "better" : "worse";
    return {text: delta === 0 ? "No change" : absolute + relative, direction};
  }
  function compareBars(baseline, candidate, candidateLabel = "Candidate") {
    const figure = append(element("figure", null, "compare"), element("figcaption", "Baseline versus " + candidateLabel.toLowerCase(), "subhead"));
    for (const [label, key, kind, higher] of comparedMeasures) {
      const left = number(baseline?.[key]);
      const right = number(candidate?.[key]);
      if (left === null && right === null) continue;
      const max = kind === "share" ? 1 : Math.max(left ?? 0, right ?? 0) || 1;
      const bar = (name, value, raw, className) => {
        const fill = element("i");
        fill.style.width = value === null ? "0" : Math.max(1, Math.round(value / max * 100)) + "%";
        return append(element("div", null, "compare-bar " + className), element("span", name), append(element("span"), fill), element("b", measureText(kind, raw)));
      };
      const change = left !== null && right !== null ? measureChange(kind, left, right, higher) : {text: "Not comparable", direction: ""};
      const delta = append(element("span", null, "compare-delta"), element("span", change.text, change.direction),
        ...(change.direction && change.direction !== "same" ? [element("span", " · " + change.direction, "muted")] : []));
      figure.append(append(element("div", null, "compare-row"), element("span", label),
        append(element("div", null, "compare-bars"), bar("Baseline", left, baseline?.[key], "baseline"), bar(candidateLabel, right, candidate?.[key], "candidate")), delta));
    }
    return figure;
  }

  // Derived research history (studies, optimizations, held-out evaluations).
  // Older hosts without the route return null, and callers fall back honestly.
  async function researchHistory(ctx) {
    try {
      return (await api("/v1/research-history", ctx.query, ctx)).items;
    } catch (error) {
      if (error.status === 401 || error.name === "AbortError") throw error;
      return null;
    }
  }
  const researchKinds = {study: "Study", optimization: "Optimization", "held-out": "Held-out evaluation"};
  const researchOutcomes = {
    recommend: ["Recommended", "good"], "preserve-baseline": ["Baseline preserved", ""], abstain: ["Abstained", "warn"],
    supported: ["Supported", "good"], rejected: ["Not supported", "bad"], inconclusive: ["Inconclusive", "warn"],
    PASS: ["Pass", "good"], FAIL: ["Fail", "bad"], INCONCLUSIVE: ["Inconclusive", "warn"], pass: ["Pass", "good"], fail: ["Fail", "bad"],
  };
  function outcomeBadge(entry) {
    if (!entry.report_available) return badge(entry.status ?? "Unavailable");
    const [label, tone] = researchOutcomes[entry.outcome] ?? [display(entry.outcome, "Recorded"), ""];
    return element("span", label, ("badge " + tone).trim());
  }
  function evidenceBadge(kind) {
    const label = {"synthetic-fixture": "Synthetic fixture", "measured-provider": "Measured provider", unverified: "Unverified"}[kind] ?? "Not labelled";
    return element("span", label, "badge " + (kind === "measured-provider" ? "good" : kind === "synthetic-fixture" ? "warn" : ""));
  }
  function entryModels(entry) {
    return [...new Set((entry.strategies ?? []).filter(row => row.role !== "generator" && row.model_id).map(row => row.provider_id + " / " + row.model_id))].join(", ") || "Unknown";
  }
  function openResearch(entry) {
    // Hand the record to the page that owns its report; nothing is copied.
    try { sessionStorage.setItem("aolab-open-research", JSON.stringify({kind: entry.kind, id: entry.record_id, related: entry.related_optimization_id ?? null})); } catch { /* storage unavailable */ }
    navigate(entry.kind === "study" ? "jobs" : "optimizer");
  }
  function takeOpenResearch() {
    try {
      const value = JSON.parse(sessionStorage.getItem("aolab-open-research") ?? "null");
      sessionStorage.removeItem("aolab-open-research");
      return value;
    } catch { return null; }
  }

  // Optimizer workspace: the selected workflow decides which panels are shown.
  const optimizerTabs = [
    ["ai", "AI-assisted optimization", "A generation model proposes and tests changes"],
    ["compare", "Compare strategies", "Measure revisions you already registered"],
    ["history", "History & reports", "Progress, reports, held-out and job lookup"],
  ];
  function tabbed(node, key) {
    if (!node || state.view !== "optimizer") return node;
    node.dataset.workspaceTab = key;
    node.hidden = Boolean(state.optimizerTab) && key !== state.optimizerTab;
    return node;
  }
  function showOptimizerTab(key) {
    if (state.view !== "optimizer") return;
    state.optimizerTab = key;
    for (const node of byId("jobs").querySelectorAll("[data-workspace-tab]")) node.hidden = node.dataset.workspaceTab !== key;
    const bar = byId("optimizer-tabs");
    if (bar && bar.dataset.selected !== key) bar.select(key);
  }
  function switchProject(project) {
    state.project = project;
    projectPicker.value = String(state.projects.indexOf(project));
    rememberProject(project);
    void render();
  }

  function tradeOff(title, candidates, measure, format, frontier) {
    const chart = append(element("figure", null, "graph tradeoff"), element("figcaption", title));
    const points = candidates.flatMap(({candidate, measurement}) => {
      const quantity = number(measurement[measure]);
      const quality = number(measurement.quality);
      return quantity === null || quality === null ? [] : [{
        id: candidate.candidate_id,
        quantity,
        quality,
      }];
    });
    if (!points.length) return append(chart, empty("No paired measurements."));
    const canvas = element("canvas");
    canvas.width = 480;
    canvas.height = 210;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", title + ". Exact values are in the candidate table.");
    const context = canvas.getContext("2d");
    if (!context) return append(chart, empty("Exact values are in the candidate table."));
    const boundary = {left: 48, right: 452, top: 20, bottom: 172};
    const max = Math.max(...points.map((point) => point.quantity));
    const plotX = (quantity) => boundary.left + (max ? quantity / max : 0) * (boundary.right - boundary.left);
    const plotY = (quality) => boundary.bottom - quality * (boundary.bottom - boundary.top);
    function draw() {
      const colors = getComputedStyle(document.documentElement);
      const color = (name) => colors.getPropertyValue(name).trim();
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.lineWidth = 1;
      context.font = "12px system-ui, sans-serif";
      context.fillStyle = color("--subtle");
      context.strokeStyle = color("--border");
      context.textAlign = "right";
      for (const quality of [0, 0.25, 0.5, 0.75, 1]) {
        const y = plotY(quality);
        context.beginPath();
        context.moveTo(boundary.left, y);
        context.lineTo(boundary.right, y);
        context.stroke();
        context.fillText(percent(quality), boundary.left - 7, y + 4);
      }
      context.textAlign = "left";
      context.fillText(format(0), boundary.left, boundary.bottom + 19);
      if (max) {
        context.textAlign = "right";
        context.fillText(format(max), boundary.right, boundary.bottom + 19);
      }
      for (const point of points) {
        const onFront = frontier.has(point.id);
        context.strokeStyle = color(onFront ? "--brand" : "--subtle");
        context.fillStyle = color(onFront ? "--brand" : "--surface");
        context.lineWidth = 2;
        context.beginPath();
        context.arc(plotX(point.quantity), plotY(point.quality), onFront ? 5 : 4, 0, Math.PI * 2);
        context.fill();
        context.stroke();
      }
    }
    plots.set(canvas, draw);
    draw();
    return append(chart, canvas, element("p", "Filled markers identify Pareto candidates.", "subhead"));
  }

  function pager(results, offset, next, previous = Math.max(0, offset - pageSize)) {
    const controls = element("div", null, "pager");
    if (offset) controls.append(button("Previous page", () => next(previous)));
    if (results.next_offset !== null && results.next_offset !== undefined) {
      controls.append(button("Next page", () => next(results.next_offset)));
    }
    return controls;
  }

  function scoped(ctx, id) {
    return ctx.signal.aborted ? null : byId(id);
  }

  function detailController(ctx) {
    state.detailLoad?.abort();
    const controller = new AbortController();
    state.detailLoad = controller;
    if (ctx.signal.aborted) controller.abort();
    else ctx.signal.addEventListener("abort", () => controller.abort(), {once: true});
    return controller;
  }

  function reportError(error) {
    if (error.name === "AbortError") return;
    if (error.status === 401) signOut(errorMessage(error));
    else showStatus(byId("status"), errorMessage(error), true);
  }

  async function allPages(path, query, options) {
    const items = [];
    let offset = 0;
    do {
      const page = await api(path, {...query, limit: 100, offset}, options);
      items.push(...page.items);
      if (page.next_offset != null && (!Number.isSafeInteger(page.next_offset) || page.next_offset <= offset)) {
        throw new Error("Invalid dashboard page cursor");
      }
      offset = page.next_offset;
    } while (offset !== null && offset !== undefined);
    return items;
  }

  function overview(ctx) {
    ctx.overview ??= api("/v1/overview", ctx.query, ctx);
    return ctx.overview;
  }

  function workspace(ctx) {
    ctx.workspace ??= api("/v1/workspace", ctx.query, ctx);
    return ctx.workspace;
  }

  function select(items, placeholder, title = display) {
    const control = element("select");
    const prompt = element("option", placeholder);
    prompt.value = "";
    control.append(prompt, ...items.map((item, index) => {
      const option = element("option", title(item));
      option.value = String(index);
      return option;
    }));
    control.disabled = !items.length;
    return control;
  }

  function field(label, control) {
    return append(element("label"), document.createTextNode(label), control);
  }

  function jsonText(value) {
    return JSON.stringify(value, null, 2);
  }

  function jsonViewer(value) {
    return element("pre", jsonText(value), "json");
  }

  function liveStatus() {
    const status = element("p", null, "notice");
    status.setAttribute("role", "status");
    status.hidden = true;
    return status;
  }

  function scopedSubmissions(collection, project) {
    return [...collection.values()].filter(({scope}) =>
      scope.project_id === project.project_id && scope.project_version === project.version).reverse();
  }

  function copyIdentity(id, label, status) {
    return button("Copy " + label, async () => {
      try {
        await navigator.clipboard.writeText(id);
        showStatus(status, label + " copied.");
      } catch {
        showStatus(status, "Select and copy " + id + ".", true);
      }
    });
  }

  function updateSubmission(entry, stage, message = "") {
    entry.stage = stage;
    entry.message = message;
    submissionEvents.dispatchEvent(new Event(entry.type));
  }

  function showSessionIdentities(ctx, target, collection, type, label) {
    const entries = scopedSubmissions(collection, ctx.project).filter((entry) => entry.type === type);
    if (ctx.signal.aborted || !entries.length) return;
    const status = liveStatus();
    target.replaceChildren(panel("Session submissions", table([label, "State", "Copy"], entries.map((entry) =>
      [entry.id, badge(entry.stage), copyIdentity(entry.id, label, status)]), ""), status));
  }

  function editor(value = "", rows = 10) {
    const input = element("textarea");
    input.value = value;
    input.rows = rows;
    input.spellcheck = false;
    input.autocomplete = "off";
    input.autocapitalize = "off";
    return input;
  }

  function isOwner() {
    return state.info?.role === "owner";
  }

  function canOperate() {
    return ["operator", "owner"].includes(state.info?.role);
  }

  function canExecute() {
    return ["execute", "operator", "owner"].includes(state.info?.role);
  }

  function configureAction({ctx, title, initial, endpoint, check, prepare, consequence, saved, summarize}) {
    const input = editor(jsonText(initial));
    const status = liveStatus();
    const review = element("div", null, "review");
    let edits = 0;
    input.addEventListener("input", () => {
      edits += 1;
      review.replaceChildren();
      showStatus(status);
    });
    const inspect = button("Review configuration", async () => {
      review.replaceChildren();
      const invalid = detail.querySelector("input:invalid, select:invalid");
      if (invalid) {
        invalid.reportValidity();
        return;
      }
      let draft;
      try {
        draft = JSON.parse(input.value);
        if (!draft || Array.isArray(draft) || typeof draft !== "object") throw new Error("Enter a JSON object.");
        const issue = check(draft);
        if (issue) throw new Error(issue);
      } catch (error) {
        showStatus(status, error instanceof SyntaxError ? "Enter valid JSON." : error.message, true);
        return;
      }
      showStatus(status);
      if (prepare) {
        const original = edits;
        inspect.disabled = true;
        try {
          draft = await prepare(draft);
          if (ctx.signal.aborted || edits !== original) return;
        } catch (error) {
          if (!ctx.signal.aborted) {
            if (error.status === 401) return reportError(error);
            showStatus(status, errorMessage(error), true);
          }
          return;
        } finally {
          inspect.disabled = false;
        }
      }
      const submit = button("Confirm " + title.toLowerCase(), async () => {
        if (!window.confirm(consequence)) return;
        input.disabled = inspect.disabled = submit.disabled = true;
        try {
          const route = typeof endpoint === "function" ? endpoint(draft) : endpoint;
          const result = await api(route, {}, {...ctx, method: "POST", body: draft});
          if (ctx.signal.aborted) return;
          showStatus(status, "Saved.");
          await saved(result);
        } catch (error) {
          if (ctx.signal.aborted) return;
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
          input.disabled = inspect.disabled = submit.disabled = false;
        }
      }, "button primary");
      const exact = summarize
        ? append(element("details", null, "drawer"), element("summary", "Exact registration payload"), jsonViewer(draft))
        : jsonViewer(draft);
      review.append(element("h3", summarize ? "Confirm registration" : "Confirm exact payload"), ...(summarize ? [summarize(draft)] : []), exact, submit);
    }, "button");
    const detail = append(element("details", null, "drawer"), element("summary", title),
      field("Configuration JSON", input), status, append(element("div", null, "actions"), inspect), review);
    return {detail, input};
  }

  function editDraft(input, edit) {
    const value = edit(JSON.parse(input.value));
    input.value = jsonText(value);
    input.dispatchEvent(new Event("input"));
  }

  function guidedConfiguration(action, description, specs) {
    const status = liveStatus();
    const fields = element("div", null, "fields guided-fields");
    const advanced = append(element("details", null, "drawer advanced-config"),
      element("summary", "Advanced configuration JSON"));
    const jsonLabel = action.input.parentElement;
    jsonLabel.replaceWith(advanced);
    advanced.before(element("p", description, "subhead"), fields, status);
    advanced.append(jsonLabel);

    const groups = new Map();
    const controls = specs.map(({label, path, kind = "text", choices, hint, group, unit, nullable = false}) => {
      const control = kind === "multiline" ? editor("", 4) : element(choices ? "select" : "input");
      control.dataset.configField = path;
      if (choices) {
        for (const [value, text] of choices) {
          const option = element("option", text);
          option.value = value;
          control.append(option);
        }
      } else if (kind !== "multiline") {
        control.type = kind === "boolean" ? "checkbox" : kind === "integer" ? "number" : kind === "date" ? "datetime-local" : "text";
        if (kind === "integer") {
          control.min = "0";
          control.step = "1";
        }
        if (kind === "money") Object.assign(control, {inputMode: "decimal", placeholder: nullable ? "Leave empty if not offered" : "0.10", autocomplete: "off"});
      }
      const node = field(label, control);
      if (unit || kind === "money") {
        const row = append(element("span", null, "control-row"), control, element("span", unit ?? "USD", "control-unit"));
        node.append(row);
      }
      if (kind === "date") node.append(element("span", "Time zone: " + localTimeZone + " · stored as UTC", "field-hint"));
      if (kind === "money") node.append(element("span", "Exact decimal; no rounding is applied.", "field-hint"));
      if (hint) node.append(element("span", hint, "subhead"));
      if (group && !groups.has(group)) {
        const container = element("div", null, "fields guided-fields");
        groups.set(group, container);
        advanced.before(append(element("fieldset", null, "study-fields"), element("legend", group), container));
      }
      (groups.get(group) ?? fields).append(node);
      const keys = path.split(".");
      control.addEventListener("change", () => {
        try {
          editDraft(action.input, draft => {
            const parent = keys.slice(0, -1).reduce((value, key) => {
              if (value[key] === null || value[key] === undefined) value[key] = {};
              return value[key];
            }, draft);
            const value = control.value.trim();
            parent[keys.at(-1)] = {
              boolean: () => control.checked,
              integer: () => value === "" ? null : Number(value),
              ratio: () => value === "" ? null : Number(value),
              flag: () => value === "" ? null : value === "true",
              list: () => value.split(",").map(item => item.trim()).filter(Boolean),
              date: () => {
                if (value === "") return "";
                const date = new Date(value);
                if (Number.isNaN(date.getTime())) throw new Error("invalid date");
                return date.toISOString();
              },
              money: () => {
                if (value === "") return nullable ? null : "";
                if (!/^\d+(\.\d{1,18})?$/.test(value)) throw new Error("invalid amount");
                return value;
              },
              reference: () => value === "" ? null : JSON.parse(value),
              nullable: () => value || null,
            }[kind]?.() ?? (["text", "multiline"].includes(kind) ? value : null);
            return draft;
          });
          control.setCustomValidity("");
          showStatus(status);
        } catch {
          const problem = kind === "money" ? label + ": use a nonnegative decimal such as 0.10." :
            kind === "date" ? label + ": choose a valid date and time." : label + ": check this value or repair the advanced configuration.";
          control.setCustomValidity(problem);
          showStatus(status, problem, true);
        }
      });
      return {control, keys, kind};
    });

    function syncFields() {
      let draft;
      try {
        draft = JSON.parse(action.input.value);
      } catch {
        return;
      }
      for (const {control, keys, kind} of controls) {
        const value = keys.reduce((item, key) => item?.[key], draft);
        if (kind === "boolean") control.checked = value === true;
        else if (kind === "date") control.value = value ? localInputValue(value) : "";
        else if (kind === "money") control.value = value === null || value === undefined ? "" : plainDecimal(value);
        else control.value = Array.isArray(value) ? value.join(", ") :
          kind === "reference" && value ? JSON.stringify(value) : value ?? "";
      }
    }
    action.input.addEventListener("input", syncFields);
    syncFields();
    if (!fields.childElementCount) fields.remove();
    return advanced;
  }

  const connectionFields = [
    {label: "Provider", path: "provider", choices: [
      ["openai", "OpenAI"], ["anthropic", "Anthropic"], ["gemini", "Google Gemini"], ["mistral", "Mistral"],
    ]},
    {label: "Connection identity", path: "ref.identity"},
    {label: "Connection name", path: "display_name"},
    {label: "Credential identity", path: "credential.identity"},
    {label: "Permitted model IDs", path: "allowed_models", kind: "list", hint: "Use exact identities from the provider catalogue."},
    {label: "Maximum lifetime requests", path: "limits.max_requests", kind: "integer"},
    {label: "Maximum lifetime cost", path: "limits.max_cost_usd", kind: "money"},
    {label: "Maximum input tokens per call", path: "limits.max_input_tokens", kind: "integer", unit: "tokens"},
    {label: "Maximum output tokens per call", path: "limits.max_output_tokens", kind: "integer", unit: "tokens"},
    {label: "Call timeout", path: "limits.timeout_seconds", kind: "integer", unit: "seconds", hint: "A deadline for one call, not a latency measurement."},
  ];


  function connectionProjectChoices(action) {
    const ids = [...new Set(state.projects.map(project => project.project_id))];
    const group = element("fieldset", null, "study-fields");
    group.append(element("legend", "Permitted projects"));
    const controls = ids.map(id => {
      const control = element("input");
      control.type = "checkbox";
      control.addEventListener("change", () => {
        try {
          editDraft(action.input, draft => {
            const projects = Array.isArray(draft.projects) ? draft.projects : [];
            return {...draft, projects: control.checked ? [...new Set([...projects, id])] : projects.filter(value => value !== id)};
          });
        } catch {
          sync();
          control.setCustomValidity("Correct the advanced configuration before changing projects.");
          control.reportValidity();
        }
      });
      group.append(checkField(id, control));
      return {id, control};
    });
    function sync() {
      try {
        const {projects} = JSON.parse(action.input.value);
        if (!Array.isArray(projects)) return;
        for (const {id, control} of controls) {
          control.setCustomValidity("");
          control.checked = projects.includes(id);
        }
      } catch {
        // Keep the last valid selection while Advanced Details are being edited.
      }
    }
    action.input.addEventListener("input", sync);
    sync();
    return group;
  }

  function connectionReview(item) {
    return metadata([
      ["Connection", versioned(item.ref.identity, item.ref.revision)], ["Provider", item.provider],
      ["Credential", versioned(item.credential.identity, item.credential.revision)],
      ["Permitted projects", item.projects.join(", ")], ["Permitted models", item.allowed_models.join(", ")],
      ["Maximum lifetime spend", money(item.limits.max_cost_usd)],
      ["Maximum lifetime requests", item.limits.max_requests], ["State", item.enabled ? "Enabled" : "Disabled"],
    ]);
  }

  function registrationTemplates(ctx, draft, endpoint, name, copy, accepted = () => true) {
    const source = select(state.projects, "Choose a source project version", (item) => versioned(item.project_id, item.version));
    const examples = element("div");
    const status = liveStatus();
    let selection = 0;
    source.addEventListener("change", async () => {
      const attempt = ++selection;
      const project = selectValue(source, state.projects);
      examples.replaceChildren();
      showStatus(status);
      if (!project) return;
      try {
        const items = (await allPages(endpoint, scopeParams(project), ctx)).filter(accepted);
        if (ctx.signal.aborted || selection !== attempt) return;
        const picker = select(items, "Choose a definition", name);
        picker.addEventListener("change", () => {
          const definition = selectValue(picker, items);
          if (!definition) return;
          draft.input.value = jsonText(copy(definition));
          draft.input.dispatchEvent(new Event("input"));
        });
        examples.append(items.length ? field("Copy template", picker) : empty("This source has no compatible templates."));
      } catch (error) {
        if (!ctx.signal.aborted && selection === attempt) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
        }
      }
    });
    return append(element("div", null, "fields filters"), field("Template source", source), examples, status);
  }

  function selectValue(control, items) {
    return control.value === "" ? undefined : items[Number(control.value)];
  }


  function rememberedProject() {
    try {
      const value = JSON.parse(sessionStorage.getItem("aolab-project"));
      return typeof value?.project_id === "string" && Number.isSafeInteger(value.version) && value.version > 0 ? value : null;
    } catch { return null; }
  }

  function rememberProject(project) {
    try {
      if (project) sessionStorage.setItem("aolab-project", JSON.stringify({project_id: project.project_id, version: project.version}));
      else sessionStorage.removeItem("aolab-project");
    } catch {
      // The current selection remains available for the lifetime of the page.
    }
  }

  function refreshProjects(preferred = state.project, options = {}) {
    return allPages("/v1/projects", {}, options).then((projects) => {
      if (options.signal?.aborted) return;
      state.projects = projects;
      state.project = projects.find((project) => project.project_id === preferred?.project_id && project.version === preferred?.version) ?? projects[0] ?? null;
      projectPicker.replaceChildren(element("option", "No project selected"));
      if (projects.length) {
        projectPicker.replaceChildren(...projects.map((project, index) => {
          const option = element("option", versioned(project.project_id, project.version));
          option.value = String(index);
          return option;
        }));
        projectPicker.value = String(projects.indexOf(state.project));
      }
      projectPicker.disabled = !projects.length;
      rememberProject(state.project);
    });
  }

  function applicationTable(activity) {
    return table(["Provider / model", "Executions", "Known calls", "Measured USD", "Open USD", "Uncertain USD"], activity.map((row) => [
      row.provider_id + " / " + row.model_id + (row.connection_id ? " · " + row.connection_id : "") +
        (row.provider_id === "offline-fixture" ? " (synthetic)" : ""),
      row.requests,
      row.unknown_calls === row.requests ? "Unknown" : row.model_calls + (row.unknown_calls ? " (" + row.unknown_calls + " unknown)" : ""),
      row.unknown_cost === row.requests ? "Unknown" : money(row.cost_usd) + (row.unknown_cost ? " (" + row.unknown_cost + " unknown)" : ""),
      money(row.open_reservations_usd), money(row.uncertain_reservations_usd),
    ]), "No application executions have been recorded.");
  }

  let overviewTarget = null;
  let workstationStatus = null;

  function openFromOverview(view, ctx, item) {
    overviewTarget = {view, project: ctx.project, item};
    navigate(view);
  }

  function takeOverviewTarget(ctx, view) {
    const target = overviewTarget;
    if (!target || target.view !== view || target.project !== ctx.project) return null;
    overviewTarget = null;
    return target.item;
  }

  async function providerSummary(ctx) {
    if (!isOwner() || state.info.project_ids.length ||
        !(workstationStatus?.discovery_configured || workstationStatus?.inference_configured || workstationStatus?.mode === "offline")) return null;
    try {
      const records = await api("/v1/provider-connections", {}, ctx);
      const connections = [...new Map(records.map(row => [row.ref.identity, row])).values()]
        .filter(row => row.projects.includes(ctx.project.project_id));
      const models = await Promise.all(connections.filter(row => row.enabled).map(async (row) => {
        const profiles = await api("/v1/provider-models", {connection_id: row.ref.identity}, ctx);
        return [...new Map(profiles.map(item => [item.ref.identity, item])).values()]
          .filter(item => item.enabled && row.allowed_models.includes(item.requested_model)).length;
      }));
      return {
        providers: new Set(connections.map(row => row.provider)).size,
        enabledProfiles: models.reduce((total, count) => total + count, 0),
      };
    } catch (error) {
      if (error.status === 401) throw error;
      return null;
    }
  }

  // Exact sums of decimal strings; null when no value is known.
  function decimalSum(values) {
    const known = values.map(parseDecimal).filter(value => value !== null);
    return known.length ? formatDecimal(known.reduce((total, value) => total + value, 0n)) : null;
  }
  // Research totals per evidence kind, so synthetic and measured numbers never mix.
  function researchTotals(entries) {
    const groups = new Map();
    for (const entry of entries.filter(item => item.report_available)) {
      const key = entry.evidence ?? "unverified";
      const group = groups.get(key) ?? {evidence: key, runs: 0, requests: 0, unknownRequests: 0, costs: [], uncertain: []};
      group.runs += 1;
      if (number(entry.requests) === null) group.unknownRequests += 1; else group.requests += Number(entry.requests);
      if (entry.measured_cost_usd !== null && entry.measured_cost_usd !== undefined) group.costs.push(entry.measured_cost_usd);
      if (entry.uncertain_usd !== null && entry.uncertain_usd !== undefined) group.uncertain.push(entry.uncertain_usd);
      groups.set(key, group);
    }
    return [...groups.values()].map(group => ({...group, cost: decimalSum(group.costs), uncertainCost: decimalSum(group.uncertain)}));
  }
  function kindCounts(entries) {
    const names = {optimization: ["optimization", "optimizations"], study: ["study", "studies"], "held-out": ["held-out evaluation", "held-out evaluations"]};
    return Object.entries(names).map(([kind, [one, many]]) => {
      const count = entries.filter(item => item.kind === kind).length;
      return count + " " + (count === 1 ? one : many);
    }).join(" · ");
  }
  const evidenceShort = {"synthetic-fixture": "synthetic", "measured-provider": "measured", unverified: "unverified"};
  function researchTable(entries, {limit = null, open = true} = {}) {
    const rows = (limit ? entries.slice(0, limit) : entries).map(entry => [
      append(element("span"), element("strong", researchKinds[entry.kind] ?? entry.kind), element("br"), shortId(entry.record_id)),
      outcomeBadge(entry), evidenceBadge(entry.evidence), entryModels(entry),
      entry.requests === null || entry.requests === undefined ? "Not reported" : String(entry.requests),
      dateTime(entry.updated_at),
      ...(open ? [entry.report_available ? button("Open report", () => openResearch(entry)) : element("span", "No report yet", "muted")] : []),
    ]);
    return table(["Research", "Outcome", "Evidence", "Model", "Requests", "Updated", ...(open ? [""] : [])], rows, "No research has been recorded in this project revision yet.");
  }

  // Long generated IDs stay complete for search and copy; only the display is shortened.
  function shortId(id) {
    const text = String(id ?? "");
    const node = element("span", text.length > 26 ? text.slice(0, 14) + "…" + text.slice(-8) : text, "codes muted");
    node.title = text;
    node.setAttribute("aria-label", text);
    return node;
  }
  function refText(value) {
    if (value === null || value === undefined || value === "") return "Not recorded";
    if (typeof value === "string") return value;
    const identity = value.identity ?? value.asset_id ?? value.dataset_id ?? value.strategy_id;
    const revision = value.revision ?? value.version;
    return identity ? versioned(identity, revision) : JSON.stringify(value);
  }
  function splitLabel(split) {
    return split === "evaluation" ? "Held-out (evaluation)" : split === "development" ? "Development" : "Not recorded";
  }
  function entryStrategies(entry, roles = ["baseline", "candidate"]) {
    return (entry.strategies ?? []).filter(row => roles.includes(row.role)).map(row => versioned(row.strategy_id, row.version)).join(", ") || "Not recorded";
  }
  function tokenText(value) {
    return value === null || value === undefined ? "Not reported" : Number(value).toLocaleString();
  }
  // One detail view of a research record: the derived projection, never the report itself.
  function researchDetail(entry) {
    const arm = (name, value) => value ? [[name + " accuracy", number(value.quality) === null ? "Not observed" : percent(value.quality)],
      [name + " reliability", number(value.reliability) === null ? "Not observed" : percent(value.reliability)],
      [name + " tokens (input · output · total)", [value.input_tokens, value.output_tokens, value.total_tokens].map(tokenText).join(" · ")],
      [name + " cost", value.cost_usd === null || value.cost_usd === undefined ? "Not reported" : money(value.cost_usd)],
      [name + " cases evaluated", value.cases_evaluated === undefined ? "Not recorded" : value.cases_evaluated + " of " + value.cases_planned]] : [];
    return panel(researchKinds[entry.kind] + " " + entry.record_id,
      headline(outcomeBadge(entry), evidenceBadge(entry.evidence),
        element("span", entry.integrity === "verified" ? "Report digest verified" : entry.report_available ? "Report " + display(entry.integrity, "recorded") : "No report yet", "muted")),
      metadata([
        ["Project revision", versioned(entry.project?.project_id ?? entry.project_id, entry.project?.project_version ?? entry.project_version)],
        ["Dataset origin", datasetOriginText(entry.dataset_origin, entry.dataset_source)],
        ["Status", entry.status], ["Updated", dateTime(entry.updated_at)],
        ["Split", splitLabel(entry.split)], ["Suite", refText(entry.suite)], ["Dataset", refText(entry.dataset)], ["Evaluator", refText(entry.evaluator)],
        ["Strategies", entryStrategies(entry)], ["Generator", entryStrategies(entry, ["generator"])], ["Models", entryModels(entry)],
        ...(entry.related_optimization_id ? [["Optimization", entry.related_optimization_id]] : []),
        ...(entry.candidate_id ? [["Candidate", entry.candidate_id]] : []),
        ...(entry.diagnosis_outcome ? [["Diagnosis", diagnosisOutcomes[entry.diagnosis_outcome]?.[0] ?? entry.diagnosis_outcome]] : []),
        ["Requests", entry.requests ?? "Not reported"], ["Model calls", entry.model_calls ?? "Not reported"],
        ["Measured cost", entry.measured_cost_usd === null || entry.measured_cost_usd === undefined ? "Not reported" : money(entry.measured_cost_usd)],
        ["Uncertain reservations", entry.uncertain_usd === null || entry.uncertain_usd === undefined ? "Not stated in the report" : money(entry.uncertain_usd)],
        ...(entry.accounted_cost_usd ? [["Ledger-accounted cost", money(entry.accounted_cost_usd) + " (keeps any unresolved reservation)"]] : []),
        ...(entry.generation ? [["Generation overhead", (entry.generation.requests ?? "?") + " requests · " + money(entry.generation.cost_usd) + " · " + tokenText(entry.generation.total_tokens) + " tokens"]] : []),
        ...arm("Baseline", entry.baseline), ...arm(entry.candidate_basis === "best-evaluated" ? "Best evaluated candidate (not recommended)" : "Candidate", entry.candidate),
      ]),
      element("p", "A derived summary of the verified report. The report itself stays immutable; open it for the full evidence, provenance and limitations.", "subhead"),
      append(element("div", null, "actions"), entry.report_available ? button("Open authoritative report", () => openResearch(entry), "button primary") :
        element("span", "The report appears when the run completes.", "muted")));
  }

  async function loadOverview(ctx) {
    const action = (label, route, primary = false) => button(label, () => navigate(route),
      primary ? "button primary" : "button");
    if (!ctx.project) {
      scoped(ctx, "overview")?.replaceChildren(append(element("section", null, "hero"),
        element("p", "Research workspace", "eyebrow"), element("h2", "Start a workspace"),
        element("p", "A research project defines what you test: its task, the models and strategies it may use, and its spending limits. The guided journey creates one in verified steps.", "lede"),
        append(element("div", null, "actions"),
          ...(isOwner() && !state.info.project_ids.length ? [action("Start a research project", "setup", true)] : []),
          action("Open Projects", "projects", !isOwner()))));
      return;
    }
    const [view, readiness, work, evidence, providers, receipts, worker, history, suites] = await Promise.all([
      overview(ctx),
      api("/ready", {}, ctx).catch(() => null),
      workspace(ctx),
      allPages("/v1/evidence", ctx.query, ctx),
      providerSummary(ctx),
      canExecute() ? api("/v1/decision-receipts", ctx.query, ctx).catch((error) => {
        if (error.status === 401) throw error;
        return null;
      }) : null,
      api("/v1/worker-status", {}, ctx).catch(() => null),
      researchHistory(ctx),
      api("/v1/provider-studies/suites", ctx.query, ctx).catch(() => null),
    ]);
    const target = scoped(ctx, "overview");
    if (!target) return;
    const entries = history ?? [];
    const completed = entries.filter(item => item.report_available);
    const latest = completed[0];
    const projectSuites = (suites ?? []).filter(suite => suite.scope.project_version === ctx.project.version);
    const providerReady = Boolean(providers?.enabledProfiles);
    const heldOut = completed.filter(item => item.kind === "held-out");
    const awaitingHeldOut = completed.find(item => item.kind === "optimization" && item.diagnosis_outcome === "recommended-awaiting-held-out");
    // One obvious next action for the current research state.
    const primary = !providerReady && providers ? ["Configure a provider", "providers"] :
      !projectSuites.length ? ["Prepare research assets", isOwner() ? "setup" : "datasets"] :
      awaitingHeldOut ? ["Run the held-out evaluation", null] :
      !completed.length ? ["Start an optimization", "optimizer"] : ["Review the latest result", null];
    const primaryButton = button(primary[0], () => primary[1] ? navigate(primary[1]) : openResearch(awaitingHeldOut ?? latest), "button primary");
    const secondary = [
      ...(isOwner() && !state.info.project_ids.length ? [action("Start a research project", "setup")] : []),
      ...(completed.length && primary[0] !== "Start an optimization" && canOperate() && projectSuites.length ? [action("New optimization", "optimizer")] : []),
      ...(canOperate() && projectSuites.length ? [action("Compare strategies", "jobs")] : []),
      action("Research history", "evidence"),
    ];
    const headline = !completed.length ? (projectSuites.length ? "Ready for your first experiment" : "Set up your research assets") :
      awaitingHeldOut ? "A recommendation is waiting for independent confirmation" :
      latest ? (researchKinds[latest.kind] ?? "Research") + " " + (researchOutcomes[latest.outcome]?.[0] ?? "recorded").toLowerCase() : "Research recorded";
    const lede = !completed.length ? (projectSuites.length ?
      "A development suite is linked. Run an optimization to let a generation model propose improvements, or compare strategies you already registered." :
      "Publish a dataset and an evaluator, link them as a development suite, then register a baseline strategy. The guided journey checks each step.") :
      awaitingHeldOut ? "The optimizer recommended a candidate on development cases. Confirm it on held-out cases before relying on it; held-out evaluation needs its own approval." :
      "Latest: " + latest.record_id + " · " + dateTime(latest.updated_at) + ". Open the report to see what changed and what to do next.";
    const totals = researchTotals(entries);
    const totalText = (field) => totals.length ? totals.map(group => (field === "cost" ? money(group.cost) : String(group.requests) + (group.unknownRequests ? "+" : "")) + " " + evidenceShort[group.evidence]).join(" · ") : "None yet";
    const hero = append(element("section", null, "hero"),
      element("p", "Research workspace", "eyebrow"), element("h2", headline), element("p", lede, "lede"),
      append(element("div", null, "actions"), primaryButton, ...secondary),
      kpis([
        ["Completed research runs", history ? String(completed.length) : "Unavailable", history ? kindCounts(completed) : "This host does not report research history"],
        ["Independent evaluations", history ? String(heldOut.length) : "—", heldOut.length ? heldOut.filter(item => item.outcome === "supported").length + " supported" : "None yet"],
        ["Research requests", history ? totalText("requests") : "—", "Approved study, optimization and held-out requests"],
        ["Research cost", history ? totalText("cost") : "—", totals.some(group => group.uncertainCost) ? "Includes uncertain amounts; see Analytics" : "Accounted by the ledger"],
        ["Provider readiness", providers ? (providerReady ? "Ready" : "Not ready") : "Unknown", providers ? providers.enabledProfiles + " enabled model profile" + (providers.enabledProfiles === 1 ? "" : "s") : ""],
      ]));
    const recentResearch = history ? panel("Recent research",
      element("p", "Studies, optimizations and held-out evaluations in this project revision, newest first. Each opens its authoritative report.", "subhead"),
      researchTable(entries, {limit: 6})) : panel("Recent experiments",
      table(["Experiment or job", "Lifecycle", "Updated"], work.recent_jobs.map(item => [
        button(item.submission.job_id, () => openFromOverview("jobs", ctx, item.submission.job_id)), badge(item.status), dateTime(item.updated_at),
      ]), "No research jobs in this revision yet."));
    const journey = [
      ["Connect a provider and verify a model", providerReady, "providers"],
      ["Publish a dataset and an evaluator, then link a development suite", projectSuites.length > 0, "datasets"],
      ["Run an optimization or a strategy comparison", completed.some(item => item.kind !== "held-out"), "optimizer"],
      ["Confirm a recommendation on held-out cases", heldOut.length > 0, "optimizer"],
      ["Review results, trade-offs and accounting", null, "analytics"],
    ];
    const next = panel("Research journey",
      append(element("ol", null, "journey-list"), ...journey.map(([label, done, route]) => {
        const item = append(element("li"), button(label, () => navigate(route), "link-button"),
          done === null ? "" : element("span", done ? "Done" : "To do", done ? "chip good" : "chip"));
        if (done) item.className = "done";
        return item;
      })),
      element("p", "Fixture profiles use scripted providers. Their numbers prove orchestration and accounting, not model performance.", "subhead"));
    const operations = append(element("details", null, "drawer"), element("summary", "Environment and limits"), metadata([
      ["API readiness", readiness?.status === "ready" ? "Ready" : "Unavailable"],
      ["Worker", {recent: "Recent heartbeat", stale: "Heartbeat stale", unknown: "No heartbeat observed"}[worker?.state] ?? "Unknown"],
      ["Last job claimed in this project", work.last_worker_activity ? dateTime(work.last_worker_activity) : "No job claimed yet"],
      ["Registered providers in project", providers?.providers],
      ["Enabled profiles on enabled connections", providers?.enabledProfiles],
      ["Project request ceiling", ctx.project.limits.max_requests],
      ["Project cost ceiling", money(ctx.project.limits.max_cost_usd)],
    ]), element("p", "Ceilings are configuration. Preflight checks remaining capacity against the current ledger.", "subhead"));
    next.append(operations);
    const recent = receipts ? table(["Request", "State", "Updated"], receipts.map(item => [
      button(item.request_id, () => openFromOverview("decisions", ctx, item)), badge(item.state), dateTime(item.updated_at),
    ]), "No execution receipts are visible in this project revision.") : empty("Receipt activity is unavailable for this session.");
    const application = panel("Application activity",
      element("p", "Runtime executions served through authorized grants. Research requests are counted in the research summary above, never here.", "subhead"),
      element("h3", "Application accounting"), applicationTable(work.application),
      element("h3", "Recent decision receipts"), recent);
    const legacy = evidence.length ? [panel("Legacy experiment evidence",
      element("p", "Records from offline benchmark experiments. Provider research is listed under Recent research.", "subhead"),
      graph("Evidence by outcome", ["PASS", "FAIL", "INCONCLUSIVE"].map(name => [name, view.outcomes?.[name]])),
      table(["Provenance", "PASS", "FAIL", "INCONCLUSIVE"], [...new Set(evidence.map(item => item.source))].map(source => [
        badge(source), ...["PASS", "FAIL", "INCONCLUSIVE"].map(outcome => evidence.filter(item => item.source === source && item.outcome === outcome).length),
      ]), ""))] : [];
    target.replaceChildren(hero, recentResearch, append(element("div", null, "split"), next, application), ...legacy);
  }

  async function loadPlayground(ctx) {
    const [work, tasks, bindings, strategies, eligibility] = await Promise.all([
      workspace(ctx), allPages("/v1/tasks", ctx.query, ctx),
      api("/v1/research-assets/prompt-bindings", ctx.query, ctx),
      allPages("/v1/strategies", ctx.query, ctx),
      allPages("/v1/runtime-strategies", ctx.query, ctx),
    ]).catch((error) => {
      showSessionIdentities(ctx, byId("playground"), executionSubmissions, "execution", "request ID");
      throw error;
    });
    const target = scoped(ctx, "playground");
    if (!target) return;
    ctx.tasks = tasks;
    if (!canExecute()) {
      target.replaceChildren(panel("Application execution", empty("An owner, operator, or execution key is required to preview and execute here.")));
      return;
    }
    const supported = tasks.filter((task) => [task.input_contract_id, task.output_contract_id].every((id) => work.contract_ids.includes(id)));
    const taskPicker = select(supported, "Choose a task", ({scope}) => versioned(scope.task_id, scope.task_version));
    const grantPicker = select([], "Choose an authorization");
    grantPicker.id = "playground-runtime-authorization";
    const routePicker = select([], "All grants with an eligible strategy");
    routePicker.id = "playground-authorization-route";
    const requestInput = editor("", 8);
    requestInput.id = "playground-request-json";
    const requestDetails = append(element("details", null, "drawer"),
      element("summary", "Advanced input JSON"), field("Input JSON", requestInput));
    const documentInput = editor("", 6);
    documentInput.id = "playground-document";
    const providerInput = editor("", 6);
    providerInput.id = "playground-provider-input";
    const providerForm = field("User input sent to the provider", providerInput);
    providerForm.hidden = true;
    const grantStatus = element("div");
    const noGrant = empty("No usable authorization is available. The list shows expired or blocked grants and why they cannot be used.");
    const authorization = element("div");
    const strategyContext = element("div");
    let availableGrants = work.execution_authorizations;
    const documentForm = append(element("details", null, "drawer"),
      element("summary", "Enter a CV as plain text"), field("CV document", documentInput));
    documentForm.hidden = true;
    const structured = element("div");
    const outcome = element("div");
    const preview = element("div");
    const receiptTarget = element("div");
    const status = liveStatus();
    const entries = () => scopedSubmissions(executionSubmissions, ctx.project);
    let selectedId = entries()[0]?.id;
    let grants = [];
    let routes = [];
    let taskGrants = [];
    let validating = false;
    const fixture = button("Load fictional CV", () => {
      documentInput.value = "Name: Rowan Vale\nCurrent role: Operations Analyst\nSkills: Python, SQL, Process Mapping\nExperience: Built a fictional shipping forecast for Pebble Harbor.";
      documentInput.dispatchEvent(new Event("input"));
      documentInput.focus();
    });
    fixture.hidden = true;

    function updateControls() {
      const pending = entries().some((entry) => ["sending", "uncertain"].includes(entry.stage));
      taskPicker.disabled = validating || pending || !supported.length;
      grantPicker.disabled = validating || pending || !grants.length;
      routePicker.disabled = validating || pending || !routes.length;
      requestInput.disabled = documentInput.disabled = providerInput.disabled =
        fixture.disabled = validating || pending;
      previewButton.disabled = validating || pending || !taskPicker.value || !grantPicker.value ||
        grantPicker.selectedOptions[0]?.disabled || !requestInput.value.trim();
    }

    function invalidate() {
      for (const entry of entries()) if (entry.stage === "reviewed") executionSubmissions.delete(entry.id);
      selectedId = entries()[0]?.id;
      outcome.replaceChildren();
      receiptTarget.replaceChildren();
      showStatus(status);
      renderReview();
    }

    const previewButton = button("Validate and preview", async () => {
      const task = selectValue(taskPicker, supported);
      const grant = selectValue(grantPicker, grants)?.authorization;
      if (!task || !grant || grantPicker.selectedOptions[0].disabled) return;
      const input = requestInput.value;
      try {
        JSON.parse(input);
      } catch {
        requestDetails.open = true;
        showStatus(status, "Enter valid JSON before previewing.", true);
        return;
      }
      invalidate();
      const expires = Math.min(Date.now() + 120_000, Date.parse(grant.expires_at));
      const id = "ui-" + crypto.randomUUID();
      const scope = task.scope;
      const authorizationId = grant.authorization_id;
      const envelope = JSON.stringify({scope, request_id: id, deadline: new Date(expires).toISOString()});
      // Forward the original input JSON to the strict server JSON parser.
      const body = '{"authorization_id":' + JSON.stringify(authorizationId) +
        ',"request":' + envelope.slice(0, -1) + ',"input":' + input + "}}";
      validating = true;
      updateControls();
      showStatus(status, "Validating the contract and previewing the decision…");
      try {
        const review = await api("/v1/decisions/review", {}, {...ctx, method: "POST", rawJson: body});
        if (ctx.signal.aborted) return;
        if (!review.reviewed_decision_sha256) {
          const reasons = review.decision.reasons;
          const refusal = reasons.includes("invalid-input") ? "The task input did not pass its installed contract." :
            reasons.includes("input-limit") ? "The input exceeds the project size ceiling." :
            reasons.includes("no-permitted-strategy") ?
              "The grant has no binding the runtime can select for this task. Review the current baseline or eligible deployment, then choose or prepare a grant." :
              "The server declined to select an executable strategy.";
          showStatus(status, refusal, true);
          preview.replaceChildren(panel("Decision unavailable", list(reasons, "No decision reasons were recorded.")));
          return;
        }
        const rawJson = body.slice(0, -1) + ',"reviewed_decision_sha256":' + JSON.stringify(review.reviewed_decision_sha256) + "}";
        const entry = {id, scope, authorizationId, expires, review, input, rawJson, type: "execution"};
        executionSubmissions.set(id, entry);
        selectedId = id;
        updateSubmission(entry, "reviewed", "Input contract passed.");
      } catch (error) {
        if (!ctx.signal.aborted) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
        }
      } finally {
        validating = false;
        if (!ctx.signal.aborted) updateControls();
      }
    }, "button primary");

    async function submit(entry) {
      const retry = entry.stage === "uncertain";
      if (!retry && (entry.stage !== "reviewed" || Date.now() >= entry.expires)) {
        showStatus(status, "Preview again to obtain a current deadline.", true);
        return;
      }
      if (!window.confirm((retry ? "Retry the exact request " : "Execute reviewed request ") + entry.id +
        " with authorization " + entry.authorizationId + "?")) return;
      const session = state.session;
      updateSubmission(entry, "sending", "Submitting the reviewed request…");
      try {
        const result = await api("/v1/executions", {}, {method: "POST", rawJson: entry.rawJson,
          signal: AbortSignal.any([session.signal, AbortSignal.timeout(130_000)])});
        if (session.signal.aborted) return;
        const changed = result.error_code === "reviewed-decision-changed";
        const message = changed ? "The decision changed. A fresh preview is required." :
          result.capacity?.length ? errorMessage(result) :
          result.error_code ? "Execution reported " + result.error_code + "." : "";
        if (result.attempt || !retry) {
          delete entry.input;
          delete entry.rawJson;
        }
        updateSubmission(entry, result.attempt ? "recorded" : retry ? "uncertain" : "refused", message);
        if (ctx.signal.aborted) return;
        const contents = panel("Execution result", metadata([
          ["Status", badge(result.status)],
          ["Selected strategy", versioned(result.decision.strategy?.strategy_id, result.decision.strategy?.version)],
          ["Request ID", entry.id],
          ...(providerErrors[result.error_code] ? providerErrorRows(result.error_code, result.attempt?.observation?.provider) :
            [["Detail", result.error_code]]),
        ]), element("p", "Output contract status describes schema validation. Semantic correctness requires separate evaluation.", "subhead"));
        if (result.status === "executed") {
          const copy = button("Copy JSON", async () => {
            try {
              await navigator.clipboard.writeText(jsonText(result.output));
              showStatus(status, "Output copied.");
            } catch {
              showStatus(status, "Clipboard access is unavailable. Select the JSON to copy it.", true);
            }
          });
          contents.append(element("h3", "Structured output"), jsonViewer(result.output), copy);
        }
        outcome.replaceChildren(contents);
        if (result.attempt) outcome.append(renderReceipt(result.attempt, ctx));
      } catch (error) {
        if (session.signal.aborted) return;
        if (error.status === 401) return reportError(error);
        const refused = !retry && [400, 403, 422].includes(error.status);
        if (refused) {
          delete entry.input;
          delete entry.rawJson;
        }
        updateSubmission(entry, refused ? "refused" : "uncertain", errorMessage(error) +
          (refused ? "" : " Look up the original receipt."));
      }
    }

    async function retrieve(entry, control) {
      control.disabled = true;
      try {
        const result = await api("/v1/executions/" + encodeURIComponent(entry.id),
          {...entry.scope, authorization_id: entry.authorizationId}, ctx);
        if (ctx.signal.aborted) return;
        delete entry.input;
        delete entry.rawJson;
        updateSubmission(entry, "recorded", "Loaded persisted execution receipt.");
        receiptTarget.replaceChildren(renderReceipt(result, ctx));
      } catch (error) {
        if (ctx.signal.aborted) return;
        if (error.status === 401) return reportError(error);
        showStatus(status, error.status === 404 && entry.stage === "uncertain" ?
          "No receipt is visible yet. A retry uses this exact request ID and payload." : errorMessage(error), true);
      } finally {
        if (!ctx.signal.aborted) control.disabled = false;
      }
    }

    function renderReview() {
      const history = entries();
      const entry = history.find((item) => item.id === selectedId) ?? history[0];
      preview.replaceChildren();
      updateControls();
      if (!entry) return;
      selectedId = entry.id;
      const {decision, reservation_usd, model_calls, tool_calls, provider, provider_request_sha256} = entry.review;
      const actions = [copyIdentity(entry.id, "request ID", status)];
      if (["reviewed", "uncertain"].includes(entry.stage)) {
        actions.push(button(entry.stage === "reviewed" ? "Execute reviewed request" : "Retry same request",
          () => void submit(entry), "button primary"));
      }
      if (entry.stage !== "reviewed" && entry.stage !== "sending") {
        const control = button("Retrieve durable receipt", () => void retrieve(entry, control), "button");
        actions.push(control);
      }
      let historyField;
      if (history.length > 1) {
        const picker = select(history, "Choose a request", (item) => item.id + " · " + item.stage);
        picker.remove(0);
        // Option values remain the original history indices.
        picker.value = String(history.indexOf(entry));
        picker.addEventListener("change", () => {
          selectedId = selectValue(picker, history)?.id;
          outcome.replaceChildren();
          receiptTarget.replaceChildren();
          showStatus(status);
          renderReview();
        });
        historyField = field("Session requests", picker);
      }
      const card = panel("Reviewed decision", ...(historyField ? [historyField] : []),
        metadata([
          ["Request ID", entry.id], ["Submission state", badge(entry.stage)],
          ["Task", versioned(entry.scope.task_id, entry.scope.task_version)], ["Authorization", entry.authorizationId],
          ["Action", badge(decision.action)],
          ["Server-selected strategy", versioned(decision.strategy?.strategy_id, decision.strategy?.version)],
          ["Configuration SHA-256", decision.configuration_sha256], ["Deadline", dateTime(entry.expires)],
          ["Reserved cost", money(reservation_usd)], ["Reserved model calls", model_calls], ["Reserved tool calls", tool_calls],
          ...(provider ? [
            ["Provider", provider.provider],
            ["Connection", versioned(provider.connection.identity, provider.connection.revision)],
            ["Model profile", versioned(provider.model.identity, provider.model.revision)],
            ["Pricing", versioned(provider.pricing.identity, provider.pricing.revision)],
            ["Provider request digest", provider_request_sha256],
          ] : []),
        ]), list(decision.reasons, "No decision reasons were recorded."));
      if (entry.input !== undefined) card.append(append(element("details", null, "drawer"),
        element("summary", "Reviewed input JSON"), element("pre", entry.input, "json")));
      card.append(append(element("div", null, "actions"), ...actions));
      preview.append(card);
      if (!validating || entry.message) showStatus(status, entry.message, ["refused", "uncertain"].includes(entry.stage));
    }

    function forTask(authorization, task) {
      return authorization.bindings.filter(binding => binding.task_id === task.scope.task_id &&
        binding.task_version === task.scope.task_version);
    }

    function eligibleBindings(task) {
      return new Set(eligibility.filter(row => row.eligible && row.scope.task_id === task.scope.task_id &&
        row.scope.task_version === task.scope.task_version).map(row => runtimeBindingKey(row.binding)));
    }

    function grantProblem({authorization, usage}, task, eligible) {
      if (usage.revoked) return "revoked";
      if (usage.blocked) return "blocked";
      if (Date.parse(authorization.expires_at) <= Date.now()) return "expired";
      if (usage.requests_used >= authorization.max_requests) return "request quota exhausted";
      if (!task || !forTask(authorization, task).some(binding => eligible.has(runtimeBindingKey(binding)))) {
        return "no runtime-eligible binding";
      }
      return "";
    }

    function showAuthorizationForm(task, previous, binding) {
      const form = authorizationForm(ctx, eligibility, {
        scope: task.scope, previous, binding,
        saved: async result => {
          const loaded = await api("/v1/workspace", ctx.query, ctx);
          if (ctx.signal.aborted) return;
          availableGrants = loaded.execution_authorizations;
          if (selectValue(taskPicker, supported) !== task) return;
          taskGrants = availableGrants.filter(({authorization}) => forTask(authorization, task).length);
          routePicker.value = "";
          showGrants(result.authorization_id);
          authorization.replaceChildren();
          invalidate();
          showStatus(status, "Authorization issued. Review the request and its reservation before execution.");
        },
      });
      authorization.replaceChildren(form);
      if (form instanceof HTMLDetailsElement) form.open = true;
      form.scrollIntoView({block: "nearest"});
    }

    function summarizeGrant() {
      const current = selectValue(grantPicker, grants);
      const task = selectValue(taskPicker, supported);
      const covered = task && current ? forTask(current.authorization, task).filter(binding =>
        eligibleBindings(task).has(runtimeBindingKey(binding))) : [];
      const route = selectValue(routePicker, routes) ?? (covered.length === 1 ? covered[0] : null);
      const strategy = route && strategies.find(row =>
        row.registration.option.strategy_id === route.strategy_id && row.registration.option.version === route.strategy_version);
      strategyContext.replaceChildren(...(strategy?.provider ? [
        append(element("details", null, "drawer"), element("summary", "Resolved system prompt"),
          element("pre", strategy.provider.system_prompt, "json")),
      ] : []));
      if (!current) {
        grantStatus.replaceChildren(empty("Select a current authorization to review its remaining capacity."));
        return;
      }
      const {authorization, usage} = current;
      grantStatus.replaceChildren(metadata([
        ["Authorization", authorization.authorization_id],
        ["Requests used / maximum", usage.requests_used + " / " + authorization.max_requests],
        ["Accounted cost", money(usage.cost_usd)], ["Authorized cost ceiling", money(authorization.max_cost_usd)],
        ["Expires", dateTime(authorization.expires_at) + " · " + remainingLifetime(authorization.expires_at)],
        ["Runtime bindings in this grant", task ? forTask(authorization, task).map(runtimeStrategyLabel).join(", ") : null],
        ...(strategy?.provider ? [["Registered max output tokens", strategy.provider.max_output_tokens],
          ["Registered reasoning effort", strategy.provider.reasoning_effort ?? "Provider default"]] : []),
      ]));
    }

    function showGrants(preferred) {
      const task = selectValue(taskPicker, supported);
      const route = selectValue(routePicker, routes);
      const eligible = task ? eligibleBindings(task) : new Set();
      grants = route && task ? taskGrants.filter(({authorization}) =>
        forTask(authorization, task).some(binding => runtimeBindingKey(binding) === runtimeBindingKey(route))) : taskGrants;
      const choices = select(grants, "Choose an authorization", item => {
        const problem = grantProblem(item, task, eligible);
        return item.authorization.authorization_id + (problem ? " (" + problem + ")" : "");
      });
      grantPicker.replaceChildren(...choices.children);
      grants.forEach((item, index) => {
        grantPicker.options[index + 1].disabled = Boolean(grantProblem(item, task, eligible));
      });
      const allowed = [...grantPicker.options].filter(option => option.value && !option.disabled);
      const matching = allowed.find(option => grants[Number(option.value)].authorization.authorization_id === preferred);
      grantPicker.value = matching?.value ?? (allowed.length === 1 ? allowed[0].value : "");
      noGrant.hidden = Boolean(allowed.length);
      summarizeGrant();
      return allowed.length;
    }

    taskPicker.addEventListener("change", () => {
      const task = selectValue(taskPicker, supported);
      authorization.replaceChildren();
      taskGrants = task ? availableGrants.filter(({authorization}) => forTask(authorization, task).length) : [];
      const scopedRows = eligibility.filter(row => task && row.scope.task_id === task.scope.task_id &&
        row.scope.task_version === task.scope.task_version);
      routes = scopedRows.filter(row => row.eligible).map(row => row.binding);
      routePicker.replaceChildren(...select(routes, "All grants with an eligible strategy", binding => {
        const prompt = bindings.find(row =>
          row.strategy.strategy_id === binding.strategy_id && row.strategy.version === binding.strategy_version)?.prompt;
        return versioned(binding.strategy_id, binding.strategy_version) + " · " +
          binding.model.provider_id + " / " + binding.model.model_id + " · " +
          (prompt ? versioned(prompt.identity, prompt.revision) : binding.provider ? "inline prompt" : "installed adapter");
      }).children);
      routePicker.value = "";
      showGrants();
      fixture.hidden = task?.input_contract_id !== "cv-document-v1";
      documentForm.hidden = fixture.hidden;
      documentForm.open = !fixture.hidden;
      providerForm.hidden = task?.input_contract_id !== "provider-text-v1";
      requestDetails.open = fixture.hidden && providerForm.hidden;
      requestInput.value = providerInput.value = documentInput.value = "";
      structured.replaceChildren(...(task ? [
        element("p", "Input " + task.input_contract_id + " · Output " + task.output_contract_id, "subhead"),
        ...(task.output_contract_id === "provider-answer-v1" ? [append(element("details", null, "drawer"),
          element("summary", "Installed output schema"), jsonViewer({type: "object", properties: {answer: {type: "string"}},
            required: ["answer"], additionalProperties: false}))] : []),
        noGrant,
        ...(isOwner() ? [button("Prepare runtime authorization", () => {
          const route = selectValue(routePicker, routes);
          const previous = taskGrants.find(({authorization}) => Date.parse(authorization.expires_at) <= Date.now() &&
            forTask(authorization, task).some(binding => eligibleBindings(task).has(runtimeBindingKey(binding))))?.authorization;
          showAuthorizationForm(task, previous, route);
        })] : []),
        ...scopedRows.filter(row => !row.eligible).map(row => element("p",
          runtimeStrategyLabel(row.binding) + " · " + row.reasons.map(runtimeEligibilityReason).join(" "), "subhead")),
      ] : []));
      invalidate();
    });
    routePicker.addEventListener("change", () => { showGrants(); invalidate(); });
    grantPicker.addEventListener("change", () => { summarizeGrant(); invalidate(); });
    for (const [control, key] of [[providerInput, "text"], [documentInput, "document"]]) {
      control.addEventListener("input", () => {
        requestInput.value = control.value.trim() ? jsonText({[key]: control.value}) : "";
        invalidate();
      });
    }
    requestInput.addEventListener("input", () => {
      try {
        const input = JSON.parse(requestInput.value);
        providerInput.value = typeof input?.text === "string" ? input.text : "";
        documentInput.value = typeof input?.document === "string" ? input.document : "";
      } catch {
        // Keep the guided input while an advanced payload is still being edited.
      }
      invalidate();
    });
    submissionEvents.addEventListener("execution", renderReview, {signal: ctx.signal});
    target.replaceChildren(
      panel("Runtime Playground",
        element("p", "The strategy filter narrows the grant list. A grant can allow several strategies. Decision preview shows the server-selected strategy before execution.", "subhead"),
        append(element("div", null, "fields guided-fields"), field("Task and version", taskPicker),
          field("Filter grants by strategy", routePicker), field("Runtime authorization", grantPicker)),
        grantStatus, structured, authorization, strategyContext, providerForm, documentForm, requestDetails,
        append(element("div", null, "actions"), fixture, previewButton), status),
      preview, outcome, receiptTarget,
      panel("Research Playground", element("p", "Compare research candidates in a protected development study. Choose a compatible suite and exact candidate revision. Study execution does not change the deployment.", "subhead"),
        button("Open development studies", () => navigate("jobs"))),
    );
    const context = takeOverviewTarget(ctx, "playground");
    if (context?.scope) {
      const index = supported.findIndex(task => task.scope.task_id === context.scope.task_id && task.scope.task_version === context.scope.task_version);
      if (index >= 0) {
        taskPicker.value = String(index);
        taskPicker.dispatchEvent(new Event("change"));
        const strategyIndex = context.binding ?
          routes.findIndex(binding => runtimeBindingKey(binding) === runtimeBindingKey(context.binding)) : -1;
        if (strategyIndex >= 0) {
          routePicker.value = String(strategyIndex);
          showGrants();
          if (context.authorize && isOwner()) showAuthorizationForm(supported[index], null, routes[strategyIndex]);
        }
      }
    }
    renderReview();
  }

  // Experiment Memory: searchable research history. Entries are derived
  // projections; each opens its authoritative report.
  async function loadResearchMemory(ctx) {
    const target = scoped(ctx, "research-memory");
    if (!target) return;
    const revisions = state.projects.filter(item => item.project_id === ctx.project.project_id);
    const scope = select(revisions, "Project revision", item => versioned(item.project_id, item.version));
    scope.value = String(revisions.indexOf(ctx.project));
    const search = element("input");
    search.type = "search";
    search.placeholder = "Run ID, strategy, model, dataset…";
    search.id = "memory-search";
    const results = element("div");
    const detail = element("div");
    const filters = element("div", null, "fields filters");
    let entries = [];
    const dimensions = [
      ["Type", item => researchKinds[item.kind] ?? item.kind], ["Outcome", item => item.report_available ? researchOutcomes[item.outcome]?.[0] ?? item.outcome : "No report yet"],
      ["Evidence", item => ({"synthetic-fixture": "Synthetic fixture", "measured-provider": "Measured provider"})[item.evidence] ?? "Unverified"],
      ["Model", item => entryModels(item)], ["Strategy", item => entryStrategies(item)],
      ["Dataset and split", item => refText(item.dataset) + " · " + splitLabel(item.split)],
    ].map(([label, read]) => ({label, read, control: select([], "All"), values: []}));
    function update() {
      const query = search.value.trim().toLowerCase();
      const matches = entries.filter(item => dimensions.every(({control, values, read}) => control.value === "" || selectValue(control, values) === read(item)) &&
        [item.record_id, item.related_optimization_id, item.candidate_id, entryStrategies(item, ["baseline", "candidate", "generator"]), entryModels(item), refText(item.dataset), refText(item.suite)]
          .some(value => String(value ?? "").toLowerCase().includes(query)));
      const rows = matches.map(item => {
        const open = button(shortId(item.record_id).textContent, () => detail.replaceChildren(researchDetail(item)), "link-button");
        open.title = item.record_id;
        open.setAttribute("aria-label", "Show " + (researchKinds[item.kind] ?? item.kind) + " " + item.record_id);
        open.dataset.record = item.record_id;
        return [append(element("span"), element("strong", researchKinds[item.kind] ?? item.kind), element("br"), open),
          outcomeBadge(item), evidenceBadge(item.evidence), dateTime(item.updated_at)];
      });
      results.replaceChildren(element("p", matches.length + " of " + entries.length + " research record" + (entries.length === 1 ? "" : "s"), "muted"),
        table(["Research record", "Outcome", "Evidence", "Updated"], rows,
          entries.length ? "No research matches these filters. Clear the search or set the filters to All." : "No study, optimization or held-out evaluation has been recorded in this project revision yet."));
    }
    async function refresh() {
      const project = selectValue(scope, revisions) ?? ctx.project;
      results.replaceChildren(empty("Loading research history…"));
      try {
        const value = await api("/v1/research-history", {project_id: project.project_id, project_version: project.version}, ctx);
        if (ctx.signal.aborted) return;
        entries = value.items;
      } catch (error) {
        if (error.status === 401 || error.name === "AbortError") throw error;
        target.replaceChildren(panel("Research history", empty("This host does not provide a research history. Open studies under Experiments and optimizations under Optimizer.")));
        return;
      }
      for (const dimension of dimensions) {
        dimension.values = [...new Set(entries.map(dimension.read).filter(Boolean))].sort();
        const replacement = select(dimension.values, "All");
        replacement.addEventListener("change", update);
        dimension.control.replaceWith(replacement);
        dimension.control = replacement;
      }
      update();
      detail.replaceChildren(entries[0] ? researchDetail(entries[0]) : empty("Select a research record to see its summary."));
    }
    scope.addEventListener("change", () => void refresh().catch(reportError));
    search.addEventListener("input", update);
    filters.append(field("Search", search), ...(revisions.length > 1 ? [field("Project revision", scope)] : []), ...dimensions.map(item => field(item.label, item.control)));
    target.replaceChildren(append(element("div", null, "split"),
      panel("Research history", element("p", "Studies, optimizations and held-out evaluations. Memory finds runs; the Optimizer runs them and Analytics compares them.", "subhead"), filters, results),
      detail));
    await refresh();
  }

  function comparativeEvidence(ctx) {
    if (!isOwner()) return [];
    const results = element("div");
    const report = element("div");
    const load = button("Load verified comparisons", async () => {
      const query = {project_id: ctx.project.project_id};
      try {
        const entries = await api("/v1/comparisons", query, ctx);
        if (ctx.signal.aborted) return;
        const groups = new Map();
        for (const entry of entries) {
          if (!groups.has(entry.evidence)) groups.set(entry.evidence, []);
          groups.get(entry.evidence).push(entry);
        }
        async function open(run) {
          try {
            const path = "/v1/comparisons/" + encodeURIComponent(run.comparison_id) + "/report";
            const value = await api(path, query, ctx);
            if (!ctx.signal.aborted) report.replaceChildren(element("h3", run.comparison_id + " · " + value.evidence), table(
              ["Arm", "Accuracy", "Macro F1", "Coverage", "Input tokens", "Output tokens", "Inference USD"],
              value.arms.map(arm => [arm.method, arm.accuracy, arm.macro_f1, arm.coverage,
                arm.input_tokens, arm.output_tokens, arm.cost_usd]), "No arm observations"));
          } catch (error) {
            if (!ctx.signal.aborted) report.replaceChildren(empty(optimizationError(error)));
          }
        }
        results.replaceChildren(...(groups.size ? [...groups].map(([evidence, runs]) =>
          append(element("section"), element("h3", evidence), table(
            ["Comparison", "Integrity", "Coverage"],
            runs.map(run => [run.integrity === "verified" ? button(run.comparison_id, () => open(run)) : run.comparison_id,
              run.integrity, run.complete === null ? null : run.complete ? "Complete" : "Incomplete"]),
            "No comparisons"))) : [empty("No comparisons")]));
      } catch (error) {
        if (!ctx.signal.aborted) results.replaceChildren(empty(optimizationError(error)));
      }
    });
    return [panel("Comparative research evidence", load, results, report)];
  }

  async function loadEvidence(ctx) {
    const [records] = await Promise.all([allPages("/v1/evidence", ctx.query, ctx), loadResearchMemory(ctx)]);
    const target = scoped(ctx, "evidence-list");
    if (!target) return;
    const search = element("input");
    search.type = "search";
    search.placeholder = "Record, dataset, strategy…";
    ctx.evidence = records;
    const dimensions = [
      ["Outcome", (item) => item.outcome], ["Provenance", (item) => item.source],
      ["Task family", (item) => item.scope.task_family], ["Strategy", (item) => item.strategy_id],
      ["Provider", (item) => item.scope.provider_id],
      ["Model", (item) => item.scope.model_id],
    ].map(([label, read]) => {
      const values = [...new Set(records.map(read).filter(Boolean))].sort();
      return {label, read, values, control: select(values, "All")};
    });
    const results = element("div");
    function update(offset = 0) {
      const query = search.value.trim().toLowerCase();
      const matches = records.filter((item) => dimensions.every(({control, values, read}) =>
        control.value === "" || selectValue(control, values) === read(item)) &&
        [item.experiment_id, item.strategy_id, item.scope.dataset_id, item.scope.task_family,
          item.scope.model_id, item.evaluation_protocol_sha256].some((value) => value?.toLowerCase().includes(query)));
      const rows = matches.slice(offset, offset + pageSize).map((record) => [
        button(versioned(record.experiment_id, record.version), () => void loadEvidenceDetail(ctx, record)),
        badge(record.outcome), badge(record.source), display(record.scope.task_family),
      ]);
      results.replaceChildren(
        table(["Experiment", "Outcome", "Provenance", "Task family"], rows, "No evidence matches these filters."),
        pager({next_offset: matches.length > offset + pageSize ? offset + pageSize : null}, offset, (next) => update(next)),
      );
    }
    search.addEventListener("input", () => update());
    dimensions.forEach(({control}) => control.addEventListener("change", () => update()));
    target.replaceChildren(...comparativeEvidence(ctx), panel("Legacy experiment records",
      element("p", "Offline benchmark evidence records. Provider studies, optimizations and held-out evaluations are listed in the research history above.", "subhead"),
      ...(records.length ? [append(element("div", null, "fields filters"),
        field("Search", search), ...dimensions.map(({label, control}) => field(label, control))), results] :
        [empty("No legacy benchmark evidence in this project revision. This is expected for provider research.")])));
    if (records.length) update();
    scoped(ctx, "evidence-detail")?.replaceChildren(records.length ? panel("Experiment detail", empty("Select an experiment to inspect the evidence.")) : "");
  }

  function accuracy(metrics) {
    const count = number(metrics?.evaluated);
    const passed = number(metrics?.passed);
    return count !== null && count > 0 && passed !== null ? passed / count : null;
  }

  function tokens(metrics) {
    const input = number(metrics?.input_tokens);
    const output = number(metrics?.output_tokens);
    return input === null || output === null ? null : input + output;
  }

  function renderEvidence(record) {
    const observed = record.metrics ?? {};
    const baseline = record.baseline_metrics ?? {};
    const identity = record.scope ?? {};
    const paired = [
      ["Accuracy", accuracy(baseline), accuracy(observed), percent, 1],
      ["Cost", baseline.cost_usd, observed.cost_usd, money],
      ["Mean latency", baseline.mean_latency_ms, observed.mean_latency_ms, latency],
      ["Total tokens", tokens(baseline), tokens(observed), display],
    ];
    return panel(
      versioned(record.experiment_id, record.version),
      metadata([
        ["Outcome", badge(record.outcome)],
        ["Provenance", badge(record.source)],
        ["Evidence strength", record.strength],
        ["Owner review", record.owner_approval],
        ["Dataset", versioned(identity.dataset_id, identity.dataset_revision)],
        ["Observed on", record.observed_on],
        ["Strategy", versioned(record.strategy_id, record.strategy_version)],
        ["Baseline strategy", record.baseline_strategy_id],
        ["Task family", identity.task_family],
        ["Model", [identity.provider_id, identity.model_id].filter(Boolean).join(" / ")],
        ["Evaluator", record.evaluation_protocol_id],
        ["Observed coverage", observed.evaluated],
        ["Quality lower bound", percent(observed.quality_lower_bound)],
        ["Input tokens", observed.input_tokens],
        ["Output tokens", observed.output_tokens],
        ["Cache read tokens", null],
        ["Cache write tokens", null],
        ["Paired improvements", null],
        ["Paired regressions", null],
        ["Dataset digest", element("span", display(identity.dataset_sha256), "codes")],
        ["Baseline configuration", element("span", display(record.baseline_configuration_sha256), "codes")],
        ["Configuration digest", element("span", display(identity.configuration_sha256), "codes")],
        ["Protocol digest", element("span", display(record.evaluation_protocol_sha256), "codes")],
      ]),
      element("h3", "Hypothesis"),
      element("p", display(record.hypothesis), "compact-list"),
      append(element("div", null, "comparison"), ...paired.map(([name, before, after, format, max]) =>
        graph(name, [["Baseline", before], ["Observed", after]], format, max)
      )),
      element("h3", "Limitations"),
      list(record.limitations, "No limitations recorded."),
      element("h3", "Failure modes"),
      list(record.failure_modes, "No failure modes recorded."),
      element("h3", "Lessons"),
      list(record.lessons, "No lessons recorded."),
      element("h3", "Evidence artifacts"),
      table(["Artifact", "Role", "Availability", "SHA-256"], (record.artifacts ?? []).map((artifact) => [
        artifact.artifact_id, artifact.role, badge(artifact.availability), element("span", artifact.sha256, "artifact-digest"),
      ]), "No artifact receipts recorded."),
    );
  }

  async function loadProjects(ctx) {
    const [work, tasks, strategies] = await Promise.all([
      workspace(ctx), ctx.project ? allPages("/v1/tasks", ctx.query, ctx) : [],
      ctx.project ? allPages("/v1/strategies", ctx.query, ctx) : [],
    ]);
    const target = scoped(ctx, "projects");
    if (!target) return;
    const details = element("div");
    if (ctx.project) details.append(
      panel("Selected project definition", jsonViewer(ctx.project)),
      panel("Tasks and installed contracts", ...tasks.map((task) =>
        append(element("details", null, "drawer"), element("summary", versioned(task.scope.task_id, task.scope.task_version)),
          metadata([["Input contract", task.input_contract_id], ["Output contract", task.output_contract_id],
            ["Dataset", task.decision.dataset_id], ["Evaluator digest", task.decision.evaluator_sha256]]), jsonViewer(task))),
      ...(tasks.length ? [] : [empty("No task versions are registered for this project revision.")])),
    );
    const rows = state.projects.map((project) => [
      button(versioned(project.project_id, project.version), () => {
        state.project = project;
        projectPicker.value = String(state.projects.indexOf(project));
        void render();
      }),
      project.task_families.join(", "), versioned(project.baseline.strategy_id, project.baseline.version),
    ]);
    const management = panel("Project versions", table(["Project", "Task families", "Baseline"], rows, "No projects have been registered."),
      ...(isOwner() && !state.info.project_ids.length ? [append(element("div", null, "actions"),
        button("Start a research project", () => navigate("setup"), "button primary"))] : []));
    target.replaceChildren(append(element("div", null, "split"), append(element("div"), management), details));
    if (!isOwner()) return;
    const project = ctx.project;
    const template = project ? structuredClone(project) : {
      project_id: "", version: 1, task_families: [], adapter_ids: [],
      baseline: {strategy_id: "standard", version: "1"},
      allowed_strategies: [{strategy_id: "standard", version: "1"}],
      allowed_models: [],
      limits: {max_requests: 1, max_cost_usd: "0", max_model_calls: 0, max_tool_calls: 0, call_timeout_seconds: 10, max_input_bytes: 16384},
    };
    if (project) {
      template.version = Math.max(...state.projects.filter((item) => item.project_id === project.project_id).map((item) => item.version)) + 1;
      template.adapter_ids = template.adapter_ids.filter((id) => work.adapter_ids.includes(id));
    }
    const adapterPicker = select(work.adapter_ids, "Choose installed adapter");
    const registered = strategies.filter((item) => work.adapter_ids.includes(item.adapter_id));
    const baselinePicker = select(registered, "Choose registered baseline", (item) =>
      versioned(item.registration.option.strategy_id, item.registration.option.version));
    const draft = configureAction({
      ctx, title: "Register project version", initial: template, endpoint: "/v1/projects",
      check: (value) => {
        if (!value.project_id || !Number.isSafeInteger(value.version) || value.version < 1) return "Supply a project ID and a positive version.";
        if (state.info.project_ids.length && !state.info.project_ids.includes(value.project_id)) return "This owner key is scoped to other project IDs.";
        if (state.projects.some((item) => item.project_id === value.project_id && item.version === value.version)) return "That project version already exists.";
        if (!Array.isArray(value.adapter_ids) || !value.adapter_ids.length || value.adapter_ids.some((id) => !work.adapter_ids.includes(id))) return "Choose installed adapters.";
        return null;
      },
      consequence: "Register this immutable project definition? Tasks, strategy versions, and authorizations require separate registration.",
      saved: async (value) => { await refreshProjects(value, ctx); if (!ctx.signal.aborted) await render(); },
    });
    function amend(control, items, apply) {
      control.addEventListener("change", () => {
        const item = selectValue(control, items);
        if (!item) return;
        try {
          editDraft(draft.input, (value) => { apply(value, item); return value; });
          control.setCustomValidity("");
        } catch {
          control.setCustomValidity("Correct the project JSON first.");
          control.reportValidity();
        }
        control.value = "";
      });
    }
    amend(adapterPicker, work.adapter_ids, (value, item) => {
      value.adapter_ids = [...new Set([...(value.adapter_ids ?? []), item])];
    });
    amend(baselinePicker, registered, (value, item) => {
      const {option, variant} = item.registration;
      const ref = {strategy_id: option.strategy_id, version: option.version};
      if (variant === "baseline") value.baseline = ref;
      value.allowed_strategies = [...(value.allowed_strategies ?? []).filter((entry) =>
        entry.strategy_id !== ref.strategy_id || entry.version !== ref.version), ref];
      const {provider_id, model_id} = option.profile;
      value.allowed_models = [...(value.allowed_models ?? []).filter((entry) =>
        entry.provider_id !== provider_id || entry.model_id !== model_id), {provider_id, model_id}];
    });
    draft.detail.insertBefore(append(element("div", null, "fields filters"),
      field("Add installed adapter", adapterPicker), field("Add registered strategy and model", baselinePicker)), draft.detail.children[1]);
    management.append(element("p", "The host installs adapters and contracts. Register an immutable definition with explicit task, model, strategy, and resource permissions.", "subhead"), draft.detail);
    if (!project) return;
    const first = tasks[0];
    const taskDraft = configureAction({
      ctx, title: "Register task version", endpoint: "/v1/tasks",
      initial: {
        scope: {project_id: project.project_id, project_version: project.version, task_id: first?.scope.task_id ?? "", task_version: first ? first.scope.task_version + 1 : 1},
        input_contract_id: first?.input_contract_id ?? "", output_contract_id: first?.output_contract_id ?? "",
        decision: first?.decision ?? {task_family: project.task_families[0], scope: "", dataset_id: "", dataset_sha256: "", evaluator_sha256: ""},
      },
      check: (value) => {
        if (value.scope?.project_id !== project.project_id || value.scope?.project_version !== project.version) return "Use the selected project revision.";
        if (![value.input_contract_id, value.output_contract_id].every((id) => work.contract_ids.includes(id))) return "Use installed input and output contracts.";
        if (!project.task_families.includes(value.decision?.task_family)) return "Use a task family allowed by this project.";
        return null;
      },
      consequence: "Register this immutable task definition for the selected project revision?",
      saved: () => render(),
    });
    const contractFields = element("div", null, "fields filters");
    for (const [key, label] of [["input_contract_id", "Installed input contract"], ["output_contract_id", "Installed output contract"]]) {
      const picker = select(work.contract_ids, "Choose installed contract");
      picker.addEventListener("change", () => {
        const id = selectValue(picker, work.contract_ids);
        if (!id) return;
        try {
          editDraft(taskDraft.input, (value) => ({...value, [key]: id}));
          picker.setCustomValidity("");
        } catch {
          picker.setCustomValidity("Correct the task JSON first.");
          picker.reportValidity();
        }
      });
      contractFields.append(field(label, picker));
    }
    taskDraft.detail.insertBefore(contractFields, taskDraft.detail.children[1]);
    taskDraft.detail.insertBefore(registrationTemplates(ctx, taskDraft, "/v1/tasks",
      ({scope}) => versioned(scope.task_id, scope.task_version),
      (item) => ({...item, scope: {...item.scope, project_id: project.project_id, project_version: project.version,
        task_version: Math.max(0, ...tasks.filter((task) => task.scope.task_id === item.scope.task_id).map((task) => task.scope.task_version)) + 1}}),
      (item) => project.task_families.includes(item.decision.task_family)
        && [item.input_contract_id, item.output_contract_id].every((id) => work.contract_ids.includes(id))),
    taskDraft.detail.children[1]);
    details.append(panel("Task registration", taskDraft.detail));
  }

  async function loadEvidenceDetail(ctx, record) {
    const controller = detailController(ctx);
    const target = byId("evidence-detail");
    target.replaceChildren(panel("Experiment detail", empty("Loading the evidence record…")));
    try {
      const detail = await api("/v1/evidence-detail", {
        ...ctx.query, experiment_id: record.experiment_id, experiment_version: record.version,
      }, controller);
        if (!controller.signal.aborted) {
          const related = (ctx.evidence ?? []).filter((item) => item !== record &&
            item.scope.task_family === detail.scope.task_family &&
            item.scope.dataset_sha256 && item.scope.dataset_sha256 === detail.scope.dataset_sha256 &&
            item.evaluation_protocol_sha256 === detail.evaluation_protocol_sha256);
          target.replaceChildren(renderEvidence(detail), panel("Related records",
            ...(related.length ? [table(["Experiment", "Strategy", "Outcome"], related.map((item) => [
              button(versioned(item.experiment_id, item.version), () => void loadEvidenceDetail(ctx, item)),
              versioned(item.strategy_id, item.strategy_version), badge(item.outcome),
            ]), "")] : [empty("No other records share this task, dataset digest, and evaluator.")])));
        }
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error.status === 401) reportError(error);
      else target.replaceChildren(panel("Experiment detail", empty(errorMessage(error))));
    }
  }

  const promptPath = "/v1/research-assets/prompts";

  function promptVariables(template) {
    return [...new Set([...template.matchAll(/\{\{([a-zA-Z][a-zA-Z0-9_]{0,31})\}\}/g)].map(match => match[1]))].sort();
  }

  function variableInputs(template) {
    const controls = promptVariables(template).map(name => {
      const control = element("input");
      control.maxLength = 2048;
      return [name, control];
    });
    return {
      fields: append(element("div", null, "fields guided-fields"), ...controls.map(([name, control]) => field(name, control))),
      values: () => Object.fromEntries(controls.map(([name, control]) => [name, control.value])),
    };
  }

  async function loadPrompts(ctx) {
    const drafts = await api(promptPath, ctx.query, ctx);
    const target = scoped(ctx, "prompts");
    if (!target) return;
    const directory = element("div");
    const detail = element("div");
    const status = liveStatus();
    let selection = 0;
    const localDrafts = new Map(drafts.map(item => [item.asset_id, item]));
    const endpoint = (id, suffix) => promptPath + "/" + encodeURIComponent(id) + "/" + suffix;

    function listDrafts(active) {
      directory.replaceChildren(panel("Project prompts",
        element("p", "Drafts and published revisions are shared across this project's revisions.", "subhead"),
        table(["Prompt", "Draft edit"], [...localDrafts.values()].map(item => [
          button(item.definition.title, () => void openDraft(item).catch(reportError),
            item.asset_id === active ? "button small primary" : "button small"), item.edit,
        ]), "No prompts in this project."),
        ...(canOperate() ? [button("New prompt", () => void openDraft(null).catch(reportError), "button")] : [])));
    }

    async function openDraft(draft, cloned = null) {
      const run = ++selection;
      showStatus(status);
      listDrafts(draft?.asset_id);
      const revisions = draft ? await api(endpoint(draft.asset_id, "revisions"), ctx.query, ctx) : [];
      if (ctx.signal.aborted || run !== selection) return;
      const definition = draft?.definition ?? cloned?.definition ?? {};
      const identity = element("input");
      identity.value = draft?.asset_id ?? "";
      identity.id = "prompt-identity";
      identity.disabled = Boolean(draft);
      identity.maxLength = 128;
      const title = element("input");
      title.value = definition.title ?? "";
      title.id = "prompt-title";
      title.maxLength = 150;
      const template = editor(definition.template ?? "", 7);
      template.maxLength = 8192;
      template.id = "prompt-template";
      const count = element("p", null, "subhead");
      const lineage = cloned?.ref ?? definition.based_on ?? null;
      const changed = () => {
        count.textContent = [...template.value].length + " characters";
        suggestPublish.disabled = !isOwner() || !draft || title.value !== draft.definition.title ||
          template.value !== draft.definition.template;
      };
      const save = button("Save prompt draft", async () => {
        const id = identity.value.trim();
        if (!id || !title.value.trim() || !template.value.trim()) {
          showStatus(status, "Enter a prompt identity, title and template.", true);
          (!id ? identity : !title.value.trim() ? title : template).focus();
          return;
        }
        try {
          save.disabled = true;
          const saved = await api(endpoint(id, "draft"), ctx.query, {...ctx, method: "PUT", body: {
            expected_edit: draft?.edit ?? 0,
            definition: {title: title.value, template: template.value, based_on: lineage},
          }});
          localDrafts.set(id, saved);
          if (run === selection && !ctx.signal.aborted) {
            await openDraft(saved);
            showStatus(status, "Saved draft edit " + saved.edit + ".");
          }
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, error.code === "asset-draft-changed" ?
            "The draft changed in another session. Copy your edits before refreshing." : errorMessage(error), true);
        } finally { save.disabled = false; }
      }, "button primary");
      const suggestPublish = button("Publish prompt revision", async () => {
        if (!window.confirm("Publish an immutable revision of this saved draft?")) return;
        suggestPublish.disabled = true;
        try {
          const published = await api(endpoint(draft.asset_id, "publish"), ctx.query,
            {...ctx, method: "POST", body: {expected_edit: draft.edit}});
          if (run === selection && !ctx.signal.aborted) {
            await openDraft(draft);
            showStatus(status, "Published " + versioned(published.ref.identity, published.ref.revision) + ".");
          }
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
          suggestPublish.disabled = false;
        }
      }, "button");

      title.disabled = template.disabled = !canOperate();
      for (const control of [title, template]) control.addEventListener("input", changed);
      changed();

      const authoring = panel(draft ? "Prompt draft" : "New prompt",
        append(element("div", null, "fields guided-fields"), field("Prompt identity", identity), field("Title", title)),
        field("Prompt template", template), count,
        element("p", "Use double braces around a variable name, such as {{topic}}. Preview uses literal substitution.", "subhead"),
        ...(lineage ? [metadata([["Based on", versioned(lineage.identity, lineage.revision)]])] : []),
        ...(canOperate() ? [append(element("div", null, "actions"), save, ...(isOwner() && draft ? [suggestPublish] : []))] : []));
      const history = panel("Published revisions",
        table(["Revision", "Published", "Template digest", "Action"], revisions.map(revision => [
          versioned(revision.ref.identity, revision.ref.revision), dateTime(revision.published_at),
          element("span", revision.definition_sha256, "codes"),
          canOperate() ? button("Clone revision " + revision.ref.revision, () => void openDraft(null, revision).catch(reportError)) : "Read only",
        ]), "Publish a saved draft to create its first revision."));
      if (!draft) {
        detail.replaceChildren(authoring);
        return;
      }
      const variants = [draft, ...revisions];
      const variant = select(variants, "Choose saved content", row => row.ref ? versioned(row.ref.identity, row.ref.revision) : "Saved draft");
      variant.value = "0";
      const preview = element("div");
      function readyPreview() {
        const row = selectValue(variant, variants);
        if (!row) {
          preview.replaceChildren(empty("Select a saved draft or revision."));
          return;
        }
        const vars = variableInputs(row.definition.template);
        const result = liveStatus();
        const renderPrompt = button("Resolve preview", async () => {
          try {
            const resolved = await api(endpoint(draft.asset_id, "preview"), ctx.query, {...ctx, method: "POST", body: {
              variables: vars.values(), revision: row.ref?.revision ?? null,
            }});
            if (result.isConnected && !ctx.signal.aborted) {
              result.replaceChildren(element("pre", resolved.content), element("p", resolved.character_count + " characters"));
              result.hidden = false;
            }
          } catch (error) {
            if (error.status === 401) return reportError(error);
            showStatus(result, errorMessage(error), true);
          }
        });
        preview.replaceChildren(vars.fields, renderPrompt, result);
      }
      variant.addEventListener("change", readyPreview);
      readyPreview();
      const names = row => versioned(row.ref.identity, row.ref.revision);
      const left = select(revisions, "Choose baseline revision", names);
      const right = select(revisions, "Choose candidate revision", names);
      left.id = "prompt-baseline";
      right.id = "prompt-candidate";
      const delta = element("div", null, "split");
      const compare = () => {
        const a = selectValue(left, revisions);
        const b = selectValue(right, revisions);
        delta.replaceChildren();
        if (a && b && a !== b) {
          delta.append(panel("Baseline · " + names(a), element("pre", a.definition.template)),
            panel("Candidate · " + names(b), element("pre", b.definition.template)));
        }
      };
      for (const control of [left, right]) control.addEventListener("change", compare);
      detail.replaceChildren(authoring, history, panel("Resolved preview", field("Source", variant), preview),
        ...(revisions.length > 1 ? [panel("Compare revisions",
          append(element("div", null, "fields guided-fields"), field("Baseline", left), field("Candidate", right)), delta)] : []));
    }
    target.replaceChildren(status, append(element("div", null, "asset-layout"), directory, detail));
    await openDraft(drafts[0] ?? null);
  }

  const evidenceAssetPath = "/v1/research-assets/evidence/";

  function checkField(label, control) {
    return append(element("label", null, "check-field"), control, element("span", label));
  }

  function objectFieldsEditor(initial = [], changed = () => {}, withValues = false) {
    const rows = initial.map(row => structuredClone(row));
    const box = element("div", null, "wide-field");
    box.dataset.objectFields = "true";
    const listing = element("div");
    const name = element("input");
    name.dataset.objectName = "true";
    const kinds = ["string", "integer", "number", "boolean"];
    const kind = select(kinds, "Choose field type");
    kind.value = "0";
    const value = element("input");
    value.dataset.objectValue = "true";
    const status = liveStatus();
    const render = () => listing.replaceChildren(table(
      ["Field", "Type", withValues ? "Value" : "Allowed strings", ""],
      rows.map((row, index) => [row.name, row.kind,
        withValues ? String(row.value) : (row.choices ?? []).join(", "),
        button("Remove " + row.name, () => { rows.splice(index, 1); render(); changed(); })]),
      "Add required fields."));
    const add = button(withValues ? "Add object value" : "Add schema field", () => {
      const fieldName = name.value.trim();
      const fieldKind = selectValue(kind, kinds);
      if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(fieldName) ||
          rows.some(row => row.name === fieldName) || rows.length >= 32) {
        showStatus(status, "Use a distinct field name; at most 32 fields are supported.", true);
        return;
      }
      const row = {name: fieldName, kind: fieldKind};
      if (withValues) {
        if (fieldKind === "boolean" && !["true", "false"].includes(value.value)) {
          showStatus(status, "Enter true or false for a boolean.", true); return;
        }
        row.value = fieldKind === "string" ? value.value : fieldKind === "boolean" ?
          value.value === "true" : Number(value.value);
        if (["number", "integer"].includes(fieldKind) &&
            (!value.value.trim() || !Number.isFinite(row.value) ||
              (fieldKind === "integer" && !Number.isSafeInteger(row.value)))) {
          showStatus(status, "Enter a finite number of the selected type.", true); return;
        }
      } else row.choices = fieldKind === "string" ?
        value.value.split(",").map(item => item.trim()).filter(Boolean) : [];
      rows.push(row);
      name.value = value.value = "";
      showStatus(status); render(); changed();
    });
    box.append(listing, append(element("div", null, "fields guided-fields"),
      field("Object field name", name), field("Object field type", kind),
      field(withValues ? "Object field value" : "Allowed strings (optional, comma separated)", value)), add, status);
    render();
    return {element: box, schema: () => ({fields: structuredClone(rows)}),
      value: () => Object.fromEntries(rows.map(row => [row.name, row.value]))};
  }

  function jsonValue(label, value = "") {
    const input = editor(typeof value === "string" ? value : jsonText(value), 3);
    input.dataset.assetValue = label.toLowerCase().replaceAll(" ", "-");
    const structured = element("input");
    structured.type = "checkbox";
    structured.checked = typeof value !== "string";
    const objectRows = value && typeof value === "object" && !Array.isArray(value) ?
      Object.entries(value).map(([name, value]) => ({name, value,
        kind: typeof value === "number" ? (Number.isInteger(value) ? "integer" : "number") : typeof value})) : [];
    const builder = objectFieldsEditor(objectRows, () => {}, true);
    builder.element.hidden = true;
    const toggle = button("Build object fields", () => {
      builder.element.hidden = !builder.element.hidden;
      input.disabled = structured.disabled = !builder.element.hidden;
    });
    return {
      fields: append(element("div"), field(label, input), checkField("Read as structured JSON", structured), toggle, builder.element),
      value: () => !builder.element.hidden ? builder.value() : structured.checked ? JSON.parse(input.value) : input.value,
    };
  }

  function caseEditor(initial, changed) {
    const cases = initial.map(item => structuredClone(item));
    const container = element("div");
    function render(selected = -1) {
      const current = cases[selected];
      const picker = select(cases, "Add a new case", item => item.case_id + " · " + item.split);
      picker.disabled = false;
      picker.value = selected === -1 ? "" : String(selected);
      picker.addEventListener("change", () => render(picker.value ? Number(picker.value) : -1));
      const identity = element("input");
      identity.id = "dataset-case-id";
      identity.value = current?.case_id ?? "";
      const split = select(["development", "evaluation"], "Choose a split");
      split.id = "dataset-case-split";
      split.value = current?.split === "evaluation" ? "1" : "0";
      const input = jsonValue("Visible input", current ? current.input : "");
      const expected = jsonValue("Expected output", current ? current.expected : "");
      const fields = append(element("div", null, "split"), input.fields, expected.fields);
      const status = liveStatus();
      const save = button(current ? "Apply case changes" : "Add case", () => {
        try {
          const id = identity.value.trim();
          if (!id || !split.value) throw new Error("Enter a case ID and split.");
          if (cases.some((item, index) => item.case_id === id && index !== selected)) {
            throw new Error("Choose a distinct case ID.");
          }
          const row = {case_id: id, split: selectValue(split, ["development", "evaluation"]), input: input.value(), expected: expected.value()};
          if (current) cases[selected] = row;
          else cases.push(row);
          changed();
          render();
        } catch (error) {
          showStatus(status, error instanceof SyntaxError ? "Enter valid JSON or choose text input." : error.message, true);
        }
      });
      const totals = cases.reduce((value, row) => {
        value[row.split] += 1;
        return value;
      }, {development: 0, evaluation: 0});
      const chips = append(element("div", null, "count-chips"),
        ...[["All cases", cases.length], ["Development", totals.development], ["Held-out (evaluation)", totals.evaluation]].map(([label, count]) =>
          append(element("span", null, "chip"), element("span", label), element("b", String(count)))));
      const search = element("input");
      search.type = "search";
      search.placeholder = "Search case ID or content";
      search.setAttribute("aria-label", "Search cases");
      const splitFilter = select(["development", "evaluation"], "All splits");
      splitFilter.setAttribute("aria-label", "Filter by split");
      const listing = element("div");
      const preview = value => {
        const text = typeof value === "string" ? value : jsonText(value);
        return text.length > 80 ? text.slice(0, 79) + "…" : text;
      };
      const showListing = () => {
        const query = search.value.trim().toLowerCase();
        const wanted = selectValue(splitFilter, ["development", "evaluation"]);
        const rows = cases.map((row, index) => [row, index]).filter(([row]) => (!wanted || row.split === wanted) &&
          [row.case_id, typeof row.input === "string" ? row.input : jsonText(row.input), typeof row.expected === "string" ? row.expected : jsonText(row.expected)]
            .some(value => value.toLowerCase().includes(query)));
        listing.replaceChildren(table(["Case", "Split", "Visible input", "Expected output", ""], rows.slice(0, 200).map(([row, index]) => [
          row.case_id, row.split === "evaluation" ? "held-out" : row.split, preview(row.input), preview(row.expected), button("Edit " + row.case_id, () => render(index), "link-button"),
        ]), cases.length ? "No case matches the search or split." : "No cases yet. Add one below or import a file."),
        ...(rows.length > 200 ? [element("p", "Showing the first 200 of " + rows.length + " matching cases. Narrow the search to see others.", "muted")] : []));
      };
      search.addEventListener("input", showListing);
      splitFilter.addEventListener("change", showListing);
      showListing();
      container.replaceChildren(chips,
        ...(cases.length ? [append(element("div", null, "toolbar"), search, splitFilter)] : []), listing,
        element("h3", current ? "Edit case " + current.case_id : "Add a case"),
        append(element("div", null, "fields guided-fields"), field("Select case", picker), field("Case identity", identity), field("Split", split)),
        fields, status, append(element("div", null, "actions"), save, ...(current ? [button("Remove case from draft", () => {
          cases.splice(selected, 1);
          changed();
          render();
        })] : [])));
    }
    render();
    return {element: container, cases};
  }

  const evaluatorMethods = {
    "exact-match": ["Exact match", "The output must equal the expected value exactly, including case and spacing.", "“Paris” passes against “Paris”; “paris” fails."],
    "normalized-string": ["Text match, ignoring case and spacing", "Compares text after trimming, collapsing spaces and ignoring letter case.", "“ Paris ” passes against “paris”."],
    "json-fields": ["Compare JSON fields", "The output must be a JSON object whose listed fields equal the expected object's fields.", "Compare field answer: {\"answer\": \"21H\"}."],
    schema: ["Structure check", "The output must be a JSON object with the required fields and types. Values are not compared.", "Requires answer as a string."],
    all: ["Structure and fields", "Applies the structure check and the field comparison; both must pass.", "Structure answer:string, then compare answer."],
  };
  function slugify(text) {
    return text.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64);
  }
  function issueText(problem) {
    const text = String(problem ?? "invalid");
    const index = text.indexOf(": ");
    return index > 0 && /^[a-z0-9-]+$/.test(text.slice(0, index)) ? text.slice(index + 2) : text;
  }
  // Format guessed from the first character; the user can still change it.
  function detectFormat(text) {
    const start = text.replace(/^\uFEFF/, "").trimStart();
    return start.startsWith("[") ? "json" : start.startsWith("{") ? "jsonl" : /^case_id\s*,/.test(start) ? "csv" : null;
  }
  function issueSentence(issues) {
    return issues.slice(0, 3).map(item => (item.row !== null && item.row !== undefined ? "Row " + item.row : "Request") +
      (item.field ? ", " + item.field : "") + ": " + issueText(item.problem)).join("; ") + (issues.length > 3 ? "; and " + (issues.length - 3) + " more." : ".");
  }
  function issueList(error) {
    if (!error.issues?.length) return element("span");
    return append(element("div", null, "issues"), element("strong", "What to fix"),
      table(["Row", "Field", "Problem"], error.issues.map(item => [item.row ?? "—", item.field ?? "—", issueText(item.problem)]), ""),
      element("p", "Row numbers count cases from 1. Values are not shown, so nothing sensitive appears here.", "muted"));
  }
  // PASS or FAIL with actual against expected and the rule explanation.
  function evaluatorVerdict(reply, definition, sample) {
    const show = value => typeof value === "string" ? value : jsonText(value);
    const checks = Array.isArray(reply.checks) ? reply.checks : [];
    const [label] = evaluatorMethods[definition.method] ?? [definition.method];
    return append(element("div", null, "result-card " + (reply.passed ? "pass" : "fail")),
      append(element("p", null, "verdict"), element("strong", reply.passed ? "PASS" : "FAIL"),
        element("span", reply.passed ? "Sample passed." : "Sample failed.")),
      append(element("div", null, "side-by-side"),
        append(element("div"), element("span", "Actual output", "muted"), element("pre", show(sample.actual))),
        append(element("div"), element("span", "Expected", "muted"), element("pre", show(sample.expected)))),
      checks.length ? table(["Check", "Result", "Explanation"], checks.map(item => [evaluatorMethods[item.rule]?.[0] ?? item.rule ?? label,
        element("span", item.passed ? "Pass" : "Fail", "badge " + (item.passed ? "good" : "bad")), item.explanation ?? item.detail ?? ""]), "") :
        element("p", "Rule: " + label + ". " + (evaluatorMethods[definition.method]?.[1] ?? ""), "subhead"));
  }

  // A declared public dataset's origin, shown wherever it is edited or linked.
  function datasetSourceSummary(source) {
    return append(element("details", null, "drawer"), append(element("summary"), "Public labelled dataset · " + source.name + " ",
      element("span", source.license, "badge")),
      metadata([["Source", source.source_url], ["Pinned revision", source.revision], ["License", source.license],
        ["Attribution", source.attribution], ["Source content SHA-256", source.content_sha256], ["Data use", source.data_use],
        ["Provider transmission", source.provider_transmission ? "Permitted by the owner" : "Not permitted"]]),
      element("p", "Dataset origin is separate from execution evidence: a fixture provider still produces synthetic evidence, a real provider measured evidence.", "subhead"));
  }

  async function loadManagedAssets(ctx, kind) {
    const target = scoped(ctx, kind);
    if (!target) return;
    if (!isOwner()) {
      target.replaceChildren(panel("Research asset access", empty("An owner key is required to manage evaluator definitions and dataset expected outputs.")));
      return;
    }
    const base = evidenceAssetPath + kind;
    const dataset = kind === "datasets";
    const noun = dataset ? "dataset" : "evaluator";
    const source = await api(base, ctx.query, ctx);
    if (ctx.signal.aborted) return;
    const directory = element("div");
    const detail = element("div");
    const status = liveStatus();
    const drafts = new Map(source.map(item => [item.asset_id, item]));
    let selection = 0;
    const address = (id, suffix) => base + "/" + encodeURIComponent(id) + "/" + suffix;
    function errorText(error) {
      return {
        "dataset-import-invalid": "Check the dataset format, case IDs, distinct inputs and split labels.",
        "invalid-request": "Check required fields, split labels and duplicate cases or evaluator fields.",
        "asset-draft-changed": "The stored draft has changed. Copy your edits before refreshing.",
        "study-provider-task-required": "Select an installed provider text task.",
        "study-evaluator-fields-incompatible": "This evaluator cannot pass for the task output contract. Answer tasks compare only the answer field; object tasks and combined criteria cannot use normalized string comparison.",
        "study-cases-must-be-text-answers": "Development cases must use a text input and an expected answer matching the task output contract.",
      }[error.code] ?? errorMessage(error);
    }

    async function openAsset(draft = null) {
      const operation = ++selection;
      showStatus(status);
      directory.replaceChildren(panel(dataset ? "Project datasets" : "Project evaluators",
        table(["Name", "Draft edit"], [...drafts.values()].map(item => [
          append(element("span"), button(item.definition.title, () => void openAsset(item).catch(reportError), "link-button"), element("br"), element("span", item.asset_id, "codes muted")), item.edit,
        ]), "No " + kind + " have been registered."),
        button("New " + noun, () => void openAsset().catch(reportError), "button")));
      const versions = draft ? await api(address(draft.asset_id, "revisions"), ctx.query, ctx) : [];
      if (ctx.signal.aborted || operation !== selection) return;
      const identity = element("input");
      identity.id = kind + "-identity";
      identity.value = draft?.asset_id ?? "";
      identity.disabled = Boolean(draft);
      const title = element("input");
      title.id = kind + "-title";
      title.value = draft?.definition.title ?? "";
      const methodOptions = ["exact-match", "normalized-string", "json-fields", "schema", "all"];
      const method = select(methodOptions, "Choose a declarative evaluator");
      method.id = "evaluator-method";
      method.value = String(methodOptions.indexOf(draft?.definition.method ?? "exact-match"));
      method.hidden = true;
      const methodCards = append(element("div", null, "method-grid"), ...methodOptions.map((id, index) => {
        const [label, description, example] = evaluatorMethods[id];
        const radio = element("input");
        radio.type = "radio";
        radio.name = "evaluator-method-choice";
        radio.value = id;
        radio.dataset.method = id;
        radio.checked = method.value === String(index);
        radio.addEventListener("change", () => {
          method.value = String(index);
          method.dispatchEvent(new Event("change"));
          markChanged();
        });
        return append(element("label", null, "method-option"), radio,
          append(element("span"), element("strong", label), element("small", description), element("small", "Example: " + example, "muted")));
      }));
      methodCards.setAttribute("role", "radiogroup");
      methodCards.setAttribute("aria-label", "Evaluation method");
      const keys = element("input");
      keys.value = (draft?.definition.criteria?.find(row => row.method === "json-fields")?.fields ?? draft?.definition.fields)?.join(", ") ?? "";
      keys.id = "evaluator-fields";
      const schemaEditor = objectFieldsEditor(
        (draft?.definition.output_schema ?? draft?.definition.criteria?.find(row => row.method === "schema")?.output_schema)?.fields ?? [],
        () => markChanged());
      const keysField = field("JSON fields to compare (comma separated)", keys);
      function showFields() {
        const selected = selectValue(method, methodOptions);
        keys.disabled = !["json-fields", "all"].includes(selected);
        keysField.hidden = keys.disabled;
        schemaEditor.element.hidden = !["schema", "all"].includes(selected);
      }
      method.addEventListener("change", showFields);
      showFields();
      const markChanged = () => { publish.disabled = true; };
      const cases = dataset ? caseEditor(draft?.definition.cases ?? [], markChanged) : null;
      const definition = () => {
        // A declared public source is kept on every save; it is never dropped silently.
        if (dataset) return {title: title.value, cases: cases.cases, ...(draft?.definition.source ? {source: draft.definition.source} : {})};
        const selected = selectValue(method, methodOptions);
        const fields = keys.value.split(",").map(key => key.trim()).filter(Boolean);
        if (selected === "all") return {title: title.value, method: "all", fields: [], criteria: [
          {method: "schema", output_schema: schemaEditor.schema()},
          {method: "json-fields", fields},
        ]};
        return {title: title.value, method: selected, fields: selected === "json-fields" ? fields : [],
          ...(selected === "schema" ? {output_schema: schemaEditor.schema()} : {})};
      };
      for (const control of [title, method, keys]) control.addEventListener("input", markChanged);
      const save = button("Save " + noun + " draft", async () => {
        const id = identity.value.trim();
        if (!id || !title.value.trim()) {
          showStatus(status, "Enter an identity and title.", true);
          (!id ? identity : title).focus();
          return;
        }
        if (dataset && !cases.cases.length) {
          const pasted = document.querySelector("#dataset-import-content")?.value.trim();
          showStatus(status, pasted ? "The draft has no cases yet. To use the pasted content, choose Import into draft below; Save keeps only the cases listed above." :
            "Add at least one case, or import a file below.", true);
          return;
        }
        try {
          save.disabled = true;
          const saved = await api(address(id, "draft"), ctx.query, {...ctx, method: "PUT",
            body: {expected_edit: draft?.edit ?? 0, definition: definition()}});
          drafts.set(id, saved);
          if (!ctx.signal.aborted && operation === selection) {
            await openAsset(saved);
            showStatus(status, "Saved " + noun + " draft edit " + saved.edit + ".");
          }
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorText(error) + (error.issues.length ? " " + issueSentence(error.issues) : ""), true);
        } finally { save.disabled = false; }
      }, "button primary");
      const publish = button("Publish " + noun + " revision", async () => {
        if (!window.confirm("Publish an immutable revision of this saved " + noun + "?")) return;
        try {
          publish.disabled = true;
          const result = await api(address(draft.asset_id, "publish"), ctx.query, {...ctx, method: "POST",
            body: {expected_edit: draft.edit}});
          if (!ctx.signal.aborted && operation === selection) {
            await openAsset(draft);
            showStatus(status, "Published " + versioned(result.ref.identity, result.ref.revision) + ".");
          }
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorText(error), true);
          publish.disabled = false;
        }
      });
      if (!draft) {
        // A new asset's identity follows its title until the user edits it.
        let derived = true;
        identity.addEventListener("input", () => { derived = identity.value === ""; });
        title.addEventListener("input", () => {
          if (derived) identity.value = slugify(title.value);
          identity.setCustomValidity(drafts.has(identity.value.trim()) ? "That identity already exists. Choose another." : "");
        });
        identity.addEventListener("input", () => identity.setCustomValidity(drafts.has(identity.value.trim()) ? "That identity already exists. Choose another." : ""));
      }
      const latest = versions.at(-1);
      const lifecycle = append(element("p", null, "lifecycle"),
        element("span", draft ? "Draft · edit " + draft.edit : "New draft · not saved", "badge"),
        element("span", latest ? "Published " + versioned(latest.ref.identity, latest.ref.revision) + (latest.definition_sha256 === draft?.definition_sha256 ? "" : "") : "Not published yet", latest ? "badge good" : "badge warn"),
        element("span", "Experiments always use a published revision; drafts are never used by a run.", "muted"));
      const stepTitle = (number, text) => element("h3", number + ". " + text, "step-title");
      const authoring = panel(draft ? "Edit " + noun + " draft" : "New " + noun, lifecycle,
        ...(dataset ? [] : [stepTitle(1, "Name the evaluator")]),
        append(element("div", null, "fields guided-fields"), field("Title", title), field("Identity", identity)),
        ...(dataset ? [] : [element("p", draft ? "The identity is fixed after the first save." : "The identity is derived from the title; you can edit it until the first save.", "field-help")]),
        dataset ? append(element("div"), ...(draft?.definition.source ? [datasetSourceSummary(draft.definition.source)] : []), cases.element) :
          append(element("div"), stepTitle(2, "Choose how outputs are judged"), methodCards, method,
          append(element("div", null, "fields guided-fields"), keysField), schemaEditor.element),
        append(element("div", null, "actions"), save, ...(draft ? [publish] : [])),
        element("p", "Save keeps an editable draft. Publish creates an immutable revision that suites and runs can pin.", "subhead"));
      const revisionPanel = panel("Published revisions", table(["Revision", "Published", "Contents"], versions.map(row => [
        versioned(row.ref.identity, row.ref.revision), dateTime(row.published_at),
        append(element("details"), element("summary", "Inspect"), dataset
          ? table(["Case", "Split", "Visible input", "Expected output"], row.definition.cases.map(item =>
            [item.case_id, item.split, jsonText(item.input), jsonText(item.expected)]), "No cases.")
          : metadata([["Method", evaluatorMethods[row.definition.method]?.[0] ?? row.definition.method], ["Fields", row.definition.fields.join(", ") || "None"]]),
          metadata([["Definition digest", element("span", row.definition_sha256, "codes")]])),
      ]), "No immutable revisions have been published."));
      if (!dataset) {
        const actual = jsonValue("Sample actual output");
        const expected = jsonValue("Sample expected output");
        const result = element("div");
        result.setAttribute("aria-live", "polite");
        // A verdict describes the inputs it was computed from; any change clears it.
        for (const box of [actual.fields, expected.fields]) {
          box.addEventListener("input", () => result.replaceChildren());
          box.addEventListener("change", () => result.replaceChildren());
        }
        const sources = ["Manual sample", "Case from a published dataset"];
        const sourcePicker = select(sources, "Choose the sample source");
        sourcePicker.value = "0";
        sourcePicker.id = "evaluator-preview-source";
        const casePicker = element("div");
        let caseChoices = null;
        const sourceHelp = element("p", "Type an actual output and the expected value. Nothing is saved.", "field-help");
        sourcePicker.addEventListener("change", async () => {
          casePicker.replaceChildren();
          result.replaceChildren();
          if (sourcePicker.value !== "1") { sourceHelp.textContent = "Type an actual output and the expected value. Nothing is saved."; return; }
          sourceHelp.textContent = "Pick a case: its expected value fills the right side. Type what a model might answer on the left.";
          try {
            if (!caseChoices) {
              const datasets = await api(evidenceAssetPath + "datasets", ctx.query, ctx);
              const revisions = (await Promise.all(datasets.map(item => api(evidenceAssetPath + "datasets/" + encodeURIComponent(item.asset_id) + "/revisions", ctx.query, ctx)))).flat();
              caseChoices = revisions.flatMap(row => row.definition.cases.map(item => ({label: versioned(row.ref.identity, row.ref.revision) + " · " + item.case_id + " (" + item.split + ")", item})));
            }
            if (!caseChoices.length) { casePicker.append(empty("No published dataset cases. Publish a dataset first, or use a manual sample.")); return; }
            const chooser = select(caseChoices, "Choose a case", row => row.label);
            chooser.id = "evaluator-preview-case";
            const shown = element("p", null, "muted");
            chooser.addEventListener("change", () => {
              const row = selectValue(chooser, caseChoices);
              result.replaceChildren();
              if (!row) return;
              const box = document.querySelector('[data-asset-value="sample-expected-output"]');
              const text = typeof row.item.expected === "string" ? row.item.expected : jsonText(row.item.expected);
              box.value = text;
              const structured = box.closest("div").querySelector("input[type=checkbox]");
              if (structured) structured.checked = typeof row.item.expected !== "string";
              shown.textContent = "Case input: " + (typeof row.item.input === "string" ? row.item.input : jsonText(row.item.input));
            });
            casePicker.append(field("Dataset case", chooser), shown);
          } catch (error) {
            if (error.status === 401) return reportError(error);
            casePicker.append(empty(errorText(error)));
          }
        });
        const evaluate = button("Evaluate sample", async () => {
          let sample;
          try {
            sample = {actual: actual.value(), expected: expected.value()};
          } catch {
            result.replaceChildren(callout("Enter valid JSON, or clear “Read as structured JSON” to compare plain text.", [], "warn"));
            return;
          }
          try {
            const definitionValue = definition();
            const reply = await api("/v1/research-assets/evaluator-preview", ctx.query, {...ctx, method: "POST", body: {
              definition: definitionValue, ...sample,
            }});
            result.replaceChildren(evaluatorVerdict(reply, definitionValue, sample));
          } catch (error) {
            if (error.status === 401) return reportError(error);
            result.replaceChildren(callout(errorText(error), [], "warn"));
          }
        }, "button primary");
        detail.replaceChildren(authoring, panel("3. Test the rule",
          element("p", "Check the rule on examples before publishing. The preview uses the current form, saved or not, and never calls a model.", "subhead"),
          append(element("div", null, "fields guided-fields"), field("Sample source", sourcePicker)), sourceHelp, casePicker,
          append(element("div", null, "side-by-side"), actual.fields, expected.fields), append(element("div", null, "actions"), evaluate), result),
          panel("4. Review and publish", element("p", latest ? "Latest published revision: " + versioned(latest.ref.identity, latest.ref.revision) + ". Publishing again creates a new revision; earlier revisions and the runs that pinned them stay unchanged." :
            "Save the draft, test it, then publish to make it available to suites.", "subhead")), revisionPanel);
        return;
      }
      const formats = ["json", "jsonl", "csv"];
      const format = select(formats, "Choose an import format");
      format.value = "0";
      const content = editor("", 5);
      content.id = "dataset-import-content";
      content.addEventListener("input", () => {
        const guessed = detectFormat(content.value);
        if (guessed) { format.value = String(formats.indexOf(guessed)); showExample(); }
      });
      const file = element("input");
      file.type = "file";
      file.accept = ".json,.jsonl,.csv";
      file.addEventListener("change", async () => {
        const selected = file.files?.[0];
        if (!selected) return;
        if (selected.size > 900000) {
          showStatus(status, "Use a file smaller than 900 KB.", true);
          return;
        }
        const suffix = selected.name.split(".").at(-1)?.toLowerCase();
        if (formats.includes(suffix)) format.value = String(formats.indexOf(suffix));
        content.value = await selected.text().catch(() => "");
      });
      const importIssues = element("div");
      importIssues.setAttribute("aria-live", "polite");
      const importAction = button("Import into draft", async () => {
        importIssues.replaceChildren();
        try {
          importAction.disabled = true;
          const imported = await api(address(identity.value.trim(), "import"), ctx.query, {...ctx, method: "POST", body: {
            title: title.value, expected_edit: draft?.edit ?? 0, format: selectValue(format, formats), content: content.value,
          }});
          drafts.set(imported.asset_id, imported);
          if (operation === selection && !ctx.signal.aborted) {
            await openAsset(imported);
            showStatus(status, "Imported " + imported.definition.cases.length + " validated cases.");
          }
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorText(error), true);
          importIssues.replaceChildren(issueList(error));
        }
        finally { importAction.disabled = false; }
      });
      const examples = {
        json: '[\n  {"case_id": "dev-01", "split": "development", "input": "Fictional question one", "expected": "label-a"},\n  {"case_id": "eval-01", "split": "evaluation", "input": "Fictional question two", "expected": "label-b"}\n]',
        jsonl: '{"case_id": "dev-01", "split": "development", "input": "Fictional question one", "expected": "label-a"}\n{"case_id": "eval-01", "split": "evaluation", "input": "Fictional question two", "expected": "label-b"}',
        csv: 'case_id,split,input,expected\ndev-01,development,"""Fictional question one""","""label-a"""\neval-01,evaluation,"""Fictional question two""","""label-b"""',
      };
      const example = element("pre", examples.json, "code-example");
      const showExample = () => { example.textContent = examples[selectValue(format, formats) ?? "json"]; };
      format.addEventListener("change", showExample);
      const useExample = button("Use this example", () => { content.value = example.textContent; });
      const importPanel = panel("Import a dataset",
        element("p", "Set the title above, then paste or choose a file. Importing replaces the saved draft after validation; published revisions never change.", "subhead"),
        append(element("div", null, "fields guided-fields"), field("Format", format), field("File", file)), field("Import content", content),
        append(element("details", null, "drawer"), element("summary", "Format and a valid example"),
          element("p", "Each case needs case_id, split (development or evaluation), input and expected. Case IDs must be distinct. In CSV, the input and expected columns hold JSON values, so text is written as a quoted JSON string.", "subhead"),
          example, useExample),
        importIssues, importAction);
      importPanel.id = "dataset-import";
      const jump = button("Have a file? Import JSON, JSONL or CSV instead", () => {
        importPanel.scrollIntoView({block: "start"});
        content.focus({preventScroll: true});
      }, "link-button");
      cases.element.before(jump);
      detail.replaceChildren(authoring, importPanel, revisionPanel);
      if (versions.length && workstationStatus?.inference_configured) {
        const attach = append(element("details", null, "drawer"), element("summary", "Link a development study suite"));
        attach.addEventListener("toggle", () => {
          if (!attach.open || attach.childElementCount > 1) return;
          void linkManagedSuite(ctx, versions, attach, status).catch(reportError);
        });
        detail.append(panel("Use in experiments", attach));
      }
    }
    target.replaceChildren(status, append(element("div", null, "asset-layout"), directory, detail));
    await openAsset(source[0] ?? null);
  }

  async function linkManagedSuite(ctx, versions, target, status) {
    const [evaluators, tasks] = await Promise.all([
      api(evidenceAssetPath + "evaluators", ctx.query, ctx), allPages("/v1/tasks", ctx.query, ctx),
    ]);
    if (ctx.signal.aborted || !target.isConnected) return;
    const providerTasks = tasks.filter(task => task.input_contract_id === "provider-text-v1" &&
      ["provider-answer-v1", "provider-object-v1"].includes(task.output_contract_id));
    const data = select(versions, "Choose a published dataset", item => versioned(item.ref.identity, item.ref.revision));
    const task = select(providerTasks, "Choose an installed provider task", item => versioned(item.scope.task_id, item.scope.task_version));
    const evaluator = select(evaluators, "Choose an evaluator asset", item => item.definition.title);
    const revision = element("div");
    let ready = [];
    let choice = null;
    let sequence = 0;
    evaluator.addEventListener("change", async () => {
      choice = null;
      revision.replaceChildren();
      const number = ++sequence;
      const item = selectValue(evaluator, evaluators);
      if (!item) return;
      try {
        ready = await api(evidenceAssetPath + "evaluators/" + encodeURIComponent(item.asset_id) + "/revisions", ctx.query, ctx);
        if (number !== sequence || ctx.signal.aborted) return;
        const picker = select(ready, "Choose a compatible published revision", row => versioned(row.ref.identity, row.ref.revision));
        picker.addEventListener("change", () => { choice = selectValue(picker, ready); });
        revision.append(field("Evaluator revision", picker));
      } catch (error) { showStatus(status, errorMessage(error), true); }
    });
    const synthetic = element("input");
    synthetic.type = "checkbox";
    synthetic.id = "managed-suite-synthetic";
    // The attestation follows the dataset's recorded origin: fictional fixtures,
    // or a declared public labelled dataset the owner approves for transmission.
    const attestation = element("div");
    const publicSource = () => selectValue(data, versions)?.definition?.source ?? null;
    function showAttestation() {
      synthetic.checked = false;
      const source = publicSource();
      attestation.replaceChildren(source ? append(element("div"),
        callout("Public labelled dataset: " + source.name + " · revision " + source.revision + " · " + source.license + ". " +
          (source.provider_transmission ? "Its declaration permits sending cases to the provider." : "Its declaration does not permit sending cases to a provider, so it cannot be linked."), [], source.provider_transmission ? "" : "warn"),
        checkField("I approve sending these development cases to the provider under the recorded source, license and data-use declaration", synthetic)) :
        checkField("The development split contains fictional fixtures", synthetic));
    }
    data.addEventListener("change", showAttestation);
    showAttestation();
    const create = button("Register scoped development suite", async () => {
      const selectedData = selectValue(data, versions);
      const sourceTask = selectValue(task, providerTasks);
      if (!selectedData || !sourceTask || !choice) {
        showStatus(status, "Select a dataset revision, provider task and compatible published evaluator.", true);
        return;
      }
      const source = publicSource();
      if (!synthetic.checked) {
        showStatus(status, source ? "Approve sending the declared public dataset's development cases to the provider." :
          "Confirm that the development split contains fictional fixture cases.", true);
        synthetic.focus();
        return;
      }
      if (!window.confirm("Create a new immutable task version with these pinned development inputs?")) return;
      try {
        create.disabled = true;
        const next = Math.max(...tasks.filter(row => row.scope.task_id === sourceTask.scope.task_id).map(row => row.scope.task_version)) + 1;
        const suite = await api("/v1/research-assets/study-suites", ctx.query, {...ctx, method: "POST", body: {
          ...(source ? {public_dataset_use: true} : {synthetic_development: true}), source_task: sourceTask.scope, task_version: next,
          dataset: selectedData.ref, evaluator: choice.ref,
        }});
        showStatus(status, "Registered " + versioned(suite.ref.identity, suite.ref.revision) + ". Open Experiments to select it.");
      } catch (error) { showStatus(status, errorMessage(error), true); }
      finally { create.disabled = false; }
    });
    target.append(empty("Only development cases are staged. Held-out cases stay in the published dataset."),
      append(element("div", null, "fields guided-fields"), field("Dataset revision", data), field("Provider task", task),
        field("Evaluator", evaluator)), revision, attestation, create);
  }


  async function providerStrategyChoices(ctx) {
    if (!isOwner() || state.info.project_ids.length || !workstationStatus?.inference_configured) return [];
    const scope = ctx.project;
    const records = await api("/v1/provider-connections", {}, ctx);
    const latest = [...new Map(records.map(row => [row.ref.identity, row])).values()];
    const matching = latest.filter(row => row.enabled && row.projects.includes(scope.project_id));
    const groups = await Promise.all(matching.map(async connection => {
      const query = {connection_id: connection.ref.identity};
      const [models, prices] = await Promise.all([
        api("/v1/provider-models", query, ctx), api("/v1/provider-prices", query, ctx),
      ]);
      const currentModels = [...new Map(models.map(row => [row.ref.identity, row])).values()];
      const currentPrices = new Map(prices.map(row => [row.ref.identity, row]));
      return currentModels.flatMap(model => {
        const price = currentPrices.get(model.pricing?.identity);
        const caps = model.capabilities;
        if (!model.enabled || !price || price.ref.revision !== model.pricing.revision ||
            Date.parse(price.expires_at) <= Date.now() ||
            !scope.allowed_models.some(row => row.provider_id === connection.provider && row.model_id === model.requested_model) ||
            !connection.allowed_models.includes(model.requested_model) || !caps.structured_output ||
            !caps.modalities?.includes("text") || !caps.max_context_tokens || !caps.max_output_tokens ||
            caps.cache_write_billing == null || price.reasoning_billing === "separate" ||
            (caps.reasoning !== false && (connection.provider !== "openai" || price.reasoning_billing !== "included-in-output")) ||
            price.tiers.some(tier => tier.cached_read == null ||
              (caps.cache_write_billing !== "none" && tier.cache_write_short == null) ||
              (caps.cache_write_billing === "tiered" && tier.cache_write_long == null))) return [];
        return [{connection, model, price}];
      });
    }));
    return groups.flat();
  }

  function providerModelProfile({connection, model, price}) {
    const caps = model.capabilities;
    const highestRate = fieldName => price.tiers.reduce((highest, tier) =>
      Number(tier[fieldName]) > Number(highest) ? tier[fieldName] : highest, "0");
    const cacheHigh = highestRate("cache_write_long");
    const cacheLow = highestRate("cache_write_short");
    return {
      provider_id: connection.provider, model_id: model.requested_model,
      capabilities: {
        text_input: true, text_output: true, structured_output: true, max_context_tokens: caps.max_context_tokens,
        tool_calling: false, reasoning: caps.reasoning === true, modalities: ["text"],
      },
      pricing: {
        input_per_million: highestRate("input"), cached_input_per_million: highestRate("cached_read"),
        output_per_million: highestRate("output"), cache_write_per_million: cacheLow,
        ...(Number(cacheHigh) > Number(cacheLow) ? {cache_write_per_million_high: cacheHigh} : {}),
        price_origin: workstationStatus?.mode === "fixture" ? "offline-fixture" : "unverified",
      },
      availability: {eligible: true},
    };
  }

  // The least reasoning a profile documents: none when listed, else the first value.
  function reasoningEffort(model) {
    const efforts = model.capabilities.reasoning === true ? model.capabilities.reasoning_configuration ?? [] : [];
    return efforts.includes("none") ? "none" : efforts[0] ?? null;
  }

  // Input bound the gateway reserves for one request with this profile.
  function reservedInputTokens(model) {
    const caps = model.capabilities;
    return caps.max_input_tokens ?? caps.max_context_tokens;
  }

  const strategyRoles = {
    baseline: ["Baseline", "The current behaviour every candidate is compared with. It answers task inputs as text.", "text"],
    candidate: ["Candidate", "An alternative configuration to measure against the baseline. It answers task inputs as text.", "text"],
    generator: ["Optimizer generator", "Proposes one bounded change per iteration. It returns the canonical proposal object, never task answers.", "object"],
  };

  // Guided registration of one provider-backed strategy for a role. It filters
  // model profiles by output contract, fills the generator's canonical proposal
  // schema from the server, and registers through the same validated endpoints
  // as the advanced form.
  // Guided project revision that permits one more strategy revision. Everything
  // else is copied unchanged; the earlier revision and its records stay as they are.
  function projectRevisionGuide(ctx, {open = false} = {}) {
    const project = ctx.project;
    const next = Math.max(...state.projects.filter(item => item.project_id === project.project_id).map(item => item.version)) + 1;
    const identity = element("input");
    identity.id = "revision-strategy-id";
    identity.maxLength = 90;
    identity.value = (project.task_families.find(item => item !== "candidate-generation") ?? "prompt") + "-candidate-" + (project.allowed_strategies.length + 1);
    const status = liveStatus();
    const review = element("div");
    const prepare = button("Review the new project revision", () => {
      const strategyId = identity.value.trim();
      if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(strategyId)) return showStatus(status, "Strategy ID: use letters, digits, dots, dashes or underscores.", true);
      if (project.allowed_strategies.some(ref => ref.strategy_id === strategyId && ref.version === "1")) return showStatus(status, "That strategy revision is already permitted.", true);
      showStatus(status);
      const definition = {...structuredClone(project), version: next, allowed_strategies: [...project.allowed_strategies, {strategy_id: strategyId, version: "1"}]};
      const confirm = button("Register project revision " + next, async () => {
        if (!window.confirm("Register " + versioned(project.project_id, next) + "? It is immutable; " + versioned(project.project_id, project.version) + " and its records stay unchanged.")) return;
        confirm.disabled = true;
        try {
          const saved = await api("/v1/projects", {}, {...ctx, method: "POST", body: definition});
          await refreshProjects(state.project, ctx);
          showStatus(status, "Registered " + versioned(saved.project_id, saved.version) + ". Switch to it when you are ready to register its tasks and strategies.");
          const target = state.projects.find(item => item.project_id === saved.project_id && item.version === saved.version);
          if (target) review.replaceChildren(button("Switch to " + versioned(saved.project_id, saved.version), () => switchProject(target), "button primary"));
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
          confirm.disabled = false;
        }
      }, "button primary");
      review.replaceChildren(panel("Review " + versioned(project.project_id, next),
        metadata([["Adds permitted strategy", versioned(strategyId, "1")], ["Baseline", versioned(project.baseline.strategy_id, project.baseline.version) + " (unchanged)"],
          ["Models, adapters and limits", "Copied unchanged from " + versioned(project.project_id, project.version)]]),
        callout("Tasks, suites and strategies belong to one project revision. The new revision starts without them: register its tasks, suite and strategies there, for example with the guided journey. Results in " +
          versioned(project.project_id, project.version) + " stay where they are and never move.", [], "warn"),
        append(element("details", null, "drawer"), element("summary", "Exact project definition"), jsonViewer(definition)), confirm));
    }, "button primary");
    const guide = append(element("details", null, "drawer"), element("summary", "Prepare a project revision that permits a new strategy"),
      append(element("div", null, "fields guided-fields"), field("New strategy ID (revision 1)", identity)), append(element("div", null, "actions"), prepare), status, review);
    // Open when it is the only way forward, so the next step is not hidden.
    guide.open = open;
    return guide;
  }

  function strategyWizard(ctx, {choices, registered = [], proposalSchema = null, family = "", onRegistered = () => {}, role: initialRole = "baseline", lockRole = false, prompts = []}) {
    const project = ctx.project;
    const status = liveStatus();
    const review = element("div");
    const roleKeys = Object.keys(strategyRoles);
    const roleSelect = select(roleKeys, "Choose a role", key => strategyRoles[key][0]);
    roleSelect.value = String(roleKeys.indexOf(initialRole));
    roleSelect.disabled = lockRole;
    roleSelect.id = "strategy-wizard-role";
    const roleHelp = element("p", null, "subhead");
    const taken = new Set(registered.map(ref => ref.strategy_id + "@" + ref.version));
    const open = project.allowed_strategies.filter(ref => !taken.has(ref.strategy_id + "@" + ref.version));
    const revision = select(open, "Choose a strategy revision allowed by the project", ref => versioned(ref.strategy_id, ref.version));
    revision.id = "strategy-wizard-revision";
    const modelBox = element("div");
    const families = element("input");
    families.maxLength = 300;
    const prompt = editor("", 5);
    prompt.id = "strategy-wizard-prompt";
    // Instructions come from the inline field or an exact published prompt revision.
    const sourceOptions = [{label: "Write the instructions here"}, ...prompts.map(item => ({label: "Prompt Studio · " + item.definition.title, item}))];
    const source = select(sourceOptions, "Choose where the instructions come from", row => row.label);
    source.id = "strategy-wizard-prompt-source";
    source.value = "0";
    const sourceBox = element("div");
    const promptField = field("System prompt", prompt);
    let bound = null; // {revision, inputs, resolved}
    source.addEventListener("change", async () => {
      bound = null;
      sourceBox.replaceChildren();
      review.replaceChildren();
      const chosenPrompt = selectValue(source, sourceOptions)?.item;
      promptField.hidden = Boolean(chosenPrompt);
      if (!chosenPrompt) return;
      try {
        const revisions = await api(promptPath + "/" + encodeURIComponent(chosenPrompt.asset_id) + "/revisions", scopeParams(project), ctx);
        if (!revisions.length) { sourceBox.append(callout("This prompt has no published revision yet. Publish it in Prompt Studio first.", [button("Open Prompt Studio", () => navigate("prompts"))], "warn")); return; }
        const revisionPicker = select(revisions, "Choose a published revision", row => versioned(row.ref.identity, row.ref.revision));
        revisionPicker.id = "strategy-wizard-prompt-revision";
        const values = element("div");
        const preview = element("div");
        const resolve = async () => {
          const revision = selectValue(revisionPicker, revisions);
          bound = null;
          if (!revision) return preview.replaceChildren();
          const inputs = values.inputs?.values() ?? {};
          try {
            const resolved = await api(promptPath + "/" + encodeURIComponent(revision.ref.identity) + "/preview", scopeParams(project), {
              ...ctx, method: "POST", body: {revision: revision.ref.revision, variables: inputs}});
            bound = {revision, inputs, resolved};
            preview.replaceChildren(element("span", "Resolved instructions sent as the system prompt", "muted"), element("pre", resolved.content, "code-example"),
              element("p", "Bound to the exact immutable revision " + versioned(revision.ref.identity, revision.ref.revision) + ". Later edits in Prompt Studio create new revisions and never change this strategy.", "field-help"));
          } catch (error) {
            if (error.status === 401) return reportError(error);
            preview.replaceChildren(callout(promptVariables(revision.definition.template).length ? "Fill in every variable to preview the prompt." : errorMessage(error), [], "warn"));
          }
        };
        revisionPicker.addEventListener("change", () => {
          const revision = selectValue(revisionPicker, revisions);
          values.inputs = revision ? variableInputs(revision.definition.template) : null;
          values.replaceChildren(...(values.inputs && promptVariables(revision.definition.template).length ? [element("p", "Variables", "field-label"), values.inputs.fields] : []));
          void resolve();
        });
        values.addEventListener("change", () => void resolve());
        revisionPicker.value = String(revisions.length - 1);
        revisionPicker.dispatchEvent(new Event("change"));
        sourceBox.append(field("Published revision", revisionPicker), values, preview);
      } catch (error) {
        if (error.status === 401) return reportError(error);
        sourceBox.append(callout(errorMessage(error), [], "warn"));
      }
    });
    const outputBox = element("div");
    const contractBox = element("div");
    const costBox = element("div");
    let compatible = [];
    let modelSelect;
    let output;
    const role = () => selectValue(roleSelect, roleKeys) ?? "baseline";
    const chosen = () => modelSelect ? selectValue(modelSelect, compatible) : undefined;
    function ceiling(choice) {
      return Math.min(choice.model.capabilities.max_output_tokens, choice.connection.limits.max_output_tokens);
    }
    function showCost() {
      const choice = chosen();
      const limit = output?.value;
      if (!choice) return costBox.replaceChildren(empty("Choose a model profile to see the reservation."));
      const reservation = Number.isSafeInteger(limit) ? reservationUsd(choice.price, reservedInputTokens(choice.model), limit) : null;
      costBox.replaceChildren(metadata([
        ["Reservation held before each request", reservation === null ? "Enter the output limit" :
          money(reservation) + " · worst case: " + reservedInputTokens(choice.model).toLocaleString() + " input tokens at the highest input rate plus " + limit.toLocaleString() + " output tokens"],
        ["Registered cost estimate", reservation === null ? "Pending" : money(reservation) + " · conservative: equals the reservation, not a measurement"],
        ["Observed cost", "Unknown until a measured run records provider receipts"],
        ["Latency bound used for routing", (Math.min(project.limits.call_timeout_seconds, choice.connection.limits.timeout_seconds) * 1000).toLocaleString() + " ms · the lower of the project and connection timeouts, an upper bound and not a measured latency"],
      ]));
    }
    function showOutput() {
      const choice = chosen();
      if (!choice) { outputBox.replaceChildren(); output = undefined; return showCost(); }
      const max = ceiling(choice);
      const suggested = Math.min(role() === "generator" ? 512 : 64, max);
      output = wholeField("Maximum output tokens", {value: String(output?.value && output.value <= max ? output.value : suggested),
        unit: "tokens", min: 1, max, onChange: showCost});
      output.control.id = "strategy-wizard-output";
      outputBox.replaceChildren(output.node, element("span", "At most " + max.toLocaleString() + ": the lower of the model profile and connection limits.", "field-hint"));
      showCost();
    }
    function showRole() {
      const key = role();
      const [, description, contract] = strategyRoles[key];
      roleHelp.textContent = description;
      const preferred = open.findIndex(ref => ref.strategy_id.toLowerCase().includes(key === "generator" ? "generat" : key));
      if (preferred >= 0) revision.value = String(preferred);
      else if (open.length === 1) revision.value = "0";
      compatible = choices.filter(choice => profileContracts(choice.model).includes(contract));
      const excluded = choices.filter(choice => !compatible.includes(choice));
      modelSelect = select(compatible, "Choose a compatible model profile", ({connection, model}) =>
        model.requested_model + " · " + versioned(model.ref.identity, model.ref.revision) + " · " + versioned(connection.ref.identity, connection.ref.revision));
      modelSelect.id = "strategy-wizard-model";
      if (compatible.length === 1) modelSelect.value = "0";
      modelSelect.addEventListener("change", showOutput);
      modelBox.replaceChildren(field("Model profile", modelSelect),
        ...(compatible.length ? [] : [element("p", "No enabled model profile can admit " + (contract === "object" ? "structured object" : "text answer") + " requests for this project. Register one under Providers & Models.", "notice error")]),
        ...(excluded.length ? [element("p", "Hidden because their attested contract does not match this role: " +
          excluded.map(({model}) => model.ref.identity).join(", ") + ".", "field-hint")] : []));
      source.disabled = key === "generator";
      if (key === "generator" && source.value !== "0") { source.value = "0"; source.dispatchEvent(new Event("change")); }
      if (key === "generator") {
        families.value = "candidate-generation";
        families.disabled = true;
        if (!prompt.value.trim()) prompt.value = "Propose one bounded configuration change for the stated objective.";
        contractBox.replaceChildren(element("p", "Output contract: the canonical proposal schema (provider-object-v1), filled automatically from the server. Use it with a candidate-generation task on the provider-object-v1 contract.", "subhead"),
          proposalSchema ? list(proposalSchema.fields.map(row => row.name + " · " + row.kind + (row.choices.length ? " · one of " + row.choices.join(", ") : ""))) :
            element("p", "The proposal schema could not be loaded. Refresh before registering a generator.", "notice error"));
      } else {
        families.disabled = false;
        if (families.value === "candidate-generation") families.value = family;
        if (prompt.value.startsWith("Propose one bounded configuration change")) prompt.value = "";
        contractBox.replaceChildren(element("p", "Output contract: the text answer envelope (provider-answer-v1). Use it with tasks on the provider-answer-v1 contract. Custom object schemas stay under Advanced configuration.", "subhead"));
      }
      review.replaceChildren();
      showOutput();
    }
    // Without a journey family, default to the project's evaluated task families.
    if (!family) family = project.task_families.filter(item => item !== "candidate-generation").join(", ");
    families.id = "strategy-wizard-families";
    families.value = family;
    roleSelect.addEventListener("change", showRole);
    function body() {
      const key = role();
      const choice = chosen();
      const ref = selectValue(revision, open);
      const problems = [];
      if (!ref) problems.push("Strategy revision: choose one that the project allows and that is not registered yet.");
      if (!choice) problems.push("Model profile: choose a compatible profile.");
      if (!output?.value) problems.push("Maximum output tokens: enter a whole number within the shown limit.");
      const familyList = families.value.split(",").map(item => item.trim()).filter(Boolean);
      if (!familyList.length) problems.push("Task families: enter at least one family.");
      const fromStudio = Boolean(selectValue(source, sourceOptions)?.item) && key !== "generator";
      if (fromStudio && !bound) problems.push("Prompt: choose a published revision and fill in its variables so it resolves.");
      if (!fromStudio && !prompt.value.trim()) problems.push("System prompt: enter the instructions.");
      if (!fromStudio && prompt.value.length > 8192) problems.push("System prompt: use at most 8,192 characters.");
      if (key === "generator" && !proposalSchema) problems.push("Proposal schema: refresh to load it.");
      if (choice && !project.allowed_models.some(row => row.provider_id === choice.connection.provider && row.model_id === choice.model.requested_model)) {
        problems.push("Model profile: the project does not allow this model.");
      }
      if (problems.length) return {problems};
      const reservation = reservationUsd(choice.price, reservedInputTokens(choice.model), output.value);
      return {ref, choice, binding: fromStudio ? bound : null, value: {
        project_id: project.project_id, project_version: project.version, adapter_id: "provider-structured-text",
        provider: {
          identity: {provider: choice.connection.provider, connection: choice.connection.ref,
            credential: choice.connection.credential, model: choice.model.ref, pricing: choice.price.ref},
          system_prompt: fromStudio ? bound.resolved.content : prompt.value.trim(), max_output_tokens: output.value,
          ...(reasoningEffort(choice.model) ? {reasoning_effort: reasoningEffort(choice.model)} : {}),
          ...(key === "generator" ? {output_schema: proposalSchema} : {}),
        },
        registration: {
          config: {composition_id: "standard", stages: [{stage_id: "execute", kind: "execute"}]},
          max_model_calls: 1, max_tool_calls: 0,
          option: {strategy_id: ref.strategy_id, version: ref.version, kind: "standard", task_families: familyList,
            profile: providerModelProfile(choice), verified_deterministic_contract: false,
            estimated_cost_usd: reservation, estimated_latency_ms: Math.min(project.limits.call_timeout_seconds, choice.connection.limits.timeout_seconds) * 1000,
            configuration_sha256: "0".repeat(64)},
        }}};
    }
    const reviewButton = button("Review strategy", () => {
      showStatus(status);
      const built = body();
      if (built.problems) return showStatus(status, built.problems.join(" "), true);
      const {value, ref, choice, binding} = built;
      const confirm = button("Register strategy", async () => {
        confirm.disabled = true;
        try {
          if (!window.confirm("Register " + versioned(ref.strategy_id, ref.version) + " as an immutable strategy? Registration does not activate or run it.")) return;
          const digest = await api("/v1/strategy-configurations/digest", scopeParams(project), {
            ...ctx, method: "POST", body: {config: value.registration.config, profile: value.registration.option.profile},
          });
          value.registration.option.configuration_sha256 = digest.configuration_sha256;
          const saved = binding ? await api("/v1/strategies/from-prompt", {}, {...ctx, method: "POST",
            body: {strategy: value, prompt: binding.revision.ref, variables: binding.inputs}}) :
            await api("/v1/strategies", {}, {...ctx, method: "POST", body: value});
          showStatus(status, "Registered " + versioned(ref.strategy_id, ref.version) + " · configuration " + digest.configuration_sha256.slice(0, 12) + "…");
          review.replaceChildren();
          await onRegistered(saved, role());
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(status, errorMessage(error), true);
        } finally { confirm.disabled = false; }
      }, "button primary");
      review.replaceChildren(panel("Review " + strategyRoles[role()][0].toLowerCase() + " strategy", metadata([
        ["Strategy", versioned(ref.strategy_id, ref.version)], ["Role", strategyRoles[role()][0]],
        ["Model", choice.model.requested_model], ["Model profile", versioned(choice.model.ref.identity, choice.model.ref.revision)],
        ["Connection", versioned(choice.connection.ref.identity, choice.connection.ref.revision)],
        ["Pricing", versioned(choice.price.ref.identity, choice.price.ref.revision)],
        ["Pricing provenance", (workstationStatus?.mode === "fixture" ? "Fixture pricing record" : "Owner-attested pricing record") +
          (choice.price.source_url ? " · source " + (() => { try { return new URL(choice.price.source_url).hostname; } catch { return "recorded"; } })() : "") +
          (choice.price.verified_at ? " · checked " + dateTime(choice.price.verified_at) : "") +
          ". Requests are reserved and charged from this record. The routing profile stores a copy of the rates and labels them " +
          (workstationStatus?.mode === "fixture" ? "offline-fixture" : "unverified, because routing does not re-check prices") + "."],
        ["Output", role() === "generator" ? "Canonical proposal object" : "Text answer"],
        ["Instructions", binding ? "Prompt Studio " + versioned(binding.revision.ref.identity, binding.revision.ref.revision) + " (exact immutable revision, " + binding.resolved.character_count + " characters)" : "Written inline"],
        ["Maximum output tokens", value.provider.max_output_tokens.toLocaleString()],
        ["Task families", value.registration.option.task_families.join(", ")],
        ["Reservation and registered estimate", money(value.registration.option.estimated_cost_usd)],
        ["Latency bound (timeout, not measured)", value.registration.option.estimated_latency_ms.toLocaleString() + " ms"],
      ]), confirm));
    }, "button primary");
    const wizard = panel("Guided strategy registration",
      element("p", "Register a provider-backed strategy for one role. Only profiles whose attested contract fits the role are offered.", "subhead"),
      append(element("div", null, "wizard-grid"), field("Role", roleSelect), field("Strategy revision", revision)), roleHelp,
      modelBox, contractBox,
      append(element("div", null, "wizard-grid"), outputBox, field("Task families", families)),
      ...(prompts.length ? [field("Instructions source", source), sourceBox] : []), promptField,
      group("Cost and latency", costBox),
      append(element("div", null, "actions"), reviewButton), status, review);
    wizard.id = "strategy-wizard";
    function group(title, ...children) {
      return append(element("fieldset", null, "wizard-group"), element("legend", title), ...children);
    }
    showRole();
    if (!open.length) {
      // Nothing can be registered here: show one explanation and one next step instead of a disabled form.
      return panel("Guided strategy registration",
        callout("All " + project.allowed_strategies.length + " strategy revisions that " + versioned(project.project_id, project.version) +
          " permits are registered. A new strategy needs a project revision that permits it; registered strategies and their results never change.", [], ""),
        ...(isOwner() ? [projectRevisionGuide(ctx, {open: true})] : [element("p", "Ask an owner to prepare a project revision that permits a new strategy.", "subhead")]));
    }
    return wizard;
  }

  function applyProviderStrategyBinding(draft, choice) {
    const {connection, model, price} = choice;
    const caps = model.capabilities;
    const profile = providerModelProfile(choice);
    editDraft(draft.input, value => {
      const registration = value.registration ?? {};
      return {...value, adapter_id: "provider-structured-text",
        provider: {
          identity: {provider: connection.provider, connection: connection.ref,
            credential: connection.credential, model: model.ref, pricing: price.ref},
          system_prompt: value.provider?.system_prompt ?? "",
          max_output_tokens: Math.min(caps.max_output_tokens, connection.limits.max_output_tokens),
        },
        registration: {
          config: {composition_id: "standard", stages: [{stage_id: "execute", kind: "execute"}]},
          max_model_calls: 1, max_tool_calls: 0,
          option: {...registration.option, kind: "standard", profile, verified_deterministic_contract: false,
            estimated_cost_usd: "", estimated_latency_ms: null},
        }};
    });
  }

  async function loadRegistry(ctx, offset = 0) {
    const [definitions, states, evidence, work, bindings, prompts] = await Promise.all([
      api("/v1/strategies", {...ctx.query, limit: pageSize, offset}, ctx),
      allPages("/v1/runtime-strategies", ctx.query, ctx),
      allPages("/v1/evidence", ctx.query, ctx),
      workspace(ctx),
      api("/v1/research-assets/prompt-bindings", ctx.query, ctx),
      isOwner() ? api(promptPath, ctx.query, ctx) : [],
    ]);
    const strategyDetail = element("div");
    strategyDetail.id = "strategy-detail";
    const rows = definitions.items.map((entry) => {
      const option = entry.registration.option;
      const matching = states.filter((item) =>
        item.binding.strategy_id === option.strategy_id && item.binding.strategy_version === option.version
      );
      const attached = evidence.filter((record) =>
        record.strategy_id === option.strategy_id && record.strategy_version === option.version
        && record.scope.configuration_sha256 === option.configuration_sha256
      );
      const prompt = bindings.find(row => row.strategy.strategy_id === option.strategy_id && row.strategy.version === option.version)?.prompt;

      const routeDetails = matching.map((item) => {
        const scopeName = versioned(item.scope.task_id, item.scope.task_version);
        return append(element("div", null, "strategy-scope"),
          metadata([["Task", scopeName], ["Role", item.role], ["Lifecycle", item.state],
            ["Runtime eligibility", item.eligible ? "Eligible for runtime review" : item.reasons.map(runtimeEligibilityReason).join(" ")],
            ["Deployment evidence", item.evidence_refs.length ? item.evidence_refs.map(([id, revision]) => versioned(id, revision)).join(", ") :
              item.role === "baseline" ? "Baseline policy applies" : "No verified deployment evidence"]]),
          append(element("div", null, "actions"),
            ...(item.eligible && canExecute() ? [
              button("Open Runtime Playground", () => openFromOverview("playground", ctx, item)),
              ...(isOwner() ? [button("Configure authorization", () => openFromOverview("playground", ctx, {...item, authorize: true}))] : []),
            ] : []),
            ...(item.role === "candidate" && entry.provider && canOperate() && workstationStatus?.inference_configured ?
              [button("Open development studies", () => openFromOverview("jobs", ctx, item))] : [])));
      });
      const details = panel("Strategy details · " + versioned(option.strategy_id, option.version),
        metadata([["Adapter", entry.adapter_id], ["Task families", option.task_families.join(", ")],
          ["Model", option.profile.provider_id + " / " + option.profile.model_id],
          ["Prompt revision", prompt ? versioned(prompt.identity, prompt.revision) : entry.provider ? "Inline" : "Unavailable"]]),
        ...routeDetails,
        append(element("div", null, "actions"),
          ...(prompt ? [button("Inspect prompts", () => navigate("prompts"))] : []),
          ...(attached.length ? [button("View research evidence", () => navigate("evidence"))] : [])),
        append(element("details", null, "drawer"), element("summary", "Advanced Details"),
          metadata([["Configuration digest", option.configuration_sha256]]),
          jsonViewer({configuration: entry.registration.config, bindings: matching.map(item => item.binding)})));
      const inspect = button("View details", () => {
        strategyDetail.replaceChildren(details);
        const heading = details.querySelector("h2");
        heading.tabIndex = -1;
        heading.focus();
      });
      inspect.dataset.strategy = option.strategy_id;
      inspect.setAttribute("aria-controls", strategyDetail.id);
      inspect.setAttribute("aria-label", "View details for " + versioned(option.strategy_id, option.version));
      return [
        versioned(option.strategy_id, option.version),
        matching.length ? list(matching.map(item => versioned(item.scope.task_id, item.scope.task_version) + " · " + item.role)) : "No compatible task",
        option.profile.provider_id + " / " + option.profile.model_id,
        prompt ? versioned(prompt.identity, prompt.revision) : entry.provider ? "Inline" : "Unavailable",
        matching.length ? list(matching.map(item => item.state + " · " +
          (item.eligible ? "Eligible for runtime review" : "Runtime blocked"))) : "Unavailable",
        attached.length ? attached.length + " legacy evidence record" + (attached.length === 1 ? "" : "s") : element("span", "See Experiment Memory", "muted"),
        inspect,
      ];
    });
    const registry = panel(
      "Registered strategy versions",
      element("p", "Lifecycle describes the registered task state. Runtime review uses the baseline or a deployment backed by approved evidence.", "subhead"),
      table(["Strategy", "Task and role", "Provider / model", "Prompt revision", "Lifecycle and runtime eligibility", "Evidence", "Details"], rows, "No strategies match this project version."),
      pager(definitions, offset, (next) => void loadRegistry(ctx, next).catch(reportError)),
    );
    const available = definitions.items.filter((item) => work.adapter_ids.includes(item.adapter_id));
    let guidedChoices = [];
    if (isOwner()) {
      const providerChoices = await providerStrategyChoices(ctx).catch(error => {
        if (error.status === 401) throw error;
        return [];
      });
      if (ctx.signal.aborted) return;
      guidedChoices = providerChoices;
      let prompt = null;
      let promptInputs = null;
      let loadingPrompts = false;
      const promptPicker = select(prompts, "Use the inline prompt", item => item.definition.title);
      const promptFields = element("div");
      const promptStatus = liveStatus();
      let promptSelection = 0;
      const draft = configureAction({
        ctx, title: "Register strategy version",
        endpoint: (value) => value.prompt ? "/v1/strategies/from-prompt" : "/v1/strategies",
        initial: available[0] ?? {project_id: ctx.project.project_id, project_version: ctx.project.version, adapter_id: "", registration: {}},
        check: (value) => {
          if (loadingPrompts) return "Wait for the prompt revisions to load.";
          if (promptPicker.value && (!prompt || !value.provider)) return "Choose a published prompt revision and a provider-backed strategy.";
          if (value.project_id !== ctx.project.project_id || value.project_version !== ctx.project.version) return "Use the selected project revision.";
          if (!work.adapter_ids.includes(value.adapter_id) || !ctx.project.adapter_ids.includes(value.adapter_id)) return "Choose a host-installed adapter allowed by this project.";
          const option = value.registration?.option;
          if (!ctx.project.allowed_strategies.some((ref) => ref.strategy_id === option?.strategy_id && ref.version === option?.version)) return "Allow the strategy revision in the project definition first.";
          if (!ctx.project.allowed_models.some((model) => model.provider_id === option.profile?.provider_id && model.model_id === option.profile?.model_id)) return "Choose a model allowed by this project.";
          if (value.provider && ((!prompt && !value.provider.system_prompt?.trim()) ||
              number(option.estimated_cost_usd) === null || number(option.estimated_latency_ms) === null)) {
            return "Enter a system prompt or select a published revision, and supply the registered cost estimate and latency bound.";
          }
          return null;
        },
        prepare: async (value) => {
          const selectedPrompt = prompt?.ref;
          const variables = promptInputs?.values();
          const registration = value.registration;
          const digest = await api("/v1/strategy-configurations/digest", ctx.query, {
            ...ctx, method: "POST", body: {config: registration.config, profile: registration.option.profile},
          });
          registration.option.configuration_sha256 = digest.configuration_sha256;
          if (!selectedPrompt) return value;
          value.provider.system_prompt ||= "Resolved from the selected published prompt.";
          return {strategy: value, prompt: selectedPrompt, variables};
        },
        summarize: draft => {
          const value = draft.strategy ?? draft;
          const option = value.registration.option;
          const provider = value.provider?.identity;
          return metadata([
            ["Strategy", versioned(option.strategy_id, option.version)],
            ["Model", option.profile.provider_id + " / " + option.profile.model_id],
            ["Task families", option.task_families.join(", ")],
            ["Connection", provider ? versioned(provider.connection.identity, provider.connection.revision) : null],
            ["Model profile", provider ? versioned(provider.model.identity, provider.model.revision) : null],
            ["Pricing", provider ? versioned(provider.pricing.identity, provider.pricing.revision) : null],
          ]);
        },
        consequence: "Register this validated, immutable strategy configuration? Registration does not activate it.",
        saved: () => render(),
      });
      promptPicker.addEventListener("change", async () => {
        const run = ++promptSelection;
        const chosen = selectValue(promptPicker, prompts);
        prompt = promptInputs = null;
        loadingPrompts = Boolean(chosen);
        promptFields.replaceChildren();
        showStatus(promptStatus);
        draft.input.dispatchEvent(new Event("input"));
        if (!chosen) return;
        try {
          const revisions = await api(promptPath + "/" + encodeURIComponent(chosen.asset_id) + "/revisions", ctx.query, ctx);
          if (ctx.signal.aborted || run !== promptSelection) return;
          const revisionPicker = select(revisions, "Choose a published revision", item => versioned(item.ref.identity, item.ref.revision));
          const values = element("div");
          revisionPicker.addEventListener("change", () => {
            prompt = selectValue(revisionPicker, revisions);
            promptInputs = prompt ? variableInputs(prompt.definition.template) : null;
            values.replaceChildren(...(promptInputs ? [promptInputs.fields] : []));
            draft.input.dispatchEvent(new Event("input"));
          });
          values.addEventListener("input", () => draft.input.dispatchEvent(new Event("input")));
          promptFields.append(field("Published prompt revision", revisionPicker), values);
        } catch (error) {
          if (error.status === 401) return reportError(error);
          showStatus(promptStatus, errorMessage(error), true);
        } finally {
          if (run === promptSelection) loadingPrompts = false;
        }
      });
      if (prompts.length) {
        draft.detail.insertBefore(append(element("div"), field("Reusable prompt", promptPicker), promptFields, promptStatus),
          draft.detail.children[1]);
      }
      const hasProvider = providerChoices.length || available.some(row => row.provider);
      const options = [
        {label: "Strategy identity", path: "registration.option.strategy_id"},
        {label: "Strategy revision", path: "registration.option.version"},
        {label: "Allowed task families", path: "registration.option.task_families", kind: "list"},
        {label: "Provider identity", path: "registration.option.profile.provider_id"},
        {label: "Model identity", path: "registration.option.profile.model_id"},
        {label: "Maximum model calls", path: "registration.max_model_calls", kind: "integer"},
        {label: "Maximum tool calls", path: "registration.max_tool_calls", kind: "integer"},
        ...(hasProvider ? [
          {label: "System prompt", path: "provider.system_prompt", kind: "multiline"},
          {label: "Registered cost estimate", path: "registration.option.estimated_cost_usd", kind: "money",
            hint: "Use the worst-case reservation for a conservative estimate. Observed cost comes from receipts."},
          {label: "Latency bound for routing", path: "registration.option.estimated_latency_ms", kind: "integer", unit: "ms",
            hint: "An upper bound such as the connection timeout. It is not a measured latency."},
          {label: "Registered max output tokens", path: "provider.max_output_tokens", kind: "integer"},
          {label: "Registered reasoning effort", path: "provider.reasoning_effort", kind: "nullable"},
        ] : []),
      ];
      guidedConfiguration(draft,
        "Start from a compatible registered template. Review exact model, adapter and configuration revisions before registration.", options);
      if (hasProvider) {
        const schemaEditor = objectFieldsEditor();
        const structuredOutput = element("input");
        structuredOutput.type = "checkbox";
        const applyOutput = button("Apply output contract", () => {
          editDraft(draft.input, value => {
            if (!value.provider) throw new Error("Choose a provider binding first.");
            const provider = {...value.provider};
            if (structuredOutput.checked) provider.output_schema = schemaEditor.schema();
            else delete provider.output_schema;
            return {...value, provider};
          });
        });
        draft.detail.insertBefore(panel("Structured output",
          checkField("Use a bounded object schema", structuredOutput), schemaEditor.element,
          element("p", "Use provider-object-v1 on the task for custom objects. The default answer envelope uses provider-answer-v1.", "subhead"),
          applyOutput), draft.detail.children[1]);
      }
      const adapters = work.adapter_ids.filter((id) => ctx.project.adapter_ids.includes(id));
      const roles = ctx.project.allowed_strategies;
      const identity = select(roles, "Choose an allowed strategy revision", row => versioned(row.strategy_id, row.version));
      identity.id = "strategy-allowed-revision";
      identity.addEventListener("change", () => {
        const chosen = selectValue(identity, roles);
        if (!chosen) return;
        editDraft(draft.input, value => ({...value, registration: {...value.registration,
          option: {...value.registration?.option, strategy_id: chosen.strategy_id, version: chosen.version},
        }}));
      });
      const bindingPicker = select(providerChoices, "Choose an exact provider model revision", ({connection, model}) =>
        model.requested_model + " · " + versioned(connection.ref.identity, connection.ref.revision) +
        " · " + versioned(model.ref.identity, model.ref.revision));
      bindingPicker.id = "strategy-provider-binding";
      bindingPicker.addEventListener("change", () => {
        const chosen = selectValue(bindingPicker, providerChoices);
        if (chosen) applyProviderStrategyBinding(draft, chosen);
      });
      const choices = append(element("div", null, "strategy-registration-choices"), field("Allowed strategy revision", identity),
        ...(providerChoices.length ? [field("Provider connection and model revision", bindingPicker)] : []));
      draft.detail.insertBefore(choices, draft.detail.children[1]);
      const picker = select(adapters, "Choose installed adapter");
      function syncAdapter() {
        try {
          const index = adapters.indexOf(JSON.parse(draft.input.value).adapter_id);
          picker.value = index < 0 ? "" : String(index);
        } catch {
          // Keep the guided choice while advanced input is incomplete.
        }
      }
      draft.input.addEventListener("input", syncAdapter);
      syncAdapter();
      picker.addEventListener("change", () => {
        try {
          editDraft(draft.input, (value) => ({...value, adapter_id: selectValue(picker, adapters)}));
          picker.setCustomValidity("");
        } catch {
          picker.setCustomValidity("Correct the strategy JSON first.");
          picker.reportValidity();
        }
      });
      draft.detail.insertBefore(field("Installed adapter", picker), draft.detail.children[1]);
      draft.detail.insertBefore(registrationTemplates(ctx, draft, "/v1/strategies",
        ({registration: {option}}) => versioned(option.strategy_id, option.version),
        (item) => ({...item, project_id: ctx.project.project_id, project_version: ctx.project.version}),
        (item) => adapters.includes(item.adapter_id)), draft.detail.children[1]);
      registry.append(draft.detail);
    }
    let guided = null;
    if (isOwner() && guidedChoices.length) {
      const [registered, proposalSchema] = await Promise.all([
        allPages("/v1/strategies", ctx.query, ctx),
        api("/v1/optimization-proposal-schema", {}, ctx).catch(error => { if (error.status === 401) throw error; return null; }),
      ]);
      if (ctx.signal.aborted) return;
      guided = strategyWizard(ctx, {choices: guidedChoices, proposalSchema, prompts,
        registered: registered.map(item => item.registration.option), onRegistered: () => render()});
    }
    scoped(ctx, "registry")?.replaceChildren(...(guided ? [guided] : []), registry, strategyDetail);
  }

  function compareEvidence(left, right) {
    if (!left || !right) return empty("Select two evidence records.");
    if (left === right) return empty("Choose two distinct evidence records.");
    const dimensions = ["task_family", "scope", "dataset_id", "dataset_revision", "dataset_sha256", "provider_id", "model_id"];
    const required = ["dataset_sha256", "provider_id", "model_id"];
    if (left.source !== right.source || dimensions.some((key) => left.scope[key] !== right.scope[key]) ||
      required.some((key) => !left.scope[key]) || !left.evaluation_protocol_sha256 ||
      left.evaluation_protocol_sha256 !== right.evaluation_protocol_sha256) {
      return empty("Comparison withheld. Evidence needs matching provenance, task, dataset revision and digest, model, and evaluator digest.");
    }
    const labels = [left, right].map((item) => versioned(item.strategy_id, item.strategy_version));
    const measures = [
      ["Accuracy", (row) => accuracy(row.metrics), percent, 1],
      ["Recorded cost", (row) => row.metrics.cost_usd, money],
      ["Mean latency", (row) => row.metrics.mean_latency_ms, latency],
      ["Input tokens", (row) => row.metrics.input_tokens, display],
      ["Output tokens", (row) => row.metrics.output_tokens, display],
    ];
    return append(element("div"), element("p", "Matched provenance: " + left.source + " · " + left.scope.dataset_id + " · " +
      left.scope.provider_id + " / " + left.scope.model_id, "subhead"),
      append(element("div", null, "comparison"), ...measures.map(([name, value, formatter, max]) =>
        graph(name, [[labels[0], value(left)], [labels[1], value(right)]], formatter, max))),
      table(["Strategy", "Correct", "Evaluated", "Outcome"], [left, right].map((item, index) => [
        labels[index], display(item.metrics.passed), display(item.metrics.evaluated), badge(item.outcome),
      ]), ""));
  }

  function compareStudyHistory(ctx, jobs) {
    const studies = jobs.filter(item => item.submission.handler_id === "provider-development-study" &&
      item.status === "completed" && item.summary?.report_sha256);
    const filter = element("input");
    const result = liveStatus();
    const choices = element("div");
    let selection = 0;
    function populate() {
      selection += 1;
      showStatus(result);
      const filtered = studies.filter(item => item.submission.job_id.toLowerCase().includes(filter.value.trim().toLowerCase()));
      const label = item => item.submission.job_id;
      const left = select(filtered, "Choose an earlier study", label);
      const right = select(filtered, "Choose a study to compare", label);
      const output = element("div");
      const compare = button("Compare study reports", async () => {
        output.replaceChildren();
        const a = selectValue(left, filtered);
        const b = selectValue(right, filtered);
        if (!a || !b || a === b) {
          showStatus(result, "Select two distinct completed studies.", true);
          return;
        }
        const attempt = ++selection;
        showStatus(result, "Checking study compatibility…");
        try {
          const reports = await Promise.all([a, b].map(item => api("/v1/provider-studies/" +
            encodeURIComponent(item.submission.job_id) + "/analysis", ctx.query, ctx)));
          if (ctx.signal.aborted || attempt !== selection) return;
          const [old, current] = reports;
          const checks = [
            ["dataset", old.suite.digest, current.suite.digest],
            ["evaluator", old.suite.evaluator_sha256, current.suite.evaluator_sha256],
            ["provenance", old.recorded_artifact.source, current.recorded_artifact.source],
            ["scope", JSON.stringify(old.draft.scope), JSON.stringify(current.draft.scope)],
            ["case selection", JSON.stringify(old.draft.case_ids), JSON.stringify(current.draft.case_ids)],
            ["repetitions", old.draft.repetitions, current.draft.repetitions],
            ["execution order", old.draft.order, current.draft.order],
            ["cost measurement", old.draft.require_measured_cost, current.draft.require_measured_cost],
            ["selection policy", JSON.stringify(old.draft.selection), JSON.stringify(current.draft.selection)],
            ["scientific gate", old.draft.minimum_improvement, current.draft.minimum_improvement],
            ["exact arm identities", JSON.stringify(old.arm_provenance.map(row => [row.strategy, row.provider, row.prompt])),
              JSON.stringify(current.arm_provenance.map(row => [row.strategy, row.provider, row.prompt]))],
          ].filter(([, first, second]) => first !== second).map(([field]) => field);
          if (checks.length) {
            showStatus(result, "These studies differ in " + checks.join(", ") + ". Open each report to inspect the differences.", true);
            return;
          }
          showStatus(result, "Compatible pinned comparisons. Values are descriptive.");
          output.append(table(["Study", "Outcome", "Scored", "Selection"], reports.map(row => [
            row.draft.study_id, badge(row.effective_outcome), row.counts.scored + " / " + row.counts.planned,
            row.effective_selection.action,
          ]), "No comparisons."));
        } catch (error) {
          if (ctx.signal.aborted || attempt !== selection) return;
          if (error.status === 401) return reportError(error);
          showStatus(result, errorMessage(error), true);
        }
      });
      choices.replaceChildren(...(filtered.length >= 2 ? [
        append(element("div", null, "fields guided-fields"), field("Earlier study", left), field("Comparison study", right)), compare, output,
      ] : [empty("Two recent completed provider studies are required for historical comparison.")]));
    }
    filter.addEventListener("input", populate);
    populate();
    return panel("Provider study history", field("Filter by study ID", filter), choices, result);
  }

  // Research overview from the derived history. Totals are kept per evidence
  // kind; runs with several models are never split; missing usage stays missing.
  function researchOverview(entries) {
    const completed = entries.filter(item => item.report_available);
    const totals = researchTotals(entries);
    if (!completed.length) {
      return panel("Research overview", callout("No completed study, optimization or held-out evaluation in this project revision yet. One completed run is enough to appear here.",
        [button("Open the Optimizer", () => navigate("optimizer"), "button primary"), button("Compare strategies", () => navigate("jobs"))]));
    }
    const groups = totals.map(group => {
      const members = completed.filter(item => (item.evidence ?? "unverified") === group.evidence);
      const generation = members.filter(item => item.generation);
      const generationCost = decimalSum(generation.map(item => item.generation.cost_usd));
      const generationRequests = generation.reduce((sum, item) => sum + (number(item.generation.requests) ?? 0), 0);
      const accounted = decimalSum(members.filter(item => item.kind === "optimization").map(item => item.accounted_cost_usd));
      const evaluationCost = group.cost === null ? null : generationCost === null ? group.cost :
        formatDecimal((parseDecimal(group.cost) ?? 0n) - (parseDecimal(generationCost) ?? 0n));
      return append(element("div", null, "evidence-group"),
        append(element("h3"), evidenceBadge(group.evidence), element("span", " " + group.runs + " completed run" + (group.runs === 1 ? "" : "s"))),
        kpis([
          ["Runs", group.runs, kindCounts(members)],
          ["Requests", group.requests + (group.unknownRequests ? " + " + group.unknownRequests + " unreported" : ""), "Research dispatches charged to approved budgets"],
          ["Measured cost", group.cost === null ? "Not reported" : money(group.cost), group.evidence === "synthetic-fixture" ? "Fixture prices; not a real bill" : "From settled ledger receipts"],
          ["Uncertain reservations", group.uncertainCost === null ? "Not stated" : money(group.uncertainCost),
            group.uncertainCost === null ? (accounted === null ? "Reports do not state uncertain amounts" : "Not in reports. Optimization ledger-accounted cost, which keeps any unresolved reservation: " + money(accounted)) : "Held until reconciled; not spent"],
          ["Generation overhead", generation.length ? generationRequests + (generationRequests === 1 ? " request · " : " requests · ") + money(generationCost) : "None", "Proposing candidates"],
          ["Evaluation", evaluationCost === null ? "Not reported" : money(evaluationCost), "Baseline, candidates and held-out cases"],
        ]));
    });
    const optimizations = completed.filter(item => item.kind === "optimization");
    const heldOut = completed.filter(item => item.kind === "held-out");
    const share = value => number(value) === null ? "Not observed" : percent(value);
    // Only a recommended candidate can be evaluated on held-out cases.
    const heldOutPending = item => item.held_out_status === "awaiting" ? element("span", "Awaiting held-out", "badge warn") :
      item.held_out_status === "not-applicable" || (!item.held_out_status && item.candidate_basis !== "recommended") ?
        element("span", item.outcome === "preserve-baseline" ? "Not applicable · baseline preserved" : "Not applicable · no eligible candidate", "muted") :
        element("span", "Not evaluated", "muted");
    const pairs = optimizations.map(item => {
      const held = heldOut.find(row => row.related_optimization_id === item.record_id);
      return [item.record_id, evidenceBadge(item.evidence),
        share(item.baseline?.quality) + " → " + share(item.candidate?.quality) + (item.candidate_basis === "best-evaluated" ? " (best evaluated, not recommended)" : ""),
        held ? share(held.baseline?.quality) + " → " + share(held.candidate?.quality) : item.held_out_status === "not-applicable" ? "Not applicable" : "Not evaluated",
        held ? outcomeBadge(held) : heldOutPending(item),
        button("Open report", () => openResearch(item))];
    });
    const models = new Map();
    for (const item of completed) {
      for (const row of (item.strategies ?? []).filter(value => value.model_id)) {
        const key = row.provider_id + " / " + row.model_id;
        const value = models.get(key) ?? {roles: new Set(), runs: new Set(), evidence: new Set()};
        value.roles.add(row.role);
        value.runs.add(item.kind + ":" + item.record_id);
        value.evidence.add(evidenceShort[item.evidence] ?? "unverified");
        models.set(key, value);
      }
    }
    const runs = completed.map(item => [
      append(element("span"), element("strong", researchKinds[item.kind]), element("br"), element("span", item.record_id, "codes muted")),
      outcomeBadge(item), evidenceBadge(item.evidence), splitLabel(item.split),
      item.requests ?? "Not reported", item.measured_cost_usd === null || item.measured_cost_usd === undefined ? "Not reported" : money(item.measured_cost_usd),
      tokenText(item.baseline?.total_tokens) + " → " + tokenText(item.candidate?.total_tokens),
      button("Open report", () => openResearch(item)),
    ]);
    return panel("Research overview",
      element("p", "Derived from verified study, optimization and held-out reports in this project revision. Synthetic and measured evidence are totalled separately and never combined. Application traffic is accounted below, not here.", "subhead"),
      ...groups,
      element("h3", "Development versus held-out accuracy"),
      element("p", "Baseline → recommended candidate. Held-out cases are independent of optimization; a small number of cases supports no statistical claim.", "subhead"),
      table(["Optimization", "Evidence", "Development", "Held-out", "Held-out outcome", ""], pairs, "No optimization has completed yet."),
      element("h3", "Completed runs"),
      table(["Run", "Outcome", "Evidence", "Split", "Requests", "Measured cost", "Total tokens (baseline → candidate)", ""], runs, ""),
      element("h3", "Models used in research"),
      element("p", "Runs per provider and model, with the roles they played. Requests and cost are reported per run above; a run using several models is not split between them.", "subhead"),
      table(["Provider / model", "Roles", "Runs", "Evidence"], [...models].map(([key, value]) => [key, [...value.roles].join(", "), value.runs.size, [...value.evidence].join(", ")]), "No model metadata recorded."));
  }

  async function loadAnalytics(ctx) {
    const [work, records, history] = await Promise.all([workspace(ctx), allPages("/v1/evidence", ctx.query, ctx), researchHistory(ctx)]);
    const target = scoped(ctx, "analytics");
    if (!target) return;
    const label = (item) => versioned(item.experiment_id, item.version) + " · " + item.strategy_id;
    const left = select(records, "Choose first record", label);
    const right = select(records, "Choose second record", label);
    const comparison = element("div");
    function update() { if (records.length > 1) comparison.replaceChildren(compareEvidence(selectValue(left, records), selectValue(right, records))); }
    left.addEventListener("change", update);
    right.addEventListener("change", update);
    update();
    const telemetry = work.application.map((row) => {
      const samples = row.recent_measurements;
      const measured = samples.map((item, index) => [
        index + 1, latency(item.latency_ms), item.input_tokens, item.output_tokens,
        item.model_calls, item.tool_calls, money(item.cost_usd),
      ]);
      return panel(row.provider_id + " / " + row.model_id + (row.connection_id ? " · " + row.connection_id : "") +
        (row.provider_id === "offline-fixture" ? " · synthetic" : ""),
        element("p", "Up to 20 latest observed executions, latest first. Accounting totals include the full project revision.", "subhead"),
        graph("Execution latency", samples.map((item, index) => ["Execution " + (index + 1), item.latency_ms]), latency),
        table(["Observation", "Latency", "Input", "Output", "Model calls", "Tool calls", "Cost"], measured, "No measurements are available for these executions."));
    });
    target.replaceChildren(...(history ? [researchOverview(history)] : []), ...comparativeEvidence(ctx), panel("Compare compatible experiments",
      records.length > 1 ? append(element("div", null, "fields filters"), field("First evidence record", left), field("Second evidence record", right)) :
        append(element("div"), empty("Comparisons need at least two compatible legacy evidence records. Provider research is summarized in the research overview above."),
          button("Open Experiments", () => navigate("jobs"))), comparison),
      compareStudyHistory(ctx, work.recent_jobs),
      panel("Application accounting", applicationTable(work.application)), ...telemetry);
  }

  async function loadSystem(ctx) {
    const [work, readiness, health, worker, catalog] = await Promise.all([
      workspace(ctx),
      api("/ready", {}, ctx).catch(() => null),
      api("/health", {}, ctx).catch(() => null),
      api("/v1/worker-status", {}, ctx).catch(() => null),
      api("/v1/benchmarks", {}, ctx),
    ]);
    const target = scoped(ctx, "system");
    if (!target) return;
    const operations = panel("Service and queue", metadata([
      ["Application version", state.info.application_version],
      ["API health", health?.status === "ok" ? "Healthy" : "Unavailable"],
      ["Readiness", readiness?.status === "ready" ? "Ready" : "Unavailable"],
      ["Queue schema version", state.info.queue_schema_version],
      ["API key expires", dateTime(state.info.expires_at)],
      ["Last worker claim", dateTime(work.last_worker_activity)],
      ["Worker liveness", {recent: "Recent heartbeat", stale: "Heartbeat stale", unknown: "No heartbeat observed"}[worker?.state] ?? "Unknown"],
      ["Latest worker heartbeat", dateTime(worker?.last_seen)],
      ...["queued", "running", "completed", "failed", "cancelled", "interrupted"].map((status) =>
        [status[0].toUpperCase() + status.slice(1), ctx.project ? work.queue[status] ?? 0 : null]),
    ]), element("p", "Worker liveness reflects the latest host heartbeat at refresh. A claim records activity in the selected project. Backup and restore use the protected host CLI.", "subhead"));
    const installed = panel("Installed capabilities", element("h3", "Execution adapters"),
      list(work.adapter_ids, "No adapters installed."), element("h3", "Contracts"),
      list(work.contract_ids, "No contracts installed."), element("h3", "Scoped job handlers"),
      list(work.jobs.map((offer) => offer.title), "No handlers are available for this project revision."));
    target.replaceChildren(append(element("div", null, "split"), operations, installed),
      panel("Benchmark catalog", element("p", "Manifest status reflects the files staged by this service for verification. Acquisition and transmission are governed separately.", "subhead"),
        ...catalog.map(({manifest, verification}) => append(element("details", null, "drawer"),
          append(element("summary"), document.createTextNode(versioned(manifest.dataset_id, manifest.version) + " "),
            badge(verification.status), ...(manifest.transmission === "blocked" ? [badge("Transmission blocked")] : [])),
          metadata([
            ["Source kind", manifest.source_kind], ["Official source", manifest.official_source],
            ["Task family", manifest.task_family], ["Pinned revision", manifest.revision],
            ["Rights", manifest.license], ["License source", manifest.license_source], ["Attribution", manifest.attribution],
            ["Acquisition", manifest.acquisition], ["Transmission", manifest.transmission], ["Evaluator", manifest.evaluator_id],
            ["Split", manifest.split_policy], ["Contamination", manifest.contamination], ["Sampling", manifest.sampling],
            ["Restrictions", manifest.content_restrictions], ["Status detail", manifest.acquisition_note], ["Manifest SHA-256", verification.manifest_sha256],
          ])))));
  }

  const jobPaths = {optimization: "/v1/optimization-jobs", experiment: "/v1/experiments"};

  const fixtureOptimizerPath = "/v1/fixture-optimizations";
  const fixtureOptimizerHandler = "normalization-configured-v1";

  function optimizerFields(config, initial, reviewPlan) {
    const baseline = select([config.baseline], "Choose a registered baseline");
    baseline.value = "0";
    const objective = select([config.selection.profile], "Choose a host policy");
    objective.value = "0";
    const controls = [
      ["Maximum generations", "max_generations", 1, config.limits.max_generations, "1"],
      ["Maximum proposals", "max_candidates", 1, config.limits.max_candidates, "1"],
      ["Maximum requests", "max_attempts", 1, config.limits.max_attempts, "1"],
      ["Total research budget (USD)", "max_cost_usd", 0, config.limits.max_cost_usd, "any"],
      ["Minimum quality (0–1)", "min_quality", config.selection.min_quality, 1, "any"],
      ["Minimum reliability (0–1)", "min_reliability", 0, 1, "any"],
      ["Eligible candidate cost (USD)", "max_candidate_cost_usd", 0, config.selection.max_cost_usd, "any"],
    ].map(([label, key, min, max, step]) => {
      const control = element("input");
      control.id = "optimizer-" + key;
      control.type = "number";
      control.min = String(min);
      control.max = String(max);
      control.step = step;
      control.required = true;
      control.value = initial?.[key] ?? (key === "min_quality" ? min : max);
      return {label, key, control, decimal: key.endsWith("_usd")};
    });
    const submit = element("button", "Review optimization plan", "button primary");
    submit.type = "submit";
    const fields = append(element("form", null, "fields guided-fields"),
      field("Baseline strategy", baseline), field("Optimization objective", objective),
      ...controls.map(({label, control}) => field(label, control)), submit);
    fields.addEventListener("submit", (event) => {
      event.preventDefault();
      if (!fields.reportValidity()) return;
      reviewPlan({
        baseline_strategy_id: config.baseline,
        objective: config.selection.profile,
        ...Object.fromEntries(controls.map(({key, control, decimal}) =>
          [key, decimal ? control.value : control.valueAsNumber])),
      });
    });
    return fields;
  }

  async function loadStudio(ctx, kind) {
    const work = await workspace(ctx).catch((error) => {
      showSessionIdentities(ctx, byId("studio"), jobSubmissions, kind, "job ID");
      throw error;
    });
    const target = scoped(ctx, "studio");
    if (!target) return;
    const offers = work.jobs.filter((item) => item.kind === kind);
    const picker = select(offers, "Choose a handler", (item) =>
      item.title + " · " + versioned(item.scope.task_id, item.scope.task_version));
    const review = element("div");
    const status = liveStatus();
    const entries = () => scopedSubmissions(jobSubmissions, ctx.project).filter((entry) => entry.type === kind);
    const matches = (entry, offering) => (entry.offeredHandler ?? entry.body.handler_id) === offering.handler_id &&
      entry.scope.task_id === offering.scope.task_id && entry.scope.task_version === offering.scope.task_version;
    const remembered = entries();
    const resume = remembered.find((entry) => ["sending", "uncertain"].includes(entry.stage)) ?? remembered[0];
    const firstOffering = resume ? offers.findIndex((offering) => matches(resume, offering)) : -1;
    if (firstOffering >= 0) picker.value = String(firstOffering);

    function prepare(offering, options) {
      const {scope, handler_id} = offering;
      const id = "ui-" + crypto.randomUUID();
      const entry = {id, scope, type: kind, body: {
        scope, handler_id: options ? fixtureOptimizerHandler : handler_id, kind, job_id: id,
      }};
      if (options) {
        entry.offeredHandler = handler_id;
        entry.request = {scope, job_id: id, ...options};
        editing = false;
      }
      jobSubmissions.set(id, entry);
      updateSubmission(entry, "reviewed");
    }

    let editing = false;

    async function send(entry, offering) {
      const retry = entry.stage === "uncertain";
      if (!["reviewed", "uncertain"].includes(entry.stage)) return;
      if (!window.confirm((retry ? "Retry job " : "Queue " + offering.title + " as ") + entry.id + "?")) return;
      const session = state.session;
      updateSubmission(entry, "sending", "Submitting " + entry.id + "…");
      try {
        const receipt = await api(entry.request ? fixtureOptimizerPath : jobPaths[kind], {}, {method: "POST", body: entry.request ?? entry.body,
          signal: AbortSignal.any([session.signal, AbortSignal.timeout(15_000)])});
        if (session.signal.aborted) return;
        updateSubmission(entry, "recorded", "Job accepted · " + receipt.submission.job_id);
        // The job's progress and results live under History & reports.
        if (kind === "optimization") showOptimizerTab("history");
      } catch (error) {
        if (session.signal.aborted) return;
        if (error.status === 401) return reportError(error);
        if (entry.stage === "recorded") return;
        const refused = !retry && [400, 403, 422].includes(error.status);
        updateSubmission(entry, refused ? "refused" : "uncertain", errorMessage(error) +
          (refused ? "" : " Look up the original job ID. A retry uses the exact same submission."));
        return;
      }
      if (!ctx.signal.aborted) {
        try {
          await loadJobs(ctx, kind);
          if (!ctx.signal.aborted) await loadJobDetail(ctx, kind, entry.id);
        } catch (error) {
          if (!ctx.signal.aborted) reportError(error);
        }
      }
    }

    function renderOffer() {
      review.replaceChildren();
      showStatus(status);
      const offering = selectValue(picker, offers);
      if (!offering) return;
      const config = offering.configuration;
      const heading = metadata([
        ["Handler", offering.handler_id],
        ["Task", versioned(offering.scope.task_id, offering.scope.task_version)],
        ["Evidence", config?.evidence_kind],
        ["Dataset", config?.dataset],
        ["Evaluator", config?.evaluator ?? config?.evaluator_sha256],
        ["Baseline", typeof config?.baseline === "string" ? config.baseline :
          config?.baseline ? versioned(config.baseline.strategy_id, config.baseline.version) : null],
        ["Policy", config?.selection?.profile],
        ["Maximum accounted cost", money(config?.limits?.max_cost_usd ?? config?.max_cost_usd)],
      ]);
      const details = append(element("details", null, "drawer"), element("summary", "Exact host configuration"),
        config ? jsonViewer(config) : empty("The host has published the identity and scope only."));
      const configurable = kind === "optimization" && config?.configurable_optimizer === true;
      review.append(heading, element("p", configurable ?
        "This deterministic fixture uses the pinned synthetic development suite. Review request and cost limits before queuing." :
        "This handler uses fixed server configuration. Submission schedules one job.", "subhead"), details);
      if (!canOperate()) {
        review.append(empty("Submitting research jobs requires an owner or operator key."));
        return;
      }
      const entry = entries().find((item) => matches(item, offering));
      if (configurable && (!entry || editing)) {
        review.append(optimizerFields(config, entry?.request, options => prepare(offering, options)));
        return;
      }
      if (!entry) return;
      review.append(metadata([["Job ID", entry.id], ["Submission state", badge(entry.stage)]]));
      if (entry.request) review.append(append(element("details", null, "drawer"),
        element("summary", "Reviewed bounded plan"), jsonViewer(entry.request)));
      const actions = [copyIdentity(entry.id, "job ID", status)];
      if (entry.stage === "reviewed" || entry.stage === "uncertain") {
        actions.push(button(entry.stage === "uncertain" ? "Retry same job" :
          kind === "experiment" ? "Submit benchmark" : "Submit optimization", () => void send(entry, offering), "button primary"));
      }
      if (entry.stage !== "reviewed" && entry.stage !== "sending") {
        actions.push(button("Retrieve job receipt", () => void loadJobDetail(ctx, kind, entry.id)));
      }
      if (["recorded", "refused"].includes(entry.stage)) {
        actions.push(button("Prepare another job", () => {
          if (configurable) {
            editing = true;
            renderOffer();
          } else prepare(offering);
        }));
      } else if (configurable && entry.stage === "reviewed") {
        actions.push(button("Edit plan", () => {
          editing = true;
          renderOffer();
        }));
      }
      if (entry.message) showStatus(status, entry.message, ["refused", "uncertain"].includes(entry.stage));
      review.append(append(element("div", null, "actions"), ...actions));
    }

    picker.addEventListener("change", () => {
      editing = false;
      const offering = selectValue(picker, offers);
      if (canOperate() && offering && !offering.configuration?.configurable_optimizer &&
        !entries().some((item) => matches(item, offering))) prepare(offering);
      else renderOffer();
    });
    submissionEvents.addEventListener(kind, renderOffer, {signal: ctx.signal});
    const lookup = element("input");
    lookup.required = true;
    lookup.maxLength = 128;
    lookup.autocomplete = "off";
    lookup.spellcheck = false;
    const find = element("button", "Find job receipt", "button");
    find.type = "submit";
    const form = append(element("form", null, "fields"), field("Job ID", lookup), find);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const id = lookup.value.trim();
      if (id) void loadJobDetail(ctx, kind, id);
    });
    const lookupPanel = panel("Find a job", form);
    if (kind === "optimization") {
      // The offline fixture optimizer appears only where the host offers it.
      target.replaceChildren(...(offers.length ? [tabbed(panel("Optimization configuration",
        element("p", "Offline deterministic fixture optimizer. It uses the pinned synthetic suite and calls no model.", "subhead"),
        field("Registered handler and task", picker), review, status), "ai")] : []), tabbed(lookupPanel, "history"));
    } else {
      target.replaceChildren(panel("Benchmark configuration",
        ...(offers.length ? [field("Registered handler and task", picker), review, status] :
          [empty("No offline benchmark handler is offered for this project revision. Use the provider research study on this page when a development suite is registered.")])),
        lookupPanel);
    }
    renderOffer();
    await loadJobs(ctx, kind);
    const fromOverview = kind === "experiment" ? takeOverviewTarget(ctx, "jobs") : null;
    if (typeof fromOverview === "string" && !ctx.signal.aborted) await loadJobDetail(ctx, kind, fromOverview);
    const openedStudy = kind === "experiment" ? takeOpenResearch() : null;
    if (openedStudy?.kind === "study" && !ctx.signal.aborted) await loadJobDetail(ctx, kind, openedStudy.id);
    await loadStudyStudio(ctx, kind, fromOverview?.binding);
  }

  function studyErrorMessage(error) {
    const guidance = {
      "invalid-request": "Check the study configuration fields, including the suite, arms, limits, and deadline.",
      "study-plan-over-limit": "Use cases from this suite and keep the scheduled attempts within the request limit.",
      "study-plan-over-budget": "Increase the study budget within the project ceiling, or review a smaller schedule.",
      "study-provider-binding-required": "Choose strategies with registered provider model and pricing bindings.",
      "study-suite-not-registered": "Refresh and select a suite registered for this project and task revision.",
      "study-execution-disabled": "Ask the host operator to enable provider study execution and start the worker.",
      "study-plan-changed": "Run preflight again to review the current plan before freezing it.",
      "study-approval-mismatch": "Run preflight again and check the exact plan, limits, and expiry before approving.",
      "provider-connection-quota-exhausted": "A provider connection cannot fit this schedule. Review the selected arms or ask a global owner about capacity.",
      "provider-project-quota-exhausted": "This project cannot fit the schedule. Review remaining project capacity and try preflight again.",
    };
    return error.capacity?.length ? errorMessage(error) : guidance[error.code] ?? errorMessage(error);
  }

  function validateStudyDraft(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return "Enter a study configuration object.";
    if (typeof value.hypothesis !== "string" || !value.hypothesis.trim() || value.hypothesis.length > 1000) {
      return "Enter a hypothesis of 1 to 1,000 characters.";
    }
    if (!value.baseline?.strategy_id || !value.baseline.version ||
        !Array.isArray(value.candidates) || value.candidates.length < 1 || value.candidates.length > 4 ||
        value.candidates.some(arm => !arm?.strategy_id || !arm.version)) {
      return "Select a baseline and one to four candidate strategy revisions.";
    }
    const identities = [value.baseline, ...value.candidates].map(arm => versioned(arm.strategy_id, arm.version));
    if (new Set(identities).size !== identities.length) return "Choose distinct baseline and candidate strategy revisions.";
    if (!Number.isInteger(value.repetitions) || value.repetitions < 1 || value.repetitions > 3) {
      return "Repetitions must be a whole number from 1 to 3.";
    }
    if (!Number.isInteger(value.max_requests) || value.max_requests < 1 || value.max_requests > 100) {
      return "Maximum requests must be a whole number from 1 to 100.";
    }
    if (number(value.max_cost_usd) === null || Number(value.max_cost_usd) < 0) return "Enter a nonnegative maximum cost in USD.";
    const deadline = Date.parse(value.deadline);
    if (!Number.isFinite(deadline) || deadline <= Date.now() || deadline > Date.now() + 3600000) {
      return "Choose a deadline within the next hour.";
    }
    return "";
  }

  function studyChoices(title, choices, draft, property, identify, label) {
    const group = append(element("fieldset", null, "study-fields"), element("legend", title));
    const controls = [];
    for (const item of choices) {
      const control = element("input");
      control.type = "checkbox";
      controls.push({control, item});
      group.append(field(label(item), control));
      control.addEventListener("change", () => {
        try {
          editDraft(draft, value => ({
            ...value, [property]: controls.filter(row => row.control.checked).map(row => row.item),
          }));
        } catch {
          control.checked = !control.checked;
          draft.closest("details").open = true;
          draft.focus();
        }
      });
    }
    function sync() {
      try {
        const values = JSON.parse(draft.value)[property];
        for (const {control, item} of controls) {
          control.checked = Array.isArray(values) && values.some(value => identify(value) === identify(item));
        }
      } catch {
        // Preserve the last valid controls while advanced text is incomplete.
      }
    }
    draft.addEventListener("input", sync);
    sync();
    return group;
  }

  function studyArmSummary(strategies, draft, suite, bindings) {
    const summary = element("div");
    function refresh() {
      try {
        const {baseline, candidates, case_ids, repetitions} = JSON.parse(draft.value);
        const arms = [baseline, ...candidates];
        const attempts = (case_ids.length || suite.case_ids.length) * repetitions * arms.length;
        const rows = arms.map((ref, index) => {
          const item = strategies.find(({registration: {option}}) => option.strategy_id === ref?.strategy_id && option.version === ref?.version);
          if (!item) return [index ? "Candidate" : "Baseline", "Unavailable", "Unknown", "Unknown"];
          const {registration: {option}, provider} = item;
          const prompt = provider?.system_prompt;
          const bound = bindings.find(row => row.strategy.strategy_id === option.strategy_id && row.strategy.version === option.version)?.prompt;
          const promptLabel = bound ? versioned(bound.identity, bound.revision) : "Inspect registered prompt";
          const promptDetail = prompt ? append(element("details"), element("summary", promptLabel), element("pre", prompt)) : "Unavailable";
          return [
            index ? "Candidate" : "Baseline", versioned(option.strategy_id, option.version),
            option.profile.provider_id + " / " + option.profile.model_id + " · profile " + provider.identity.model.revision,
            provider.max_output_tokens, promptDetail,
          ];
        });
        summary.replaceChildren(
          table(["Arm", "Strategy revision", "Model and profile revision", "Max output tokens", "Prompt"], rows, "Select a baseline and candidate."),
          metadata([["Planned requests and maximum model calls", attempts],
            ["Dataset revision", versioned(suite.ref.identity, suite.ref.revision)], ["Split", "Synthetic development"],
            ["Evaluator", "Independent exact match"], ["Evaluator digest", suite.evaluator_sha256]]));
      } catch {
        summary.replaceChildren(empty("Complete the draft to see its schedule and pinned evidence."));
      }
    }
    draft.addEventListener("input", refresh);
    refresh();
    return summary;
  }

  async function loadStudyStudio(ctx, kind, preferredCandidate) {
    const target = scoped(ctx, "provider-study");
    if (!target) return;
    const title = kind === "optimization" ? "Compare registered strategies" : "Provider research study";
    if (!canOperate()) {
      target.replaceChildren(panel(title, empty("An owner or operator key is required to prepare a provider study. You can still open existing job receipts.")));
      return;
    }
    const schedules = await api("/v1/provider-studies/suites", ctx.query, ctx);
    const suites = schedules.filter((suite) => suite.scope.project_version === ctx.project.version);
    if (ctx.signal.aborted) return;
    if (!suites.length) {
      target.replaceChildren(panel(title, empty("A development study needs a published synthetic dataset and a compatible evaluator registered as a suite for this task."),
        ...(isOwner() ? [button("Open Datasets", () => navigate("datasets"))] : []),
        button("Browse Projects", () => navigate("projects"))));
      return;
    }
    const [registered, bindings] = await Promise.all([
      allPages("/v1/strategies", ctx.query, ctx), api("/v1/research-assets/prompt-bindings", ctx.query, ctx),
    ]);
    const strategies = registered.filter((item) =>
      item.provider && ctx.project.allowed_strategies.some(ref =>
        ref.strategy_id === item.registration.option.strategy_id && ref.version === item.registration.option.version));
    if (ctx.signal.aborted) return;
    if (strategies.length < 2) {
      target.replaceChildren(panel(title, empty("A provider study needs a baseline and a distinct registered provider candidate for this project revision."),
        button("Open Execution Strategies", () => navigate("registry"))));
      return;
    }
    if (kind === "optimization") byId("provider-optimization").after(target);
    else target.parentElement.prepend(target);
    const suitePicker = select(suites, "Choose a host-registered suite", (suite) => versioned(suite.ref.identity, suite.ref.revision));
    const detail = element("div");
    const status = liveStatus();
    suitePicker.addEventListener("change", () => {
      detail.replaceChildren();
      showStatus(status);
      const suite = selectValue(suitePicker, suites);
      if (!suite) return;
      const refs = strategies.map(({registration}) => ({
        strategy_id: registration.option.strategy_id, version: registration.option.version,
      }));
      const baseline = refs.find(ref => ref.strategy_id === ctx.project.baseline.strategy_id &&
        ref.version === ctx.project.baseline.version) ?? refs[0];
      const draft = editor(jsonText({
        study_id: "study-" + crypto.randomUUID(),
        scope: suite.scope, suite: suite.ref, hypothesis: "",
        baseline,
        candidates: refs.filter(ref => ref !== baseline).sort((left, right) => {
          const selected = ref => ref.strategy_id === preferredCandidate?.strategy_id &&
            ref.version === preferredCandidate.strategy_version;
          return Number(selected(right)) - Number(selected(left));
        }).slice(0, 1),
        repetitions: 1, case_ids: suite.case_ids, order: "rotate-by-case",
        max_requests: Math.min(ctx.project.limits.max_requests, 100), max_cost_usd: ctx.project.limits.max_cost_usd,
        deadline: new Date(Date.now() + 20 * 60 * 1000).toISOString(),
        minimum_improvement: 0, require_measured_cost: true,
        selection: {profile: "balanced", min_quality: 1, min_reliability: 1},
      }));
      const hypothesis = element("input");
      hypothesis.type = "text";
      hypothesis.id = "study-hypothesis";
      hypothesis.required = true;
      hypothesis.maxLength = 1000;
      const hypothesisError = liveStatus();
      hypothesisError.id = "study-hypothesis-error";
      hypothesis.setAttribute("aria-describedby", hypothesisError.id);
      const hypothesisField = field("Hypothesis", hypothesis);
      hypothesisField.className = "wide-field";
      const notes = [
        ["Title", element("input")],
        ["Research question", element("input")],
        ["Optimization objective", element("input")],
        ["Research notes", editor("", 2)],
      ];
      for (const [label, control] of notes) {
        control.maxLength = 200;
        control.dataset.studyNote = label.toLowerCase().replaceAll(" ", "-");
      }
      let joinedHypothesis = "";
      function updateHypothesis() {
        try {
          const formulated = hypothesis.value.trim();
          joinedHypothesis = formulated ? [
            ...notes.filter(([, control]) => control.value.trim()).map(([label, control]) => label + "\n" + control.value.trim()),
            formulated,
          ].join("\n\n") : "";
          editDraft(draft, value => ({...value, hypothesis: joinedHypothesis}));
        } catch {
          showStatus(status, "Correct the advanced configuration before editing the hypothesis.", true);
        }
      }
      hypothesis.addEventListener("input", updateHypothesis);
      for (const [, control] of notes) control.addEventListener("input", updateHypothesis);
      const hypothesisFields = append(element("fieldset", null, "study-fields"), element("legend", "Hypothesis and objective"),
        append(element("div", null, "fields guided-fields"), ...notes.map(([label, control]) => field(label, control)), hypothesisField),
        element("p", "These fields are recorded together in the frozen hypothesis. The combined text can use up to 1,000 characters.", "subhead"),
        hypothesisError);
      const idOf = ref => versioned(ref?.strategy_id, ref?.version);
      const comparison = append(element("div"), field("Study configuration JSON", draft));
      const advanced = guidedConfiguration({detail: comparison, input: draft}, "Select pinned strategy revisions and set the limits for this comparison.", [
        {label: "Baseline strategy and revision", path: "baseline", kind: "reference", group: "Baseline",
          choices: refs.map(ref => [JSON.stringify(ref), idOf(ref)])},
        {label: "Repetitions", path: "repetitions", kind: "integer", group: "Evidence"},
        {label: "Ordering", path: "order", group: "Evidence",
          choices: [["rotate-by-case", "Rotate by case"], ["fixed", "Fixed order"]]},
        {label: "Minimum quality (0 to 1)", path: "selection.min_quality", kind: "ratio", group: "Evidence"},
        {label: "Minimum reliability (0 to 1)", path: "selection.min_reliability", kind: "ratio", group: "Evidence"},
        {label: "Selection profile", path: "selection.profile", group: "Evidence", choices: [
          ["balanced", "Balanced"], ["quality-first", "Quality first"],
          ["cost-constrained", "Cost constrained"], ["latency-constrained", "Latency constrained"],
        ]},
        {label: "Maximum requests", path: "max_requests", kind: "integer", group: "Budget and deadline"},
        {label: "Maximum cost", path: "max_cost_usd", kind: "money", group: "Budget and deadline"},
        {label: "Deadline", path: "deadline", kind: "date", group: "Budget and deadline"},
      ]);
      const baselineGroup = comparison.querySelector(".study-fields");
      baselineGroup.after(studyChoices("Candidate strategy revisions", refs, draft, "candidates", idOf, idOf));
      const cases = append(element("details", null, "drawer"),
        element("summary", "Select development cases"),
        element("p", "Clear all case selections to use the entire pinned suite.", "subhead"),
        studyChoices("Case IDs", suite.case_ids, draft, "case_ids", item => item, item => item));
      comparison.insertBefore(cases, advanced);
      comparison.insertBefore(studyArmSummary(strategies, draft, suite, bindings), advanced);
      const result = element("div");
      const preflight = button("Preflight study", async () => {
        result.replaceChildren();
        const invalid = comparison.querySelector("input:invalid, select:invalid");
        if (invalid) {
          invalid.reportValidity();
          return;
        }
        let proposed;
        try {
          proposed = JSON.parse(draft.value);
        } catch {
          showStatus(status, "Enter valid study configuration JSON.", true);
          return;
        }
        const issue = validateStudyDraft(proposed);
        if (issue) {
          if (issue.startsWith("Enter a hypothesis")) {
            hypothesis.setAttribute("aria-invalid", "true");
            showStatus(hypothesisError, issue, true);
            hypothesis.focus();
          } else {
            showStatus(status, issue, true);
            const path = issue.includes("Repetitions") ? "repetitions" : issue.includes("Maximum requests") ? "max_requests" :
              issue.includes("maximum cost") ? "max_cost_usd" : issue.includes("deadline") ? "deadline" : "baseline";
            comparison.querySelector('[data-config-field="' + path + '"]')?.focus();
          }
          return;
        }
        const checkedDraft = draft.value;
        const controls = [...detail.querySelectorAll("input,textarea,select")];
        function lock(locked) {
          for (const control of controls) control.disabled = locked;
          suitePicker.disabled = locked;
          preflight.disabled = locked;
        }
        lock(true);
        showStatus(status, "Checking the study plan and remaining capacity…");
        try {
          const prepared = await api("/v1/provider-studies/preflight-view", {}, {...ctx, method: "POST", body: proposed});
          if (ctx.signal.aborted || !result.isConnected || draft.value !== checkedDraft) return;
          const planned = prepared.plan;
          const notes = append(element("details", null, "drawer"),
            element("summary", "Exact plan and request identities"), jsonViewer(planned));
          result.append(metadata([
            ["Plan digest", prepared.plan_sha256], ["Dataset provenance", planned.suite.provenance],
            ["Dataset digest", planned.suite.digest], ["Requests", planned.attempts.length],
            ["Maximum model calls", planned.attempts.reduce((sum, attempt) => sum + attempt.intent.model_calls, 0)],
            ["Project request ceiling", ctx.project.limits.max_requests], ["Project cost ceiling", money(ctx.project.limits.max_cost_usd)],
            ["Required reservation", money(planned.reservation_usd)], ["Deadline", dateTime(planned.draft.deadline)],
            ["Evaluation", "Independent exact match on synthetic development cases"],
          ]), table(["Scope", "Resource", "Required", "Remaining at preflight"], prepared.capacity.map(row => [
            row.scope + " · " + row.identity, {cost_usd: "Cost in USD", requests: "Requests", model_calls: "Model calls"}[row.resource],
            row.resource === "cost_usd" ? money(row.required) : row.required,
            row.resource === "cost_usd" ? money(row.remaining) : row.remaining,
          ]), "No capacity data was supplied."), notes);
          showStatus(status, "Preflight complete. It performed no inference and holds no capacity.");
          if (!isOwner()) {
            result.append(empty("An owner must freeze and approve the exact plan before it can be queued."));
            return;
          }
          const freeze = button("Freeze study plan", async () => {
            if (!window.confirm("Freeze the exact reviewed study plan? Approval to queue it is a separate step.")) return;
            freeze.disabled = true;
            lock(true);
            showStatus(status, "Freezing the reviewed plan…");
            try {
              await api("/v1/provider-studies/freeze", {}, {...ctx, method: "POST",
                body: {draft: proposed, plan_sha256: prepared.plan_sha256}});
              if (ctx.signal.aborted || !result.isConnected || draft.value !== checkedDraft) return;
              freeze.textContent = "Study plan frozen";
              showStatus(status, "Study plan frozen. Review and approve its exact limits before queueing.");
              const approval = {
                approval_id: "approve-" + crypto.randomUUID(), plan_sha256: prepared.plan_sha256,
                max_requests: planned.attempts.length, max_cost_usd: planned.reservation_usd,
                expires_at: planned.draft.deadline,
              };
              const approve = button("Approve and queue study", async () => {
                if (!window.confirm("Approve this one-use study plan and its displayed request and USD limits?")) return;
                approve.disabled = true;
                showStatus(status, "Approving the exact plan and queueing the study…");
                try {
                  const receipt = await api("/v1/provider-studies/" + encodeURIComponent(proposed.study_id) + "/approve", ctx.query,
                    {...ctx, method: "POST", body: approval});
                  if (ctx.signal.aborted || !result.isConnected) return;
                  approve.textContent = "Study queued";
                  showStatus(status, "Study queued · " + receipt.submission.job_id);
                  await loadJobs(ctx, "experiment");
                  if (!ctx.signal.aborted) await loadJobDetail(ctx, "experiment", receipt.submission.job_id);
                } catch (error) {
                  if (ctx.signal.aborted || !result.isConnected) return;
                  approve.disabled = false;
                  showStatus(status, studyErrorMessage(error) + " Use the original study ID to look up its receipt.", true);
                }
              }, "button primary");
              const another = button("Prepare another study", () => {
                suitePicker.disabled = false;
                suitePicker.dispatchEvent(new Event("change"));
              });
              result.append(panel("Separate owner authorization", metadata([
                ["Study identity", proposed.study_id], ["Exact plan digest", approval.plan_sha256],
                ["Approved request limit", approval.max_requests], ["Approved cost ceiling", money(approval.max_cost_usd)],
                ["Approval expiry", dateTime(approval.expires_at)],
              ]), append(element("details", null, "drawer"), element("summary", "Exact owner authorization"), jsonViewer(approval)),
              append(element("div", null, "actions"), approve, another)));
            } catch (error) {
              if (!ctx.signal.aborted && result.isConnected) {
                freeze.disabled = false;
                lock(false);
                showStatus(status, studyErrorMessage(error), true);
              }
            }
          });
          result.append(freeze);
        } catch (error) {
          if (!ctx.signal.aborted && result.isConnected) showStatus(status, studyErrorMessage(error), true);
        } finally {
          lock(false);
        }
      });
      draft.addEventListener("input", () => {
        result.replaceChildren();
        showStatus(status);
        showStatus(hypothesisError);
        hypothesis.removeAttribute("aria-invalid");
        try {
          const value = JSON.parse(draft.value)?.hypothesis;
          if (typeof value === "string" && value !== joinedHypothesis) {
            joinedHypothesis = value;
            hypothesis.value = value;
            for (const [, control] of notes) control.value = "";
          }
        } catch {
          // Keep the last valid hypothesis visible while the JSON is being edited.
        }
      });
      detail.append(hypothesisFields, comparison,
        append(element("div", null, "actions"), preflight), result);
    });
    target.replaceChildren(panel(title,
      element("p", kind === "optimization" ?
        "Runs strategy revisions that are already registered on the development suite and recommends one. Nothing new is generated, and selection is advisory." :
        "A frozen comparison uses registered revisions and synthetic development cases. Selection is advisory.", "subhead"),
      field("Registered suite", suitePicker), detail, status));
    if (preferredCandidate) {
      const firstCompatible = suites.findIndex(suite => suite.scope.task_id === preferredCandidate.task_id &&
        suite.scope.task_version === preferredCandidate.task_version);
      if (firstCompatible >= 0) {
        suitePicker.value = String(firstCompatible);
        suitePicker.dispatchEvent(new Event("change"));
      }
    }
  }

  function studyCountRows(counts) {
    if (!counts) return [];
    return [
      ["Planned attempts", counts.planned], ["Attempted", counts.attempted],
      ["Successful", counts.successful], ["Failed", counts.failed], ["Refused", counts.refused],
      ["Uncertain", counts.uncertain], ["Replayed", counts.replayed], ["Scored", counts.scored],
    ];
  }

  function metricDelta(candidate, baseline, unit = "", scale = 1) {
    const current = number(candidate);
    const previous = number(baseline);
    if (current === null || previous === null) return "Unknown";
    const difference = (current - previous) * scale;
    return (difference > 0 ? "+" : "") + difference.toLocaleString(undefined, {maximumFractionDigits: 3}) + unit;
  }

  function providerStudyReport(view) {
    const {recorded_artifact: report, artifact_sha256, effective_outcome, effective_selection, counts} = view;
    const comparison = view.comparison ?? [];
    const metricsByArm = new Map(comparison.map(metrics =>
      [versioned(metrics.strategy.strategy_id, metrics.strategy.version), metrics]));
    const recommended = comparison.find(metrics => metrics.selection_id === effective_selection.candidate_id);
    const reason = {
      "policy-improvement": "The selected arm improved on the baseline under the configured policy.",
      "baseline-policy-failure": "The baseline missed a policy gate and the selected arm passed the gates.",
      "no-policy-improvement": "No eligible candidate improved on the baseline under the configured policy.",
      "baseline-evidence-unavailable": "The baseline lacks the evidence needed for selection.",
      "no-eligible-configuration": "No configuration passed the selection gates.",
      "comparison-evidence-incomplete": "Required comparison evidence is incomplete.",
    }[effective_selection.reason] ?? effective_selection.reason;
    const rows = report.arms.map((item, index) => {
      const arm = versioned(item.strategy.strategy_id, item.strategy.version);
      const metrics = metricsByArm.get(arm);
      return [
        index === 0 ? arm + " (baseline)" : arm, item.evaluated + " / " + item.planned,
        percent(item.quality), display(metrics?.input_tokens), display(metrics?.output_tokens),
        display(metrics?.total_tokens), money(item.measured_cost_usd), latency(metrics?.average_latency_ms),
        item.improvements + " / " + item.regressions + " / " + item.ties, badge(item.outcome),
      ];
    });
    const baseline = comparison[0];
    const deltas = report.arms.slice(1).map(item => {
      const arm = versioned(item.strategy.strategy_id, item.strategy.version);
      const metrics = metricsByArm.get(arm);
      const cost = metrics?.estimated_cost_delta_usd;
      return [
        arm, metricDelta(item.quality, report.arms[0].quality, " pp", 100),
        metricDelta(metrics?.input_tokens, baseline?.input_tokens),
        metricDelta(metrics?.output_tokens, baseline?.output_tokens),
        metricDelta(metrics?.total_tokens, baseline?.total_tokens),
        number(cost) === null ? "Unknown" : "USD " + (Number(cost) > 0 ? "+" : "") + cost,
        metricDelta(metrics?.average_latency_ms, baseline?.average_latency_ms, " ms"),
      ];
    });
    const relative = (current, base) => {
      const now = number(current);
      const prior = number(base);
      if (now === null || prior === null || !prior) return "Unknown";
      return percent((now - prior) / prior);
    };
    const relativeRows = report.arms.slice(1).map(arm => {
      const identity = versioned(arm.strategy.strategy_id, arm.strategy.version);
      const metrics = metricsByArm.get(identity);
      return [identity, relative(arm.quality, report.arms[0].quality),
        relative(metrics?.input_tokens, baseline?.input_tokens), relative(metrics?.output_tokens, baseline?.output_tokens),
        relative(metrics?.total_tokens, baseline?.total_tokens), relative(arm.measured_cost_usd, report.arms[0].measured_cost_usd),
        relative(metrics?.average_latency_ms, baseline?.average_latency_ms)];
    });
    const provenance = view.arm_provenance ?? [];
    const distributions = provenance.filter(row => row.observed_latencies_ms.length >= 5).map(row => {
      const exact = [...row.observed_latencies_ms].sort((a, b) => a - b);
      const rank = fraction => exact[Math.ceil(fraction * exact.length) - 1];
      return [versioned(row.strategy.strategy_id, row.strategy.version), exact.length, latency(exact[0]),
        latency(rank(.5)), latency(rank(.9)), latency(exact.at(-1))];
    });
    const assets = view.research_assets;
    const digestRows = view.suite ? [
      ["Development suite", versioned(view.suite.ref.identity, view.suite.ref.revision)],
      ["Dataset SHA-256", view.suite.digest], ["Evaluator SHA-256", view.suite.evaluator_sha256],
      ...(assets ? [["Dataset revision", versioned(assets.dataset.identity, assets.dataset.revision)],
        ["Evaluator revision", versioned(assets.evaluator.identity, assets.evaluator.revision)]] : []),
    ] : [];
    return panel("Provider study artifact",
      append(element("div", null, effective_outcome === "inconclusive" ? "notice report-outcome incomplete" : "notice report-outcome"),
        element("strong", "Scientific outcome "), badge(effective_outcome),
        element("span", " · " + counts.scored + " / " + counts.planned + " scored")),
      ...(view.draft ? [element("h3", "Hypothesis"), element("p", view.draft.hypothesis, "study-hypothesis")] : []),
      metadata([["Dataset provenance", report.source], ...studyCountRows(counts),
        ["Advisory selection", effective_selection.action],
        ...(recommended ? [["Selected arm", versioned(recommended.strategy.strategy_id, recommended.strategy.version)]] : []),
        ["Selection reason", reason]]),
      table(["Arm", "Scored coverage", "Quality", "Input tokens", "Output tokens", "Total tokens", "Estimated cost",
        "Average latency", "Better / worse / ties", "Outcome"], rows, "No arms observed."),
      element("p", "Unknown means measurements are missing or incomplete for the arm.", "subhead"),
      element("h3", "Differences from baseline"),
      table(["Candidate", "Quality", "Input tokens", "Output tokens", "Total tokens", "Estimated cost", "Average latency"],
        deltas, "No candidate differences are available."),
      append(element("details", null, "drawer"), element("summary", "Relative differences from baseline"),
        table(["Candidate", "Quality", "Input tokens", "Output tokens", "Total tokens", "Estimated cost", "Mean latency"],
          relativeRows, "No candidate differences are available.")),
      append(element("div", null, "comparison"),
        graph("Scored coverage by arm", report.arms.map(arm => [
          versioned(arm.strategy.strategy_id, arm.strategy.version), arm.planned ? arm.evaluated / arm.planned : null,
        ]), percent, 1),
        graph("Estimated cost by arm", report.arms.map(arm => [
          versioned(arm.strategy.strategy_id, arm.strategy.version), arm.measured_cost_usd,
        ]), money)),
      ...(distributions.length ? [panel("Observed latency distribution",
        element("p", "Observed values use nearest-rank percentiles. Fixture samples do not establish statistical significance.", "subhead"),
        table(["Arm", "Observations", "Minimum", "P50", "P90", "Maximum"], distributions, ""))] : []),
      append(element("details", null, "drawer"), element("summary", "Plan, revisions and provenance"),
        metadata([["Plan SHA-256", report.plan_sha256], ["Artifact SHA-256", artifact_sha256], ...digestRows]),
        table(["Arm", "Provider", "Model profile", "Pricing profile", "Prompt revision"], provenance.map(row => [
          versioned(row.strategy.strategy_id, row.strategy.version), row.provider?.provider,
          row.provider ? versioned(row.provider.model.identity, row.provider.model.revision) : "Unknown",
          row.provider ? versioned(row.provider.pricing.identity, row.provider.pricing.revision) : "Unknown",
          row.prompt ? versioned(row.prompt.prompt.identity, row.prompt.prompt.revision) : "Inline or unavailable",
        ]), "No arm provenance is available.")),
      append(element("details", null, "drawer"), element("summary", "Observations and effective selection"),
        jsonViewer({observations: report.observations, effective_outcome, effective_selection})),
      append(element("details", null, "drawer"), element("summary", "Recorded artifact for reference"),
        empty("This artifact preserves the original recorded selection. Use the effective decision above."),
        jsonViewer(report)));
  }

  async function loadJobs(ctx, kind = "optimization", offset = 0) {
    state.detailLoad?.abort();
    scoped(ctx, "job-detail")?.replaceChildren(panel("Job detail", empty("Select a job to inspect its receipt.")));
    scoped(ctx, "job-result")?.replaceChildren();
    await refreshJobList(ctx, kind, offset);
  }

  // Re-reads the job list only; the selected detail and result stay as they are.
  async function refreshJobList(ctx, kind = "optimization", offset = 0) {
    const [results, access] = await Promise.all([
      api(jobPaths[kind], {...ctx.query, limit: pageSize, offset}, ctx),
      overview(ctx),
    ]);
    ctx.canCancelJobs = access.can_cancel_jobs;
    ctx.jobRows = new Map();
    const rows = results.items.map((receipt) => {
      const {job_id, handler_id} = receipt.submission;
      const status = append(element("span"), badge(receipt.status));
      const time = element("time", dateTime(receipt.updated_at));
      const control = button(job_id, () => void loadJobDetail(ctx, kind, job_id));
      control.title = job_id;
      ctx.jobRows.set(job_id, {status, time});
      return [control, status, handler_id, time];
    });
    scoped(ctx, "job-list")?.replaceChildren(panel(
      kind === "experiment" ? "Benchmark jobs" : "Optimization jobs",
      table(["Job", "State", "Handler", "Updated"], rows, "No jobs on this page match this project version."),
      pager(results, offset, (next) => void refreshJobList(ctx, kind, next).catch(reportError)),
    ));
  }

  function renderReport(report, plan) {
    const candidates = [report.baseline, ...report.evaluations];
    const frontier = new Set(report.selection.pareto_ids);
    const labels = new Map(candidates.map(({candidate}) => [candidate.candidate_id, candidate.registration.option.strategy_id]));
    const rows = candidates.map((candidate) => {
      const measurement = candidate.measurement;
      const id = candidate.candidate.candidate_id;
      return [
        candidate === report.baseline ? labels.get(id) + " (baseline)" : labels.get(id),
        candidate.generation,
        labels.get(candidate.candidate.parent_candidate_id) ?? display(candidate.candidate.parent_strategy_id, "None"),
        candidate.completed_cases + " / " + candidate.expected_cases,
        percent(measurement.quality),
        percent(measurement.reliability),
        measurement.safety_passed === true ? "Passed" : measurement.safety_passed === false ? "Failed" : "Unknown",
        money(measurement.cost_usd),
        latency(measurement.latency_ms),
        display(measurement.total_tokens),
        frontier.has(id) ? "On front" : "—",
      ];
    });
    const series = (metric) => candidates.map(({candidate, measurement}) => [
      labels.get(candidate.candidate_id), measurement[metric],
    ]);
    return append(
      element("div"),
      metadata([
        ["Provenance", badge(report.source)],
        ["Scientific outcome", report.selection.action === "abstain" ? badge("inconclusive") : "Conclusive comparison"],
        ["Recommendation", report.selection.action],
        ["Selected strategy", labels.get(report.selection.candidate_id) ?? "None"],
        ["Selection reason", report.selection.reason],
        ["Stop reason", report.stop_reason],
        ["Generations", report.generations],
        ["Plan digest", report.plan_sha256],
        ["Attempted cases", report.resources.attempts],
        ["Reserved cost", money(report.resources.cost_usd)],
        ["Reserved model calls", report.resources.model_calls],
        ["Reserved tool calls", report.resources.tool_calls],
      ]),
      element("p", "The recommendation is advisory. Fixture costs are simulated.", "subhead"),
      ...(plan ? [append(element("details", null, "drawer"), element("summary", "Frozen limits and evidence"),
        metadata([
          ["Run ID", plan.run_id], ["Development suite", plan.task.dataset_id],
          ["Development dataset digest", plan.task.dataset_sha256],
          ["Evaluator digest", plan.task.evaluator_sha256], ["Objective", plan.selection.profile],
          ["Minimum quality", percent(plan.selection.min_quality)],
          ["Minimum reliability", percent(plan.selection.min_reliability)],
          ["Request limit", plan.limits.max_attempts], ["Research budget", money(plan.limits.max_cost_usd)],
          ["Generation limit", plan.limits.max_generations], ["Proposal limit", plan.limits.max_candidates],
        ]), jsonViewer(plan))] : []),
      graph("Evaluated candidates by generation", [...new Set(candidates.map((item) => item.generation))].map((generation) =>
        [generation === 0 ? "Baseline" : "Generation " + generation, candidates.filter((item) => item.generation === generation).length])),
      table(["Candidate", "Generation", "Parent", "Complete", "Quality", "Reliability", "Safety", "Cost", "Latency", "Tokens", "Pareto"], rows, "No candidates were evaluated."),
      append(element("div", null, "comparison"),
        tradeOff("Quality versus cost", candidates, "cost_usd", money, frontier),
        tradeOff("Quality versus latency", candidates, "latency_ms", latency, frontier),
        graph("Total tokens", series("total_tokens")),
      ),
      element("h3", "Rejected proposals"),
      table(["Generation", "Strategy", "Reason"], report.rejections.map((item) => [item.generation, item.strategy_id, item.reason]), "No proposals were rejected."),
      element("h3", "Selection exclusions"),
      table(["Candidate", "Reasons"], report.selection.rejected.map((item) => [
        labels.get(item.candidate_id) ?? item.candidate_id, item.reasons.join(", "),
      ]), "No candidate exclusions were recorded."),
      append(element("details", null, "drawer"), element("summary", "Candidate provenance"),
        table(["Candidate", "Generator", "Configuration digest", "Evidence ID"], candidates.map((item) => [
          versioned(item.candidate.registration.option.strategy_id, item.candidate.registration.option.version),
          item.candidate.generator_id, element("span", item.candidate.registration.option.configuration_sha256, "codes"),
          element("span", display(item.evidence_id), "codes"),
        ]), "No candidate evidence was recorded.")),
      list(report.selection.limitations, "No recommendation limitations were recorded."),
    );
  }

  function heldOutPanel(ctx, controller, path) {
    const body = element("div");
    const status = liveStatus();
    const options = {...controller, signal: controller.signal};
    function showReview(review) {
      body.replaceChildren(metadata([
        ["Review status", badge(review.status)], ["Held-out cases", review.held_out_cases],
        ["Dataset revision", versioned(review.dataset.identity, review.dataset.revision)],
        ["Evaluator revision", versioned(review.evaluator.identity, review.evaluator.revision)],
      ]), append(element("details", null, "drawer"),
        element("summary", "Held-out review provenance"), jsonViewer(review)));
    }
    const selectRevisions = button("Select held-out revisions", async () => {
      selectRevisions.disabled = true;
      try {
        const {datasets, evaluators} = await api(fixtureOptimizerPath + "/held-out-options", ctx.query, options);
        if (controller.signal.aborted) return;
        const choose = (list, label) => select(list, label, item => versioned(item.identity, item.revision));
        const data = choose(datasets, "Choose a published dataset");
        data.id = "held-out-dataset";
        const evaluator = choose(evaluators, "Choose a published exact-match evaluator");
        evaluator.id = "held-out-evaluator";
        if (!datasets.length || !evaluators.length) {
          showStatus(status, "Publish a dataset with evaluation cases and an exact-match evaluator in this project.", true);
          return;
        }
        const prepare = button("Prepare held-out review", async () => {
          const dataset = selectValue(data, datasets);
          const metric = selectValue(evaluator, evaluators);
          if (!dataset || !metric) return showStatus(status, "Select both published revisions.", true);
          if (!window.confirm("Pin these revisions for independent authorization?")) return;
          prepare.disabled = true;
          try {
            showReview(await api(path, ctx.query, {...options, method: "POST", body: {
              dataset, evaluator: metric,
            }}));
            showStatus(status, "Held-out review saved.");
          } catch (error) {
            const message = {
              "held-out-development-overlap": "An evaluation input overlaps the optimizer development suite.",
              "held-out-normalization-contract": "Evaluation inputs must contain a token and expected outputs must contain a normalized value.",
              "held-out-review-identity-conflict": "This run already has an immutable review. Reload its job receipt.",
            }[error.code];
            if (!controller.signal.aborted) showStatus(status, message ?? errorMessage(error), true);
          } finally { prepare.disabled = false; }
        }, "button primary");
        body.replaceChildren(append(element("div", null, "fields guided-fields"),
          field("Dataset revision", data), field("Evaluator revision", evaluator)), prepare);
      } catch (error) {
        if (!controller.signal.aborted) showStatus(status, errorMessage(error), true);
      } finally { selectRevisions.disabled = false; }
    });
    void api(path, ctx.query, options).then(review => {
      if (controller.signal.aborted) return;
      if (review) showReview(review);
      else body.replaceChildren(selectRevisions);
    }).catch(error => {
      if (!controller.signal.aborted) showStatus(status, errorMessage(error), true);
    });
    return panel("Independent held-out review",
      element("p", "An owner can pin a published evaluation split for separate authorization. Preparing the review schedules zero requests.", "subhead"),
      body, status);
  }

  function renderJob(ctx, kind, receipt, controller, progress, report) {
    const {submission, summary} = receipt;
    const study = submission.handler_id === "provider-development-study";
    const active = ["queued", "running"].includes(receipt.status);
    const studyOutcome = report ? report.effective_outcome :
      (["pass", "fail", "inconclusive"].includes(summary?.outcome) ? summary.outcome : "inconclusive");
    const contents = panel(submission.job_id, metadata([
      ["Status", badge(receipt.status)],
      ["Handler", submission.handler_id],
      ["Task", versioned(submission.scope.task_id, submission.scope.task_version)],
      ["Updated", dateTime(receipt.updated_at)],
      ...(study ? [
        ["Scientific outcome", active ? "Pending" : badge(studyOutcome)],
        ...studyCountRows(progress?.counts ?? report?.counts),
        ...(!progress?.counts && !report?.counts ? [["Attempt progress", "Unavailable. Refresh the job receipt to try again."]] : []),
      ] : [
        ["Outcome", summary ? badge(summary.outcome) : "Pending"],
        ["Observations", summary?.observations],
      ]),
      ["Stop reason", summary?.reason_codes?.join(", ") || receipt.error_code],
      ["Report digest", element("span", display(summary?.report_sha256), "codes")],
    ]));
    if (ctx.canCancelJobs && (receipt.status === "queued" || receipt.status === "running")) {
      const cancel = button("Cancel job", async () => {
        if (!window.confirm("Request cancellation of this research job?")) return;
        cancel.disabled = true;
        try {
          await api(jobPaths[kind] + "/" + encodeURIComponent(submission.job_id) + "/cancel", ctx.query, {method: "POST", signal: controller.signal});
          if (!controller.signal.aborted) {
            await loadJobs(ctx, kind);
            await loadJobDetail(ctx, kind, submission.job_id);
          }
        } catch (error) {
          reportError(error);
          cancel.disabled = false;
        }
      }, "button small danger");
      cancel.disabled = receipt.cancel_requested;
      contents.append(append(element("div", null, "actions"), cancel));
    }
    if (study && !active && isOwner()) {
      const status = liveStatus();
      const recover = button("Recover study report", async () => {
        recover.disabled = true;
        try {
          const route = "/v1/provider-studies/" + encodeURIComponent(submission.job_id);
          await api(route + "/recover-view", ctx.query, {method: "POST", signal: controller.signal});
          const recovered = await api(route + "/analysis", ctx.query, controller);
          if (!controller.signal.aborted) {
            byId("job-result").replaceChildren(providerStudyReport(recovered));
            showStatus(status, "Recovered the study report from recorded observations.");
          }
        } catch (error) {
          if (!controller.signal.aborted) showStatus(status, errorMessage(error), true);
        } finally { recover.disabled = false; }
      }, "button");
      contents.append(recover, status);
    }
    return contents;
  }

  async function loadJobDetail(ctx, kind, jobId) {
    const controller = detailController(ctx);
    const target = byId("job-detail");
    const output = byId("job-result");
    target.replaceChildren(panel("Job detail", empty("Loading the job receipt…")));
    output.replaceChildren();
    try {
      ctx.canCancelJobs ??= (await overview(ctx)).can_cancel_jobs;
      if (controller.signal.aborted) return;
      const path = jobPaths[kind] + "/" + encodeURIComponent(jobId);
      let previous = "";
      async function refreshReceipt() {
        const receipt = await api(path, ctx.query, controller);
        if (controller.signal.aborted) return;
        if (receipt.submission.scope.project_version !== ctx.project.version) {
          target.replaceChildren(panel("Job detail", empty("This job belongs to a different project version.")));
          return;
        }
        const saved = jobSubmissions.get(jobId);
        const found = receipt.submission;
        if (saved?.type === kind && saved.stage !== "recorded" &&
          saved.body.handler_id === found.handler_id && Object.keys(found.scope).every((key) => found.scope[key] === saved.scope[key])) {
          updateSubmission(saved, "recorded", "Loaded persisted job receipt.");
        }
        const study = receipt.submission.handler_id === "provider-development-study";
        const studyPath = "/v1/provider-studies/" + encodeURIComponent(jobId);
        const progress = study ? await api(studyPath + "/progress-view", ctx.query, controller).catch(error => {
          if (error.status === 401) throw error;
          return null;
        }) : null;
        if (controller.signal.aborted) return;
        const snapshot = JSON.stringify([receipt, progress]);
        const active = ["queued", "running"].includes(receipt.status);
        if (snapshot !== previous) {
          previous = snapshot;
          const row = ctx.jobRows?.get(jobId);
          row?.status.replaceChildren(badge(receipt.status));
          if (row) row.time.textContent = dateTime(receipt.updated_at);
          target.replaceChildren(renderJob(ctx, kind, receipt, controller, progress, null));
          const configured = receipt.submission.handler_id === fixtureOptimizerHandler;
          const recoverable = configured && receipt.status === "interrupted";
          if (!active && (receipt.summary?.report_sha256 || progress?.report_available || recoverable)) {
            const reportPath = study ? studyPath + "/analysis" :
              path + (kind === "optimization" ? "/report" : "/evidence");
            const configurationPath = fixtureOptimizerPath + "/" + encodeURIComponent(jobId);
            const [record, plan] = await Promise.all([
              api(reportPath, ctx.query, controller).catch(error => {
                if (recoverable && error.status === 404) return null;
                throw error;
              }),
              configured ? api(configurationPath, ctx.query, controller) : null,
            ]);
            if (!controller.signal.aborted) {
              if (study) target.replaceChildren(renderJob(ctx, kind, receipt, controller, progress, record));
              if (!record) {
                output.replaceChildren(panel("Unfinished optimization", empty("The worker lease expired before a final report was recorded. The original job identity cannot dispatch again.")));
              } else {
                output.replaceChildren(study ? providerStudyReport(record) :
                  kind === "optimization" ? panel("Optimization results", renderReport(record, plan)) : renderEvidence(record));
                if (configured && receipt.status === "completed" && record.selection.action === "recommend" && isOwner()) {
                  output.append(heldOutPanel(ctx, controller, configurationPath + "/held-out-review"));
                }
              }
            }
          }
        }
        if (active) {
          window.setTimeout(() => {
            if (!controller.signal.aborted) void refreshReceipt().catch(report);
          }, 1500);
        }
      }
      function report(error) {
        if (controller.signal.aborted) return;
        if (error.status === 401) reportError(error);
        else if (previous) output.replaceChildren(panel("Job update unavailable", empty(errorMessage(error))));
        else target.replaceChildren(panel("Job detail", empty(errorMessage(error))));
      }
      await refreshReceipt().catch(report);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error.status === 401) reportError(error);
      else target.replaceChildren(panel("Job detail", empty(errorMessage(error))));
    }
  }

  async function loadDecisions(ctx) {
    fields.task.disabled = true;
    fields.find.disabled = true;
    const tasks = await allPages("/v1/tasks", ctx.query, ctx);
    if (ctx.signal.aborted) return;
    ctx.tasks = tasks;
    fields.task.replaceChildren(element("option", "Choose a task"));
    fields.task.firstElementChild.value = "";
    tasks.forEach((task, index) => {
      const option = element("option", versioned(task.scope.task_id, task.scope.task_version));
      option.value = String(index);
      fields.task.append(option);
    });
    fields.task.disabled = !tasks.length;
    fields.find.disabled = !tasks.length;
    if (!tasks.length) byId("receipt-detail").replaceChildren(panel("Execution receipt", empty("No tasks match this project version.")));
    const receipt = takeOverviewTarget(ctx, "decisions");
    const taskIndex = receipt && tasks.findIndex(({scope}) =>
      scope.task_id === receipt.scope.task_id && scope.task_version === receipt.scope.task_version);
    if (receipt && taskIndex >= 0) {
      fields.task.value = String(taskIndex);
      fields.request.value = receipt.request_id;
      fields.grant.value = receipt.authorization_id;
      await findReceipt(ctx);
    }
  }

  function renderReceipt(receipt, ctx) {
    const {intent, observation} = receipt;
    const metrics = observation?.metrics;
    const provider = observation?.provider;
    const task = ctx.tasks.find((item) => item.scope.task_id === intent.task_id && item.scope.task_version === intent.task_version);
    const policy = ctx.project.limits;
    return panel(
      intent.request_id,
      metadata([
        ["State", badge(receipt.state)],
        ["Adapter outcome", outcomeLabel(observation)],
        ...providerErrorRows(provider?.error_code, provider),
        ["Authorization", receipt.authorization_id],
        ["Mode", intent.mode],
        ["Task", versioned(intent.task_id, intent.task_version)],
        ["Selected strategy", versioned(intent.strategy_id, intent.strategy_version)],
        ["Model", [intent.model?.provider_id, intent.model?.model_id].filter(Boolean).join(" / ")],
        ["Received", dateTime(receipt.created_at)],
        ["Reserved cost", money(intent.reservation_usd)],
        ["Observed cost", money(metrics?.cost_usd)],
        ["Reserved model calls", intent.model_calls],
        ["Observed model calls", metrics?.model_calls],
        ["Reserved tool calls", intent.tool_calls],
        ["Observed tool calls", metrics?.tool_calls],
        ["Observed latency", latency(metrics?.latency_ms)],
        ["Observed input tokens", metrics?.input_tokens],
        ["Observed output tokens", metrics?.output_tokens],
        ["Output contract", observation?.output_valid === true ? "Passed" : observation?.output_valid === false ? "Failed" : "Unknown"],
        ["Configuration", element("span", display(intent.configuration_sha256), "codes")],
        ["Dispatch digest", element("span", display(receipt.dispatch_sha256), "codes")],
        ...(intent.provider ? [
          ["Connection", versioned(intent.provider.connection.identity, intent.provider.connection.revision)],
          ["Pricing revision", versioned(intent.provider.pricing.identity, intent.provider.pricing.revision)],
          ["Provider request digest", intent.provider_request_sha256],
          ["Returned model", provider?.returned_model], ["Provider response ID", provider?.response_id],
          ["Cache reads", provider?.cached_input_tokens], ["Cache writes", provider?.cache_write_tokens],
          ["Reasoning tokens", provider?.reasoning_tokens], ["Total tokens", provider?.total_tokens],
          ["Estimated lower cost", money(provider?.cost_lower_usd)], ["Estimated upper cost", money(provider?.cost_upper_usd)],
          ["Usage integrity", provider?.usage_status], ["Accounting status", provider?.accounting_status],
        ] : []),
      ]),
      element("h3", "Decision reasons"),
      list(intent.decision_reasons, "No decision reasons were recorded."),
      element("h3", "Evidence references"),
      list(intent.evidence_refs?.map(([id, version]) => versioned(id, version)), "No evidence references were recorded."),
      element("h3", "Registered constraints"),
      metadata([
        ["Project request limit", policy?.max_requests],
        ["Project cost limit", money(policy?.max_cost_usd)],
        ["Project model call limit", policy?.max_model_calls],
        ["Project tool call limit", policy?.max_tool_calls],
        ["Task quality floor", percent(task?.decision.min_quality)],
      ]),
    );
  }

  async function findReceipt(ctx) {
    const task = fields.task.value === "" ? null : ctx.tasks?.[Number(fields.task.value)];
    const requestId = fields.request.value.trim();
    if (!task || !requestId) return;
    const controller = detailController(ctx);
    const target = byId("receipt-detail");
    fields.find.disabled = true;
    target.replaceChildren(panel("Execution receipt", empty("Looking up the execution receipt…")));
    try {
      const receipt = await api("/v1/executions/" + encodeURIComponent(requestId), {
        ...task.scope, authorization_id: fields.grant.value.trim(),
      }, controller);
      if (!controller.signal.aborted) target.replaceChildren(renderReceipt(receipt, ctx));
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error.status === 401) reportError(error);
      else if (error.status === 403 && ["authorization-refused", "authorization-forbidden"].includes(error.code)) {
        // Access rules are unchanged; explain what stays visible instead.
        target.replaceChildren(panel("Execution receipt", callout("Attempt detail is served only through an active authorization. " +
          "This authorization is revoked, expired or not yours, so its attempt detail stays protected, also for owners. " +
          "Receipt summaries under Application activity on the Overview and the accounting in Analytics remain visible.", [button("Open Analytics", () => navigate("analytics"))], "warn")));
      } else target.replaceChildren(panel("Execution receipt", empty(errorMessage(error))));
    } finally {
      if (!controller.signal.aborted) fields.find.disabled = false;
    }
  }


  function capacitySummary(rows) {
    return metadata(rows.map(row => [
      (row.scope === "project" ? "Project" : "Connection") + " remaining " +
        ({requests: "requests", model_calls: "model calls", cost_usd: "cost"}[row.resource] ?? row.resource),
      row.resource === "cost_usd" ? money(row.remaining) : row.remaining,
    ]));
  }

  function runtimeBindingKey(binding) {
    const provider = binding.provider;
    const revisions = provider ? [provider.connection, provider.credential, provider.model, provider.pricing]
      .map(({identity, revision}) => [identity, revision]) : [];
    return JSON.stringify([binding.task_id, binding.task_version, binding.strategy_id, binding.strategy_version,
      binding.configuration_sha256, binding.model.provider_id, binding.model.model_id, provider?.provider, revisions]);
  }

  function runtimeStrategyLabel(binding) {
    return versioned(binding.strategy_id, binding.strategy_version) + " · " +
      binding.model.provider_id + " / " + binding.model.model_id;
  }

  function runtimeEligibilityReason(code) {
    return {
      "candidate-requires-approved-deployment": "Research candidate. Use a protected development study. Runtime use requires an approved deployment.",
      "active-evidence-unavailable": "The active deployment has no verifiable evidence for this task.",
      "adapter-unavailable": "The required adapter is unavailable on this host.",
      "contract-unavailable": "The required task input or output contract is unavailable.",
      "task-family-incompatible": "The strategy does not support this task.",
      "lifecycle-blocked": "The lifecycle state prevents execution.",
      "project-call-limit": "The task would exceed the project's call ceilings.",
    }[code] ?? code;
  }

  function remainingLifetime(expiration) {
    const minutes = Math.ceil((Date.parse(expiration) - Date.now()) / 60_000);
    if (!Number.isFinite(minutes)) return "Unknown";
    if (minutes <= 0) return "Expired";
    if (minutes < 60) return minutes + " min remaining";
    return Math.floor(minutes / 60) + " h " + minutes % 60 + " min remaining";
  }

  function authorizationForm(ctx, rows, {scope, previous, saved = () => render(), binding} = {}) {
    const eligible = rows.filter(row => row.eligible);
    if (!eligible.length) return empty("No strategy is currently eligible for runtime review in this project. Check Execution Strategies or use a development study.");
    const taskKey = entry => versioned(entry.task_id, entry.task_version);
    const tasks = [...new Map(eligible.map(row => [taskKey(row.scope), row.scope])).values()];
    const task = select(tasks, "Choose a task", taskKey);
    const strategy = select([], "Choose a strategy");
    const durations = [15, 30, 60, 240];
    const duration = select(durations, "Choose a lifetime", minutes => minutes + " minutes");
    duration.value = "2";
    const name = element("input");
    name.placeholder = "Optional short authorization ID";
    name.maxLength = 100;
    const limits = ctx.project.limits;
    const controls = {};
    for (const [key, label] of Object.entries({
      max_requests: "Requests", max_model_calls: "Model calls", max_tool_calls: "Tool calls", max_cost_usd: "Maximum cost (USD)",
    })) {
      const input = element("input");
      input.type = "number";
      input.required = true;
      input.min = key === "max_requests" ? "1" : "0";
      input.max = String(limits[key]);
      input.step = key === "max_cost_usd" ? "any" : "1";
      input.value = String(Math.min(Number(previous?.[key] ?? input.min), Number(input.max)));
      controls[key] = {input, label};
    }
    const identity = "ui-" + crypto.randomUUID();
    let options = [];
    const action = configureAction({
      ctx, title: "Issue runtime authorization", endpoint: "/v1/authorizations", initial: {},
      check: value => {
        const selected = selectValue(strategy, options);
        if (!selected || !Number.isFinite(Date.parse(value.expires_at))) return "Choose a task, strategy and lifetime.";
        if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$/.test(value.authorization_id)) return "Use letters, numbers, dashes, underscores or periods for the authorization ID.";
        if (value.max_model_calls < selected.max_model_calls || value.max_tool_calls < selected.max_tool_calls ||
            Number(value.max_cost_usd) < Number(selected.estimated_cost_usd)) return "Raise the limits to cover the selected strategy's registered estimate.";
        return null;
      },
      prepare: async value => {
        const current = await allPages("/v1/runtime-strategies", ctx.query, ctx);
        if (!current.some(row => row.eligible && runtimeBindingKey(row.binding) === runtimeBindingKey(value.bindings[0]))) {
          throw new ApiError(409, "", "runtime-strategy-ineligible");
        }
        return value;
      },
      summarize: value => metadata([
        ["Authorization", value.authorization_id], ["Task", taskKey(value.bindings[0])],
        ["Strategy and model", runtimeStrategyLabel(value.bindings[0])], ["Expires", dateTime(value.expires_at)],
        ["Request limit", value.max_requests], ["Model call limit", value.max_model_calls],
        ["Tool call limit", value.max_tool_calls], ["Cost ceiling", money(value.max_cost_usd)],
      ]),
      consequence: "Issue this reviewed runtime authorization? This creates a separate grant. Existing shared capacity limits still apply.",
      saved,
    });
    action.input.readOnly = true;
    const technical = action.input.parentElement;
    const advanced = append(element("details", null, "drawer"), element("summary", "Advanced Details"));
    technical.replaceWith(advanced);
    advanced.append(technical);
    const estimate = element("p", null, "subhead");
    const shared = element("div");
    let capacityVersion = 0;
    action.detail.children[0].after(
      element("p", previous ? "Review a replacement for " + previous.authorization_id + ". Its expiry and usage remain intact." :
        "Choose an exact task and runtime strategy. Project and provider capacity still apply to every request.", "subhead"),
      append(element("div", null, "fields guided-fields"), field("Task and version", task), field("Runtime strategy and model", strategy),
        field("Lifetime", duration), field("Authorization ID", name),
        ...Object.values(controls).map(({input, label}) => field(label, input))),
      estimate, shared,
    );
    function update() {
      const row = selectValue(strategy, options);
      const minutes = selectValue(duration, durations);
      action.input.value = jsonText({
        authorization_id: name.value.trim() || identity, project_id: ctx.project.project_id, project_version: ctx.project.version,
        bindings: row ? [row.binding] : [], mode: "runtime", operations: ["execute"],
        expires_at: minutes ? new Date(Date.now() + minutes * 60_000).toISOString() : null,
        ...Object.fromEntries(Object.entries(controls).map(([key, {input}]) => [
          key, key === "max_cost_usd" ? input.value : number(input.value),
        ])),
      });
      action.input.dispatchEvent(new Event("input"));
      estimate.textContent = row ? "Registered estimate: " + row.max_model_calls + " model calls, " +
        row.max_tool_calls + " tool calls, " + money(row.estimated_cost_usd) +
        ". Decision preview checks the actual reservation." : "";
    }
    function recommendLimits() {
      const row = selectValue(strategy, options);
      const request = ++capacityVersion;
      shared.replaceChildren();
      if (row?.binding.provider) {
        const query = {...ctx.query, connection_id: row.binding.provider.connection.identity};
        shared.replaceChildren(empty("Checking shared provider capacity…"));
        void api("/v1/runtime-capacity", query, ctx).then(capacity => {
          if (ctx.signal.aborted || request !== capacityVersion) return;
          const remaining = resource => Math.min(...capacity.filter(item => item.resource === resource)
            .map(item => Number(item.remaining)));
          const requests = remaining("requests");
          const calls = remaining("model_calls");
          const cost = remaining("cost_usd");
          const blocked = requests < 1 || calls < row.max_model_calls || cost < Number(row.estimated_cost_usd);
          shared.replaceChildren(capacitySummary(capacity), empty(blocked ?
            "The shared capacity snapshot cannot cover the registered request estimate. A new grant cannot replenish it." :
            "Suggested ceilings for one attempt: 1 request, " + row.max_model_calls + " model calls, and at most " +
            money(Math.min(Number(limits.max_cost_usd), cost)) + " within shared headroom. Preview calculates the actual reservation."));
        }).catch(error => {
          if (ctx.signal.aborted || request !== capacityVersion) return;
          if (error.status === 401) reportError(error);
          else shared.replaceChildren(empty("Shared provider capacity could not be loaded. Runtime admission still enforces the applicable limits."));
        });
      }
      if (row) {
        for (const key of ["max_model_calls", "max_tool_calls", "max_cost_usd"]) {
          const suggested = key === "max_cost_usd" ?
            Math.max(Number(row.estimated_cost_usd), row.binding.provider ? 0.01 : 0) : row[key];
          controls[key].input.value = String(Math.min(Number(limits[key]), Math.max(Number(previous?.[key] ?? 0), suggested)));
        }
      }
      update();
    }
    function populateStrategies(preferred) {
      const selectedTask = selectValue(task, tasks);
      options = eligible.filter(row => selectedTask && taskKey(row.scope) === taskKey(selectedTask));
      strategy.replaceChildren(...select(options, "Choose a runtime strategy", row =>
        runtimeStrategyLabel(row.binding) + " · " + row.role).children);
      const match = preferred ? options.findIndex(row => runtimeBindingKey(row.binding) === runtimeBindingKey(preferred)) : -1;
      const baseline = options.findIndex(row => row.role === "baseline");
      if (match >= 0) strategy.value = String(match);
      else if (baseline >= 0) strategy.value = String(baseline);
      else if (options.length === 1) strategy.value = "0";
      recommendLimits();
    }
    const preferred = binding ?? previous?.bindings.find(item => eligible.some(row => runtimeBindingKey(row.binding) === runtimeBindingKey(item)));
    task.value = String(Math.max(tasks.findIndex(item => taskKey(item) === taskKey(scope ?? preferred ?? {})), 0));
    populateStrategies(preferred);
    task.addEventListener("change", () => populateStrategies());
    strategy.addEventListener("change", recommendLimits);
    for (const control of [duration, name, ...Object.values(controls).map(row => row.input)]) control.addEventListener("input", update);
    return action.detail;
  }

  async function loadAccess(ctx, offset = 0, auditCursor = 0, auditHistory = []) {
    if (!canOperate()) {
      scoped(ctx, "access")?.replaceChildren(panel("Scoped control plane", empty("Authorization and audit inspection requires an owner or operator key.")));
      return;
    }
    const [grants, audit, access, lifecycle, eligibility] = await Promise.all([
      api("/v1/authorizations", {...ctx.query, limit: pageSize, offset}, ctx),
      api("/v1/audit", {...ctx.query, limit: pageSize, after_sequence: auditCursor}, ctx),
      overview(ctx),
      allPages("/v1/strategy-states", ctx.query, ctx),
      allPages("/v1/runtime-strategies", ctx.query, ctx),
    ]);
    const replacement = element("div");
    const create = isOwner() ? authorizationForm(ctx, eligibility) : null;
    const scopedGrants = grants.items.filter((grant) => grant.project_version === ctx.project.version);
    const usage = await Promise.all(scopedGrants.map(async (grant) => {
      const path = "/v1/authorizations/" + encodeURIComponent(grant.authorization_id) + "/state";
      try {
        return await api(path, ctx.query, ctx);
      } catch (error) {
        if (ctx.signal.aborted || error.status === 401) throw error;
        return null;
      }
    }));
    const rows = scopedGrants.map((grant, index) => {
      const measurements = usage[index];
      let status = "Unknown";
      if (measurements) {
        if (measurements.revoked) status = "Revoked";
        else if (measurements.blocked) status = "Blocked";
        else if (new Date(grant.expires_at).getTime() <= Date.now()) status = "Expired";
        else status = "Issued";
      }
      const revoke = button("Revoke", async () => {
        if (!window.confirm("Permanently revoke authorization " + grant.authorization_id + " for " + ctx.project.project_id + "? Future requests using this grant will be refused.")) return;
        revoke.disabled = true;
        try {
          await api("/v1/authorizations/" + encodeURIComponent(grant.authorization_id) + "/revoke", ctx.query, {method: "POST", signal: ctx.signal});
          if (!ctx.signal.aborted) {
            showStatus(byId("status"), "Authorization revoked.");
            await loadAccess(ctx, offset, auditCursor, auditHistory);
          }
        } catch (error) {
          reportError(error);
          revoke.disabled = false;
        }
      }, "button small danger");
      return [
        grant.authorization_id,
        list(grant.bindings.map(runtimeStrategyLabel), "No runtime binding"),
        badge(status),
        dateTime(grant.expires_at) + " · " + remainingLifetime(grant.expires_at),
        display(measurements?.requests_used) + " / " + grant.max_requests,
        display(measurements?.model_calls) + " / " + grant.max_model_calls,
        display(measurements?.tool_calls) + " / " + grant.max_tool_calls,
        money(measurements?.cost_usd) + " / " + money(grant.max_cost_usd),
        (grant.operations ?? []).join(", "),
        append(element("div", null, "actions"),
          ...(access.can_revoke && measurements && !measurements.revoked ? [revoke] : []),
          ...(isOwner() && grant.mode !== "research" ? [button("Prepare replacement", () => {
            const form = authorizationForm(ctx, eligibility, {previous: grant});
            replacement.replaceChildren(form);
            if (form instanceof HTMLDetailsElement) form.open = true;
            form.scrollIntoView({block: "nearest"});
          })] : [])),
      ];
    });
    const researchRows = rows.filter((_, index) => scopedGrants[index].mode === "research");
    const runtimeRows = rows.filter((_, index) => scopedGrants[index].mode !== "research");
    const auditRows = audit.items.map((event) => [
      event.sequence,
      dateTime(event.occurred_at),
      event.event,
      event.authorization_id,
      display(event.request_id, "—"),
    ]);
    const awaitingReview = lifecycle.filter((row) => row.state === "eligible-for-review").map((row) => [
      versioned(row.strategy.strategy_id, row.strategy.version),
      versioned(row.scope.task_id, row.scope.task_version),
      badge(row.state),
    ]);
    const auditPager = element("div", null, "pager");
    if (auditHistory.length) auditPager.append(button("Previous audit page", () =>
      void loadAccess(ctx, offset, auditHistory.at(-1), auditHistory.slice(0, -1)).catch(reportError)
    ));
    if (audit.next_offset !== null && audit.next_offset !== undefined) {
      auditPager.append(button("Next audit page", () =>
        void loadAccess(ctx, offset, audit.next_offset, [...auditHistory, auditCursor]).catch(reportError)
      ));
    }
    scoped(ctx, "access")?.replaceChildren(
      panel(
        "Pending owner review",
        table(["Strategy", "Task", "State"], awaitingReview, "No strategy versions await owner review."),
      ),
      panel(
        "Runtime authorizations",
        table(["Authorization", "Strategy and model", "State", "Expires", "Requests used / limit", "Model calls", "Tool calls", "Cost used / limit", "Operations", "Action"], runtimeRows, "No runtime authorizations on this page match this project version."),
        ...(researchRows.length ? [append(element("details", null, "drawer"),
          element("summary", "Research authorizations on this page (" + researchRows.length + ")"),
          element("p", "Approved studies, optimizations and held-out evaluations create one single-request grant per dispatch. They are audit records and cannot be replaced.", "subhead"),
          table(["Authorization", "Strategy and model", "State", "Expires", "Requests used / limit", "Model calls", "Tool calls", "Cost used / limit", "Operations", "Action"], researchRows, ""))] : []),
        pager(grants, offset, (next) => void loadAccess(ctx, next, auditCursor, auditHistory).catch(reportError)),
        ...(create ? [create, replacement] : []),
      ),
      panel(
        "Execution audit",
        element("p", "Audit events cover all versions of the selected project.", "subhead"),
        table(["Sequence", "Time", "Event", "Authorization", "Request"], auditRows, "No audit events are available."),
        auditPager,
      ),
    );
  }

  // Plain-language provider error categories. "Observed" facts come from the
  // provider response; "Likely cause" is an inference shown as such.
  const providerErrors = {
    "provider-authentication-failed": ["Authentication failed", "The provider rejected the credential.", "Check or replace the API key for this connection."],
    "provider-permission-denied": ["Permission or model access denied", "The provider refused access for this account.", "Check that the account may use this model and endpoint."],
    "provider-model-unavailable": ["Model not found", "The provider did not recognize the model or endpoint.", "Run discovery again and check the exact model identity."],
    "provider-billing-rejected": ["Billing or credit rejected", "The provider refused the request for billing reasons.", "Add credit or enable billing at the provider, then submit a new request."],
    "provider-rate-limited": ["Rate limited", "The provider asked the client to slow down.", "Wait before submitting a new request."],
    "provider-invalid-request": ["Invalid request", "The provider rejected the request body.", "Check the model profile, output limit and structured output support."],
    "provider-request-too-large": ["Request too large", "The provider rejected the request size.", "Shorten the input or instructions."],
    "provider-service-failure": ["Provider service failure", "The provider returned a server error. It may still have processed the request.", "Do not resubmit automatically. Check the provider's usage console, then reconcile."],
    "provider-http-failure": ["Unclassified provider response", "The provider returned an unexpected HTTP status. It may have processed the request.", "Check the HTTP status and the provider's usage console before any new request."],
    "provider-network-failure": ["Connection failure", "The connection failed before a complete response arrived. The request may have been processed.", "Check connectivity and the provider's usage console before any new request."],
    "provider-timeout": ["Timed out", "No complete response arrived within the timeout. The request may have been processed.", "Check the provider's usage console before any new request."],
    "provider-invalid-response": ["Unreadable response", "The provider response could not be read as JSON. It may have been processed.", "Check the provider's usage console."],
    "provider-output-contract-failed": ["Output contract failed", "The reply did not match the required structured output.", "Use a model with strict structured output or simplify the schema."],
    "provider-usage-invalid": ["Usage contradicts bounds", "Reported usage contradicted the verified bounds. The reservation was retained.", "Review the model profile bounds before further use."],
  };
  const uncertainProviderErrors = new Set(["provider-service-failure", "provider-http-failure", "provider-network-failure", "provider-timeout", "provider-invalid-response", "provider-response-too-large"]);
  function providerErrorRows(code, telemetry = null) {
    if (!code) return [];
    const [title, observed, next] = providerErrors[code] ?? ["Provider error", "The request did not complete.", "Review the receipt before trying again."];
    return [
      ["Error category", title + (uncertainProviderErrors.has(code) ? " · outcome uncertain" : "")],
      ["Error code", element("span", code, "codes")],
      ...(telemetry?.http_status ? [["Observed HTTP status", String(telemetry.http_status)]] : []),
      ...(telemetry?.provider_error_code ? [["Observed provider code", element("span", telemetry.provider_error_code, "codes")]] : []),
      ["What happened", observed], ["Next step", next],
    ];
  }
  function outcomeLabel(observation) {
    if (!observation?.status) return "Pending";
    if (observation.status !== "timeout") return badge(observation.status);
    // The adapter marks every possibly-processed failure "timeout"; show what was observed.
    return element("span", observation.provider?.error_code === "provider-timeout" ?
      "Timed out · uncertain" : "No confirmed result · uncertain", "badge warn");
  }

  function discoveryError(error) {
    const guidance = {
      "credential-revision-unavailable": "Store a credential and make sure this connection revision references it.",
      "credential-revoked-or-quarantined": "Register a replacement credential and a connection revision that uses it.",
      "credential-unreadable": "Check the host vault configuration or register a replacement credential.",
      "vault-unavailable": "Ask the host operator to configure the credential vault.",
      "provider-authentication-failed": "Check the provider credential and replace it if necessary.",
      "provider-permission-denied": "Check that the credential can list models for this account.",
      "provider-discovery-disabled": "Ask the host operator whether model discovery is enabled.",
      "provider-rate-limited": "Wait before trying discovery again.",
      "provider-timeout": "Check provider connectivity and try again.",
      "provider-billing-rejected": "The provider refused the request for billing reasons. Check the account's credit or billing status.",
      "provider-service-failure": "The provider returned a server error. Try discovery again later.",
      "provider-catalogue-invalid": "The model list could not be read. Try again or contact the host operator.",
      "provider-catalogue-limit": "The model list exceeded the discovery limit. Contact the host operator.",
      "provider-revision-unavailable": "Refresh to load the latest connection revision.",
    };
    return guidance[error.code ?? error.error_code] ??
      "Check provider connectivity and credential permissions, then try again.";
  }


  // Versioned presets verified by the project owner against the provider's
  // own documentation. A preset only fills the form: the owner still opens
  // each source and attests the values before anything is registered.
  const providerPresets = [{
    preset: "mistral-ministral-3b-2512", version: 1, provider: "mistral", model: "ministral-3b-2512",
    name: "Mistral Ministral 3 3B (25.12)", verifiedOn: "2026-12-06",
    pricingSource: "https://docs.mistral.ai/inference/pricing",
    modelSource: "https://docs.mistral.ai/models/ministral-3-3b-25-12",
    inputRate: "0.10", outputRate: "0.10", cachedRead: "0.10", cacheWrites: "none",
    context: 262144, inputBound: "context", reasoning: false, reasoningEfforts: [],
    assumptions: "Standard tier, global endpoint. No cached-input rate is listed, so cached reads use the input rate (no discount assumed). The documented 256K context is read as 262,144 tokens, the larger reading, and covers prompt and completion.",
  }, {
    preset: "openai-gpt-5.4-nano-2026-03-17", version: 1, provider: "openai", model: "gpt-5.4-nano-2026-03-17",
    name: "OpenAI GPT-5.4 nano (2026-03-17 snapshot)", verifiedOn: "2026-12-06",
    pricingSource: "https://developers.openai.com/api/docs/pricing",
    modelSource: "https://developers.openai.com/api/docs/models/gpt-5.4-nano",
    inputRate: "0.20", outputRate: "1.25", cachedRead: "0.02", cacheWrites: "none",
    context: 400000, input: 272000, inputBound: "explicit",
    reasoning: true, reasoningEfforts: ["none", "low", "medium", "high", "xhigh"],
    // Lifecycle as published by the provider; no replacement is offered until one is verified.
    lifecycle: {state: "deprecated", checkedOn: "2026-12-06", replacement: null},
    assumptions: "Standard tier, global endpoint; regional data-residency endpoints add 10% and are not used. The pricing table lists no cache-write rate for this model. Reasoning tokens are billed as output tokens (reasoning guide). The model page marks the snapshot deprecated; discovery must still list it.",
  }];
  const presetStaleDays = 30;
  function presetAge(preset) {
    return Math.floor((Date.now() - Date.parse(preset.verifiedOn + "T00:00:00Z")) / 86_400_000);
  }

  // The gateway's worst-case reservation, as prepare() in providers/inference.py
  // computes it: the per-request charge plus (input bound × highest input-side
  // rate + output limit × highest output rate) / 1,000,000, rounded up.
  function reservationUsd(price, inputBound, outputLimit) {
    if (!price?.tiers?.length || !Number.isSafeInteger(inputBound) || !Number.isSafeInteger(outputLimit)) return null;
    const inputs = price.tiers.flatMap(tier => [tier.input, tier.cached_read, tier.cache_write_short, tier.cache_write_long])
      .filter(rate => rate !== null && rate !== undefined && rate !== "").map(parseDecimal);
    const outputs = price.tiers.map(tier => parseDecimal(tier.output));
    const perRequest = parseDecimal(price.per_request ?? "0");
    if (!inputs.length || [...inputs, ...outputs, perRequest].includes(null)) return null;
    const highest = values => values.reduce((left, right) => left > right ? left : right);
    const numerator = highest(inputs) * BigInt(inputBound) + highest(outputs) * BigInt(outputLimit);
    return formatDecimal(perRequest + numerator / 1_000_000n + (numerator % 1_000_000n ? 1n : 0n));
  }

  // Which output contracts a model profile can admit. A combined context
  // attestation names exactly one; a documented input limit bounds both.
  function profileContracts(profile) {
    const contract = profile?.context_bound?.request_contract;
    if (!contract) return ["text", "object"];
    return [contract.endsWith("object-v1") ? "object" : "text"];
  }

  function providerSetup(ctx, existing, completed, leave, options = {}) {
    const labels = ["Connection", "Credential", "Discovery", "Capabilities and pricing", "Execution limits", "Review and activation"];
    const scopeProject = options.project ?? ctx.project?.project_id ?? null;
    // No capability or limit defaults: every value comes from a verified preset
    // or from the owner reading the provider's documentation.
    const draft = {provider: options.provider ?? "openai", name: "", id: "", projects: new Set(scopeProject ? [scopeProject] : []),
      source: "", rateNotes: "", inputRate: "", outputRate: "", cachedRead: "", cacheWrites: "none", shortWrite: "", longWrite: "",
      context: "", input: "", output: "", expiresAt: new Date(Date.now() + 7 * 86_400_000).toISOString(),
      inputBound: "explicit", contextSource: "", preset: null, maxRequests: "", cost: "", timeout: "20",
      reasoning: false, reasoningEfforts: ""};
    const body = element("div");
    const steps = element("ol", null, "provider-steps");
    steps.setAttribute("aria-label", "Provider setup progress");
    const notice = liveStatus();
    const setup = panel("Provider setup wizard", steps, body, notice,
      button(options.leaveLabel ?? "Back to provider management", leave));
    setup.id = "provider-setup";
    const projectIds = [...new Set(state.projects.map(project => project.project_id))];
    // Unfinished setups: a disabled latest revision without permitted models.
    // A credential replacement during setup adds revisions, so any revision counts.
    const partial = existing.filter(row => !row.enabled && !row.allowed_models.length &&
      (!scopeProject || row.projects.includes(scopeProject)));
    let step = 0;
    let connection;
    let credentialReady = false;
    // A stored credential revision newer than the one the connection pins.
    let pendingCredential = null;
    let reviewedCapabilities = false;
    let result;
    let discovery = "idle";
    let discoveryProblem = "";
    let model;
    let price;
    let profile;
    let objectProfile;
    let finished;
    let busy = false;

    function textField(label, key, settings = {}) {
      const control = element("input");
      control.type = settings.type ?? "text";
      Object.assign(control, settings);
      control.value = draft[key];
      control.addEventListener("input", () => { draft[key] = control.value; });
      return field(label, control);
    }
    function bound(handle, key) {
      handle.control.addEventListener("input", () => { draft[key] = handle.control.value.trim(); });
      handle.control.addEventListener("change", () => { draft[key] = handle.control.value.trim(); });
      return handle;
    }
    function rate(label, key, disabled) {
      return bound(decimalField(label, {value: draft[key], unit: "USD / 1M", placeholder: "0.10", disabled}), key).node;
    }
    function group(title, ...children) {
      return append(element("fieldset", null, "wizard-group"), element("legend", title), ...children);
    }
    function grid(...children) { return append(element("div", null, "wizard-grid"), ...children); }
    function fields(...children) { return append(element("div", null, "fields guided-fields"), ...children); }
    // Step state comes from verified facts, never from how far the owner clicked.
    // Discovery must succeed in this session, for the exact pinned credential.
    function discoveryVerified() {
      return discovery === "done" && Boolean(result?.catalogue_retrieved) && Boolean(model) &&
        result.models.some(row => row.model_id === model.model_id);
    }
    function done(index) {
      return [Boolean(connection), credentialReady, discoveryVerified(),
        discoveryVerified() && (reviewedCapabilities || Boolean(profile)),
        discoveryVerified() && Boolean(profile), Boolean(finished)][index];
    }
    function firstIncomplete() {
      const index = labels.findIndex((_, position) => !done(position));
      return index < 0 ? labels.length - 1 : index;
    }
    function change(nextStep) {
      step = Math.min(nextStep, firstIncomplete());
      draw();
      body.querySelector("h3")?.focus({preventScroll: true});
    }
    function post(path, value) { return api(path, {}, {...ctx, method: "POST", body: value}); }
    function route() {
      return "/v1/provider-connections/" + encodeURIComponent(connection.ref.identity) + "/revisions/" + connection.ref.revision;
    }
    // Mistral Chat Completions can derive its input bound from a verified combined context bound.
    function contextDerived() { return draft.provider === "mistral" && draft.inputBound === "context"; }
    function inputTokens() { return Number(contextDerived() ? draft.context : draft.input); }
    function limits(configured = false) {
      return {
        max_requests: configured ? Number(draft.maxRequests) : 1,
        max_cost_usd: configured ? draft.cost : "0",
        max_input_tokens: configured ? inputTokens() : 1,
        max_output_tokens: configured ? Number(draft.output) : 1,
        timeout_seconds: configured ? Number(draft.timeout) : 20,
      };
    }
    function connectionDraft(configured, enabled = false) {
      const id = draft.id.trim();
      return {
        ref: {identity: id, revision: configured ? connection.ref.revision + 1 : 1},
        display_name: draft.name.trim(), provider: draft.provider, authentication: "api-key",
        credential: connection?.credential ?? {identity: id + "-credential", revision: 1}, projects: [...draft.projects],
        allowed_models: configured ? [model.model_id] : [], enabled, limits: limits(configured),
      };
    }
    function priceDraft() {
      return {per_request: "0", tiers: [{input: draft.inputRate, output: draft.outputRate, cached_read: draft.cachedRead,
        cache_write_short: draft.cacheWrites === "none" ? null : draft.shortWrite,
        cache_write_long: draft.cacheWrites === "tiered" ? draft.longWrite : null}]};
    }
    function reasoningEfforts() {
      return draft.reasoning && draft.provider === "openai" ?
        [...new Set(String(draft.reasoningEfforts).split(",").map(item => item.trim()).filter(item => /^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(item)))] : [];
    }
    function worstCase() {
      return reservationUsd(price ?? priceDraft(), inputTokens(), Number(draft.output));
    }
    function validIdentity() {
      return /^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(draft.id.trim()) &&
        draft.name.trim() && draft.projects.size && draft.projects.size <= 100 &&
        !existing.some(row => row.ref.identity === draft.id.trim());
    }
    function whole(value, minimum, maximum = 10_000_000) {
      return Number.isSafeInteger(number(value)) && Number(value) >= minimum && Number(value) <= maximum;
    }
    function usd(value) {
      return typeof value === "string" && /^\d+(?:\.\d{1,18})?$/.test(value);
    }
    async function perform(action, message = errorMessage) {
      if (busy) return;
      busy = true;
      showStatus(notice);
      const controls = [...body.querySelectorAll("button, input, select")].filter(control => !control.disabled);
      controls.forEach(control => { control.disabled = true; });
      try { await action(); }
      catch (error) {
        if (ctx.signal.aborted) return;
        if (error.status === 401 && ["authentication-required", "api-key-expired", "api-key-revoked"].includes(error.code)) reportError(error);
        else showStatus(notice, message(error), true);
      } finally {
        controls.forEach(control => { control.disabled = false; });
        busy = false;
      }
    }
    function next(action, label = "Next") {
      return button(label, () => void perform(action), "button primary");
    }
    function block(message) { showStatus(notice, message, true); }
    function applyPreset(preset) {
      Object.assign(draft, {preset, source: preset.pricingSource, rateNotes: preset.assumptions,
        inputRate: preset.inputRate, outputRate: preset.outputRate, cachedRead: preset.cachedRead,
        cacheWrites: preset.cacheWrites, context: String(preset.context), inputBound: preset.inputBound,
        input: preset.input ? String(preset.input) : "", reasoning: preset.reasoning === true,
        reasoningEfforts: (preset.reasoningEfforts ?? []).join(", "),
        contextSource: preset.inputBound === "context" ? preset.modelSource : ""});
    }
    // Rebuild the form from records an earlier, interrupted setup registered.
    function restore() {
      const tier = price?.tiers?.[0];
      if (price && tier) {
        Object.assign(draft, {source: price.source_url, rateNotes: price.assumptions, expiresAt: price.expires_at,
          inputRate: plainDecimal(tier.input), outputRate: plainDecimal(tier.output), cachedRead: plainDecimal(tier.cached_read ?? ""),
          shortWrite: tier.cache_write_short ? plainDecimal(tier.cache_write_short) : "",
          longWrite: tier.cache_write_long ? plainDecimal(tier.cache_write_long) : "",
          cacheWrites: tier.cache_write_long ? "tiered" : tier.cache_write_short ? "short" : "none"});
        model = {model_id: price.requested_model};
      }
      if (profile) {
        const caps = profile.capabilities;
        Object.assign(draft, {context: String(caps.max_context_tokens ?? ""), output: String(caps.max_output_tokens ?? ""),
          input: caps.max_input_tokens === null ? "" : String(caps.max_input_tokens ?? ""),
          inputBound: caps.max_input_tokens === null && profile.context_bound ? "context" : "explicit",
          contextSource: profile.context_bound?.source_url ?? "", cacheWrites: caps.cache_write_billing ?? draft.cacheWrites,
          reasoning: caps.reasoning === true, reasoningEfforts: (caps.reasoning_configuration ?? []).join(", ")});
        model = {model_id: profile.requested_model};
      }
    }
    async function resume(record) {
      const id = record.ref.identity;
      const [keys, prices, models] = await Promise.all([
        api("/v1/provider-connections/" + encodeURIComponent(id) + "/credentials", {}, ctx),
        api("/v1/provider-prices", {connection_id: id}, ctx),
        api("/v1/provider-models", {connection_id: id}, ctx),
      ]);
      if (ctx.signal.aborted) return;
      connection = record;
      Object.assign(draft, {provider: record.provider, name: record.display_name, id, projects: new Set(record.projects)});
      credentialReady = keys.some(key => key.ref.revision === record.credential.revision && key.status === "registered");
      pendingCredential = credentialReady ? null :
        keys.find(key => key.status === "registered" && key.ref.revision > record.credential.revision)?.ref ?? null;
      price = prices.filter(row => row.ref.identity === id + "-price").at(-1);
      profile = models.filter(row => row.ref.identity === id + "-model").at(-1);
      objectProfile = models.filter(row => row.ref.identity === id + "-model-object").at(-1);
      restore();
      // Resume at the credential or discovery step: a stored key is verified again.
      change(!credentialReady ? 1 : 2);
      showStatus(notice, "Resumed the unfinished setup of " + id + ". Records registered earlier are reused, not duplicated.");
    }
    function draw() {
      steps.replaceChildren(...labels.map((label, index) => {
        const state = finished && !finished.enabled && index === labels.length - 1 ? "Not enabled" :
          finished || done(index) ? "Complete" : index === 2 && discovery === "error" ? "Failed" :
          index === step ? "Current" : index === firstIncomplete() ? "Next" : "Blocked";
        const node = element("li", label + " · " + state);
        if (!finished && index === step) node.setAttribute("aria-current", "step");
        return node;
      }));
      body.replaceChildren();
      showStatus(notice);
      if (finished && !finished.enabled) {
        // Registered but disabled: research cannot dispatch through it yet. Say so,
        // and enable only on an explicit, confirmed request.
        body.append(element("h3", "Connection registered but disabled"), connectionReview(finished),
          metadata([["Text answer profile", versioned(profile.ref.identity, profile.ref.revision)],
            ["Structured object profile", objectProfile ? versioned(objectProfile.ref.identity, objectProfile.ref.revision) : "Same profile (documented input limit)"],
            ["Worst-case reservation per request", money(worstCase())]]),
          callout(versioned(finished.ref.identity, finished.ref.revision) + " is disabled, so studies and optimizations cannot use it yet. " +
            "Enabling registers a new revision with the same settings; the disabled revision stays recorded.", [
            button("Enable this connection", () => void perform(async () => {
              if (!window.confirm("Register an enabled revision of this exact connection? Separate grants and limits continue to apply.")) return;
              connection = finished;
              finished = await post("/v1/provider-connections", connectionDraft(true, true));
              draw();
            }), "button primary"),
            button(options.finishLabel ? "Leave it disabled for now" : "Manage this connection", () => completed(finished, {price, profile, objectProfile})),
          ], "warn"));
        return;
      }
      if (finished) {
        body.append(element("h3", "Provider setup complete"), connectionReview(finished),
          metadata([["Text answer profile", versioned(profile.ref.identity, profile.ref.revision)],
            ["Structured object profile", objectProfile ? versioned(objectProfile.ref.identity, objectProfile.ref.revision) : "Same profile (documented input limit)"],
            ["Worst-case reservation per request", money(worstCase())]]),
          element("p", "Catalogue access was verified. To test inference, first register a strategy that pins this connection and model revision. Runtime Playground and development studies require separate authorization.", "subhead"),
          append(element("div", null, "actions"),
            button(options.finishLabel ?? "Manage this connection", () => completed(finished, {price, profile, objectProfile})),
            ...(!options.finishLabel && ctx.project && draft.projects.has(ctx.project.project_id) ? [button("Open Execution Strategies", () => navigate("registry"))] : [])));
        return;
      }
      const heading = element("h3", labels[step]);
      heading.tabIndex = -1;
      body.append(heading);
      const actions = element("div", null, "actions");
      if (step > 0) actions.append(button("Previous", () => change(step - 1)));
      if (step === 0) {
        if (!connection && partial.length) {
          body.append(append(element("div", null, "discovery-panel"),
            element("p", "Unfinished provider setup found. Resume it to continue where it stopped, instead of registering a duplicate connection.", "subhead"),
            append(element("div", null, "actions"), ...partial.map(row => button("Resume " + row.display_name + " · " + row.provider,
              () => void perform(() => resume(row)), "button primary")))));
        }
        const provider = select(providerKinds, "Choose a provider");
        provider.value = String(providerKinds.indexOf(draft.provider));
        provider.addEventListener("change", () => { draft.provider = selectValue(provider, providerKinds); });
        const projects = element("fieldset");
        projects.append(element("legend", "Permitted projects"));
        for (const id of projectIds) {
          const selected = element("input");
          selected.type = "checkbox";
          selected.checked = draft.projects.has(id);
          selected.addEventListener("change", () => { if (selected.checked) draft.projects.add(id); else draft.projects.delete(id); });
          projects.append(checkField(id, selected));
        }
        const nameField = textField("Connection name", "name", {maxLength: 150});
        const idField = textField("Connection ID", "id", {maxLength: 90});
        const idHelp = element("p", null, "field-help");
        idHelp.setAttribute("aria-live", "polite");
        const identity = fields(field("Provider", provider), nameField, idField, projects);
        if (connection) {
          identity.querySelectorAll("input, select").forEach(control => { control.disabled = true; });
          idHelp.textContent = "The connection ID is permanent once registered.";
        } else {
          // The ID follows the name until edited; collisions are reported before registration.
          const nameControl = nameField.querySelector("input");
          const idControl = idField.querySelector("input");
          let derived = !draft.id;
          const check = () => {
            const value = idControl.value.trim();
            const taken = existing.some(row => row.ref.identity === value);
            idControl.setAttribute("aria-invalid", String(taken));
            idHelp.textContent = !value ? "Derived from the name. You can edit it until the connection is registered; afterwards it never changes." :
              taken ? value + " already exists. Resume it above or choose another ID." : "Available. The ID is permanent once the connection is registered.";
            idHelp.className = taken ? "field-help error-text" : "field-help";
          };
          nameControl.addEventListener("input", () => {
            if (!derived) return;
            idControl.value = draft.id = slugify(nameControl.value).slice(0, 90);
            check();
          });
          idControl.addEventListener("input", () => { derived = idControl.value === ""; check(); });
          check();
        }
        idField.after(idHelp);
        body.append(element("p", "Create a disabled connection first. Discovery uses the exact credential and connection revision.", "subhead"), identity);
        actions.append(next(async () => {
          if (!connection) {
            const id = draft.id.trim();
            if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(id)) return block("Connection ID: use 1 to 90 letters, digits, dots, dashes or underscores, starting with a letter or digit.");
            if (existing.some(row => row.ref.identity === id)) return block("Connection ID: " + id + " already exists. Resume it or choose another ID.");
            if (!draft.name.trim()) return block("Connection name: enter a name.");
            if (!validIdentity()) return block("Permitted projects: choose at least one project.");
            if (!window.confirm("Register this disabled connection for credential setup?")) return;
            connection = await post("/v1/provider-connections", connectionDraft(false));
          }
          change(1);
        }));
      } else if (step === 1) {
        const credential = element("input");
        Object.assign(credential, {type: "password", autocomplete: "off", maxLength: 4096});
        const fixtureHint = workstationStatus?.mode === "fixture" ?
          [element("p", "Fixture workspace: no provider is contacted. Use a fictional key that starts with fake-, for example fake-key-preview. Any other key is refused as an authentication failure.", "field-hint")] : [];
        const replacement = append(element("details", null, "drawer"), element("summary", "Replace this credential"),
          element("p", "Use this if discovery reports an authentication failure or the provider key was changed. The replacement becomes a new credential revision; this unfinished, disabled connection then pins it in a new revision. Earlier revisions stay recorded.", "subhead"),
          field("Replacement provider API key", credential), ...fixtureHint);
        // Pin a stored credential revision in the next revision of this disabled connection.
        async function pin(ref) {
          const {created_at, registered_at, ...definition} = connection;
          connection = await post("/v1/provider-connections", {...definition, ref: {...connection.ref, revision: connection.ref.revision + 1}, credential: ref});
          credentialReady = true;
          pendingCredential = null;
          result = undefined;
          discovery = "idle";
          discoveryProblem = "";
        }
        async function store(value) {
          const keys = await api("/v1/provider-connections/" + encodeURIComponent(connection.ref.identity) + "/credentials", {}, ctx);
          const revision = keys.length ? Math.max(...keys.map(key => key.ref.revision)) + 1 : 1;
          const stored = await api(route() + "/credential", {credential_revision: revision}, {...ctx, method: "PUT", body: {api_key: value}});
          if (stored.ref.revision === connection.credential.revision) {
            credentialReady = true;
            result = undefined;
            discovery = "idle";
          } else await pin(stored.ref);
        }
        if (credentialReady) {
          body.append(element("p", "The host vault stores the credential. The browser clears this field when it submits it and never keeps it.", "subhead"),
            metadata([["Pinned credential", versioned(connection.credential.identity, connection.credential.revision)], ["State", "Stored · verify it with discovery in the next step"]]),
            replacement);
          actions.append(button("Store replacement credential", () => void perform(async () => {
            const value = credential.value;
            credential.value = "";
            if (!value) return block("Replacement provider API key: enter the new key, or continue with the stored one.");
            if (!window.confirm("Store a replacement credential and register a new revision of this disabled connection that pins it?")) return;
            await store(value);
            change(2);
            showStatus(notice, "Replacement credential stored and pinned. Verify it with discovery.");
          })));
        } else if (pendingCredential) {
          body.append(element("p", "A newer stored credential revision exists, but this connection still pins an older one. Pin the newer revision to continue, or store another key.", "subhead"),
            metadata([["Pinned credential", versioned(connection.credential.identity, connection.credential.revision) + " · not usable"],
              ["Stored replacement", versioned(pendingCredential.identity, pendingCredential.revision)]]), replacement);
        } else {
          body.append(element("p", "The host vault stores the credential. The browser clears this field when it submits it and never keeps it.", "subhead"),
            field("Write-only provider API key", credential), ...fixtureHint);
        }
        actions.append(next(async () => {
          if (!credentialReady) {
            const value = credential.value;
            credential.value = "";
            if (!value && pendingCredential) {
              if (!window.confirm("Register a new revision of this disabled connection that pins credential revision " + pendingCredential.revision + "?")) return;
              await pin(pendingCredential);
            } else {
              if (!value) return block("Write-only provider API key: enter the key for this connection.");
              await store(value);
            }
          }
          change(2);
        }));
      } else if (step === 2) {
        const fixed = Boolean(price || profile);
        const status = element("p", null, "notice");
        status.setAttribute("role", "status");
        const search = element("input");
        search.type = "search";
        const searchField = field("Search discovered model identities", search);
        const selection = element("div");
        let matches = [];
        function describe() {
          if (fixed && discovery === "done") return "Credential verified. The registered " + (profile ? "model profile" : "pricing") + " fixes the model: " + model.model_id + ", which discovery listed.";
          if (discovery === "loading") return "Checking the credential and requesting the model list from " + draft.provider + "…";
          if (discovery === "error") return discoveryProblem;
          if (!result) return (fixed ? "The registered " + (profile ? "model profile" : "pricing") + " fixes the model: " + model.model_id + ". " : "") +
            "Not checked yet. Discovery verifies the stored credential and lists the models it can see. It sends no inference request.";
          if (!result.models.length) return "Credential verified, but the provider listed no models for this account. Check model access at the provider.";
          return "Credential verified · " + result.models.length + " model" + (result.models.length === 1 ? "" : "s") + " found. Catalogue access verified. Inference remains unverified.";
        }
        function showModels() {
          status.textContent = describe();
          status.classList.toggle("error", discovery === "error");
          const listed = !fixed && Boolean(result?.models?.length);
          searchField.hidden = !listed;
          matches = (result?.models ?? []).filter(row => row.model_id.toLowerCase().includes(search.value.trim().toLowerCase()));
          if (!listed) return selection.replaceChildren();
          const picker = select(matches, "Choose a model", row => {
            const known = providerPresets.find(item => item.provider === draft.provider && item.model === row.model_id);
            return row.model_id + (known ? " · verified preset" + (known.lifecycle?.state === "deprecated" ? " · deprecated by provider" : "") : "");
          });
          const index = matches.findIndex(row => row.model_id === model?.model_id);
          if (index >= 0) picker.value = String(index);
          picker.addEventListener("change", () => { model = selectValue(picker, matches); });
          selection.replaceChildren(field("Discovered model", picker),
            ...(matches.length ? [] : [empty("No discovered model matches this search.")]));
        }
        search.addEventListener("input", showModels);
        const discover = button(result ? "Discover models again" : discovery === "error" ? "Try discovery again" : "Verify credential and discover models",
          () => void perform(async () => {
            if (!window.confirm("Send an authenticated model-list request to " + draft.provider + "? It is not an inference request.")) return;
            discovery = "loading";
            showModels();
            try {
              const checked = await post(route() + "/diagnostic", undefined);
              if (!checked.authentication_verified || !checked.catalogue_retrieved) {
                result = undefined;
                model = undefined;
                discovery = "error";
                discoveryProblem = "Discovery failed: " + discoveryError(checked);
              } else if (fixed && !checked.models.some(row => row.model_id === model.model_id)) {
                result = undefined;
                discovery = "error";
                discoveryProblem = "Discovery failed: the credential works, but the provider did not list the registered model " + model.model_id + ". Check model access for this account.";
              } else {
                result = checked;
                discovery = "done";
                if (!result.models.some(row => row.model_id === model?.model_id)) model = undefined;
              }
            } catch (error) {
              discovery = "error";
              discoveryProblem = "Discovery failed: " + discoveryError(error);
            }
            draw();
          }), "button primary");
        showModels();
        const credentialProblem = discovery === "error" && /credential|authentication|permission/i.test(discoveryProblem) ?
          [append(element("p", null, "subhead"), document.createTextNode("If the key is wrong or was changed at the provider, replace it. "),
            button("Replace the credential", () => change(1)))] : [];
        body.append(append(element("div", null, "discovery-panel"), discover, status, ...credentialProblem, searchField, selection));
        actions.append(next(() => {
          if (discovery === "error") return block("Discovery failed, so the credential is not verified. Fix the cause shown above, then verify again.");
          if (!discoveryVerified()) return block("Discovered model: verify the credential, then choose an exact discovered model.");
          change(3);
        }));
      } else if (step === 3) {
        const lockedPrice = Boolean(price);
        const lockedProfile = Boolean(profile);
        const preset = providerPresets.find(item => item.provider === draft.provider && item.model === model.model_id);
        const presetBox = element("div");
        if (preset) {
          const age = presetAge(preset);
          const sources = append(element("p", null, "subhead"), document.createTextNode("Sources: "));
          for (const [text, href] of [["pricing", preset.pricingSource], ["model page", preset.modelSource]]) {
            const link = element("a", text);
            Object.assign(link, {href, target: "_blank", rel: "noopener noreferrer"});
            sources.append(link, document.createTextNode(text === "pricing" ? ", " : "."));
          }
          presetBox.append(group("Verified preset",
            element("p", preset.name + " · preset " + preset.preset + " v" + preset.version + " · verified " + preset.verifiedOn + " against the provider's documentation.", "subhead"),
            sources,
            ...(preset.lifecycle?.state === "deprecated" ? [append(element("p", null, "notice"),
              element("span", "Deprecated", "badge warn"),
              document.createTextNode(" The provider marks this snapshot deprecated (checked " + preset.lifecycle.checkedOn + "). It still works while discovery lists it. " +
                (preset.lifecycle.replacement ? "Verified replacement preset: " + preset.lifecycle.replacement + "." : "No replacement preset has been verified yet, so none is offered.") +
                " Strategies already pinned to it are not changed."))] : []),
            ...(age > presetStaleDays ? [append(element("p", null, "notice error"),
              document.createTextNode("This preset was verified " + age + " days ago. Rates and limits may have changed: re-check both sources before you attest."))] : []),
            ...(lockedPrice ? [] : [button(draft.preset === preset ? "Preset applied" : "Apply verified preset", () => { applyPreset(preset); draw(); })])));
        } else {
          presetBox.append(element("p", "No verified preset exists for " + model.model_id + ". Enter each value from the provider's documentation. Discovery does not establish capabilities or rates.", "notice"));
        }
        const cacheModes = ["none", "short", "tiered"];
        const cache = select(cacheModes, "Choose cache write billing", item => ({
          none: "No cache write charge", short: "Short cache write rate", tiered: "Short and long cache write rates",
        })[item]);
        cache.value = String(cacheModes.indexOf(draft.cacheWrites));
        cache.disabled = lockedPrice;
        const shortWrite = rate("Short cache write USD per million", "shortWrite", lockedPrice);
        const longWrite = rate("Long cache write USD per million", "longWrite", lockedPrice);
        function showCacheTerms() {
          shortWrite.hidden = !["short", "tiered"].includes(draft.cacheWrites);
          longWrite.hidden = draft.cacheWrites !== "tiered";
        }
        cache.addEventListener("change", () => { draft.cacheWrites = selectValue(cache, cacheModes); showCacheTerms(); });
        showCacheTerms();
        const boundModes = ["explicit", "context"];
        const boundSelect = select(boundModes, "Choose how the input bound is set", item => ({
          explicit: "Documented separate input limit", context: "Verified combined context bound",
        })[item]);
        boundSelect.value = String(boundModes.indexOf(draft.inputBound));
        boundSelect.disabled = lockedProfile;
        const contextField = bound(wholeField("Model context tokens", {value: draft.context, unit: "tokens", min: 2, disabled: lockedProfile}), "context").node;
        const inputField = bound(wholeField("Model input tokens", {value: draft.input, unit: "tokens", min: 1, disabled: lockedProfile}), "input").node;
        const contextSource = textField("Combined context source (HTTPS)", "contextSource", {maxLength: 1024, disabled: lockedProfile});
        const combined = element("input");
        combined.type = "checkbox";
        combined.checked = lockedProfile;
        const combinedField = checkField("I verified that the context limit covers the prompt and completion tokens of this exact snapshot", combined);
        const contracts = element("div");
        const boundFields = draft.provider === "mistral" ? [field("Input bound", boundSelect)] : [];
        function showBoundTerms() {
          const derived = contextDerived();
          inputField.hidden = derived;
          for (const node of [contextSource, combinedField]) node.hidden = !derived;
          const id = connection.ref.identity;
          contracts.replaceChildren(derived ?
            element("p", "Two model profiles will be registered for this snapshot with the same pricing and limits. " + id +
              "-model attests text answer requests, used by baseline and candidate strategies. " + id +
              "-model-object attests structured object requests, used by the optimizer's generator for its proposal schema. A text attestation cannot admit an object request, and the reverse.", "subhead") :
            element("p", "One model profile, " + id + "-model, will serve both text answer requests and structured object requests, because a documented separate input limit bounds both.", "subhead"),
          element("p", derived ?
            "Reservation: every request reserves the whole combined context at the highest input rate, plus its output limit. No separate input limit is entered." :
            "Reservation: every request reserves the documented input limit at the highest input rate, plus its output limit.", "subhead"));
        }
        boundSelect.addEventListener("change", () => { draft.inputBound = selectValue(boundSelect, boundModes) ?? "explicit"; showBoundTerms(); });
        showBoundTerms();
        // OpenAI reasoning models are bounded: reasoning tokens count as output
        // tokens within the output limit. Other providers stay non-reasoning.
        const reasoningBox = element("input");
        reasoningBox.type = "checkbox";
        reasoningBox.checked = draft.reasoning;
        reasoningBox.disabled = lockedProfile;
        const effortsField = textField("Documented reasoning effort values", "reasoningEfforts", {maxLength: 200, disabled: lockedProfile, placeholder: "none, low, medium"});
        reasoningBox.addEventListener("change", () => { draft.reasoning = reasoningBox.checked; effortsField.hidden = !draft.reasoning; });
        effortsField.hidden = !draft.reasoning;
        const reasoningFields = draft.provider === "openai" ?
          [checkField("Reasoning model: the source states that reasoning tokens are billed as output tokens", reasoningBox), effortsField,
            element("p", "Strategies use the effort none when it is listed, otherwise the first listed value. Reasoning tokens count within each request's output limit.", "field-hint")] :
          [metadata([["Reasoning", "Not used: only non-reasoning operation is supported for this provider"]])];
        const expiry = dateTimeField("Pricing valid until", {value: draft.expiresAt, disabled: lockedPrice,
          presets: [["In 7 days", 7 * 86_400_000], ["In 30 days", 30 * 86_400_000]], onChange: (iso) => { draft.expiresAt = iso; }});
        const checks = [
          "I opened the pricing source and the rates match it",
          "I verified the snapshot, reasoning behaviour, token limits, structured output and rates against the source",
        ].map(text => {
          const control = element("input");
          control.type = "checkbox";
          control.checked = lockedProfile;
          const node = checkField(text, control);
          // Inline guidance names the exact statement still unconfirmed.
          const hint = element("span", "Required: confirm this statement after checking the source.", "error-text");
          hint.id = "verify-hint-" + Math.random().toString(36).slice(2, 9);
          hint.hidden = true;
          node.append(hint);
          control.addEventListener("change", () => {
            hint.hidden = true;
            control.removeAttribute("aria-invalid");
            control.removeAttribute("aria-describedby");
          });
          return [control, node, hint];
        });
        body.append(presetBox,
          group("Documented capabilities",
            element("p", "Copy these from the provider's documentation for this exact snapshot. They describe the model, not your spending choices.", "subhead"),
            grid(textField("Capability and pricing source (HTTPS)", "source", {maxLength: 1024, disabled: lockedPrice}),
              contextField, ...boundFields, inputField, contextSource),
            metadata([["Structured output", "Required: confirm in the source"]]),
            ...reasoningFields, combinedField),
          group("Pricing (standard tier, USD per million tokens)",
            grid(rate("Input USD per million", "inputRate", lockedPrice), rate("Output USD per million", "outputRate", lockedPrice),
              rate("Cached read USD per million", "cachedRead", lockedPrice), field("Cache write billing", cache), shortWrite, longWrite),
            grid(textField("Pricing assumptions", "rateNotes", {maxLength: 1000, disabled: lockedPrice}), expiry.node)),
          group("Output contracts", contracts),
          group("Owner verification", ...checks.map(([, node]) => node)));
        actions.append(next(() => {
          const derived = contextDerived();
          const problems = [];
          if (!/^https:\/\//.test(draft.source)) problems.push("Capability and pricing source: enter an HTTPS address.");
          if (!whole(draft.context, 2)) problems.push("Model context tokens: enter a whole number of at least 2.");
          if (!derived && (!whole(draft.input, 1) || Number(draft.input) >= Number(draft.context))) problems.push("Model input tokens: enter a whole number below the context.");
          if (derived && !lockedProfile && (!/^https:\/\//.test(draft.contextSource) || !combined.checked)) problems.push("Enter an HTTPS source for the combined context bound and confirm that it covers prompt and completion tokens.");
          for (const [label, key] of [["Input USD per million", "inputRate"], ["Output USD per million", "outputRate"], ["Cached read USD per million", "cachedRead"]]) {
            if (!usd(draft[key])) problems.push(label + ": enter a nonnegative amount such as 0.10.");
          }
          if (draft.cacheWrites !== "none" && !usd(draft.shortWrite)) problems.push("Short cache write USD per million: enter an amount.");
          if (draft.cacheWrites === "tiered" && !usd(draft.longWrite)) problems.push("Long cache write USD per million: enter an amount.");
          if (!draft.rateNotes.trim()) problems.push("Pricing assumptions: describe the tier and any assumption.");
          const expires = Date.parse(draft.expiresAt);
          if (!lockedPrice && (!Number.isFinite(expires) || expires <= Date.now() || expires > Date.now() + 365 * 86_400_000)) {
            problems.push("Pricing valid until: choose a future time within one year.");
          }
          if (draft.reasoning && !reasoningEfforts().length) problems.push("Documented reasoning effort values: list them, separated by commas, such as none, low.");
          const unconfirmed = checks.filter(([control]) => !control.checked);
          for (const [control, , hint] of unconfirmed) {
            hint.hidden = false;
            control.setAttribute("aria-invalid", "true");
            control.setAttribute("aria-describedby", hint.id);
          }
          if (unconfirmed.length) problems.push("Owner verification: confirm " + (unconfirmed.length === checks.length ? "both statements" : "the marked statement") + " after checking the source.");
          if (problems.length) {
            if (problems.length === 1 && unconfirmed.length) unconfirmed[0][0].focus();
            return block(problems.join(" "));
          }
          reviewedCapabilities = true;
          change(4);
        }));
      } else if (step === 4) {
        const lockedProfile = Boolean(profile);
        const derived = contextDerived();
        const ceiling = Math.max(1, derived ? Number(draft.context) - 1 : Number(draft.context) - Number(draft.input));
        const reservation = element("div");
        function showReservation() {
          const each = worstCase();
          const cost = parseDecimal(draft.cost);
          const requests = Number(draft.maxRequests);
          const rows = [
            ["Input bound reserved per request", (derived ? inputTokens().toLocaleString() + " tokens (the whole combined context)" : inputTokens().toLocaleString() + " tokens (the documented input limit)")],
            ["Worst-case reservation per request", each === null ? "Enter the output limit" : money(each) + " at the maximum output; a strategy with a lower output limit reserves less"],
          ];
          if (each !== null && cost !== null && parseDecimal(each) > 0n) {
            const covered = cost / parseDecimal(each);
            rows.push(["Requests the cost limit covers at worst case", covered.toLocaleString()]);
            if (Number.isSafeInteger(requests) && requests > 0 && BigInt(requests) > covered) {
              rows.push(["Warning", "The cost limit covers only " + covered.toLocaleString() + " of " + requests.toLocaleString() + " requests at worst case. Later requests will be refused, not overspent."]);
            }
          }
          reservation.replaceChildren(metadata(rows));
        }
        const watch = (handle, key) => { bound(handle, key); handle.control.addEventListener("input", showReservation); return handle.node; };
        body.append(element("p", "These are your spending and safety choices, not provider capabilities. Lifetime request and cost limits apply across connection revisions.", "subhead"),
          group("Execution limits",
            grid(watch(wholeField("Maximum output tokens per request", {value: draft.output, unit: "tokens", min: 1, max: ceiling, disabled: lockedProfile}), "output"),
              watch(wholeField("Maximum lifetime requests", {value: draft.maxRequests, unit: "requests", min: 1}), "maxRequests"),
              watch(decimalField("Maximum lifetime cost", {value: draft.cost, unit: "USD", placeholder: "0.50"}), "cost"),
              watch(wholeField("Timeout", {value: draft.timeout, unit: "seconds", min: 1, max: 120}), "timeout")),
            element("p", "The timeout is the longest the host waits for one response. It is a deadline, not a latency measurement.", "field-hint")),
          group("Automatic worst-case reservation", reservation));
        showReservation();
        actions.append(next(async () => {
          const problems = [];
          if (!whole(draft.output, 1, ceiling)) problems.push("Maximum output tokens per request: enter a whole number from 1 to " + ceiling.toLocaleString() + ".");
          if (!whole(draft.maxRequests, 1)) problems.push("Maximum lifetime requests: enter a whole number of at least 1.");
          if (!usd(draft.cost)) problems.push("Maximum lifetime cost: enter a USD amount such as 0.50.");
          if (!whole(draft.timeout, 1, 120)) problems.push("Timeout: enter 1 to 120 seconds.");
          if (problems.length) return block(problems.join(" "));
          const id = connection.ref.identity;
          const verified = new Date().toISOString();
          const common = {connection_id: id, provider: draft.provider, requested_model: model.model_id};
          if (!price) price = await post("/v1/provider-prices", {
            ...common, source_url: draft.source, verified_at: verified, ref: {identity: id + "-price", revision: 1},
            expires_at: draft.expiresAt, reasoning_billing: reasoningEfforts().length ? "included-in-output" : "unavailable", assumptions: draft.rateNotes.trim(),
            tiers: [{up_to_input_tokens: null, ...priceDraft().tiers[0]}],
          });
          const profileBody = (identity, contract) => ({
            ...common, ref: {identity, revision: 1}, returned_models: [model.model_id],
            identity_type: "snapshot", enabled: true, pricing: price.ref, verification: {source_url: draft.source, verified_at: verified},
            capabilities: {max_context_tokens: Number(draft.context), max_input_tokens: derived ? null : Number(draft.input),
              max_output_tokens: Number(draft.output), modalities: ["text"], structured_output: true,
              reasoning: reasoningEfforts().length > 0, cache_write_billing: draft.cacheWrites,
              ...(reasoningEfforts().length ? {reasoning_configuration: reasoningEfforts()} : {})},
            ...(derived ? {context_bound: {
              source_url: draft.contextSource, verified_at: verified, model: model.model_id,
              max_context_tokens: Number(draft.context), request_contract: "mistral-chat-completions-stateless-" + contract,
              includes_input_and_output: true, includes_reasoning_output: true,
            }} : {}),
          });
          if (!profile) profile = await post("/v1/provider-models", profileBody(id + "-model", "text-v1"));
          if (derived && !objectProfile) objectProfile = await post("/v1/provider-models", profileBody(id + "-model-object", "object-v1"));
          change(5);
        }));
      } else {
        const activate = element("input");
        activate.type = "checkbox";
        const exact = element("div");
        function showActivation() { exact.replaceChildren(connectionReview(connectionDraft(true, activate.checked))); }
        activate.addEventListener("change", showActivation);
        showActivation();
        body.append(exact, metadata([
          ["Text answer profile", versioned(profile.ref.identity, profile.ref.revision)],
          ["Structured object profile", objectProfile ? versioned(objectProfile.ref.identity, objectProfile.ref.revision) : "Same profile (documented input limit)"],
          ["Pricing", versioned(price.ref.identity, price.ref.revision) + " · valid until " + dateTime(price.expires_at)],
          ["Worst-case reservation per request", money(worstCase())],
          ["Inference verification", "Unverified"],
        ]), checkField("Enable this connection for separately authorized inference", activate));
        actions.append(button("Confirm setup", () => void perform(async () => {
          if (!window.confirm(activate.checked ?
            "Register and enable this exact connection revision? Separate grants and limits continue to apply." :
            "Register this reviewed connection revision and keep it disabled?")) return;
          finished = await post("/v1/provider-connections", connectionDraft(true, activate.checked));
          draw();
        }), "button primary"));
      }
      body.append(actions);
    }
    draw();
    return setup;
  }

  // Guided credential rotation for one connection. Every state is derived from
  // server records, so an interrupted rotation resumes where it stopped. Old
  // revisions stay recorded and are never rebound; strategies that pin them are
  // listed for the owner to replace with new versions.
  function credentialRotation(ctx, {item, revisions, keys, diagnosis, status, reopen}) {
    const id = item.ref.identity;
    const base = "/v1/provider-connections/" + encodeURIComponent(id);
    const route = base + "/revisions/" + item.ref.revision;
    const registered = keys.filter(key => key.status === "registered");
    const latestKey = registered.at(-1)?.ref ?? null;
    const pinsLatest = Boolean(latestKey) && latestKey.revision === item.credential.revision;
    const lastEnabled = [...revisions].reverse().find(row => row.enabled);
    const verified = pinsLatest && diagnosis?.catalogue_retrieved && diagnosis.credential?.revision === item.credential.revision;
    const older = keys.filter(key => key.ref.revision < item.credential.revision && key.status !== "revoked");
    // Verification and activation apply to a disabled replacement revision.
    const stage = !keys.length ? "store" :
      latestKey && !pinsLatest ? "pin" :
      !pinsLatest ? "store" :
      !item.enabled && !verified ? "verify" :
      !item.enabled && lastEnabled ? "activate" :
      older.length ? "retire" : "done";
    const labels = [["store", "Store the replacement"], ["pin", "Review the replacement revision"], ["verify", "Verify the new credential"],
      ["activate", "Activate the new revision"], ["retire", "Retire the previous credential"]];
    const order = labels.map(([key]) => key);
    // Only a connection that has stored more than one credential revision has
    // ever been rotated. Its first credential in place is the idle state, not a
    // completed rotation.
    const idle = stage === "done" && keys.length <= 1;
    const position = stage === "done" ? order.length : order.indexOf(stage);
    const progress = element("ol", null, "provider-steps");
    progress.setAttribute("aria-label", "Credential rotation progress");
    progress.replaceChildren(...labels.map(([key, label], index) => {
      const node = element("li", label + " · " + (idle ? "Not started" : index < position ? "Complete" : index === position ? "Current" : "Blocked"));
      if (!idle && index === position) node.setAttribute("aria-current", "step");
      return node;
    }));
    const body = element("div");
    const run = (action) => async () => {
      showStatus(status);
      try { await action(); }
      catch (error) {
        if (error.status === 401) reportError(error);
        else showStatus(status, errorMessage(error), true);
      }
    };
    const pinned = versioned(item.credential.identity, item.credential.revision);
    function storeForm() {
      const form = element("div");
      const input = element("input");
      Object.assign(input, {type: "password", autocomplete: "off", maxLength: 4096});
      const fixtureHint = workstationStatus?.mode === "fixture" ?
        [element("p", "Fixture workspace: use a fictional key that starts with fake-.", "field-hint")] : [];
      const next = keys.length ? Math.max(...keys.map(key => key.ref.revision)) + 1 : 1;
      form.append(element("p", keys.length ?
        "Storing a replacement creates credential revision " + next + ". From then on only the newest revision is usable, so dispatch on " + pinned + " stops until a connection revision pins the replacement." :
        "Store the provider API key for this connection. The host vault keeps it; the browser does not.", "subhead"),
        ...(stage === "verify" ? [element("p", "Discovery failed with the pinned credential. Store another replacement, or check the provider account.", "notice error")] : []),
        field("Write-only API key", input), ...fixtureHint,
        button(keys.length ? "Store replacement credential" : "Save API key", run(async () => {
          const value = input.value;
          input.value = "";
          if (!value) return showStatus(status, "Write-only API key: enter the key.", true);
          if (!window.confirm(keys.length ? "Store credential revision " + next + "? Dispatch on the current revision stops until the replacement is pinned." :
            "Store this credential for " + id + "?")) return;
          await api(route + "/credential", {credential_revision: next}, {...ctx, method: "PUT", body: {api_key: value}});
          if (await reopen()) showStatus(status, next === item.credential.revision ? "Credential revision stored." : "Replacement stored. Review the connection revision that pins it.");
        }), "button primary"));
      return form;
    }
    if (stage === "store") {
      body.append(storeForm());
    } else if (stage === "pin") {
      const {created_at, registered_at, ...definition} = item;
      const draft = {...definition, ref: {...item.ref, revision: item.ref.revision + 1}, credential: latestKey, enabled: false};
      body.append(element("p", "This disabled revision changes only the credential, from " + pinned + " to " +
        versioned(latestKey.identity, latestKey.revision) + ". Models, projects and limits stay the same. You verify it before activation.", "subhead"),
        connectionReview(draft),
        button("Register the replacement revision", run(async () => {
          if (!window.confirm("Register disabled connection revision " + draft.ref.revision + " pinning the replacement credential?")) return;
          await api("/v1/provider-connections", {}, {...ctx, method: "POST", body: draft});
          if (await reopen()) showStatus(status, "Replacement revision registered. Verify the new credential with discovery.");
        }), "button primary"));
    } else if (stage === "verify") {
      body.append(element("p", "Discovery checks that the provider accepts the replacement and lists models. It sends no inference request.", "subhead"),
        button("Verify the new credential", run(async () => {
          if (!window.confirm("Send an authenticated model-list request to " + item.provider + "?")) return;
          const checked = await api(route + "/diagnostic", {}, {...ctx, method: "POST"});
          if (!await reopen()) return;
          if (checked.catalogue_retrieved) showStatus(status, "The new credential is verified.");
          else showStatus(status, "Verification failed: " + discoveryError(checked), true);
        }), "button primary"),
        ...(diagnosis && !diagnosis.catalogue_retrieved && keys.length > 0 ? [append(element("details", null, "drawer"),
          element("summary", "Store another replacement"), storeForm())] : []));
    } else if (stage === "activate") {
      const {created_at, registered_at, ...definition} = item;
      const draft = {...definition, ref: {...item.ref, revision: item.ref.revision + 1}, enabled: true};
      body.append(element("p", "Activation registers an enabled revision identical to the verified one. Separate authorization and limits still apply.", "subhead"),
        connectionReview(draft),
        button("Activate the new revision", run(async () => {
          if (!window.confirm("Register and enable connection revision " + draft.ref.revision + "?")) return;
          await api("/v1/provider-connections", {}, {...ctx, method: "POST", body: draft});
          if (await reopen()) showStatus(status, "The new revision is active.");
        }), "button primary"));
    } else if (stage === "retire") {
      body.append(element("p", "Earlier credential revisions are already unusable, because only the newest revision can dispatch. Revocation also makes that permanent.", "subhead"),
        ...older.map(key => button("Revoke " + versioned(key.ref.identity, key.ref.revision), run(async () => {
          if (!window.confirm("Revoke credential revision " + key.ref.revision + "? This cannot be undone.")) return;
          await api(base + "/credentials/revoke", {}, {...ctx, method: "POST", body: key.ref});
          if (await reopen()) showStatus(status, "Previous credential revoked.");
        }), "button danger")));
    } else {
      body.append(empty(idle ? "No credential rotation in progress. The connection pins its original credential " + pinned + "." :
        "Last rotation complete. The connection pins the current credential " + pinned + "."));
    }
    if (stage === "retire" || stage === "done") {
      body.append(append(element("details", null, "drawer"), element("summary", "Start a credential rotation"), storeForm()));
    }
    const affected = element("div");
    // Strategies pin exact connection and credential revisions; list the stale ones.
    void Promise.all(item.projects.map(project => {
      const version = state.projects.find(row => row.project_id === project)?.version ?? 1;
      return allPages("/v1/strategies", {project_id: project, project_version: version}, ctx).catch(() => []);
    })).then(pages => {
      const stale = pages.flat().filter(entry => entry.provider?.identity?.connection?.identity === id &&
        (entry.provider.identity.connection.revision !== item.ref.revision ||
          entry.provider.identity.credential.revision !== item.credential.revision));
      affected.replaceChildren(append(element("details", null, "drawer"),
        element("summary", "Affected strategy bindings · " + stale.length),
        element("p", "Strategies pin exact connection and credential revisions and are never rebound. Register a new strategy version for each one below to use the current revision; historical records keep their bindings.", "subhead"),
        table(["Project", "Strategy", "Pinned connection", "Pinned credential"], stale.map(entry => [
          entry.project_id, entry.registration.option.strategy_id + " " + entry.registration.option.version,
          "Revision " + entry.provider.identity.connection.revision, "Revision " + entry.provider.identity.credential.revision,
        ]), "No strategy pins an earlier revision of this connection.")));
    });
    const section = panel("Credential custody and rotation", progress, body, affected);
    section.id = "credential-rotation";
    return section;
  }

  async function loadProviders(ctx) {
    const target = byId("providers");
    if (!isOwner() || state.info.project_ids.length) {
      target.replaceChildren(panel("Provider access", empty("Provider management requires a global owner key.")));
      return;
    }
    let definitions;
    try {
      definitions = await api("/v1/provider-connections", {}, ctx);
    } catch (error) {
      if (ctx.signal.aborted) return;
      if (error.code === "provider-registry-unavailable") {
        target.replaceChildren(panel("Provider registry", empty("This host is running the offline fixture service.")));
        return;
      }
      throw error;
    }
    if (ctx.signal.aborted) return;
    const latest = new Map();
    for (const record of definitions) latest.set(record.ref.identity, record);
    const options = [...latest.values()];
    const chooser = select(options, "Choose a connection", (item) => item.display_name + " · " + item.provider);
    const detail = element("div");
    const wizard = element("div");
    const status = liveStatus();
    let selection = 0;
    const refreshed = async (record) => {
      state.providerConnection = record.ref.identity;
      await render();
    };
    const create = configureAction({
      ctx, title: "Register connection", endpoint: "/v1/provider-connections",
      initial: {
        ref: {identity: "new-connection", revision: 1}, display_name: "New connection",
        provider: "openai", authentication: "api-key", credential: {identity: "new-credential", revision: 1},
        projects: ctx.project ? [ctx.project.project_id] : [], allowed_models: [], enabled: false,
        limits: {max_requests: 1, max_cost_usd: "0", max_input_tokens: 1000, max_output_tokens: 100, timeout_seconds: 20},
      },
      check: (value) => providerKinds.includes(value.provider) && value.enabled === false && value.projects?.length ?
        null : "Choose a provider, allow at least one project and keep the first connection revision disabled.",
      consequence: "Register this disabled provider connection?",
      saved: refreshed,
      summarize: connectionReview,
    });
    const connectionAdvanced = guidedConfiguration(create, "Choose a provider, name the connection, set project access and review its limits. The first revision stays disabled.", connectionFields);
    connectionAdvanced.before(connectionProjectChoices(create));

    async function openConnection() {
      const number = ++selection;
      detail.replaceChildren();
      showStatus(status);
      const item = selectValue(chooser, options);
      state.providerConnection = item?.ref.identity ?? null;
      if (!item) return false;
      const id = item.ref.identity;
      const base = "/v1/provider-connections/" + encodeURIComponent(id);
      const route = base + "/revisions/" + item.ref.revision;
      try {
        const project = ctx.project && item.projects.includes(ctx.project.project_id) ? ctx.project :
          state.projects.filter(row => item.projects.includes(row.project_id)).at(-1);
        const [keys, diagnosis, models, prices, capacity, inference, history] = await Promise.all([
          api(base + "/credentials", {}, ctx), api(route + "/diagnostic", {}, ctx),
          api("/v1/provider-models", {connection_id: id}, ctx),
          api("/v1/provider-prices", {connection_id: id}, ctx),
          project ? api("/v1/runtime-capacity", scopeParams(project, {connection_id: id}), ctx).catch(error => {
            if (error.status === 401) throw error;
            return [];
          }) : [],
          api(route + "/inference-status", {}, ctx),
          // Provenance only; an older host without the route shows no history.
          api(base + "/diagnostic-history", {}, ctx).catch(error => { if (error.status === 401) throw error; return []; }),
        ]);
        if (ctx.signal.aborted || number !== selection) return false;
        // Discovery is recorded per connection revision. An earlier successful
        // discovery is shown with its exact revision and credential; it is
        // relevant only while this revision pins that same, unrevoked credential,
        // and it never verifies this revision.
        const earlier = diagnosis ? null : (history ?? []).find(row => row.connection.revision < item.ref.revision &&
          row.authentication_verified && row.catalogue_retrieved && !row.error_code) ?? null;
        const earlierSameKey = Boolean(earlier) && earlier.credential.identity === item.credential.identity &&
          earlier.credential.revision === item.credential.revision &&
          keys.some(row => row.ref.revision === item.credential.revision && row.status === "registered");
        const earlierText = earlier ? "Discovery has not been run for revision " + item.ref.revision + ". It ran on revision " + earlier.connection.revision + " at " + dateTime(earlier.checked_at) + " with credential " +
          versioned(earlier.credential.identity, earlier.credential.revision) + " (" + earlier.models.length + " models listed). " +
          (earlierSameKey ? "This revision pins the same, unrevoked credential, so that check still describes this key. It is not recorded for revision " + item.ref.revision + "; run discovery again to record it here." :
            "This revision does not pin that credential, or it was revoked, so that check does not apply here. Run discovery for this revision.") : "";
        const isCurrent = () => !ctx.signal.aborted && number === selection;
        const {created_at, registered_at, ...definition} = item;
        const edit = configureAction({
          ctx, title: "Register connection revision", endpoint: "/v1/provider-connections",
          initial: {...definition, ref: {...item.ref, revision: item.ref.revision + 1},
            credential: keys.at(-1)?.ref ?? item.credential},
          check: (value) => value.ref?.identity === id && value.ref?.revision === item.ref.revision + 1 &&
            value.provider === item.provider ? null : "Keep the connection identity and use the next revision.",
          consequence: "Register the connection revision? Earlier revisions cannot admit new executions.",
          saved: async () => { await render(); },
          summarize: connectionReview,
        });
        const editAdvanced = guidedConfiguration(edit,
          "Review project and model permissions and the exact credential revision before creating the next connection revision.",
          connectionFields.filter(spec => !["provider", "ref.identity", "credential.identity"].includes(spec.path)));
        editAdvanced.before(connectionProjectChoices(edit));
        const toggle = button(item.enabled ? "Prepare disable revision" : "Prepare enable revision", () => {
          editDraft(edit.input, (draft) => ({...draft, enabled: !item.enabled}));
          edit.detail.open = true;
          edit.detail.querySelector("[data-config-field]").focus();
        });
        const price = configureAction({
          ctx, title: "Register pricing profile", endpoint: "/v1/provider-prices",
          initial: {
            ref: {identity: id + "-pricing", revision: 1}, connection_id: id, provider: item.provider, requested_model: "",
            source_url: "", verified_at: "", expires_at: "", reasoning_billing: "unavailable",
            tiers: [{up_to_input_tokens: null, input: "", output: "", cached_read: null}],
            assumptions: "",
          },
          check: (value) => value.connection_id === id && value.provider === item.provider ? null : "Use the selected connection and provider.",
          consequence: "Register owner-verified pricing for the selected connection?",
          saved: () => openConnection(),
          summarize: (profile) => {
            const rates = profile.tiers.flatMap(tier => [tier.input, tier.cached_read, tier.cache_write_short, tier.cache_write_long])
              .filter(rate => rate !== null && rate !== undefined).map(Number);
            const inputRate = Math.max(...rates);
            const outputRate = Math.max(...profile.tiers.map(tier => Number(tier.output)));
            const estimate = Number(profile.per_request ?? 0) +
              (item.limits.max_input_tokens * inputRate + item.limits.max_output_tokens * outputRate) / 1e6;
            return metadata([
              ["Price revision", versioned(profile.ref.identity, profile.ref.revision)], ["Model", profile.requested_model],
              ["Source", profile.source_url], ["Expires", dateTime(profile.expires_at)],
              ["Estimated ceiling per call at connection token bounds", profile.reasoning_billing === "separate" || !Number.isFinite(estimate)
                ? "Unknown" : money(estimate.toPrecision(10))],
            ]);
          },
        });
        const model = configureAction({
          ctx, title: "Register model profile", endpoint: "/v1/provider-models",
          initial: {
            ref: {identity: id + "-model", revision: 1}, connection_id: id, provider: item.provider,
            requested_model: "", returned_models: [], identity_type: "unknown", capabilities: {},
            pricing: null, verification: null, enabled: false,
          },
          check: (value) => value.connection_id === id && value.provider === item.provider ? null : "Use the selected connection and provider.",
          consequence: "Register this immutable model profile?",
          saved: () => openConnection(),
          summarize: (profile) => metadata([
            ["Profile", versioned(profile.ref.identity, profile.ref.revision)], ["Requested model", profile.requested_model],
            ["Identity", profile.identity_type], ["Pricing", profile.pricing ? versioned(profile.pricing.identity, profile.pricing.revision) : "Unverified"],
            ["State", profile.enabled ? "Enabled" : "Disabled"],
          ]),
        });
        guidedConfiguration(price,
          "Enter owner-verified standard rates in USD per million tokens. For volume tiers, use advanced configuration.",
          [
            {label: "Price identity", path: "ref.identity"},
            {label: "Price revision", path: "ref.revision", kind: "integer"},
            {label: "Exact model identity", path: "requested_model"},
            {label: "Pricing source HTTPS URL", path: "source_url"},
            {label: "Verified at", path: "verified_at", kind: "date"},
            {label: "Expires at", path: "expires_at", kind: "date"},
            {label: "Input USD per million", path: "tiers.0.input", kind: "money", unit: "USD / 1M"},
            {label: "Output USD per million", path: "tiers.0.output", kind: "money", unit: "USD / 1M"},
            {label: "Cached read USD per million", path: "tiers.0.cached_read", kind: "money", unit: "USD / 1M", nullable: true},
            {label: "Reasoning billing", path: "reasoning_billing", choices: [
              ["unavailable", "Unverified"], ["included-in-output", "Included in output"],
            ]},
            {label: "Rate assumptions", path: "assumptions"},
            {label: "Additional USD per request", path: "per_request", kind: "money"},
          ]);
        guidedConfiguration(model,
          "Use a verified immutable snapshot for protected execution. Discovery alone leaves capabilities unverified. Enter documented or conservatively derived bounds with their source.",
          [
            {label: "Model profile identity", path: "ref.identity"},
            {label: "Model profile revision", path: "ref.revision", kind: "integer"},
            {label: "Requested model identity", path: "requested_model"},
            {label: "Verified returned identities", path: "returned_models", kind: "list"},
            {label: "Identity type", path: "identity_type", choices: [
              ["unknown", "Unverified"], ["snapshot", "Immutable snapshot"], ["alias", "Mutable alias"],
            ]},
            {label: "Maximum context tokens", path: "capabilities.max_context_tokens", kind: "integer", unit: "tokens"},
            {label: "Maximum input tokens", path: "capabilities.max_input_tokens", kind: "integer", unit: "tokens"},
            {label: "Maximum output tokens", path: "capabilities.max_output_tokens", kind: "integer", unit: "tokens"},
            {label: "Supported modalities", path: "capabilities.modalities", kind: "list"},
            {label: "Structured output", path: "capabilities.structured_output", kind: "flag",
              choices: [["", "Unverified"], ["true", "Verified supported"], ["false", "Verified unavailable"]]},
            {label: "Reasoning", path: "capabilities.reasoning", kind: "flag",
              choices: [["", "Unverified"], ["true", "Verified supported"], ["false", "Verified unavailable"]]},
            {label: "Cache write billing", path: "capabilities.cache_write_billing", kind: "nullable",
              choices: [["", "Unverified"], ["none", "None"], ["short", "Short"], ["tiered", "Tiered"]]},
            {label: "Capability source HTTPS URL", path: "verification.source_url"},
            {label: "Capabilities verified at", path: "verification.verified_at", kind: "date"},
            {label: "Register as enabled", path: "enabled", kind: "boolean",
              hint: "Requires verified identity and current pricing. Connection activation remains separate."},
            {label: "Exact pricing profile", path: "pricing", kind: "reference",
              choices: [["", "Choose a verified price"], ...prices.map(row => [JSON.stringify(row.ref), versioned(row.ref.identity, row.ref.revision) + " · " + row.requested_model])]},
          ]);
        let discovered = [];
        const registeredFor = (identity) => [...new Map(models.filter(row => row.requested_model === identity)
          .map(row => [row.ref.identity, row])).values()];
        const discoverySelect = select(discovered, "Choose a discovered model");
        function useDiscovered(value) {
          const matching = prices.filter(row => row.requested_model === value.model_id && Date.parse(row.expires_at) > Date.now());
          editDraft(price.input, draft => ({...draft, requested_model: value.model_id}));
          editDraft(model.input, (draft) => ({
            ...draft, requested_model: value.model_id, enabled: false,
            pricing: matching.length === 1 ? matching[0].ref : null,
            capabilities: {max_input_tokens: value.max_input_tokens, max_output_tokens: value.max_output_tokens},
          }));
        }
        function prepareRevision(value) {
          const profiles = registeredFor(value.model_id);
          if (profiles.length !== 1) return false;
          const [latest] = profiles;
          editDraft(model.input, () => ({...latest, ref: {...latest.ref, revision: latest.ref.revision + 1}, enabled: false}));
          return true;
        }
        discoverySelect.addEventListener("change", () => {
          const value = selectValue(discoverySelect, discovered);
          if (!value) return;
          try {
            if (registeredFor(value.model_id).length && !prepareRevision(value)) {
              showStatus(status, "Multiple profiles use this model. Choose the exact profile revision in Models and prices.", true);
            } else if (!registeredFor(value.model_id).length) useDiscovered(value);
          } catch {
            showStatus(status, "Correct the model configuration JSON before selecting a discovered model.", true);
          }
        });
        model.detail.insertBefore(field("Use discovered identity", discoverySelect), model.detail.children[1]);

        const diagnosticStatus = liveStatus();
        const diagnosticDetails = element("div");
        const diagnostics = button("Verify authentication and discover models", async () => {
          if (!window.confirm("Send an authenticated model listing request to " + item.provider + "?")) return;
          showStatus(status);
          showStatus(diagnosticStatus, "Checking authentication and retrieving models…");
          diagnosticDetails.setAttribute("aria-busy", "true");
          diagnosticDetails.replaceChildren();
          diagnostics.disabled = true;
          diagnostics.textContent = "Discovering models…";
          discoverySelect.disabled = true;
          try {
            const result = await api(route + "/diagnostic", {}, {...ctx, method: "POST"});
            if (isCurrent()) renderDiagnostic(result);
          } catch (error) {
            if (isCurrent()) {
              if (error.status === 401 && ["api-key-expired", "api-key-revoked", "authentication-required"].includes(error.code)) reportError(error);
              else renderDiagnostic(null, discoveryError(error));
            }
          } finally {
            diagnostics.disabled = false;
            diagnostics.textContent = "Verify authentication and discover models";
            diagnosticDetails.removeAttribute("aria-busy");
          }
        });

        function renderDiagnostic(result, requestFailure) {
          const succeeded = Boolean(result?.authentication_verified && result.catalogue_retrieved && !result.error_code);
          discovered = succeeded ? result.models : [];
          discoverySelect.replaceChildren(...select(discovered, "Choose a discovered model", (value) =>
            value.model_id + (registeredFor(value.model_id).length ? " · Already registered" : "")).children);
          discoverySelect.disabled = !discovered.length;
          diagnosticDetails.replaceChildren();
          if (!result && !requestFailure) {
            showStatus(diagnosticStatus);
            diagnosticDetails.append(empty(earlierText || "Discovery has not been run for this connection and credential revision."));
            return;
          }
          if (!succeeded) {
            showStatus(diagnosticStatus, "Discovery failed. " + (requestFailure ?? discoveryError(result)), true);
            if (result) diagnosticDetails.append(metadata([["Checked at", dateTime(result.checked_at)]]));
            return;
          }
          showStatus(diagnosticStatus, "Discovery succeeded. Retrieved " + discovered.length +
            (discovered.length === 1 ? " model." : " models."));
          diagnosticDetails.append(
            metadata([["Retrieved at", dateTime(result.checked_at)], ["Discovered models", discovered.length]]),
            element("p", "Choose a new model to register or review a new revision for an existing profile. Discovery verifies catalogue access only.", "subhead"),
            table(["Model identity", "Registration", "Action"], discovered.map((value, index) => [
              value.model_id,
              registeredFor(value.model_id).length ? badge("Already registered") : "New",
              registeredFor(value.model_id).length > 1 ? "Review exact profiles below" :
              button((registeredFor(value.model_id).length ? "Prepare revision for " : "Register ") + value.model_id, () => {
                try {
                  if (registeredFor(value.model_id).length) prepareRevision(value);
                  else useDiscovered(value);
                  discoverySelect.value = String(index);
                  model.detail.open = true;
                  model.detail.querySelector("[data-config-field]").focus();
                } catch {
                  model.detail.open = true;
                  model.detail.querySelector("[data-config-field]").focus();
                  showStatus(status, "Correct the model configuration JSON before selecting a discovered model.", true);
                }
              }),
            ]), "The provider returned no models."),
          );
        }
        renderDiagnostic(diagnosis);
        const capabilities = panel("Models and prices",
          table(["Profile", "Model", "State", "Pricing"], models.map((row) => [
            versioned(row.ref.identity, row.ref.revision), row.requested_model, row.enabled ? "Enabled" : "Disabled",
            row.pricing ? versioned(row.pricing.identity, row.pricing.revision) : "Unregistered",
          ]), "Register a profile manually or select a discovered identity."),
          ...models.map((row) => append(element("details", null, "drawer"),
            element("summary", versioned(row.ref.identity, row.ref.revision)), jsonViewer(row))),
          model.detail, price.detail,
          ...prices.map((row) => append(element("details", null, "drawer"),
            element("summary", versioned(row.ref.identity, row.ref.revision)), jsonViewer(row))));
        const rotation = credentialRotation(ctx, {item, revisions: definitions.filter(row => row.ref.identity === id), keys, diagnosis, status,
          reopen: async () => {
            // Load the new revisions before reopening; the chooser keeps its order.
            const fresh = await api("/v1/provider-connections", {}, ctx);
            if (!isCurrent()) return false;
            definitions = fresh;
            const current = new Map();
            for (const record of fresh) current.set(record.ref.identity, record);
            options.forEach((row, index) => { options[index] = current.get(row.ref.identity) ?? row; });
            return await openConnection();
          }});
        const credentials = panel("Credential revisions",
          table(["Credential", "State", "Action"], keys.map((row) => [
            versioned(row.ref.identity, row.ref.revision), badge(row.status),
            row.status === "revoked" ? "Revoked" : button("Revoke", async () => {
              if (!window.confirm("Revoke this credential revision? New dispatches will be refused.")) return;
              showStatus(status);
              try {
                await api(base + "/credentials/revoke", {}, {...ctx, method: "POST", body: row.ref});
                if (isCurrent() && await openConnection()) showStatus(status, "Credential revision revoked.");
              } catch (error) {
                if (isCurrent()) {
                  if (error.status === 401) reportError(error);
                  else showStatus(status, errorMessage(error), true);
                }
              }
            }, "button small danger"),
          ]), "No credential is stored."));
        const credentialReady = keys.some(row => row.ref.revision === item.credential.revision && row.status === "registered");
        detail.replaceChildren(panel(item.display_name,
          metadata([["Connection", versioned(id, item.ref.revision)], ["Provider", item.provider],
            ["Status", item.enabled ? "Enabled" : "Disabled"], ["Permitted projects", item.projects.join(", ")],
            ["Credential", credentialReady ? "Stored" : "Needs attention"],
            ["Discovery verification", diagnosis?.catalogue_retrieved ? "Verified on this revision" :
              earlierSameKey ? "Not run on this revision · verified on revision " + earlier.connection.revision + " with the same credential" :
              earlier ? "Not run on this revision · an earlier check used another credential" : "Unverified"],
            ["Inference verification", inference ? "Successful protected receipt · " + dateTime(inference) : "Unverified"],
            ["Models registered", models.length],
            ["Lifetime request limit", item.limits.max_requests], ["Lifetime cost ceiling", money(item.limits.max_cost_usd)],
          ]),
          ...(capacity.length ? [capacitySummary(capacity.filter(row => row.scope === "connection"))] : []),
          append(element("div", null, "actions"), toggle), edit.detail, rotation, credentials),
          panel("Model discovery", diagnostics, diagnosticStatus, diagnosticDetails), capabilities);
        return true;
      } catch (error) {
        if (!ctx.signal.aborted && number === selection) reportError(error);
        return false;
      }
    }
    chooser.addEventListener("change", () => void openConnection());
    wizard.hidden = true;
    const start = button("Start provider setup", () => {
      if (!wizard.childElementCount) wizard.append(providerSetup(ctx, options, refreshed, () => {
        wizard.hidden = true;
        manager.hidden = detail.hidden = false;
        start.textContent = "Resume provider setup";
        start.focus();
      }));
      manager.hidden = detail.hidden = true;
      wizard.hidden = false;
      const title = wizard.querySelector("h2");
      title.tabIndex = -1;
      title.focus();
    }, "button primary");
    const manager = panel("Provider connections",
      element("p", "Provider management is global. The workspace project picker does not filter connections. Each connection lists its permitted projects.", "subhead"),
      start, field("Connection", chooser), table(["Connection", "Provider", "State", "Projects"], options.map(row => [
        button(row.display_name, () => { chooser.value = String(options.indexOf(row)); void openConnection(); }),
        row.provider, badge(row.enabled ? "Enabled" : "Disabled"), row.projects.join(", "),
      ]), "No provider connections registered."), create.detail, status);
    target.replaceChildren(manager, wizard, detail);
    const index = options.findIndex(item => item.ref.identity === state.providerConnection);
    if (index >= 0 || options.length === 1) {
      chooser.value = String(index >= 0 ? index : 0);
      await openConnection();
    } else {
      state.providerConnection = null;
    }
  }

  const optimizationOperations = [
    ["revise-instructions", "Refine instructions", "Rewrite the system prompt."],
    ["restructure-prompt", "Restructure the prompt", "Reorganize the system prompt without changing its purpose."],
    ["compress-prompt", "Compress the prompt", "Shorten the system prompt. Proposals that are not shorter are rejected."],
    ["adjust-output-limit", "Change the output bound", "Change the maximum output tokens within the model limit."],
    ["adjust-reasoning", "Change the reasoning setting", "Change the reasoning effort. OpenAI reasoning models only."],
    ["select-registered-strategy", "Select a registered alternative", "Switch to another registered strategy revision."],
  ];
  const optimizationOperationLabels = Object.fromEntries(optimizationOperations.map(([id, label]) => [id, label]));
  const selectionProfiles = [
    ["quality-first", "Quality first", "Recommends the candidate with the highest quality, then reliability, cost, latency and tokens, if it ranks above the baseline."],
    ["balanced", "Balanced", "Recommends a candidate only if it is at least as good as the baseline on every measure and better on at least one."],
    ["cost-constrained", "Lowest cost", "Ranks by total cost first, then quality and reliability. The candidate must rank above the baseline."],
    ["latency-constrained", "Lowest latency", "Ranks by mean latency first, then quality and reliability. The candidate must rank above the baseline."],
    ["token-constrained", "Fewest tokens", "Ranks by total tokens first, then quality and reliability. The candidate must rank above the baseline."],
  ];
  const optimizationStops = {
    "iteration-limit": "Iteration limit reached", "candidate-limit": "Candidate limit reached",
    "budget-exhausted": "Approved budget exhausted", "request-limit": "Request limit reached",
    "model-call-limit": "Model-call limit reached", deadline: "Deadline or wall-time limit reached",
    cancelled: "Cancelled", "uncertain-execution": "Stopped after an uncertain dispatch; nothing was retried",
    "dispatch-refused": "A dispatch was refused", "no-improvement": "No improvement within the patience limit",
    "baseline-incomplete": "Baseline evidence was incomplete",
    "baseline-unavailable": "The baseline could not be measured, so no candidate was generated",
  };
  const evidenceLabels = {
    "synthetic-fixture": "Synthetic fixture evidence. It proves orchestration, not model performance.",
    "measured-provider": "Measured provider evidence",
    unverified: "Evidence source unverified",
  };
  const optimizationReasons = {
    "proposal-schema-invalid": "The proposal did not match the required schema",
    "operation-not-allowed": "The proposal used an operation that was not allowed",
    "rationale-invalid": "The rationale was missing or invalid",
    "unexpected-field-change": "The proposal changed a field its operation may not change",
    "prompt-invalid": "The proposed prompt was empty or invalid",
    "prompt-unchanged": "The proposed prompt was identical to the current prompt",
    "prompt-not-shorter": "The compressed prompt was not shorter",
    "output-limit-invalid": "The output limit was outside the permitted range",
    "reasoning-invalid": "The reasoning setting was unsupported or unchanged",
    "strategy-not-allowed": "The proposal selected a strategy that is not an allowed alternative",
    "duplicate-candidate": "The proposal repeated an earlier candidate",
    "unsupported-configuration": "The model does not support the proposed configuration",
    "generator-output-invalid": "The generator returned unusable output",
    "conflicting-measurements": "Repeated measurements disagreed",
    "missing-evidence": "Evidence was missing",
    "missing-quality": "Quality was not measured on every case",
    "missing-resource-measurements": "Cost, latency or tokens were not measured on every case",
    "missing-reliability": "Reliability was not measured on every case",
    "missing-safety-verdict": "No safety verdict was recorded",
    "quality-below-minimum": "Quality is below the minimum",
    "reliability-below-minimum": "Reliability is below the minimum",
    "safety-gate-failed": "The safety gate failed",
    "cost-limit-exceeded": "Cost exceeds the limit",
    "latency-limit-exceeded": "Latency exceeds the limit",
    "token-limit-exceeded": "Tokens exceed the limit",
    dominated: "Another candidate is at least as good on every measure",
    "no-policy-improvement": "Does not rank above the baseline under the ranking priority",
    "baseline-evidence-unavailable": "Baseline evidence is incomplete, so no comparison is possible",
    "lower-policy-priority": "Eligible, but ranked below the recommended candidate",
    "policy-improvement": "A candidate ranks above the baseline under the ranking priority",
    "baseline-policy-failure": "The baseline failed a gate and an eligible candidate passed",
    "no-eligible-configuration": "Neither the baseline nor any candidate passed the gates",
    "comparison-evidence-incomplete": "Comparison evidence is incomplete",
    "held-out-evidence-incomplete": "Held-out evidence is incomplete",
    "selection-policy-not-met": "The candidate did not rank above the baseline on held-out cases",
    "quality-improvement-below-minimum": "The quality improvement is below the required minimum",
    "held-out-policy-improvement": "The candidate ranked above the baseline on held-out cases",
    "advisory-only": "Advisory only; a person decides what to deploy",
    "development-evidence-only": "Measured on development cases only",
    "requires-independent-held-out-evaluation": "Needs independent held-out evaluation before any claim",
    "no-automatic-promotion": "Nothing is promoted automatically",
    "single-held-out-evaluation": "One held-out evaluation; small samples support no statistical claim",
    "dataset-previously-used-not-independent": "The dataset was used before, so this is not independent validation",
    "fixture-evidence-not-real-performance": "Fixture evidence; it does not measure real model performance",
  };

  function reasonText(code) {
    return optimizationReasons[code] ? optimizationReasons[code] + " (" + code + ")" : code;
  }

  function evidenceNotice(evidence) {
    if (evidence === "measured-provider") return element("span");
    return element("p", evidence === "synthetic-fixture" ?
      "Synthetic fixture evidence. A scripted fixture provider produced these numbers. They demonstrate orchestration, budgeting and accounting, not real model performance." :
      "The evidence source is unverified. Do not treat these numbers as measured provider performance.", "notice evidence-notice");
  }

  function optimizationError(error) {
    return ({
      "optimization-budget-insufficient": "The budget cannot cover the baseline plus one full generation and evaluation. Raise the maximum cost or use fewer development cases.",
      "optimization-request-limit-insufficient": "Raise the request and model-call limits under Advanced limits to cover one full iteration.",
      "optimization-generator-contract-invalid": "Choose a generator registered on an object task with the canonical proposal schema.",
      "optimization-strategy-not-registered": "Choose strategies allowed in this project revision.",
      "optimization-deadline-out-of-range": "Choose a deadline within the next hour.",
      "optimization-approval-mismatch": "The approval must match the frozen plan and stay within its limits.",
      "optimization-execution-disabled": "Provider research execution is disabled on this host.",
      "optimization-operation-unsupported": "The baseline model does not accept reasoning settings. Clear “Change the reasoning setting” and run preflight again.",
      "optimization-ceiling-unavailable": "A worst-case reservation could not be computed. Check that every model has verified pricing and limits.",
      "optimization-plan-changed": "The configuration changed after preflight. Run preflight again before approving.",
      "optimization-not-found": "No optimization with this ID exists in this project revision.",
      "optimization-report-unavailable": "The report is not published yet. Follow progress until the run completes.",
      "holdout-requires-recommended-candidate": "Only the recommended candidate of a completed optimization can be held-out evaluated.",
      "holdout-cases-not-independent": "Held-out cases must not repeat any development case input or identity.",
      "holdout-evaluation-case-limit": "Choose a dataset with 1 to 64 evaluation cases.",
      "holdout-evaluator-incompatible": "This evaluator cannot score the task's output. Choose a compatible evaluator revision.",
      "holdout-requires-separate-authorization": "Held-out evaluation needs its own approval, distinct from the optimization approval.",
      "holdout-plan-over-limit": "Raise the held-out request or cost limit to cover both arms on every case.",
      "holdout-report-unavailable": "The held-out report is not published yet. The worker is still evaluating; try again in a moment.",
      "holdout-execution-disabled": "Provider research execution is disabled on this host.",
      "playground-preview-changed": "The input or candidate changed after review. Preview again.",
      "playground-reservation-over-limit": "The reviewed reservation exceeds the spend ceiling.",
      "playground-execution-disabled": "Provider research execution is disabled on this host.",
    })[error.code] ?? errorMessage(error);
  }

  function numberInput(value, step = "1", min = "0") {
    const input = element("input");
    input.type = "number";
    input.step = step;
    input.min = min;
    input.value = String(value);
    return input;
  }

  function strategyLabel(item) {
    const option = item.registration.option;
    return versioned(option.strategy_id, option.version) + " · " + option.profile.model_id;
  }

  function strategyRef(item) {
    return {strategy_id: item.registration.option.strategy_id, version: item.registration.option.version};
  }

  function rememberedOptimizations(ctx) {
    try {
      return JSON.parse(sessionStorage.getItem("aolab-optimizations-" + ctx.project.project_id) ?? "[]");
    } catch {
      return [];
    }
  }

  function rememberOptimization(ctx, id) {
    const ids = [id, ...rememberedOptimizations(ctx).filter(item => item !== id)].slice(0, 10);
    sessionStorage.setItem("aolab-optimizations-" + ctx.project.project_id, JSON.stringify(ids));
  }

  function optimizationStep(title, help, ...content) {
    return append(element("fieldset", null, "optimization-step"), element("legend", title),
      ...(help ? [element("p", help, "field-help")] : []), ...content);
  }

  // Projects the user can already open whose revision has a development suite.
  // Offered as explicit choices; the current project never changes silently.
  async function compatibleProjects(ctx) {
    const others = state.projects.filter(item => item !== ctx.project).slice(-12);
    const found = await Promise.all(others.map(async (project) => {
      try {
        const suites = await api("/v1/provider-studies/suites", {project_id: project.project_id, project_version: project.version}, ctx);
        return suites.some(suite => suite.scope.project_version === project.version) ? project : null;
      } catch (error) {
        if (error.status === 401) throw error;
        return null;
      }
    }));
    return found.filter(Boolean);
  }

  function comparisonInspector(ctx) {
    const target = scoped(ctx, "comparative-research");
    if (!target) return;
    if (!isOwner()) {
      target.replaceChildren();
      return;
    }
    const identity = element("input");
    identity.id = "comparison-id";
    identity.maxLength = 128;
    const result = element("div");
    result.setAttribute("aria-live", "polite");
    const inspect = button("Inspect comparison", async () => {
      const id = identity.value.trim();
      if (!id) {
        result.replaceChildren(empty("Enter a comparison ID."));
        return;
      }
      const path = "/v1/comparisons/" + encodeURIComponent(id);
      inspect.disabled = true;
      try {
        const query = {project_id: ctx.project.project_id};
        const progress = await api(path + "/progress", query, ctx);
        if (ctx.signal.aborted) return;
        result.replaceChildren(element("p",
          progress.observed + " / " + progress.planned + " observed · " + progress.evidence +
          " · Reserved USD " + progress.reservation_usd));
        if (!progress.report_available) return;
        const report = await api(path + "/report", query, ctx);
        if (ctx.signal.aborted) return;
        result.append(table(
          ["Method", "Provenance", "Accuracy", "Macro F1", "Reliability", "Coverage", "Input tokens",
            "Output tokens", "Inference USD", "Search USD", "Median ms", "P95 ms"],
          report.arms.map(arm => [arm.method, arm.origin, arm.accuracy, arm.macro_f1, arm.reliability,
            arm.coverage, arm.input_tokens, arm.output_tokens, arm.cost_usd,
            arm.optimization_overhead_usd, arm.median_ms, arm.p95_ms]),
          "No arm observations"));
        for (const arm of report.arms) {
          const details = append(element("details"),
            element("summary", "Confusion matrix · " + arm.method),
            table(["Actual label", ...report.labels, "Invalid or missing"],
              arm.confusion.map((row, index) => [report.labels[index], ...row]),
              "No classification observations"));
          result.append(details);
        }
        result.append(table(
          ["Arm vs baseline", "Pairs", "Accuracy difference", "Paired 95% interval", "Holm-adjusted p"],
          report.paired.map(pair => [pair.arm_id, pair.pairs, pair.difference,
            pair.interval_95?.join(" to "), pair.mcnemar_holm_p]),
          "No paired observations"));
        result.append(element("p", report.complete ?
          "Complete paired schedule. Statistical estimates are descriptive." :
          "Incomplete paired schedule. No confirmatory verdict."));
      } catch (error) {
        if (!ctx.signal.aborted) result.replaceChildren(empty(optimizationError(error)));
      } finally {
        inspect.disabled = false;
      }
    });
    const file = element("input");
    file.type = "file";
    file.accept = ".json,application/json";
    const review = element("div");
    review.setAttribute("aria-live", "polite");
    let reviewed = null;
    file.addEventListener("change", () => {
      reviewed = null;
      review.replaceChildren();
    });
    const prepare = button("Preflight JSON", async () => {
      const current = file.files?.[0];
      if (!current) {
        review.replaceChildren(empty("Choose an experiment submission JSON file."));
        return;
      }
      prepare.disabled = true;
      reviewed = null;
      try {
        const payload = JSON.parse(await current.text());
        if (payload.draft?.scope?.project_id !== ctx.project.project_id ||
            payload.draft?.scope?.project_version !== ctx.project.version) {
          review.replaceChildren(empty("The submission must use the current project revision."));
          return;
        }
        const prepared = await api("/v1/comparisons/preflight", {}, {...ctx, method: "POST", body: payload});
        if (ctx.signal.aborted || current !== file.files?.[0]) return;
        reviewed = {payload, prepared};
        const freeze = button("Freeze reviewed comparison", async () => {
          if (reviewed?.prepared !== prepared) return;
          freeze.disabled = true;
          try {
            await api("/v1/comparisons/freeze", {}, {...ctx, method: "POST",
              body: {...payload, plan_sha256: prepared.plan_sha256}});
            if (ctx.signal.aborted || reviewed?.prepared !== prepared) return;
            const id = payload.draft.comparison_id;
            identity.value = id;
            const approvalId = element("input");
            approvalId.id = "comparison-approval-id";
            approvalId.maxLength = 128;
            const approvalStatus = element("p");
            approvalStatus.setAttribute("aria-live", "polite");
            const approve = button("Approve held-out execution", async () => {
              if (reviewed?.prepared !== prepared || !approvalId.value.trim()) {
                showStatus(approvalStatus, "Enter a separate held-out approval ID.", true);
                return;
              }
              approve.disabled = true;
              try {
                await api("/v1/comparisons/" + encodeURIComponent(id) + "/approve",
                  {project_id: ctx.project.project_id}, {...ctx, method: "POST", body: {
                    approval_id: approvalId.value.trim(),
                    plan_sha256: prepared.plan_sha256,
                    max_requests: prepared.planned,
                    max_cost_usd: prepared.reservation_usd,
                    expires_at: payload.draft.deadline,
                  }});
                showStatus(approvalStatus, "Queued for the research worker.");
              } catch (error) {
                if (!ctx.signal.aborted) showStatus(approvalStatus, optimizationError(error), true);
                approve.disabled = false;
              }
            });
            review.append(field("Held-out approval ID", approvalId), approve, approvalStatus);
          } catch (error) {
            if (!ctx.signal.aborted) review.append(empty(optimizationError(error)));
            freeze.disabled = false;
          }
        });
        review.replaceChildren(element("p", prepared.planned + " requests · Reserve USD " +
          prepared.reservation_usd + " · " + prepared.evidence),
          table(["Method", "Version", "Prompt digest"],
            prepared.finalists.map(arm => [arm.provenance.method, arm.provenance.method_version,
              arm.prompt_sha256]), "No finalists"),
          element("p", "Plan " + prepared.plan_sha256), freeze);
      } catch (error) {
        if (!ctx.signal.aborted) review.replaceChildren(empty(error instanceof SyntaxError ?
          "The submission file is not valid JSON." : optimizationError(error)));
      } finally {
        prepare.disabled = false;
      }
    });
    const history = element("div");
    const list = button("Load comparison history", async () => {
      try {
        const entries = await api("/v1/comparisons", {project_id: ctx.project.project_id}, ctx);
        if (!ctx.signal.aborted) history.replaceChildren(table(
          ["Comparison", "Experiment", "Evidence", "Integrity"],
          entries.map(entry => [button(entry.comparison_id, () => {
            identity.value = entry.comparison_id;
            inspect.click();
          }), versioned(entry.experiment.identity, entry.experiment.revision),
          entry.evidence, entry.integrity]), "No comparisons"));
      } catch (error) {
        if (!ctx.signal.aborted) history.replaceChildren(empty(optimizationError(error)));
      }
    });
    const importForm = append(element("details"), element("summary", "Prepare a comparison"),
      field("Comparative submission JSON", file), prepare, review);
    target.replaceChildren(tabbed(panel("Comparative evaluation",
      importForm, list, history, field("Comparison ID", identity), inspect, result), "compare"));
  }

  async function loadProviderOptimization(ctx, opened = null) {
    const target = scoped(ctx, "provider-optimization");
    if (!target) return;
    const title = "Provider-assisted optimization";
    let suites, registered, tasks;
    try {
      [suites, registered, tasks] = await Promise.all([
        api("/v1/provider-studies/suites", ctx.query, ctx),
        allPages("/v1/strategies", ctx.query, ctx), allPages("/v1/tasks", ctx.query, ctx),
      ]);
    } catch (error) {
      if (!ctx.signal.aborted) target.replaceChildren(panel(title, empty(optimizationError(error))));
      return;
    }
    if (ctx.signal.aborted) return;
    suites = suites.filter(suite => suite.scope.project_version === ctx.project.version);
    const allowed = registered.filter(item => item.provider && ctx.project.allowed_strategies.some(ref =>
      ref.strategy_id === item.registration.option.strategy_id && ref.version === item.registration.option.version));
    const generators = allowed.filter(item => item.provider.output_schema?.fields?.some(row => row.name === "operation"));
    const evaluated = allowed.filter(item => !generators.includes(item));
    const generationTasks = tasks.filter(task => task.output_contract_id === "provider-object-v1" &&
      task.decision.task_family === "candidate-generation");
    const inspect = tabbed(optimizationInspector(ctx), "history");
    const openRemembered = () => {
      const remembered = opened && opened.kind !== "study" ? (opened.kind === "held-out" ? opened.related : opened.id) : rememberedOptimizations(ctx)[0];
      if (remembered) inspect.follow(remembered, {quiet: true, scroll: false, report: Boolean(opened), holdout: opened?.kind === "held-out" ? opened.id : null});
    };
    if (!canOperate() || !suites.length || !evaluated.length || !generators.length || !generationTasks.length) {
      const project = versioned(ctx.project.project_id, ctx.project.version);
      const reason = !canOperate() ? "Preparing an optimization needs an owner or operator key. You can still open existing reports under History & reports." :
        !suites.length ? project + " has no development suite yet, so there is nothing to measure candidates on. A suite links a published dataset and evaluator to the task." :
        !generationTasks.length || !generators.length ?
          project + " has no generation model yet. Register a candidate-generation task and a generator strategy; the guided journey does both." :
          project + " has no provider baseline strategy. Register one in Execution Strategies.";
      const actions = !canOperate() ? [] : !suites.length ? [
        // Comparing strategies needs a suite too, so it is not offered here.
        ...(isOwner() ? [button("Create a dataset", () => navigate("datasets"), "button primary"), button("Open the guided journey", () => navigate("setup"))] : []),
      ] : [button(isOwner() ? "Open the guided journey" : "Open Execution Strategies", () => navigate(isOwner() ? "setup" : "registry"), "button primary"),
        button("Compare strategies instead", () => showOptimizerTab("compare"))];
      const choices = element("div");
      const remediation = tabbed(panel(title, callout(reason, actions, "warn"), choices), "ai");
      target.replaceChildren(remediation, inspect);
      openRemembered();
      if (canOperate() && !suites.length) {
        const projects = await compatibleProjects(ctx);
        if (ctx.signal.aborted) return;
        choices.replaceChildren(...(projects.length ? [element("h3", "Projects you can open that are ready to optimize"),
          element("p", "Switching changes the selected project for every page. Nothing is copied between projects.", "subhead"),
          append(element("div", null, "actions"), ...projects.map(item => button("Switch to " + versioned(item.project_id, item.version), () => switchProject(item))))] : []));
      }
      return;
    }
    const suite = select(suites, "Choose a development suite", item => versioned(item.ref.identity, item.ref.revision));
    suite.id = "optimization-suite";
    const baseline = select(evaluated, "Choose the baseline strategy", strategyLabel);
    baseline.id = "optimization-baseline";
    const baselineIndex = evaluated.findIndex(item => item.registration.option.strategy_id === ctx.project.baseline.strategy_id &&
      item.registration.option.version === ctx.project.baseline.version);
    if (baselineIndex >= 0) baseline.value = String(baselineIndex);
    const generator = select(generators, "Choose the generation model", strategyLabel);
    generator.id = "optimization-generator";
    if (generators.length === 1) generator.value = "0";
    const generation = select(generationTasks, "Choose the generation task", task => versioned(task.scope.task_id, task.scope.task_version));
    generation.id = "optimization-generation-task";
    if (generationTasks.length === 1) generation.value = "0";
    if (suites.length === 1) suite.value = "0";
    const objective = element("textarea", null, "prose-input");
    objective.id = "optimization-objective";
    objective.rows = 2;
    objective.maxLength = 1000;
    // A research question from "Start a research project" seeds the objective once.
    let seeded = null;
    try {
      seeded = sessionStorage.getItem("aolab-objective");
      sessionStorage.removeItem("aolab-objective");
    } catch { /* no stored objective */ }
    objective.value = seeded?.slice(0, 1000) || "Maximize development quality, then reduce tokens and cost.";
    const profile = select(selectionProfiles, "Choose how candidates are ranked", item => item[1]);
    profile.id = "optimization-profile";
    profile.value = "0";
    const profileHelp = element("p", null, "field-help");
    profileHelp.id = "optimization-profile-help";
    profile.setAttribute("aria-describedby", profileHelp.id);
    const describeProfile = () => { profileHelp.textContent = selectionProfiles[Number(profile.value)]?.[2] ?? ""; };
    profile.addEventListener("change", describeProfile);
    describeProfile();
    const minQuality = numberInput(50, "1");
    minQuality.id = "optimization-min-quality";
    minQuality.max = "100";
    const minReliability = numberInput(100, "1");
    minReliability.id = "optimization-min-reliability";
    minReliability.max = "100";
    const operations = optimizationOperations.filter(([id]) => id !== "select-registered-strategy").map(([id, label, help]) => {
      const box = element("input");
      box.type = "checkbox";
      box.value = id;
      box.checked = ["revise-instructions", "compress-prompt"].includes(id);
      box.dataset.optimizationOperation = id;
      const note = element("small", help);
      const card = append(element("label", null, "operation-option"), box, append(element("span"), element("strong", label), note));
      return {id, box, card, note, help};
    });
    function syncCompatibility() {
      const base = selectValue(baseline, evaluated);
      const provider = base?.registration.option.profile.provider_id;
      const reasoning = operations.find(row => row.id === "adjust-reasoning");
      const supported = !base || provider === "openai";
      reasoning.box.disabled = !supported;
      if (!supported) reasoning.box.checked = false;
      reasoning.card.classList.toggle("unsupported", !supported);
      reasoning.note.textContent = !base ? reasoning.help : supported ?
        reasoning.help + " Preflight confirms that the baseline model supports it." :
        "Not available for the selected baseline: only OpenAI reasoning models accept reasoning settings.";
    }
    baseline.addEventListener("change", syncCompatibility);
    syncCompatibility();
    const alternatives = evaluated.map(item => {
      const box = element("input");
      box.type = "checkbox";
      box.dataset.optimizationAlternative = item.registration.option.strategy_id;
      return [box, item];
    });
    const limits = {
      max_iterations: numberInput(2, "1", "1"), candidates_per_iteration: numberInput(1, "1", "1"),
      max_candidates: numberInput(2, "1", "1"), max_requests: numberInput(Math.min(ctx.project.limits.max_requests, 40), "1", "1"),
      max_model_calls: numberInput(Math.min(ctx.project.limits.max_model_calls || 40, 40), "1", "1"),
      max_cost_usd: element("input"), max_wall_seconds: numberInput(900, "1", "60"), no_improvement_patience: numberInput(0),
    };
    limits.max_cost_usd.value = String(Math.min(Number(ctx.project.limits.max_cost_usd), 1));
    limits.max_cost_usd.inputMode = "decimal";
    for (const [name, control] of Object.entries(limits)) control.id = "optimization-" + name.replaceAll("_", "-");
    const minutes = numberInput(30, "1", "5");
    minutes.id = "optimization-deadline-minutes";
    minutes.max = "60";
    const status = liveStatus();
    const result = element("div");
    function share(control, name) {
      const value = Number(control.value);
      if (control.value.trim() === "" || !Number.isFinite(value) || value < 0 || value > 100) {
        throw new Error(name + " must be a percentage from 0 to 100.");
      }
      return Math.round(value * 100) / 10000;
    }
    function draft() {
      const chosen = selectValue(suite, suites);
      const base = selectValue(baseline, evaluated);
      const gen = selectValue(generator, generators);
      const task = selectValue(generation, generationTasks);
      if (!chosen || !base || !gen || !task) throw new Error("Choose the suite, baseline, generator and generation task.");
      if (!objective.value.trim()) throw new Error("Describe the objective for the generator.");
      if (!/^\d+(\.\d+)?$/.test(limits.max_cost_usd.value.trim())) throw new Error("Enter the maximum cost in USD as a number such as 0.50.");
      const alt = alternatives.filter(([box, item]) => box.checked && item !== base).map(([, item]) => strategyRef(item));
      const ops = operations.filter(({box}) => box.checked && !box.disabled).map(({box}) => box.value);
      if (alt.length) ops.push("select-registered-strategy");
      if (!ops.length) throw new Error("Allow at least one candidate operation.");
      const offered = [...caseChoices.querySelectorAll("[data-optimization-case]")];
      const picked = offered.filter(box => box.checked).map(box => box.dataset.optimizationCase);
      if (!picked.length) throw new Error("Choose at least one development case.");
      const integer = name => Number.parseInt(limits[name].value, 10);
      return {
        optimization_id: "optimization-" + crypto.randomUUID(),
        scope: chosen.scope, suite: chosen.ref, objective: objective.value.trim(),
        baseline: strategyRef(base), generation_scope: task.scope, generator: strategyRef(gen),
        allowed_operations: ops, alternatives: alt, case_ids: picked.length === offered.length ? [] : picked,
        selection: {profile: selectionProfiles[Number(profile.value)]?.[0] ?? "quality-first",
          min_quality: share(minQuality, "Minimum quality"), min_reliability: share(minReliability, "Minimum reliability")},
        limits: {
          max_iterations: integer("max_iterations"), candidates_per_iteration: integer("candidates_per_iteration"),
          max_candidates: integer("max_candidates"), max_requests: integer("max_requests"),
          max_model_calls: integer("max_model_calls"), max_cost_usd: limits.max_cost_usd.value.trim(),
          max_wall_seconds: integer("max_wall_seconds"), no_improvement_patience: integer("no_improvement_patience"),
        },
        deadline: new Date(Date.now() + Number(minutes.value) * 60 * 1000).toISOString(),
      };
    }
    const preflight = button("Preflight optimization", async () => {
      result.replaceChildren();
      let proposed;
      try {
        proposed = draft();
      } catch (error) {
        showStatus(status, error.message, true);
        return;
      }
      preflight.disabled = true;
      showStatus(status, "Checking the optimization plan…");
      try {
        const prepared = await api("/v1/provider-optimizations/preflight", {}, {...ctx, method: "POST", body: proposed});
        if (ctx.signal.aborted) return;
        const plan = prepared.plan;
        result.append(panel("Resource review", evidenceNotice(plan.evidence), metadata([
          ["Worst case for every candidate", money(plan.worst_case_usd) + " of " + money(proposed.limits.max_cost_usd) + " approved"],
          ["Minimum for one iteration", money(plan.minimum_iteration_usd)],
          ["Worst-case requests", plan.worst_case_requests + " of " + proposed.limits.max_requests + " allowed"],
          ["Development cases", plan.baseline_attempts.length],
          ["Iterations and candidates", proposed.limits.max_iterations + " iterations, up to " + proposed.limits.max_candidates + " candidates"],
          ["Allowed operations", proposed.allowed_operations.map(id => optimizationOperationLabels[id] ?? id).join(", ")],
          ["Output limit ceiling", plan.output_limit_ceiling + " tokens"],
          ["Reasoning settings", plan.reasoning_choices.length ? plan.reasoning_choices.join(", ") : "Not supported by the baseline model"],
          ["Evidence", evidenceLabels[plan.evidence]], ["Deadline", dateTime(proposed.deadline)],
        ]), element("p", "One authoritative budget covers baseline, generation and evaluation. Every dispatch reserves atomically; the run stops instead of exceeding it. No model was called during preflight.", "subhead"),
        append(element("details", null, "drawer"), element("summary", "Reservation breakdown and plan digest"), metadata([
          ["Plan digest", prepared.plan_sha256], ["Baseline reservation", money(plan.baseline_reservation_usd)],
          ["Reservation per generation", money(plan.generation_reservation_usd)],
          ["Worst-case reservation per evaluated case", money(plan.candidate_case_ceiling_usd)],
          ["Model-call limit", proposed.limits.max_model_calls], ["Wall time", proposed.limits.max_wall_seconds + " s"],
          ["Stop after iterations without improvement", proposed.limits.no_improvement_patience || "Disabled"],
        ])),
        append(element("details", null, "drawer"), element("summary", "Exact plan"), jsonViewer(plan))));
        showStatus(status, "Preflight complete. Review the worst case, then approve to queue the run.");
        if (!isOwner()) {
          result.append(empty("An owner must freeze and approve this plan."));
          return;
        }
        const approve = button("Approve and queue optimization", async () => {
          if (!window.confirm("Approve this optimization with the displayed request, model-call and USD limits? Candidates are never promoted automatically.")) return;
          approve.disabled = true;
          try {
            await api("/v1/provider-optimizations/freeze", {}, {...ctx, method: "POST", body: {draft: proposed, plan_sha256: prepared.plan_sha256}});
            const receipt = await api("/v1/provider-optimizations/" + encodeURIComponent(proposed.optimization_id) + "/approve", ctx.query, {
              ...ctx, method: "POST", body: {
                approval_id: "approve-" + crypto.randomUUID(), plan_sha256: prepared.plan_sha256,
                max_requests: proposed.limits.max_requests, max_model_calls: proposed.limits.max_model_calls,
                max_cost_usd: proposed.limits.max_cost_usd, expires_at: proposed.deadline,
              }});
            if (ctx.signal.aborted) return;
            rememberOptimization(ctx, proposed.optimization_id);
            approve.textContent = "Optimization queued";
            showStatus(status, "Optimization queued · " + receipt.submission.job_id + ". Live progress is shown under History & reports.");
            showOptimizerTab("history");
            inspect.follow(proposed.optimization_id, {note: "Optimization queued · " + receipt.submission.job_id});
          } catch (error) {
            if (ctx.signal.aborted) return;
            approve.disabled = false;
            showStatus(status, optimizationError(error), true);
          }
        }, "button primary");
        result.append(append(element("div", null, "actions"), approve));
      } catch (error) {
        if (!ctx.signal.aborted) showStatus(status, optimizationError(error), true);
      } finally {
        preflight.disabled = false;
      }
    }, "button primary");
    // Every selected development case costs one baseline request and one
    // request per evaluated candidate; fewer cases mean fewer requests.
    const caseChoices = element("fieldset", null, "study-fields");
    caseChoices.id = "optimization-cases";
    function showCaseChoices() {
      const chosen = selectValue(suite, suites);
      caseChoices.replaceChildren(element("legend", "Development cases"),
        ...(chosen?.case_ids ?? []).map(id => {
          const box = element("input");
          box.type = "checkbox";
          box.checked = true;
          box.dataset.optimizationCase = id;
          return checkField(id, box);
        }),
        element("p", "Each selected case uses one baseline request and one request per evaluated candidate.", "field-hint"));
    }
    suite.addEventListener("change", showCaseChoices);
    showCaseChoices();
    const advanced = append(element("details", null, "drawer advanced-limits"),
      element("summary", "Advanced limits: cases, requests, model calls, time and patience"),
      append(element("div", null, "fields guided-fields"),
        field("Maximum requests", limits.max_requests), field("Maximum model calls", limits.max_model_calls),
        field("Maximum wall time in seconds", limits.max_wall_seconds),
        field("Stop after iterations without improvement (0 disables)", limits.no_improvement_patience),
        field("Deadline in minutes (at most 60)", minutes)), caseChoices);
    const wide = control => {
      const label = field("Objective for the generator", control);
      label.className = "wide-field";
      return label;
    };
    target.replaceChildren(tabbed(panel(title,
      element("p", "Generated candidates are research-only. Nothing is promoted, and every request is charged to one approved budget. Results are confirmed separately on held-out cases.", "subhead"),
      optimizationStep("1. Objective", "The generator reads the objective. The ranking priority decides which measured candidate is recommended.",
        append(element("div", null, "fields guided-fields"), wide(objective), field("Ranking priority", profile)), profileHelp),
      append(element("div", null, "optimization-pair"),
        optimizationStep("2. Baseline and development suite", "Candidates are compared with this baseline on the suite's development cases.",
          append(element("div", null, "fields guided-fields"), field("Development suite", suite), field("Baseline strategy", baseline))),
        optimizationStep("3. Generation model", "Proposals must match a strict schema. Model output is validated and never executed.",
          append(element("div", null, "fields guided-fields"), field("Generation model", generator), field("Generation task", generation)))),
      optimizationStep("4. Quality and reliability gates",
        "Quality is the percentage of development cases the evaluator accepts. Reliability is the percentage of cases that returned a valid structured output. A candidate below either gate is never recommended, however cheap or fast.",
        append(element("div", null, "fields guided-fields"), field("Minimum quality (%)", minQuality), field("Minimum reliability (%)", minReliability))),
      optimizationStep("5. Allowed candidate operations", "Each candidate makes exactly one of these changes. Proposals using any other operation are rejected.",
        append(element("div", null, "operation-grid"), ...operations.map(row => row.card)),
        ...(alternatives.length ? [append(element("div", null, "alternative-choices"),
          element("p", "Registered alternatives the generator may select (optional)", "field-label"),
          append(element("div", null, "inline-checks"), ...alternatives.map(([box, item]) => checkField(strategyLabel(item), box))))] : [])),
      optimizationStep("6. Budget and stopping", "The run stops at whichever limit it reaches first. Preflight shows the worst-case cost before anything runs.",
        append(element("div", null, "fields guided-fields"),
          field("Maximum iterations", limits.max_iterations), field("Candidates per iteration", limits.candidates_per_iteration),
          field("Maximum candidates", limits.max_candidates), field("Maximum cost in USD", limits.max_cost_usd)), advanced),
      optimizationStep("7. Review and run", "Preflight checks the plan and computes reservations without calling a model. An owner then approves the exact plan.",
        append(element("div", null, "actions"), preflight), status, result)), "ai"), inspect);
    openRemembered();
  }

  function optimizationProgressState(value) {
    if (!value.approved) return ["Not approved", "warn", "An owner must approve the frozen plan before any work runs."];
    if (value.job_status === "interrupted") {
      return ["Interrupted", "warn", "The worker stopped before the run finished. Interrupted jobs are not requeued, and nothing is dispatched twice. Check the worker in Settings, then prepare a new optimization."];
    }
    if (value.job_status === "failed") return ["Failed", "bad", "The job failed. Recorded steps remain auditable. Check the worker logs, then prepare a new optimization."];
    if (value.job_status === "cancelled" || value.stopping_reason === "cancelled") return ["Cancelled", "warn", "Open the report to review the work recorded before cancellation."];
    if (["uncertain-execution", "dispatch-refused", "baseline-incomplete", "baseline-unavailable"].includes(value.stopping_reason)) {
      return ["Stopped for review", "bad", optimizationStops[value.stopping_reason] + ". Nothing is retried automatically. Open the report, and check the provider usage console before another run."];
    }
    if (value.report_available) return ["Completed", "good", "Open the report to compare the candidates with the baseline."];
    if (value.stopping_reason) return ["Finishing", "running", "The run reached a stopping condition and is publishing its report."];
    if (!value.started) return ["Queued", "running", "Waiting for a worker to claim the job. If this does not change, check the worker heartbeat in Settings."];
    return ["Running", "running", "The worker is generating and evaluating candidates."];
  }

  function renderOptimizationProgress(value, plan, showReport, following) {
    const [label, tone, next] = optimizationProgressState(value);
    const limits = plan?.draft?.limits;
    const cases = plan?.baseline_attempts?.length;
    const of = (count, total) => total ? count + " of " + total : String(count);
    const usage = value.usage;
    const running = value.approved && value.started && !value.stopping_reason && !value.report_available;
    return panel("Optimization progress",
      append(element("p", null, "progress-state"), element("span", label, ("badge " + tone).trim()), element("span", next)),
      metadata([
        ["Current iteration", running && limits ? Math.min(value.iterations_completed + 1, limits.max_iterations) + " of " + limits.max_iterations : "Not running"],
        ["Completed iterations", of(value.iterations_completed, limits?.max_iterations)],
        ["Candidates generated", of(value.generations, limits?.max_candidates)],
        ["Accepted / rejected proposals", value.candidates_accepted + " accepted · " + value.candidates_rejected + " rejected"],
        ["Candidate case evaluations", cases ? of(value.evaluations, value.candidates_accepted * cases) : value.evaluations],
        ["Requests used", usage ? of(usage.requests, usage.requests + usage.remaining_requests) : "Not approved"],
        ["Accounted cost", usage ? money(usage.accounted_cost_usd) : "Not approved"],
        ["Remaining budget", usage ? money(usage.remaining_cost_usd) : "Not approved"],
        ["Stopping condition", value.stopping_reason ? optimizationStops[value.stopping_reason] : "Not reached yet"],
        ["Report", value.report_available ? "Available" : "Not yet published"],
      ]),
      element("p", (following ? "Refreshing every 2 seconds from recorded steps. " : "Counts come from recorded steps. ") +
        "No completion estimate is shown because generation outcomes decide how much work remains.", "subhead"),
      ...(value.report_available ? [append(element("div", null, "actions"), button("Show report", showReport, "button primary"))] : []));
  }

  function optimizationInspector(ctx) {
    const id = element("input");
    id.dataset.optimizationId = "true";
    id.id = "optimization-inspect-id";
    id.maxLength = 128;
    id.value = rememberedOptimizations(ctx)[0] ?? "";
    const status = liveStatus();
    const output = element("div");
    const query = () => ({project_id: ctx.project.project_id});
    const path = () => "/v1/provider-optimizations/" + encodeURIComponent(id.value.trim());
    let timer = null;
    let plan = null;
    let planFor = null;
    let announced = null;
    const stopFollowing = () => {
      clearTimeout(timer);
      timer = null;
    };
    ctx.signal.addEventListener("abort", stopFollowing, {once: true});
    async function refreshProgress(follow, quiet = false) {
      stopFollowing();
      const current = id.value.trim();
      if (!current) {
        if (!quiet) showStatus(status, "Enter an optimization ID, or queue an optimization above.", true);
        return;
      }
      try {
        if (planFor !== current) {
          plan = await api(path() + "/plan", query(), ctx).catch(() => null);
          planFor = current;
        }
        const value = await api(path() + "/progress", query(), ctx);
        if (ctx.signal.aborted || id.value.trim() !== current) return;
        output.dataset.optimization = current;
        const terminal = !value.approved || value.report_available ||
          ["failed", "cancelled", "interrupted"].includes(value.job_status);
        const [label] = optimizationProgressState(value);
        output.replaceChildren(renderOptimizationProgress(value, plan, showReport, follow && !terminal));
        if (announced !== label) {
          showStatus(status, "Optimization state: " + label + ".");
          // The job list was read when the page opened; a queued or finished
          // run must appear there without a manual reload.
          void refreshJobList(ctx, "optimization").catch(error => { if (error.status === 401) reportError(error); });
        }
        announced = label;
        if (follow && !terminal) timer = setTimeout(() => void refreshProgress(true, true), 2000);
      } catch (error) {
        if (!ctx.signal.aborted && !quiet) showStatus(status, optimizationError(error), true);
      }
    }
    // A held-out record opened from research history shows its own report
    // above the optimization report it confirms; both are read, never changed.
    async function showReport(holdout = null) {
      stopFollowing();
      output.replaceChildren();
      try {
        const [value, diagnosis] = await Promise.all([
          api(path() + "/report", query(), ctx),
          // Derived on request; an older host without the route still shows the report.
          api(path() + "/diagnosis", query(), ctx).catch(error => { if (error.status === 401) throw error; return null; }),
        ]);
        if (ctx.signal.aborted) return;
        if (planFor !== id.value.trim()) {
          plan = await api(path() + "/plan", query(), ctx).catch(() => null);
          planFor = id.value.trim();
        }
        if (ctx.signal.aborted) return;
        output.append(renderOptimizationReport(ctx, id.value.trim(), value, diagnosis, plan));
        if (holdout) {
          const held = await api("/v1/provider-holdouts/" + encodeURIComponent(holdout) + "/report", {project_id: ctx.project.project_id}, ctx);
          if (ctx.signal.aborted) return;
          const node = renderHoldoutReport(held);
          node.id = "opened-holdout-report";
          node.querySelector("h2").after(element("p", "Held-out evaluation " + holdout + " of optimization " + id.value.trim() + ". The optimization report it confirms follows.", "subhead"));
          output.prepend(node);
        }
        showStatus(status);
      } catch (error) {
        if (!ctx.signal.aborted) showStatus(status, optimizationError(error), true);
      }
    }
    const progress = button("Show progress", () => void refreshProgress(true));
    const report = button("Show report", () => void showReport());
    const note = element("p", null, "next-step");
    note.hidden = true;
    const container = panel("Inspect an optimization",
      element("p", "Progress follows the live run and stops refreshing when it ends. Reopening this page resumes the most recent optimization in this browser session. Experiment Memory lists every earlier run.", "subhead"),
      append(element("div", null, "fields guided-fields"), field("Optimization ID", id)),
      append(element("div", null, "actions"), progress, report), note, status, output);
    container.follow = (optimizationId, {quiet = false, scroll = true, note: message = "", report: openReport = false, holdout = null} = {}) => {
      if (id.value.trim() !== optimizationId) output.replaceChildren(empty("Loading progress for " + optimizationId + "…"));
      id.value = optimizationId;
      announced = null;
      note.textContent = message;
      note.hidden = !message;
      if (openReport) void showReport(holdout); else void refreshProgress(true, quiet);
      if (scroll) {
        container.scrollIntoView({block: "start"});
        const heading = container.querySelector("h2");
        heading.tabIndex = -1;
        heading.focus({preventScroll: true});
      }
    };
    return container;
  }

  function tokenTotal(arm) {
    if (!arm) return "Not evaluated";
    // Unknown usage stays unknown: failed requests report no token counts.
    if (arm.total_tokens === null || arm.total_tokens === undefined) return "Unavailable (usage not reported)";
    const total = Number(arm.total_tokens).toLocaleString();
    return arm.input_tokens === undefined || arm.input_tokens === null ? total :
      total + " (" + Number(arm.input_tokens).toLocaleString() + " in · " + Number(arm.output_tokens).toLocaleString() + " out)";
  }

  const diagnosisOutcomes = {
    "recommended-awaiting-held-out": ["Recommended, awaiting held-out evaluation", "good"],
    "recommended-held-out-reported": ["Recommended, held-out evaluation reported", "good"],
    "evaluated-not-recommended": ["Evaluated, baseline preserved", ""],
    "rejected-without-evaluation": ["Rejected without evaluation", "bad"],
    "interrupted-or-uncertain": ["Interrupted or uncertain", "warn"],
    "no-candidates": ["No candidates generated", "warn"],
    "baseline-unavailable": ["Baseline not measured", "bad"],
  };
  function renderDiagnosis(diagnosis) {
    const [label, tone] = diagnosisOutcomes[diagnosis.outcome] ?? [diagnosis.outcome, ""];
    const rows = diagnosis.candidates.map(item => [
      item.candidate_id, optimizationOperationLabels[item.operation] ?? "No valid operation",
      item.accepted ? (item.evaluated ? "Evaluated" : "Valid, not evaluated") : "Rejected, not evaluated",
      item.offending_fields.length ? item.offending_fields.join(", ") : "None",
      item.explanation,
    ]);
    const findings = diagnosis.candidates.filter(item => item.findings.length || item.normalized_fields.length || item.generation_error).map(item =>
      append(element("details", null, "drawer"), element("summary", item.candidate_id + " · field findings"),
        ...(item.findings.length ? [table(["Field", "Expected", "Observed"], item.findings.map(row => [row.field, row.expected, row.observed]), "")] : []),
        ...(item.normalized_fields.length ? [element("p", "Read as unchanged because the generator repeated the current value: " + item.normalized_fields.join(", ") + ".", "subhead")] : []),
        ...(item.generation_error ? [metadata([["Generation status", item.generation_status], ["Generation error", item.generation_error]])] : []),
        ...(item.next_step ? [element("p", "Next step: " + item.next_step, "next-step")] : [])));
    const section = append(element("section", null, "diagnosis"),
      element("h3", "Diagnosis"),
      append(element("p", null, "report-outcome"), element("span", label, "badge " + tone), element("span", " " + diagnosis.summary)),
      metadata([
        ["Proposal protocol", diagnosis.protocol], ["Approved operations", diagnosis.allowed_operations.map(item => optimizationOperationLabels[item] ?? item).join(", ")],
        ["Why it stopped", diagnosis.stopping_explanation || optimizationStops[diagnosis.stopping_reason]],
        ...(diagnosis.baseline_preserved_reason ? [["Why the baseline was preserved", diagnosis.baseline_preserved_reason]] : []),
        ...(diagnosis.baseline_errors?.length ? [["Baseline errors", diagnosis.baseline_errors.join(", ")]] : []),
      ]),
      table(["Candidate", "Operation", "Outcome", "Offending fields", "Explanation"], rows, "No candidates were generated."),
      ...findings,
      ...(diagnosis.next_steps.length ? [element("h4", "Suggested next steps"), list(diagnosis.next_steps)] : []));
    section.id = "optimization-diagnosis";
    return section;
  }

  function armRow(label, arm, extra = []) {
    return [label, arm ? percent(arm.quality) : "Not evaluated", arm ? percent(arm.reliability) : "Not evaluated",
      tokenTotal(arm), arm ? money(arm.cost_usd) : "Not evaluated", arm ? latency(arm.latency_ms) : "Not evaluated", ...extra];
  }

  function signedNumber(value, digits) {
    const text = Math.abs(value).toLocaleString(undefined, {maximumFractionDigits: digits});
    return (value > 0 ? "+" : value < 0 ? "−" : "") + text;
  }

  function costDifference(left, right) {
    const decimal = /^\d+(\.\d+)?$/;
    if (!decimal.test(String(left)) || !decimal.test(String(right))) return signedNumber(Number(right) - Number(left), 8) + " USD";
    const scale = Math.max(...[left, right].map(value => (String(value).split(".")[1] ?? "").length));
    const integer = value => {
      const [whole, fraction = ""] = String(value).split(".");
      return BigInt(whole + fraction.padEnd(scale, "0"));
    };
    const difference = integer(right) - integer(left);
    const digits = (difference < 0n ? -difference : difference).toString().padStart(scale + 1, "0");
    const fraction = scale ? digits.slice(-scale).replace(/0+$/, "") : "";
    return (difference > 0n ? "+" : difference < 0n ? "−" : "") + "USD " + digits.slice(0, digits.length - scale) + (fraction ? "." + fraction : "");
  }

  function armComparison(baseline, candidate) {
    const measures = [
      ["Quality (cases passed)", "quality", "share", true], ["Reliability (valid output)", "reliability", "share", true],
      ["Total tokens, all cases", "total_tokens", "count", false],
      ...(number(baseline?.input_tokens) !== null && number(candidate?.input_tokens) !== null ? [
        ["Input tokens, all cases", "input_tokens", "count", false], ["Output tokens, all cases", "output_tokens", "count", false],
      ] : []),
      ["Total cost, all cases", "cost_usd", "money", false],
      ["Mean latency per case", "latency_ms", "latency", false],
    ];
    const format = (kind, value) => number(value) === null ? "Not observed" : kind === "share" ? percent(value) :
      kind === "money" ? money(value) : kind === "latency" ? latency(value) : Number(value).toLocaleString();
    const rows = measures.map(([label, key, kind, higher]) => {
      const left = number(baseline?.[key]);
      const right = number(candidate?.[key]);
      if (left === null || right === null) return [label, format(kind, baseline?.[key]), format(kind, candidate?.[key]), "Not available", "Not available", "Not comparable"];
      const delta = right - left;
      const absolute = kind === "share" ? signedNumber(delta * 100, 1) + " percentage points" :
        kind === "money" ? costDifference(baseline[key], candidate[key]) :
        kind === "latency" ? signedNumber(delta, 3) + " ms" : signedNumber(delta, 0) + " tokens";
      const relative = left === 0 ? (right === 0 ? "0%" : "Not defined (baseline is 0)") : signedNumber(delta / Math.abs(left) * 100, 1) + "%";
      return [label, format(kind, baseline[key]), format(kind, candidate[key]), absolute, relative,
        delta === 0 ? "Same" : (delta > 0) === higher ? "Better" : "Worse"];
    });
    rows.push(["Cases observed", baseline.observed + " of " + baseline.planned, candidate.observed + " of " + candidate.planned,
      "Not applicable", "Not applicable", baseline.observed === baseline.planned && candidate.observed === candidate.planned ? "Complete" : "Incomplete"]);
    return table(["Measure", "Baseline", "Recommended candidate", "Absolute difference", "Relative difference", "Direction"], rows, "");
  }

  // A metric-aware headline. It states what the measurements show (accuracy
  // first, then efficiency) on the strongest available evidence: held-out
  // cases when reported, otherwise development cases. A policy outcome such as
  // "supported" is never presented as proof that accuracy was preserved.
  function outcomeHeadline(report, baseline, candidateArm, held) {
    if (report.recommendation === "preserve-baseline") return ["Baseline preserved · no candidate ranked above it", ""];
    if (!candidateArm) return ["No recommendation · the evidence did not support one", "warn"];
    if (held?.outcome === "inconclusive") return ["Held-out evidence inconclusive", "warn"];
    const heldMeasured = held && number(held.baseline_quality) !== null && number(held.candidate_quality) !== null;
    const scope = heldMeasured ? "held-out" : "development";
    const [before, after] = heldMeasured ? [held.baseline_quality, held.candidate_quality] : [baseline.quality, candidateArm.quality];
    const [tokensBefore, tokensAfter] = heldMeasured && number(held.baseline_total_tokens) !== null && number(held.candidate_total_tokens) !== null ?
      [held.baseline_total_tokens, held.candidate_total_tokens] : [baseline.total_tokens, candidateArm.total_tokens];
    const fewer = number(tokensBefore) !== null && number(tokensAfter) !== null && Number(tokensAfter) < Number(tokensBefore);
    if (number(before) === null || number(after) === null) {
      if (held) return [held.outcome === "supported" ? "Held-out evaluation supported the candidate" : "Held-out evaluation did not support the candidate", held.outcome === "supported" ? "good" : "warn"];
      return ["Recommended on development cases", "good"];
    }
    const delta = Number(after) - Number(before);
    const label = delta > 0 ? "Higher " + scope + " accuracy" + (fewer ? " with fewer tokens" : "") :
      delta === 0 ? "Equal " + scope + " accuracy" + (fewer ? " with fewer tokens" : "") :
      "Lower " + scope + " accuracy" + (fewer ? "; fewer tokens" : "") + " · review the trade-off";
    const pending = !held ? " · held-out not yet evaluated" : held.outcome === "rejected" ? " · held-out did not support it" : "";
    return [label + pending, delta < 0 || held?.outcome === "rejected" ? "warn" : "good"];
  }

  // Executive summary: what was tested, what changed, whether it improved,
  // trade-offs, held-out status and the next step. Every statement is read
  // from the verified report, its frozen plan or the derived diagnosis.
  function optimizationSummary(report, diagnosis, plan) {
    const recommended = report.candidates.find(row => row.candidate.candidate_id === report.recommended_candidate_id);
    const evaluatedCount = report.candidates.filter(row => row.evaluation).length;
    const baseline = report.baseline;
    const objective = plan?.draft?.objective;
    const baselineRef = plan?.draft?.baseline ? versioned(plan.draft.baseline.strategy_id, plan.draft.baseline.version) : "the baseline";
    const tested = (objective ? "Objective: “" + objective + "”. " : "") + "Baseline " + baselineRef + " on " + baseline.planned +
      " development case" + (baseline.planned === 1 ? "" : "s") + "; " + report.candidates.length + " candidate" + (report.candidates.length === 1 ? "" : "s") +
      " generated, " + evaluatedCount + " evaluated." + (plan?.suite ? " Cases: " + datasetOriginText(plan.suite.provenance, plan.suite.source) + "." : "");
    const changed = recommended ? (optimizationOperationLabels[recommended.candidate.operation] ?? "Registered alternative") +
      (recommended.candidate.rationale ? ": " + recommended.candidate.rationale : "") : "Nothing adopted. The baseline stays as it is.";
    const candidateArm = recommended?.evaluation;
    const qualityText = arm => number(arm?.quality) === null ? "not observed" : percent(arm.quality);
    const improved = candidateArm ? "Accuracy " + qualityText(baseline) + " → " + qualityText(candidateArm) + " and reliability " +
      (number(baseline.reliability) === null ? "not observed" : percent(baseline.reliability)) + " → " + (number(candidateArm.reliability) === null ? "not observed" : percent(candidateArm.reliability)) +
      " on development cases." : report.recommendation === "preserve-baseline" ? "No: no candidate ranked above the baseline (" + reasonText(report.selection.reason) + ")." :
      "Not determined: " + reasonText(report.selection.reason) + ".";
    const tradeOffs = candidateArm ? comparedMeasures.filter(([, key, kind]) => kind !== "share").flatMap(([label, key, kind, higher]) => {
      const left = number(baseline[key]);
      const right = number(candidateArm[key]);
      if (left === null || right === null) return [];
      const change = measureChange(kind, left, right, higher);
      return change.direction === "same" ? [] : [label.toLowerCase() + " " + change.text + " (" + change.direction + ")"];
    }) : [];
    const held = diagnosis?.held_out?.find(row => row.candidate_id === report.recommended_candidate_id) ?? diagnosis?.held_out?.[0];
    const heldText = !recommended ? "Not applicable: held-out evaluation needs a recommended candidate." :
      held ? "Independent held-out evaluation " + held.evaluation_id + ": " + ({supported: "supported", rejected: "not supported", inconclusive: "inconclusive"}[held.outcome] ?? held.outcome) + "." +
        (number(held.baseline_quality) !== null && number(held.candidate_quality) !== null ?
          " Accuracy " + percent(held.baseline_quality) + " → " + percent(held.candidate_quality) + " on held-out cases." : "") +
        (held.outcome === "supported" ? " Supported is a selection-policy outcome on these cases, not a statistical test of non-inferiority." : "") :
      "Not yet evaluated. Development results alone do not confirm the candidate.";
    const next = diagnosis?.next_steps?.[0] ?? (recommended ? "Approve a separate held-out evaluation of the candidate." :
      "Review the reasons below and prepare a new optimization with a different objective or operations.");
    const [label, tone] = outcomeHeadline(report, baseline, candidateArm, recommended ? held : null);
    return append(element("section", null, "executive-summary"),
      headline(element("span", label, ("badge " + tone).trim()),
        element("span", evidenceLabels[report.evidence] + " · development evidence")),
      append(element("dl", null, "summary-grid"),
        ...[["What was tested", tested], ["What changed", changed], ["Did it improve?", improved],
          ["Trade-offs", tradeOffs.length ? tradeOffs.join("; ") + "." : candidateArm ? "No measured trade-off." : "Not applicable."],
          ["Held-out status", heldText], ["Next step", next]].map(([term, text]) => append(element("div"), element("dt", term), element("dd", text)))),
      ...(candidateArm ? [compareBars(baseline, candidateArm, "Recommended candidate")] : []));
  }

  function renderOptimizationReport(ctx, optimizationId, report, diagnosis = null, plan = null) {
    const recommendation = {
      recommend: "Recommend candidate " + report.recommended_candidate_id + " for independent held-out evaluation",
      "preserve-baseline": "Preserve the baseline; no candidate ranked above it",
      abstain: "Abstain; the evidence does not support a recommendation",
    }[report.recommendation];
    const recommended = report.candidates.find(row => row.candidate.candidate_id === report.recommended_candidate_id);
    const planned = report.baseline.planned;
    const outcome = row => row.candidate.candidate_id === report.recommended_candidate_id ? element("span", "recommended", "badge good") :
      row.candidate.accepted ? element("span", "evaluated", "badge") : badge("rejected");
    const rows = report.candidates.map(row => [
      row.candidate.candidate_id, row.candidate.iteration,
      optimizationOperationLabels[row.candidate.operation] ?? "Invalid proposal", outcome(row),
      ...armRow("", row.evaluation).slice(1),
      row.candidate.candidate_id === report.recommended_candidate_id ? "Recommended" :
        (row.eligibility_reasons ?? []).map(reasonText).join("; ") || "None recorded",
    ]);
    const details = report.candidates.map(row => append(element("details", null, "drawer"),
      element("summary", row.candidate.candidate_id + " provenance"),
      metadata([
        ["Parent strategy", row.candidate.parent ? versioned(row.candidate.parent.strategy_id, row.candidate.parent.version) : ""],
        ["Registered alternative", row.candidate.registered ? versioned(row.candidate.registered.strategy_id, row.candidate.registered.version) : ""],
        ["Generator", versioned(row.generation.generator.strategy_id, row.generation.generator.version)],
        ["Generation model", row.generation.generator_model.model.identity],
        ["Generation protocol", row.generation.protocol], ["Generation input digest", row.generation.input_sha256],
        ["Generation cost", money(row.generation.observation.cost_usd)], ["Rationale", row.candidate.rationale],
        ["Validation", row.candidate.accepted ? "Accepted" : (row.candidate.validation_reasons ?? []).map(reasonText).join("; ")],
      ]), row.candidate.provider ? jsonViewer({system_prompt: row.candidate.provider.system_prompt,
        max_output_tokens: row.candidate.provider.max_output_tokens, reasoning_effort: row.candidate.provider.reasoning_effort}) : element("span")));
    const children = [
      evidenceNotice(report.evidence),
      optimizationSummary(report, diagnosis, plan),
      append(element("p", null, "report-outcome"), element("strong", recommendation), element("span", " · " + reasonText(report.selection.reason))),
      ...(diagnosis ? [renderDiagnosis(diagnosis)] : []),
      metadata([
        ["Evidence", evidenceLabels[report.evidence]], ["Scope", "Development evidence only"],
        ["Stopping condition", optimizationStops[report.stopping_reason]], ["Completed iterations", report.iterations_completed],
        ["Accounted cost", money(report.usage.accounted_cost_usd)], ["Remaining budget", money(report.usage.remaining_cost_usd)],
        ["Requests", report.usage.requests + " (" + report.usage.model_calls + " model calls)"], ["Deployment", "Not performed; no automatic promotion"],
      ]),
      element("h3", recommended?.evaluation ? "Baseline versus recommended candidate" : "Baseline"),
      ...(recommended?.evaluation ? [armComparison(report.baseline, recommended.evaluation)] :
        [table(["Configuration", "Quality", "Reliability", "Total tokens", "Total cost", "Mean latency"], [armRow("Baseline", report.baseline)], "")]),
      element("p", "Quality is the share of development cases the evaluator accepted and reliability the share with a valid structured output. Cost and tokens are totals over all " +
        planned + " development cases; latency is the mean per case. With " + planned + " cases, one case changes quality by " +
        signedNumber(100 / Math.max(planned, 1), 1).replace("+", "") + " percentage points, so differences are indicative only and carry no statistical significance. " + (report.baseline.input_tokens === undefined || report.baseline.input_tokens === null ?
        "Input and output tokens are not recorded separately in this report format." :
        "Input and output tokens come from verified provider receipts.") + " Latency is measured; it is never a timeout.", "subhead"),
      element("h3", "Candidates"),
      table(["Candidate", "Iteration", "Operation", "Outcome", "Quality", "Reliability", "Total tokens", "Total cost", "Mean latency", "Reasons"],
        rows, "No candidates were generated."),
      ...details,
      element("h3", "Limitations"), list(report.limitations.map(reasonText), "None recorded."),
      append(element("details", null, "drawer"), element("summary", "Provenance"), metadata([
        ["Plan digest", report.plan_sha256], ["Baseline selection digest", report.baseline.selection_id],
        ["Baseline receipts", report.baseline.receipts.length], ["Optimization ID", optimizationId],
      ])),
    ];
    if (report.recommendation === "recommend" && report.recommended_candidate_id) {
      children.push(element("p", "Next: confirm the recommendation on independent held-out cases. Held-out evaluation needs its own approval and budget.", "next-step"),
        providerHoldoutPanel(ctx, optimizationId, report), researchPlaygroundPanel(ctx, optimizationId, report));
    } else {
      children.push(element("p", "Next: held-out evaluation is available only for a recommended candidate. Review the reasons and suggested next steps above. Keep the quality and reliability gates and the held-out cases unchanged; a new optimization may use a different objective or operations.", "next-step"));
    }
    return panel("Optimization report", ...children);
  }

  function providerHoldoutPanel(ctx, optimizationId, report) {
    const status = liveStatus();
    const output = element("div");
    const host = element("div");
    const load = button("Prepare independent held-out evaluation", async () => {
      load.disabled = true;
      try {
        const [datasets, evaluators] = await Promise.all([
          api(evidenceAssetPath + "datasets", ctx.query, ctx), api(evidenceAssetPath + "evaluators", ctx.query, ctx),
        ]);
        const revisions = async (kind, items) => (await Promise.all(items.map(item =>
          api(evidenceAssetPath + kind + "/" + encodeURIComponent(item.asset_id) + "/revisions", ctx.query, ctx)))).flat();
        const [dataRevisions, evaluatorRevisions] = await Promise.all([revisions("datasets", datasets), revisions("evaluators", evaluators)]);
        if (ctx.signal.aborted) return;
        const independent = dataRevisions.filter(row => row.definition.cases?.some(item => item.split === "evaluation"));
        const dataset = select(independent, "Choose a published dataset with evaluation cases", row => versioned(row.ref.identity, row.ref.revision));
        dataset.id = "holdout-dataset";
        const evaluator = select(evaluatorRevisions, "Choose a published evaluator revision", row => versioned(row.ref.identity, row.ref.revision) + " · " + row.definition.method);
        evaluator.id = "holdout-evaluator";
        const requests = numberInput(20, "1", "1");
        requests.id = "holdout-max-requests";
        const cost = element("input");
        cost.id = "holdout-max-cost";
        cost.value = "0.50";
        const run = button("Preflight held-out evaluation", async () => {
          output.replaceChildren();
          const data = selectValue(dataset, independent);
          const scoring = selectValue(evaluator, evaluatorRevisions);
          if (!data || !scoring) return showStatus(status, "Choose the dataset and evaluator revisions.", true);
          const proposed = {
            evaluation_id: "held-out-" + crypto.randomUUID(), project_id: ctx.project.project_id,
            optimization_id: optimizationId, candidate_id: report.recommended_candidate_id,
            dataset: data.ref, evaluator: scoring.ref, repetitions: 1, minimum_improvement: 0,
            max_requests: Number.parseInt(requests.value, 10), max_cost_usd: cost.value.trim(),
            deadline: new Date(Date.now() + 30 * 60 * 1000).toISOString(),
          };
          try {
            const prepared = await api("/v1/provider-holdouts/preflight", {}, {...ctx, method: "POST", body: proposed});
            if (ctx.signal.aborted) return;
            const plan = prepared.plan;
            output.append(metadata([
              ["Plan digest", prepared.plan_sha256], ["Frozen candidate", plan.candidate.candidate_id],
              ["Baseline", versioned(plan.baseline.strategy_id, plan.baseline.version)],
              ["Evaluation cases", plan.case_ids.length], ["Paired requests", plan.attempts.length],
              ["Reservation", money(plan.reservation_usd)], ["Independence", plan.independence === "first-use" ? "First use of this dataset" : "Dataset used before; not independent validation"],
              ["Dataset digest", plan.dataset_sha256], ["Evaluator digest", plan.evaluator_sha256],
            ]));
            if (!isOwner()) return output.append(empty("An owner must separately approve held-out evaluation."));
            const approve = button("Separately approve held-out evaluation", async () => {
              if (!window.confirm("Separately approve this independent held-out evaluation and its displayed limits?")) return;
              approve.disabled = true;
              try {
                await api("/v1/provider-holdouts/freeze", {}, {...ctx, method: "POST", body: {draft: proposed, plan_sha256: prepared.plan_sha256}});
                await api("/v1/provider-holdouts/" + encodeURIComponent(proposed.evaluation_id) + "/approve", ctx.query, {...ctx, method: "POST", body: {
                  approval_id: "held-out-approval-" + crypto.randomUUID(), plan_sha256: prepared.plan_sha256,
                  max_requests: plan.attempts.length, max_cost_usd: plan.reservation_usd, expires_at: proposed.deadline,
                }});
                approve.textContent = "Held-out evaluation queued";
                const show = button("Show held-out report", async () => {
                  try {
                    const value = await api("/v1/provider-holdouts/" + encodeURIComponent(proposed.evaluation_id) + "/report",
                      {project_id: ctx.project.project_id}, ctx);
                    output.append(renderHoldoutReport(value));
                    show.disabled = true;
                  } catch (error) {
                    showStatus(status, optimizationError(error), true);
                  }
                });
                output.append(show);
                showStatus(status, "Held-out evaluation queued · " + proposed.evaluation_id);
              } catch (error) {
                approve.disabled = false;
                showStatus(status, optimizationError(error), true);
              }
            }, "button primary");
            output.append(append(element("div", null, "actions"), approve));
          } catch (error) {
            if (!ctx.signal.aborted) showStatus(status, optimizationError(error), true);
          }
        });
        host.replaceChildren(append(element("div", null, "fields guided-fields"), field("Held-out dataset", dataset),
          field("Evaluator revision", evaluator), field("Maximum requests", requests), field("Maximum cost in USD", cost)),
          append(element("div", null, "actions"), run));
      } catch (error) {
        load.disabled = false;
        if (!ctx.signal.aborted) showStatus(status, optimizationError(error), true);
      }
    });
    return panel("Independent held-out evaluation",
      element("p", "Requires separate approval. The generator never receives held-out cases, and held-out results never feed generation.", "subhead"),
      load, host, status, output);
  }

  function renderHoldoutReport(report) {
    const outcome = {supported: "Supported", rejected: "Rejected", inconclusive: "Inconclusive"}[report.outcome];
    return panel("Held-out report", element("p", "Supported means the candidate ranked at or above the baseline under the selection policy on these cases. It is not a statistical test of non-inferiority; small samples support no such claim.", "subhead"), metadata([
      ["Outcome", badge(outcome)], ["Evidence", evidenceLabels[report.evidence]], ["Scope", "Independent held-out evaluation"],
      ["Independence", report.independence === "first-use" ? "First use of this dataset" : "Dataset used before; not independent validation"],
      ["Improvements", report.improvements], ["Regressions", report.regressions], ["Ties", report.ties],
      ["Quality difference", report.quality_delta === null ? "Not available; evidence is incomplete" :
        signedNumber(report.quality_delta * 100, 1) + " percentage points (candidate minus baseline)"],
      ["Reasons", report.reasons.map(reasonText).join("; ")], ["Deployment", "Not performed; no automatic promotion"],
    ]), evidenceNotice(report.evidence), table(["Arm", "Quality", "Reliability", "Total tokens", "Total cost", "Mean latency", "Coverage"], [
      armRow("Baseline", report.baseline, [percent(report.baseline.coverage)]),
      armRow("Candidate", report.candidate, [percent(report.candidate.coverage)]),
    ], ""), element("h3", "Limitations"), list(report.limitations.map(reasonText), "None recorded."));
  }

  function researchPlaygroundPanel(ctx, optimizationId, report) {
    const text = editor("", 3);
    text.id = "research-playground-input";
    text.maxLength = 32768;
    const status = liveStatus();
    const output = element("div");
    const confirm = element("input");
    confirm.type = "checkbox";
    confirm.id = "research-playground-confirm";
    let reviewed = null;
    const execute = button("Execute research candidate", async () => {
      if (!reviewed || !confirm.checked) return showStatus(status, "Review the preview and confirm execution first.", true);
      execute.disabled = true;
      try {
        const value = await api("/v1/research-playground/execute", {}, {...ctx, method: "POST", body: {
          draft: reviewed.draft, preview_sha256: reviewed.preview_sha256, confirm_execution: true,
          max_cost_usd: reviewed.reservation_usd,
        }});
        const observed = value.receipt.observation;
        output.append(metadata([
          ["Status", badge(observed.status)], ["Structured output", value.output === null ? "Not available" : jsonViewer(value.output)],
          ["Tokens", observed.total_tokens], ["Cost", money(observed.cost_usd)], ["Latency", latency(observed.latency_ms)],
          ["Receipt digest", value.receipt_sha256], ["Runtime promotion", "Not available from the research playground"],
        ]));
      } catch (error) {
        showStatus(status, optimizationError(error), true);
      } finally {
        reviewed = null;
        confirm.checked = false;
      }
    });
    execute.disabled = !isOwner();
    const preview = button("Preview research execution", async () => {
      output.replaceChildren();
      reviewed = null;
      try {
        const value = await api("/v1/research-playground/preview", {}, {...ctx, method: "POST", body: {
          project_id: ctx.project.project_id, optimization_id: optimizationId, target: "candidate",
          candidate_id: report.recommended_candidate_id, request_id: "playground-" + crypto.randomUUID(),
          text: text.value, deadline: new Date(Date.now() + 10 * 60 * 1000).toISOString(),
        }});
        reviewed = value;
        output.append(metadata([
          ["Candidate", versioned(value.strategy.strategy_id, value.strategy.version)], ["Model", value.model],
          ["Output contract", value.output_contract], ["Reservation", money(value.reservation_usd)],
          ["Evidence", evidenceLabels[value.evidence]], ["Preview digest", value.preview_sha256],
        ]), jsonViewer({system_prompt: value.system_prompt, max_output_tokens: value.max_output_tokens}));
        execute.disabled = !isOwner();
        showStatus(status, "Review the exact candidate and reservation, then confirm.");
      } catch (error) {
        showStatus(status, optimizationError(error), true);
      }
    });
    return panel("Research playground",
      element("p", "Runs the exact recommended candidate under research authorization. It never changes runtime eligibility or deployment.", "subhead"),
      field("Input", text), append(element("div", null, "actions"), preview), checkField("I confirm this research execution and its reservation", confirm),
      append(element("div", null, "actions"), execute), status, output);
  }

  // "Start a research project": one resumable journey from an empty workspace
  // to a study or optimizer run. Progress is derived from server records; the
  // browser keeps only non-secret choices (never credentials) to resume.
  const setupStorageKey = "aolab-research-setup";
  const setupRefs = {
    baseline: {strategy_id: "baseline", version: "v1"},
    candidate: {strategy_id: "candidate", version: "v1"},
    generator: {strategy_id: "generator", version: "v1"},
  };
  const setupSteps = [
    ["project", "Name the project and research question"],
    ["model", "Choose the model and project budget"],
    ["provider", "Connect the provider and verify the model"],
    ["baseline", "Register the baseline strategy"],
    ["candidate", "Register a candidate strategy"],
    ["generator", "Register the optimizer generator"],
    ["dataset", "Add development and held-out cases"],
    ["evaluator", "Choose, preview and publish the evaluator"],
    ["task", "Register the evaluated task"],
    ["suite", "Link the development suite"],
    ["generation", "Register the candidate-generation task"],
    ["handoff", "Run a study or the optimizer"],
  ];
  function readSetupDraft() {
    try {
      const value = JSON.parse(localStorage.getItem(setupStorageKey) ?? "{}");
      return value && typeof value === "object" && !Array.isArray(value) ? value : {};
    } catch { return {}; }
  }
  function writeSetupDraft(value) {
    // Only identifiers and choices: the API key is never part of this object.
    const {projectId, question, family, provider, model, maxRequests, cost, timeout, datasetId, evaluatorId} = value;
    try {
      localStorage.setItem(setupStorageKey, JSON.stringify({projectId, question, family, provider, model, maxRequests, cost, timeout, datasetId, evaluatorId}));
    } catch {
      // The journey still works for this page; it just cannot resume after a reload.
    }
  }

  async function inspectSetup(ctx, draft) {
    const facts = {project: null, connection: null, choices: [], strategies: [], dataset: null, evaluator: null,
      task: null, suite: null, suiteTask: null, generation: null, schema: null, connections: []};
    facts.project = state.projects.find(row => row.project_id === draft.projectId && row.version === 1) ?? null;
    if (!facts.project) return facts;
    const project = facts.project;
    const pctx = {project, query: scopeParams(project), signal: ctx.signal};
    const asset = (kind, id) => id ? api("/v1/research-assets/evidence/" + kind + "/" + encodeURIComponent(id) + "/revisions", pctx.query, ctx) : [];
    const [connections, strategies, datasets, evaluators, tasks, suites, schema] = await Promise.all([
      api("/v1/provider-connections", {}, ctx).catch(error => { if (error.status === 401) throw error; return []; }),
      allPages("/v1/strategies", pctx.query, ctx),
      asset("datasets", draft.datasetId), asset("evaluators", draft.evaluatorId),
      allPages("/v1/tasks", pctx.query, ctx),
      api("/v1/research-assets/study-suites", pctx.query, ctx),
      api("/v1/optimization-proposal-schema", {}, ctx).catch(error => { if (error.status === 401) throw error; return null; }),
    ]);
    facts.connections = [...new Map(connections.map(row => [row.ref.identity, row])).values()];
    facts.connection = facts.connections.find(row => row.enabled && row.provider === draft.provider &&
      row.projects.includes(project.project_id) && row.allowed_models.includes(draft.model)) ?? null;
    facts.choices = facts.connection ? (await providerStrategyChoices(pctx).catch(error => { if (error.status === 401) throw error; return []; }))
      .filter(choice => choice.model.requested_model === draft.model) : [];
    facts.strategies = strategies;
    facts.schema = schema;
    facts.dataset = datasets.at(-1) ?? null;
    facts.evaluator = evaluators.at(-1) ?? null;
    const family = project.task_families.find(item => item !== "candidate-generation") ?? draft.family;
    facts.task = tasks.find(row => row.scope.task_id === family && row.scope.task_version === 1) ?? null;
    facts.suite = suites.find(row => row.scope.task_id === family && row.dataset.identity === facts.dataset?.ref.identity &&
      row.evaluator.identity === facts.evaluator?.ref.identity) ?? null;
    facts.suiteTask = facts.suite ? tasks.find(row => row.scope.task_id === family && row.scope.task_version === facts.suite.scope.task_version) ?? null : null;
    facts.generation = tasks.find(row => row.scope.task_id === family + "-generation" && row.output_contract_id === "provider-object-v1") ?? null;
    return facts;
  }

  function setupProgress(draft, facts) {
    const registered = ref => facts.strategies.some(row => row.registration.option.strategy_id === ref.strategy_id && row.registration.option.version === ref.version);
    const done = {
      project: Boolean(draft.projectId && draft.family) || Boolean(facts.project),
      model: Boolean(facts.project),
      provider: Boolean(facts.connection),
      baseline: registered(setupRefs.baseline),
      candidate: registered(setupRefs.candidate),
      generator: registered(setupRefs.generator),
      dataset: Boolean(facts.dataset),
      evaluator: Boolean(facts.evaluator),
      task: Boolean(facts.task),
      suite: Boolean(facts.suite && facts.suiteTask),
      generation: Boolean(facts.generation),
      handoff: false,
    };
    return {done, current: setupSteps.findIndex(([key]) => !done[key])};
  }

  async function loadSetup(ctx) {
    const target = byId("setup");
    if (!isOwner() || state.info.project_ids.length) {
      target.replaceChildren(panel("Start a research project", empty("Setting up a research project requires a global owner key.")));
      return;
    }
    const draft = readSetupDraft();
    const facts = await inspectSetup(ctx, draft);
    if (ctx.signal.aborted) return;
    const {done, current} = setupProgress(draft, facts);
    let step = current;
    const status = liveStatus();
    const list = element("ol", null, "journey-steps");
    list.setAttribute("aria-label", "Research project setup progress");
    const body = element("div");
    const project = facts.project;
    const pctx = project ? {project, query: scopeParams(project), signal: ctx.signal} : null;
    const family = project?.task_families.find(item => item !== "candidate-generation") ?? draft.family ?? "";
    async function refresh(message = "") {
      writeSetupDraft(draft);
      await render();
      const view = byId("setup");
      if (message) showStatus(view.querySelector(".panel > [role=status]") ?? status, message);
      // Bring the next step into view; the progress list stays above it.
      view.querySelector(".panel > div > h3")?.focus();
    }
    function save(changes) { Object.assign(draft, changes); writeSetupDraft(draft); }
    function heading(text) {
      const node = element("h3", text);
      node.tabIndex = -1;
      return node;
    }
    function textInput(value, settings = {}) {
      const control = element("input");
      Object.assign(control, {type: "text", autocomplete: "off", spellcheck: false, ...settings});
      control.value = value ?? "";
      return control;
    }
    async function guarded(action, control) {
      showStatus(status);
      if (control) control.disabled = true;
      try { await action(); }
      catch (error) {
        if (ctx.signal.aborted) return;
        if (error.status === 401) return reportError(error);
        showStatus(status, errorMessage(error), true);
      } finally { if (control) control.disabled = false; }
    }
    function show(index) {
      step = index;
      draw();
      body.querySelector("h3")?.focus({preventScroll: true});
    }
    // Compact progress; the full checklist stays one click away.
    const progress = element("div", null, "progress-compact");
    const checklist = append(element("details", null, "drawer checklist"), element("summary", "All " + setupSteps.length + " steps"), list);
    function draw() {
      const completed = setupSteps.filter(([key]) => done[key]).length;
      const track = element("div", null, "progress-track");
      track.setAttribute("role", "progressbar");
      track.setAttribute("aria-label", "Setup progress");
      track.setAttribute("aria-valuemin", "0");
      track.setAttribute("aria-valuemax", String(setupSteps.length));
      track.setAttribute("aria-valuenow", String(completed));
      track.setAttribute("aria-valuetext", completed + " of " + setupSteps.length + " steps complete");
      track.append(...setupSteps.map(([key], index) => element("span", null, done[key] ? "done" : index === step ? "current" : "")));
      progress.replaceChildren(append(element("p", null, "progress-line"), element("strong", "Step " + (step + 1) + " of " + setupSteps.length + ": " + setupSteps[step][1]),
        element("span", completed + " of " + setupSteps.length + " complete", "muted")), track);
      list.replaceChildren(...setupSteps.map(([key, label], index) => {
        const reachable = index <= current || done[key];
        const item = append(element("li"), element("span", String(index + 1), "step-index"), element("span", label, "step-name"),
          element("span", done[key] ? "Complete" : index === current ? "Next" : "Waiting", "badge" + (done[key] ? " good" : "")));
        if (index === step) item.setAttribute("aria-current", "step");
        if (reachable && index !== step) item.append(button(done[key] ? "Review" : "Open", () => show(index)));
        return item;
      }));
      body.replaceChildren();
      showStatus(status);
      const [key, label] = setupSteps[step];
      body.append(heading((step + 1) + ". " + label));
      (renderers[key] ?? (() => {}))();
    }
    const nextButton = (label, action) => {
      const control = button(label, () => void guarded(() => action(control), control), "button primary");
      return control;
    };
    function locked(message) { body.append(element("p", message, "notice")); }

    const renderers = {
      project() {
        const id = textInput(draft.projectId, {maxLength: 90});
        const question = textInput(draft.question, {maxLength: 500});
        const familyInput = textInput(draft.family || "answer", {maxLength: 60});
        if (project) [id, familyInput].forEach(control => { control.disabled = true; });
        body.append(element("p", "A project groups the model, strategies, dataset and tasks for one research question. Identifiers are permanent; the question is kept only in this browser to prefill the optimizer objective.", "subhead"),
          append(element("div", null, "wizard-grid"), field("Project ID", id), field("Task family", familyInput)),
          field("Research question", question),
          append(element("div", null, "actions"), nextButton("Continue", async () => {
            const projectId = id.value.trim();
            const familyId = familyInput.value.trim();
            if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(projectId)) return showStatus(status, "Project ID: use letters, digits, dots, dashes or underscores, starting with a letter or digit.", true);
            if (!project && state.projects.some(row => row.project_id === projectId)) return showStatus(status, "Project ID: " + projectId + " already exists. Choose another ID; existing projects are never changed here.", true);
            if (!/^[a-z0-9][a-z0-9-]{0,59}$/.test(familyId) || familyId === "candidate-generation") return showStatus(status, "Task family: use lowercase letters, digits and dashes, for example answer. candidate-generation is reserved.", true);
            if (!question.value.trim()) return showStatus(status, "Research question: describe what you want to learn.", true);
            save({projectId, family: familyId, question: question.value.trim()});
            show(1);
          }), button("Start over", () => {
            if (!window.confirm("Forget this browser's setup progress? Registered records are kept.")) return;
            try { localStorage.removeItem(setupStorageKey); } catch { /* nothing stored */ }
            void render();
          })));
      },
      model() {
        if (project) {
          body.append(metadata([["Project", versioned(project.project_id, project.version)],
            ["Model", project.allowed_models.map(row => row.provider_id + " / " + row.model_id).join(", ")],
            ["Request limit", project.limits.max_requests.toLocaleString()], ["Cost limit", money(project.limits.max_cost_usd)],
            ["Call timeout", project.limits.call_timeout_seconds + " seconds"]]));
          return locked("The project revision is registered and immutable. Continue with the provider.");
        }
        if (!draft.projectId) return locked("Complete step 1 first.");
        const provider = select(providerKinds, "Choose a provider");
        provider.value = String(providerKinds.indexOf(draft.provider ?? "mistral"));
        const model = textInput(draft.model, {maxLength: 200});
        const presetButtons = providerPresets.map(preset => button("Use " + preset.name + (preset.lifecycle?.state === "deprecated" ? " (deprecated)" : ""), () => {
          provider.value = String(providerKinds.indexOf(preset.provider));
          model.value = preset.model;
        }));
        const requests = wholeField("Project request limit", {value: draft.maxRequests ?? "", unit: "requests", min: 1});
        const cost = decimalField("Project cost limit", {value: draft.cost ?? "", unit: "USD", placeholder: "0.50"});
        const timeout = wholeField("Call timeout", {value: draft.timeout ?? "20", unit: "seconds", min: 1, max: 120});
        body.append(element("p", "Name the exact model snapshot the project may use. Discovery in the next step must list this exact identity.", "subhead"),
          append(element("div", null, "wizard-grid"), field("Provider", provider), field("Exact model identity", model)),
          ...(presetButtons.length ? [append(element("div", null, "control-presets"), ...presetButtons)] : []),
          append(element("div", null, "wizard-grid"), requests.node, cost.node, timeout.node),
          element("p", "The call timeout is the longest the host waits for one response. It is a deadline, not a latency measurement.", "field-hint"),
          append(element("div", null, "actions"), button("Previous", () => show(0)), nextButton("Register project", async () => {
            const chosenProvider = selectValue(provider, providerKinds);
            const problems = [];
            if (!chosenProvider) problems.push("Provider: choose one.");
            if (!/^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}$/.test(model.value.trim())) problems.push("Exact model identity: enter the snapshot identity, for example ministral-3b-2512.");
            if (!requests.value) problems.push("Project request limit: enter a whole number of at least 1.");
            if (!cost.value) problems.push("Project cost limit: enter a USD amount such as 0.50.");
            if (!timeout.value) problems.push("Call timeout: enter 1 to 120 seconds.");
            if (problems.length) return showStatus(status, problems.join(" "), true);
            save({provider: chosenProvider, model: model.value.trim(), maxRequests: requests.value, cost: cost.value, timeout: timeout.value});
            const definition = {
              project_id: draft.projectId, version: 1, task_families: [draft.family, "candidate-generation"],
              adapter_ids: ["provider-structured-text"], baseline: setupRefs.baseline,
              allowed_strategies: [setupRefs.baseline, setupRefs.candidate, setupRefs.generator],
              allowed_models: [{provider_id: draft.provider, model_id: draft.model}],
              limits: {max_requests: requests.value, max_cost_usd: cost.value, max_model_calls: requests.value, max_tool_calls: 0,
                call_timeout_seconds: timeout.value},
            };
            if (!window.confirm("Register project " + draft.projectId + " v1? Project revisions are immutable.")) return;
            const saved = await api("/v1/projects", {}, {...ctx, method: "POST", body: definition});
            await refreshProjects(saved, {signal: ctx.signal});
            await refresh("Registered " + versioned(saved.project_id, saved.version) + ".");
          })));
      },
      provider() {
        if (!project) return locked("Register the project first.");
        if (facts.connection) {
          body.append(connectionReview(facts.connection));
          return locked("An enabled connection permits " + draft.model + " for this project.");
        }
        const mismatch = facts.connections.find(row => row.projects.includes(project.project_id) && row.allowed_models.length && !row.allowed_models.includes(draft.model));
        body.append(element("p", "Store the provider API key in the host vault, discover models, verify " + draft.model +
          " against the provider's documentation and choose execution limits. On the last step, enable the connection: strategies can bind only an enabled connection.", "subhead"),
          ...(mismatch ? [element("p", "Connection " + mismatch.ref.identity + " permits " + mismatch.allowed_models.join(", ") + ", not " + draft.model + ". It cannot serve this project's model.", "notice error")] : []),
          providerSetup(pctx, facts.connections, async (finished) => {
            if (!finished.allowed_models.includes(draft.model)) {
              return showStatus(status, "The connection permits " + finished.allowed_models.join(", ") + ", but the project declares " + draft.model + ". Set up a connection for the declared model.", true);
            }
            if (!finished.enabled) return showStatus(status, "The connection was registered disabled. Select Enable this connection above, or open Providers & Models to register an enabled revision.", true);
            await refresh("Connection " + finished.ref.identity + " is ready.");
          }, () => navigate("providers"), {project: project.project_id, provider: draft.provider, finishLabel: "Continue to strategies", leaveLabel: "Open Providers & Models instead"}));
      },
      baseline() { strategyStep("baseline"); },
      candidate() { strategyStep("candidate"); },
      generator() { strategyStep("generator"); },
      dataset() {
        if (!project) return locked("Register the project first.");
        if (facts.dataset) {
          const cases = facts.dataset.definition.cases ?? [];
          body.append(metadata([["Dataset", versioned(facts.dataset.ref.identity, facts.dataset.ref.revision)],
            ["Development cases", cases.filter(row => row.split === "development").length],
            ["Held-out cases", cases.filter(row => row.split === "evaluation").length],
            ["Definition digest", element("span", facts.dataset.definition_sha256, "codes")]]));
          return locked("The dataset revision is published and immutable.");
        }
        const assetId = textInput(draft.datasetId || family + "-cases", {maxLength: 90});
        const title = textInput(family ? "Cases for " + family : "", {maxLength: 150});
        const modes = ["manual", "import"];
        const mode = select(modes, "Choose how to add cases", item => item === "manual" ? "Enter cases here" : "Import JSON, JSONL or CSV");
        mode.value = "0";
        const area = element("div");
        const rows = [];
        const rowBox = element("div", null, "dataset-rows");
        function addRow(input = "", expected = "", split = "development") {
          const inputControl = textInput(input, {maxLength: 4000});
          const expectedControl = textInput(expected, {maxLength: 1000});
          const splitControl = select(["development", "evaluation"], "Split", item => item === "development" ? "Development" : "Held-out");
          splitControl.value = split === "development" ? "0" : "1";
          const row = append(element("div", null, "wizard-grid dataset-row"), field("Input " + (rows.length + 1), inputControl),
            field("Expected answer " + (rows.length + 1), expectedControl), field("Split " + (rows.length + 1), splitControl));
          rows.push({inputControl, expectedControl, splitControl});
          rowBox.append(row);
        }
        const formats = ["json", "jsonl", "csv"];
        const format = select(formats, "Choose a format", item => item.toUpperCase());
        format.value = "0";
        const content = editor("", 8);
        content.addEventListener("input", () => {
          const guessed = detectFormat(content.value);
          if (guessed) format.value = String(formats.indexOf(guessed));
        });
        const file = element("input");
        file.type = "file";
        file.accept = ".json,.jsonl,.csv,application/json,text/csv";
        file.addEventListener("change", async () => {
          const chosen = file.files?.[0];
          if (!chosen) return;
          if (chosen.size > 900_000) return showStatus(status, "Import file: use a file under 900 KB.", true);
          content.value = await chosen.text();
          const extension = chosen.name.split(".").at(-1).toLowerCase();
          if (formats.includes(extension)) format.value = String(formats.indexOf(extension));
        });
        function showMode() {
          const manual = selectValue(mode, modes) === "manual";
          area.replaceChildren(...(manual ? [rowBox, button("Add case", () => addRow()),
            element("p", "Development cases are used by studies and the optimizer. Held-out cases are kept for independent evaluation and never reach the generator.", "field-hint")] : [
            append(element("div", null, "wizard-grid"), field("Format", format), field("File", file)), field("Content", content),
            element("p", "Each case needs case_id, split (development or evaluation), input and expected. CSV headers: case_id,split,input,expected, with JSON values in the input and expected cells.", "field-hint")]));
        }
        mode.addEventListener("change", showMode);
        addRow(); addRow(); addRow("", "", "evaluation");
        showMode();
        body.append(element("p", "Add at least one development case (up to 32 are used by a suite) and, for later independent evaluation, held-out cases. Inputs must be unique.", "subhead"),
          append(element("div", null, "wizard-grid"), field("Dataset ID", assetId), field("Dataset title", title), field("Entry", mode)), area,
          append(element("div", null, "actions"), nextButton("Save and publish dataset", async () => {
            const id = assetId.value.trim();
            if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(id)) return showStatus(status, "Dataset ID: use letters, digits, dots, dashes or underscores.", true);
            if (!title.value.trim()) return showStatus(status, "Dataset title: enter a title.", true);
            const drafts = await api("/v1/research-assets/evidence/datasets", pctx.query, ctx);
            const edit = drafts.find(row => row.asset_id === id)?.edit ?? 0;
            const route = "/v1/research-assets/evidence/datasets/" + encodeURIComponent(id);
            let saved;
            if (selectValue(mode, modes) === "manual") {
              const cases = rows.map((row, index) => ({case_id: "case-" + String(index + 1).padStart(3, "0"),
                split: selectValue(row.splitControl, ["development", "evaluation"]) ?? "development",
                input: row.inputControl.value.trim(), expected: row.expectedControl.value.trim()})).filter(row => row.input || row.expected);
              const incomplete = cases.findIndex(row => !row.input || !row.expected);
              if (incomplete >= 0) return showStatus(status, "Case " + (incomplete + 1) + ": enter both the input and the expected answer.", true);
              if (!cases.some(row => row.split === "development")) return showStatus(status, "Cases: add at least one development case.", true);
              if (new Set(cases.map(row => row.input)).size !== cases.length) return showStatus(status, "Cases: every input must be unique across splits.", true);
              saved = await api(route + "/draft", pctx.query, {...ctx, method: "PUT", body: {expected_edit: edit, definition: {title: title.value.trim(), cases}}});
            } else {
              if (!content.value.trim()) return showStatus(status, "Content: paste cases or choose a file.", true);
              try {
                saved = await api(route + "/import", pctx.query, {...ctx, method: "POST",
                  body: {format: selectValue(format, formats), expected_edit: edit, title: title.value.trim(), content: content.value}});
              } catch (error) {
                if (error.status !== 401 && error.issues?.length) return showStatus(status, errorMessage(error) + " What to fix: " + issueSentence(error.issues), true);
                throw error;
              }
            }
            const counts = saved.definition.cases.reduce((total, row) => ({...total, [row.split]: (total[row.split] ?? 0) + 1}), {});
            if (!counts.development) return showStatus(status, "The imported cases have no development split. Add at least one development case.", true);
            if (counts.development > 32) return showStatus(status, "A linked suite uses at most 32 development cases; this dataset has " + counts.development + ". Move some to the held-out split.", true);
            if (!window.confirm("Publish " + id + " with " + counts.development + " development and " + (counts.evaluation ?? 0) + " held-out cases? Published revisions are immutable.")) return;
            await api(route + "/publish", pctx.query, {...ctx, method: "POST", body: {expected_edit: saved.edit}});
            save({datasetId: id});
            await refresh("Published dataset " + id + ".");
          })));
      },
      evaluator() {
        if (!project) return locked("Register the project first.");
        if (!facts.dataset) return locked("Publish the dataset first.");
        if (facts.evaluator) {
          body.append(metadata([["Evaluator", versioned(facts.evaluator.ref.identity, facts.evaluator.ref.revision)],
            ["Method", facts.evaluator.definition.method], ["Definition digest", element("span", facts.evaluator.definition_sha256, "codes")]]));
          return locked("The evaluator revision is published and immutable.");
        }
        const assetId = textInput(draft.evaluatorId || family + "-evaluator", {maxLength: 90});
        const methods = ["exact-match", "normalized-string", "json-fields"];
        const method = select(methods, "Choose a comparison", item => ({
          "exact-match": "Exact match of the answer", "normalized-string": "Match ignoring case and spacing", "json-fields": "Match the answer field",
        })[item]);
        method.value = "1";
        const sample = (facts.dataset.definition.cases ?? []).find(row => row.split === "development");
        const actual = textInput(typeof sample?.expected === "string" ? sample.expected.toUpperCase() + " " : "", {maxLength: 1000});
        const expected = textInput(typeof sample?.expected === "string" ? sample.expected : "", {maxLength: 1000});
        const result = element("p", null, "notice");
        result.hidden = true;
        const definition = () => {
          const chosen = selectValue(method, methods) ?? "normalized-string";
          return {title: "Answer evaluation for " + family, method: chosen, fields: chosen === "json-fields" ? ["answer"] : []};
        };
        const answer = value => selectValue(method, methods) === "json-fields" ? {answer: value} : value;
        body.append(element("p", "Text answer tasks compare the model's answer with each expected answer. Preview a comparison before publishing.", "subhead"),
          append(element("div", null, "wizard-grid"), field("Evaluator ID", assetId), field("Comparison", method)),
          group("Preview", append(element("div", null, "wizard-grid"), field("Model answer", actual), field("Expected answer", expected)),
            button("Preview comparison", () => void guarded(async () => {
              const outcome = await api("/v1/research-assets/evaluator-preview", pctx.query, {...ctx, method: "POST",
                body: {definition: definition(), actual: answer(actual.value), expected: answer(expected.value)}});
              result.hidden = false;
              result.textContent = outcome.passed ? "Pass: this answer would be accepted." : "Fail: this answer would be rejected.";
            })), result),
          append(element("div", null, "actions"), nextButton("Publish evaluator", async () => {
            const id = assetId.value.trim();
            if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,89}$/.test(id)) return showStatus(status, "Evaluator ID: use letters, digits, dots, dashes or underscores.", true);
            const drafts = await api("/v1/research-assets/evidence/evaluators", pctx.query, ctx);
            const edit = drafts.find(row => row.asset_id === id)?.edit ?? 0;
            const route = "/v1/research-assets/evidence/evaluators/" + encodeURIComponent(id);
            if (!window.confirm("Publish evaluator " + id + "? Published revisions are immutable.")) return;
            const saved = await api(route + "/draft", pctx.query, {...ctx, method: "PUT", body: {expected_edit: edit, definition: definition()}});
            await api(route + "/publish", pctx.query, {...ctx, method: "POST", body: {expected_edit: saved.edit}});
            save({evaluatorId: id});
            await refresh("Published evaluator " + id + ".");
          })));
      },
      task() {
        if (!facts.dataset || !facts.evaluator) return locked("Publish the dataset and evaluator first.");
        const scope = {project_id: project.project_id, project_version: project.version, task_id: family, task_version: 1};
        const decision = {task_family: family, scope: project.project_id, dataset_id: facts.dataset.ref.identity,
          dataset_sha256: facts.dataset.definition_sha256, dataset_revision: String(facts.dataset.ref.revision),
          evaluator_sha256: facts.evaluator.definition_sha256};
        body.append(metadata([["Task", versioned(family, 1)], ["Contracts", "provider-text-v1 → provider-answer-v1 (text answer)"],
          ["Dataset", versioned(facts.dataset.ref.identity, facts.dataset.ref.revision)],
          ["Dataset digest", element("span", decision.dataset_sha256, "codes")],
          ["Evaluator digest", element("span", decision.evaluator_sha256, "codes")]]));
        if (facts.task) return locked("Task " + versioned(family, 1) + " is registered.");
        body.append(append(element("div", null, "actions"), nextButton("Register task", async () => {
          if (!window.confirm("Register task " + versioned(family, 1) + " with these published digests?")) return;
          await api("/v1/tasks", {}, {...ctx, method: "POST", body: {scope, input_contract_id: "provider-text-v1", output_contract_id: "provider-answer-v1", decision}});
          await refresh("Registered task " + versioned(family, 1) + ".");
        })));
      },
      suite() {
        if (!facts.task) return locked("Register the task first.");
        if (facts.suite) {
          body.append(metadata([["Suite", versioned(facts.suite.ref.identity, facts.suite.ref.revision)],
            ["Task revision", versioned(facts.suite.scope.task_id, facts.suite.scope.task_version)],
            ["Dataset", versioned(facts.suite.dataset.identity, facts.suite.dataset.revision)],
            ["Evaluator", versioned(facts.suite.evaluator.identity, facts.suite.evaluator.revision)]]));
          return locked("The development suite is linked. Studies and the optimizer use task " + versioned(family, facts.suite.scope.task_version) + ".");
        }
        const synthetic = element("input");
        synthetic.type = "checkbox";
        // The attestation follows the dataset's recorded origin, as in the Datasets view.
        const source = facts.dataset.definition.source ?? null;
        const attest = source ? [
          callout("Public labelled dataset: " + source.name + " · revision " + source.revision + " · " + source.license + ". " +
            (source.provider_transmission ? "Its declaration permits sending cases to the provider." : "Its declaration does not permit sending cases to a provider, so it cannot be linked."), [], source.provider_transmission ? "" : "warn"),
          checkField("I approve sending these development cases to the provider under the recorded source, license and data-use declaration", synthetic),
        ] : [checkField("The development split contains fictional fixtures", synthetic)];
        body.append(element("p", "Linking stages only the development cases into a suite and registers task " + versioned(family, 2) +
          " carrying the suite's digests. Held-out cases stay in the published dataset.", "subhead"),
          ...attest,
          append(element("div", null, "actions"), nextButton("Link suite", async () => {
            if (!synthetic.checked) return showStatus(status, source ? "Approve sending the declared public dataset's development cases to the provider." :
              "Confirm that the development split contains fictional fixtures; without a declared public source the host links only synthetic development data.", true);
            await api("/v1/research-assets/study-suites", {}, {...ctx, method: "POST", body: {...(source ? {public_dataset_use: true} : {synthetic_development: true}),
              source_task: facts.task.scope, task_version: 2, dataset: facts.dataset.ref, evaluator: facts.evaluator.ref}});
            await refresh("Linked the development suite.");
          })));
      },
      generation() {
        if (!facts.suiteTask) return locked("Link the development suite first.");
        const scope = {project_id: project.project_id, project_version: project.version, task_id: family + "-generation", task_version: 1};
        const decision = {task_family: "candidate-generation", scope: project.project_id, dataset_id: facts.suite.ref.identity,
          dataset_sha256: facts.suiteTask.decision.dataset_sha256, evaluator_sha256: facts.suiteTask.decision.evaluator_sha256};
        body.append(element("p", "The optimizer's generator runs on its own task with the structured object contract. It records the suite's digests; it never receives held-out cases.", "subhead"),
          metadata([["Task", versioned(scope.task_id, 1)], ["Contracts", "provider-text-v1 → provider-object-v1 (proposal object)"],
            ["Suite digest", element("span", decision.dataset_sha256, "codes")]]));
        if (facts.generation) return locked("The generation task is registered.");
        body.append(append(element("div", null, "actions"), nextButton("Register generation task", async () => {
          await api("/v1/tasks", {}, {...ctx, method: "POST", body: {scope, input_contract_id: "provider-text-v1", output_contract_id: "provider-object-v1", decision}});
          await refresh("Registered the generation task.");
        })));
      },
      handoff() {
        if (current !== setupSteps.length - 1 && current !== -1) return locked("Complete the earlier steps first.");
        const open = view => {
          state.project = project;
          projectPicker.value = String(state.projects.indexOf(project));
          rememberProject(project);
          if (draft.question) sessionStorage.setItem("aolab-objective", draft.question);
          navigate(view);
        };
        body.append(element("p", "Everything a measured comparison needs is registered. Each run still needs its own preflight, reservation review and explicit owner approval before any paid request.", "subhead"),
          metadata([["Project", versioned(project.project_id, project.version)], ["Model", draft.model],
            ["Connection", versioned(facts.connection.ref.identity, facts.connection.ref.revision)],
            ["Suite task", versioned(family, facts.suite.scope.task_version)], ["Generation task", versioned(family + "-generation", 1)]]),
          append(element("div", null, "actions"), button("Open Experiments for a study", () => open("jobs"), "button primary"),
            button("Open the Optimizer", () => open("optimizer"))));
      },
    };
    function group(title, ...children) {
      return append(element("fieldset", null, "wizard-group"), element("legend", title), ...children);
    }
    function strategyStep(role) {
      if (!facts.connection) return locked("Connect the provider first.");
      const ref = setupRefs[role];
      const existing = facts.strategies.find(row => row.registration.option.strategy_id === ref.strategy_id && row.registration.option.version === ref.version);
      if (existing) {
        body.append(metadata([["Strategy", versioned(ref.strategy_id, ref.version)], ["Model profile", versioned(existing.provider.identity.model.identity, existing.provider.identity.model.revision)],
          ["Maximum output tokens", existing.provider.max_output_tokens], ["Registered cost estimate", money(existing.registration.option.estimated_cost_usd)]]));
        return locked("Registered and immutable.");
      }
      if (!facts.choices.length) {
        return locked("No usable model profile: check that the connection is enabled, its pricing is unexpired and the host has provider execution configured.");
      }
      const others = facts.strategies.map(row => row.registration.option);
      // Only this step's revision is offered.
      const scoped = {...pctx, project: {...project, allowed_strategies: [ref]}};
      body.append(strategyWizard(scoped, {choices: facts.choices, registered: others, proposalSchema: facts.schema,
        family, role, lockRole: true, onRegistered: () => refresh("Registered " + versioned(ref.strategy_id, ref.version) + ".")}));
    }
    draw();
    target.replaceChildren(panel("Start a research project",
      element("p", "Set up a complete study or optimization from an empty workspace. Each step registers one validated record; progress is read back from the server, so you can leave and resume.", "subhead"),
      progress, checklist, body, status));
  }

  const loaders = {
    setup: loadSetup,
    overview: loadOverview, projects: loadProjects, providers: loadProviders, playground: loadPlayground, evidence: loadEvidence,
    prompts: loadPrompts, datasets: (ctx) => loadManagedAssets(ctx, "datasets"),
    evaluators: (ctx) => loadManagedAssets(ctx, "evaluators"), registry: loadRegistry, jobs: (ctx) => loadStudio(ctx, "experiment"), optimizer: async (ctx) => {
      const opened = takeOpenResearch();
      const bar = workspaceTabs("optimizer-tabs", optimizerTabs, "ai", key => showOptimizerTab(key));
      bar.setAttribute("aria-label", "Optimizer workflows");
      if (opened && opened.kind !== "study") bar.select("history");
      state.optimizerTab = bar.dataset.selected;
      scoped(ctx, "workspace-tabs")?.replaceChildren(bar);
      tabbed(byId("provider-study"), "compare");
      tabbed(byId("job-list").parentElement, "history");
      tabbed(byId("job-result"), "history");
      comparisonInspector(ctx);
      await loadProviderOptimization(ctx, opened);
      if (!ctx.signal.aborted) await loadStudio(ctx, "optimization");
    },
    analytics: loadAnalytics, decisions: loadDecisions, access: loadAccess, system: loadSystem,
  };
  let activeScope = null;

  function routeView() {
    const route = /^#view\/([a-z]+)$/.exec(window.location.hash)?.[1];
    return route && Object.hasOwn(titles, route) ? route : null;
  }

  function expandNavigation(expanded) {
    navigation.hidden = !expanded;
    navigationToggle.setAttribute("aria-expanded", String(expanded));
  }

  function updateView(view) {
    state.view = view;
    if (narrowNavigation.matches) expandNavigation(false);
    window.scrollTo(0, 0);
    if (state.key) byId("main").focus({preventScroll: true});
    void render();
  }

  function navigate(view) {
    if (routeView() !== view) window.history.pushState(null, "", "#view/" + view);
    updateView(view);
  }

  function showWorkstation(workstation) {
    workstationStatus = workstation;
    const mode = workstation?.mode;
    const label = {
      fixture: "Fixture environment",
      live: "Live provider environment",
      offline: "Offline environment",
    }[mode] ?? "Environment unknown";
    const indicator = byId("environment-mode");
    indicator.textContent = label;
    indicator.className = "badge " + (mode === "fixture" || mode === "live" ? "warn" : "");
    const provider = byId("provider-mode");
    provider.textContent = !workstation ? "Provider execution availability unknown"
      : workstation.inference_configured ? (mode === "fixture" ? "Fixture provider execution" : "Provider transport configured")
      : "Provider execution disabled";
    byId("scopebar").hidden = !state.info;
  }

  function clearPanels() {
    byId("studio").after(byId("provider-study"));
    byId("workspace-tabs").replaceChildren();
    state.optimizerTab = null;
    for (const node of byId("jobs").querySelectorAll("[data-workspace-tab]")) {
      delete node.dataset.workspaceTab;
      node.hidden = false;
    }
    for (const id of ["research-memory", "overview", "setup", "projects", "providers", "playground", "evidence-list", "evidence-detail", "registry",
      "prompts", "datasets", "evaluators", "studio", "provider-study", "provider-optimization", "comparative-research", "job-list", "job-detail", "job-result", "receipt-detail", "access", "analytics", "system"]) {
      byId(id).replaceChildren();
    }
    fields.task.replaceChildren();
    fields.task.disabled = true;
    fields.find.disabled = true;
    fields.request.value = "";
    fields.grant.value = "";
  }

  async function render() {
    state.viewLoad?.abort();
    state.detailLoad?.abort();
    clearPanels();
    showStatus(byId("status"));
    const panelId = state.view === "optimizer" ? "jobs" : state.view;
    for (const panel of document.querySelectorAll("[data-panel]")) panel.hidden = panel.id !== panelId;
    for (const nav of document.querySelectorAll("nav [data-view]")) {
      if (nav.dataset.view === state.view) nav.setAttribute("aria-current", "page");
      else nav.removeAttribute("aria-current");
    }
    byId("view-title").textContent = titles[state.view];
    byId("view-purpose").textContent = purposes[state.view] ?? "";
    byId("project-context").textContent = state.view === "providers" ? "Global provider management" : state.project ? versioned(state.project.project_id, state.project.version) : "Workspace";
    byId("scope-project").textContent = state.view === "providers" ? "Global owner scope" :
      state.project ? versioned(state.project.project_id, state.project.version) : "Workspace";
    if (!state.key) return;
    if (!state.project && !["overview", "setup", "projects", "providers", "system"].includes(state.view)) {
      const target = byId(panelId);
      const message = panel("Project required", empty("Select an accessible project revision to open this view."),
        button("Go to Projects", () => navigate("projects")));
      if (panelId === "jobs") byId("studio").replaceChildren(message);
      else if (panelId === "decisions") byId("receipt-detail").replaceChildren(message);
      else if (panelId === "evidence") byId("evidence-list").replaceChildren(message);
      else target.replaceChildren(message);
      return;
    }
    state.viewLoad = new AbortController();
    const ctx = {project: state.project, query: state.project ? scopeParams(state.project) : {}, signal: state.viewLoad.signal};
    activeScope = ctx;
    showStatus(byId("status"), "Loading " + titles[state.view].toLowerCase() + "…");
    try {
      await loaders[state.view](ctx);
      if (!ctx.signal.aborted) showStatus(byId("status"));
    } catch (error) {
      if (!ctx.signal.aborted) reportError(error);
    }
  }

  async function connect(event) {
    event.preventDefault();
    const keyField = byId("key");
    const key = keyField.value.trim();
    keyField.value = "";
    if (!key) {
      showStatus(byId("sign-in-status"), "Enter an AOLAB API key.", true);
      return;
    }
    state.session?.abort();
    const controller = new AbortController();
    state.session = controller;
    byId("connect").disabled = true;
    showStatus(byId("sign-in-status"), "Connecting…");
    try {
      const options = {key, signal: controller.signal};
      const info = await api("/v1/session", {}, options);
      const [workstation] = await Promise.all([
        api("/v1/workstation", {}, options).catch(() => null),
        refreshProjects(rememberedProject(), options),
      ]);
      if (controller.signal.aborted) return;
      state.key = key;
      state.info = info;
      showWorkstation(workstation);
      byId("session-role").textContent = info.role[0].toUpperCase() + info.role.slice(1) + " · Connected";
      showSessionLifetime();
      byId("refresh").disabled = false;
      byId("sign-out").disabled = false;
      signIn.close();
      showStatus(byId("sign-in-status"));
      await render();
      if (!signIn.open) byId("main").focus();
    } catch (error) {
      if (!controller.signal.aborted) {
        showStatus(byId("sign-in-status"), errorMessage(error), true);
        keyField.focus();
      }
    } finally {
      byId("connect").disabled = false;
    }
  }

  function clearSession() {
    state.session?.abort();
    state.viewLoad?.abort();
    state.detailLoad?.abort();
    executionSubmissions.clear();
    jobSubmissions.clear();
    state.key = "";
    state.info = null;
    showWorkstation(null);
    state.projects = [];
    state.project = null;
    state.providerConnection = null;
    overviewTarget = null;
    activeScope = null;
    projectPicker.replaceChildren(element("option", "No project selected"));
    projectPicker.disabled = true;
    byId("refresh").disabled = true;
    byId("sign-out").disabled = true;
    byId("session-role").textContent = "Signed out";
    showSessionLifetime();
    byId("key").value = "";
    void render();
  }

  function signOut(message = "") {
    clearSession();
    showStatus(byId("sign-in-status"), message, Boolean(message));
    if (!signIn.open) signIn.showModal();
    byId("key").focus();
  }

  function showSessionLifetime() {
    const target = byId("session-expiry");
    if (!state.info) {
      target.hidden = true;
      target.textContent = "";
      return;
    }
    const expiry = state.info.expires_at;
    if (Date.parse(expiry) <= Date.now()) {
      signOut("Your session expired. Connect again with a current key for this workstation.");
      return;
    }
    target.hidden = false;
    target.textContent = remainingLifetime(expiry);
    target.title = "Expires " + dateTime(expiry);
  }

  window.setInterval(showSessionLifetime, 15_000);
  byId("sign-in-form").addEventListener("submit", connect);
  signIn.addEventListener("cancel", (event) => event.preventDefault());
  byId("sign-out").addEventListener("click", () => signOut());
  byId("refresh").addEventListener("click", async () => {
    const signal = state.session?.signal;
    try {
      await refreshProjects(state.project, {signal});
      if (!signal?.aborted) await render();
    } catch (error) {
      if (!signal?.aborted) reportError(error);
    }
  });
  projectPicker.addEventListener("change", () => {
    state.project = state.projects[Number(projectPicker.value)] ?? null;
    rememberProject(state.project);
    void render();
  });
  navigation.addEventListener("click", (event) => {
    const control = event.target.closest("button[data-view]");
    if (!control || !Object.hasOwn(titles, control.dataset.view)) return;
    navigate(control.dataset.view);
  });
  window.addEventListener("hashchange", () => {
    if (window.location.hash === "#main") return;
    updateView(routeView() ?? "overview");
  });
  navigationToggle.addEventListener("click", () => expandNavigation(navigation.hidden));
  narrowNavigation.addEventListener("change", (event) => expandNavigation(!event.matches));
  expandNavigation(!narrowNavigation.matches);
  state.view = routeView() ?? "overview";
  byId("receipt-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (activeScope && !activeScope.signal.aborted) void findReceipt(activeScope);
  });
  window.addEventListener("pagehide", clearSession);
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) signOut();
  });
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    byId("theme").textContent = theme === "dark" ? "Light theme" : "Dark theme";
    for (const canvas of document.querySelectorAll("canvas")) plots.get(canvas)?.();
  }
  let preference;
  try {
    preference = localStorage.getItem("aolab-theme");
  } catch {
    preference = null;
  }
  setTheme(preference === "dark" || preference === "light" ? preference :
    window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  byId("theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    setTheme(theme);
    try {
      localStorage.setItem("aolab-theme", theme);
    } catch {
      // Theme remains usable in this document when browser storage is disabled.
    }
  });
  signOut();
})();
