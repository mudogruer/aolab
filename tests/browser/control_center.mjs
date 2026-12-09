// Native Chromium integration against the example API and a separate worker.
import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync} from "node:fs";
import {join, resolve} from "node:path";
import {createServer} from "node:net";
import {setTimeout as delay} from "node:timers/promises";

const win = process.platform === "win32";
const chromiumStartupTimeout = 60_000;
const processStopTimeout = 5_000;
const python = resolve(".venv", win ? "Scripts/python.exe" : "bin/python");
const browsers = win ? [
  join(process.env.ProgramFiles ?? "C:/Program Files", "Google/Chrome/Application/chrome.exe"),
  join(process.env["ProgramFiles(x86)"] ?? "C:/Program Files (x86)", "Microsoft/Edge/Application/msedge.exe"),
] : ["/usr/bin/chromium", "/usr/bin/google-chrome"];
const browser = process.env.AOLAB_BROWSER || browsers.find(existsSync);
assert(browser && existsSync(browser), "Set AOLAB_BROWSER to an installed Chromium executable.");
mkdirSync(".aolab", {recursive: true});
const directory = mkdtempSync(resolve(".aolab/task071-browser-"));
const state = join(directory, "fixture.sqlite3");
const profile = join(directory, "chromium");
const cliMode = process.argv.includes("--cli-workstation");
// The shipped CLI provider-fixture profile, not the bespoke browser host.
const cliProviderMode = process.argv.includes("--cli-provider");
// Product acceptance: the redesigned research journey on the shipped CLI provider-fixture profile.
const productMode = process.argv.includes("--product");
const fixtureProfile = cliProviderMode || productMode;
const managedMode = cliMode || fixtureProfile;
assert(!managedMode || win, "The real clipboard CLI journey uses Windows.");
const cli = resolve(".venv", "Scripts/aolab.exe");
const uatMode = process.argv.includes("--uat");
const optimizationMode = process.argv.includes("--optimization");
const journeyMode = process.argv.includes("--journey");
const providerMode = uatMode || optimizationMode || journeyMode || fixtureProfile || process.argv.includes("--providers");
const studyCapacityMode = process.argv.includes("--study-capacity");
const headed = process.argv.includes("--headed");
assert(!studyCapacityMode || providerMode, "--study-capacity requires --providers.");
const fixture = [...(providerMode
  ? ["tests/browser/provider_host.py", ...(optimizationMode ? ["--optimization"] : []), ...(journeyMode ? ["--journey"] : [])]
  : ["-m", "agent_optimizer_lab.service.example"]), "--state", state];
const env = {};
for (const name of ["SystemRoot", "windir", "ComSpec", "PATH", "PATHEXT", "TEMP", "TMP", "LANG"]) {
  if (process.env[name] !== undefined) env[name] = process.env[name];
}
const children = new Set();
const statuses = new Map();
const consoleErrors = [];
const failedRequests = [];
let socket;
let acceptanceError;

function start(command, args, {visible = false, chromium = false} = {}) {
  const childEnv = {...env};
  if (visible && !win) {
    for (const name of ["DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR"]) {
      if (process.env[name] !== undefined) childEnv[name] = process.env[name];
    }
  }
  const processGroup = chromium && !win;
  const child = spawn(command, args, {
    env: childEnv, windowsHide: !visible, detached: processGroup, stdio: ["ignore", "ignore", "pipe"],
  });
  children.add(child);
  child.processGroup = processGroup;
  child.output = "";
  child.on("error", (error) => { child.processError = error; });
  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk) => { child.output = (child.output + chunk).slice(chromium ? -16_000 : -4_000); });
  child.closed = new Promise((done) => child.once("close", () => {
    if (!processGroup) children.delete(child);
    done();
  }));
  return child;
}

function signalProcessGroup(child, signal) {
  try {
    process.kill(-child.pid, signal);
  } catch (error) {
    if (error.code !== "ESRCH") throw error;
  }
}

function waitForClose(child, ms) {
  return Promise.race([child.closed.then(() => true), delay(ms, false, {ref: false})]);
}

async function stop(child) {
  if (!child) return;
  const running = child.pid && child.exitCode === null && child.signalCode === null;
  if (child.processGroup && child.pid) {
    // Keep ownership of the browser's group even if its parent exits first.
    signalProcessGroup(child, "SIGTERM");
  } else if (win && running) {
    // The Windows virtual environment launcher has a separate Python child.
    const tree = spawnSync("taskkill.exe", ["/PID", String(child.pid), "/T", "/F"],
      {env, windowsHide: true, timeout: processStopTimeout});
    if (tree.status !== 0) child.kill("SIGKILL");
  } else if (running) child.kill();
  const closed = await waitForClose(child, processStopTimeout);
  if (child.processGroup && child.pid) signalProcessGroup(child, "SIGKILL");
  else if (!closed && running) child.kill("SIGKILL");
  if (!closed && !await waitForClose(child, processStopTimeout)) {
    child.stderr.destroy();
    throw new Error("Process did not close after termination (PID " + child.pid + ")");
  }
  children.delete(child);
}

function issue(role, id = "browser-" + role, ttl) {
  const extra = uatMode ? ["--uat", ...(ttl ? ["--key-ttl-seconds", String(ttl)] : [])] : [];
  const result = spawnSync(python, [...fixture, "init", "--key-id", id, "--role", role, ...extra],
    {env, windowsHide: true, encoding: "utf8"});
  assert.equal(result.status, 0, "Could not issue isolated " + role + " key");
  return result.stdout.trim();
}

async function until(fn, description, ms = 15_000) {
  const limit = Date.now() + ms;
  while (Date.now() < limit) {
    const value = await fn();
    if (value) return value;
    await delay(80);
  }
  throw new Error("Timed out waiting for " + description);
}

async function connectChromium(chrome) {
  const startup = AbortSignal.timeout(chromiumStartupTimeout);
  const activePort = join(profile, "DevToolsActivePort");
  try {
    const debugPort = await until(() => {
      if (chrome.processError) throw chrome.processError;
      if (chrome.exitCode !== null || chrome.signalCode !== null) {
        throw new Error("Chromium exited before native debugging became available");
      }
      try {
        return Number(readFileSync(activePort, "utf8").split("\n")[0]);
      } catch (error) {
        if (!["ENOENT", "EBUSY", "EACCES", "EPERM"].includes(error.code)) throw error;
        return null;
      }
    }, "native Chromium debugging (" + chrome.pid + ")", chromiumStartupTimeout);
    startup.throwIfAborted();
    const response = await fetch(`http://127.0.0.1:${debugPort}/json/list`, {signal: startup});
    if (!response.ok) throw new Error("Chromium debugging returned HTTP " + response.status);
    const tabs = await response.json();
    const url = tabs.find((tab) => tab.type === "page")?.webSocketDebuggerUrl;
    if (!url) throw new Error("Chromium debugging returned no page target");
    startup.throwIfAborted();
    socket = new WebSocket(url);
    await new Promise((done, reject) => {
      startup.addEventListener("abort", () => reject(startup.reason), {once: true});
      socket.addEventListener("open", done, {once: true});
      socket.addEventListener("error", () => reject(new Error("Chromium debugging WebSocket failed")), {once: true});
    });
  } catch (error) {
    if (chrome.processError || chrome.exitCode !== null || chrome.signalCode !== null) {
      await waitForClose(chrome, 250);
    }
    console.error("Chromium startup failed", {
      pid: chrome.pid ?? null, exitCode: chrome.exitCode, signal: chrome.signalCode,
      processError: chrome.processError?.message ?? null,
    });
    console.error("Chromium stderr:\n" + (chrome.output || "(empty)"));
    throw error;
  }
}

let nextId = 0;
const pending = new Map();
function command(method, params = {}) {
  const id = ++nextId;
  return new Promise((complete, reject) => {
    pending.set(id, {complete, reject});
    socket.send(JSON.stringify({id, method, params}));
  });
}

async function evaluate(fn, ...args) {
  const response = await command("Runtime.evaluate", {
    expression: "(" + fn.toString() + ")(..." + JSON.stringify(args) + ")",
    awaitPromise: true, returnByValue: true,
  });
  if (response.exceptionDetails) throw new Error(response.exceptionDetails.text);
  return response.result.value;
}

const includes = (selector, text) => evaluate((css, expected) => document.querySelector(css)?.innerText.includes(expected), selector, text);
const waitText = (selector, text) => until(() => includes(selector, text), selector + " containing " + text);
async function click(selector, label = null) {
  await until(() => evaluate((css, exact) => [...document.querySelectorAll(css)].some((el) =>
    el.getClientRects().length && !el.disabled && (exact === null || el.textContent === exact)), selector, label), selector + " " + label);
  await evaluate((css, exact) => {
    [...document.querySelectorAll(css)].find((el) => el.getClientRects().length && !el.disabled &&
      (exact === null || el.textContent === exact)).click();
  }, selector, label);
}
async function set(selector, value, event = "input") {
  await until(() => evaluate((css, content) => {
    const control = document.querySelector(css);
    return Boolean(control?.getClientRects().length) && !control.disabled &&
      (control.tagName !== "SELECT" || [...control.options].some((item) => item.value === content));
  }, selector, value), selector);
  await evaluate((css, content, type) => {
    const el = document.querySelector(css);
    el.value = content;
    el.dispatchEvent(new Event(type, {bubbles: true}));
  }, selector, value, event);
}
async function nav(view) {
  if (await evaluate(() => document.querySelector("#navigation").hidden)) {
    await click("#nav-toggle");
  }
  await click(`[data-view="${view}"]`);
}
async function createEvidenceAssets(normalization = false) {
  await nav("datasets");
  await set("#datasets-identity", "fictional-evidence");
  await set("#datasets-title", "Fictional evidence cases");
  await set("#dataset-case-id", "development-example");
  await set('#datasets [data-asset-value="visible-input"]', "Fictional input");
  await set('#datasets [data-asset-value="expected-output"]', "fixture");
  await click("#datasets button", "Add case");
  await set("#dataset-case-id", "evaluation-example");
  await set("#dataset-case-split", "1", "change");
  if (normalization) {
    await evaluate(() => {
      for (const control of document.querySelectorAll("#datasets .split input[type=checkbox]")) control.click();
    });
  }
  await set('#datasets [data-asset-value="visible-input"]',
    normalization ? JSON.stringify({token: " Oak "}) : "Separate held-out fixture");
  await set('#datasets [data-asset-value="expected-output"]',
    normalization ? JSON.stringify({normalized: "oak"}) : "fixture-held-out");
  await click("#datasets button", "Add case");
  await click("#datasets button", "Save dataset draft");
  await waitText("#datasets", "Saved dataset draft edit 1");
  await click("#datasets button", "Publish dataset revision");
  await waitText("#datasets", "Published fictional-evidence v1");
  await capture("dataset-manager");
  await nav("evaluators");
  await set("#evaluators-identity", "fictional-exact");
  await set("#evaluators-title", "Fixture exact match");
  await click("#evaluators button", "Save evaluator draft");
  await waitText("#evaluators", "Saved evaluator draft edit 1");
  await click("#evaluators button", "Publish evaluator revision");
  await waitText("#evaluators", "Published fictional-exact v1");
  await set('#evaluators [data-asset-value="sample-actual-output"]', "fixture");
  await set('#evaluators [data-asset-value="sample-expected-output"]', "fixture");
  await click("#evaluators button", "Evaluate sample");
  await waitText("#evaluators", "Sample passed.");
  await capture("evaluator-manager");
  if (providerMode) {
    await click("#evaluators button", "New evaluator");
    await set("#evaluators-identity", "zz-fictional-combined");
    await set("#evaluators-title", "Schema and answer comparison");
    await click('#evaluators [data-method="all"]');
    await set("#evaluator-fields", "answer");
    await set("#evaluators [data-object-fields] [data-object-name]", "answer");
    await click("#evaluators button", "Add schema field");
    await click("#evaluators button", "Save evaluator draft");
    await waitText("#evaluators", "Saved evaluator draft edit 1");
    await click("#evaluators button", "Publish evaluator revision");
    await waitText("#evaluators", "Published zz-fictional-combined v1");
    for (const [index, label] of ["sample-actual-output", "sample-expected-output"].entries()) {
      await evaluate((label, index) => {
        const container = document.querySelector('[data-asset-value="' + label + '"]').parentElement.parentElement;
        container.id = "object-sample-" + index;
      }, label, index);
      await click("#object-sample-" + index + " button", "Build object fields");
      await set("#object-sample-" + index + " [data-object-name]", "answer");
      await set("#object-sample-" + index + " [data-object-value]", "fixture");
      await click("#object-sample-" + index + " button", "Add object value");
    }
    await click("#evaluators button", "Evaluate sample");
    await waitText("#evaluators", "Sample passed.");
    await capture("combined-evaluator");
  }
}
async function refreshView(selector) {
  await evaluate((css) => document.querySelector(css).firstElementChild.setAttribute("data-test-before-refresh", ""), selector);
  await click("#refresh");
  await until(() => evaluate(() => document.querySelector("[data-test-before-refresh]") === null), "dashboard refresh");
}
async function signIn(key, role) {
  await set("#key", key);
  await click("#connect");
  await waitText("#session-role", role + " · Connected");
}

async function capture(name) {
  assert(await evaluate(() => [...document.querySelectorAll('input[type="password"]')]
    .every(field => !field.value || !field.getClientRects().length) &&
    !document.body.innerText.includes("fake-browser-credential-value")), "Screenshot must not contain credentials");
  const image = await command("Page.captureScreenshot", {format: "png", captureBeyondViewport: false});
  writeFileSync(join(directory, name + ".png"), Buffer.from(image.data, "base64"));
}

async function protectedStatus(key, path, body = undefined) {
  return evaluate(async (token, route, payload) => {
    const headers = {Authorization: "Bearer " + token};
    if (payload) headers["Content-Type"] = "application/json";
    const response = await fetch(route, {headers, method: payload ? "POST" : "GET",
      body: payload ? JSON.stringify(payload) : undefined, cache: "no-store"});
    return response.status;
  }, key, path, body);
}


let managedWorkspace;
function manage(...args) {
  const result = spawnSync(cli, [...args, "--workspace", managedWorkspace, ...(fixtureProfile ? ["--profile", "provider-fixture"] : [])],
    {env, windowsHide: true, encoding: "utf8"});
  assert.equal(result.status, 0, "CLI command failed: " + args[0] + " " + result.stderr);
  return result.stdout.trim();
}

async function managedPort() {
  const reservation = createServer();
  await new Promise((done, reject) => {
    reservation.once("error", reject);
    reservation.listen(0, "127.0.0.1", done);
  });
  const port = reservation.address().port;
  await new Promise(done => reservation.close(done));
  return port;
}

function readManagedClipboard() {
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
    "$value = Get-Clipboard -Raw; Set-Clipboard -Value 'AOLAB fixture verification'; [Console]::Write($value)"],
  {env, windowsHide: true, encoding: "utf8"});
  assert.equal(result.status, 0, "Could not read the Windows fixture clipboard");
  const key = result.stdout.trim();
  assert(/^[A-Za-z0-9][A-Za-z0-9_.-]*\.[A-Za-z0-9_-]{43}$/.test(key), "Clipboard did not contain a valid bearer");
  return key;
}

try {
  let owner, operator, reader, port;
  if (managedMode) {
    managedWorkspace = join(directory, "workstation");
    port = await managedPort();
    manage("init", "--port", String(port));
    const started = JSON.parse(manage("start"));
    assert.equal(started.api, "ready");
    assert.equal(started.worker, "recent");
    const repeated = JSON.parse(manage("start"));
    assert.equal(repeated.api, "ready");
    assert.equal(JSON.parse(manage("doctor")).dashboard_assets, "healthy");
    manage("login", "--role", "owner", "--ttl", "24h", "--no-open");
    owner = readManagedClipboard();
  } else {
    owner = issue("owner");
    operator = issue("operator");
    reader = issue("research");
  }
  function serve(port = 0) {
    return start(python, [...fixture, "serve", "--port", String(port), ...(providerMode ? ["--slow-discovery"] : [])]);
  }
  let api;
  function listeningPort() {
    if (api.processError) throw api.processError;
    if (api.exitCode !== null) throw new Error("Fixture API stopped: " + api.output);
    return Number(api.output.match(/127\.0\.0\.1:(\d+)/)?.[1]);
  }
  if (!managedMode) {
    api = serve();
    port = await until(listeningPort, "isolated API startup");
  }
  const destination = `http://127.0.0.1:${port}/dashboard`;
  await until(async () => (await fetch(destination).catch(() => null))?.ok, "fixture dashboard response");
  const chrome = start(browser, [
    ...(headed ? [] : ["--headless=new"]), "--no-first-run", "--disable-background-networking", "--disable-component-update",
    "--disable-extensions", "--disable-sync", "--no-proxy-server", "--disable-default-apps",
    "--host-resolver-rules=EXCLUDE 127.0.0.1, EXCLUDE localhost, MAP * ~NOTFOUND",
    "--window-size=1440,1000", "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
    "--user-data-dir=" + profile, "about:blank",
  ], {visible: headed, chromium: true});
  await connectChromium(chrome);
  let fault;
  let heldJobList;
  const submissions = [];
  socket.addEventListener("message", ({data}) => {
    const msg = JSON.parse(String(data));
    if (msg.id) {
      const request = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) request.reject(new Error(msg.error.message));
      else request.complete(msg.result);
    }
    if (msg.method === "Page.javascriptDialogOpening") void command("Page.handleJavaScriptDialog", {accept: true});
    if (msg.method === "Runtime.exceptionThrown") consoleErrors.push(msg.params.exceptionDetails.text);
    if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") consoleErrors.push("console.error");
    if (msg.method === "Network.loadingFailed" && !msg.params.canceled) failedRequests.push(msg.params.errorText);
    if (msg.method === "Network.requestWillBeSent") {
      const {request} = msg.params;
      if (request.method === "POST" && ["/v1/executions", "/v1/experiments", "/v1/fixture-optimizations"].some((path) =>
        request.url === new URL(path, destination).href)) submissions.push(request.postData);
    }
    if (msg.method === "Fetch.requestPaused") {
      const {request, requestId, responseStatusCode} = msg.params;
      if (heldJobList && request.method === "GET" &&
          new URL(request.url).pathname === "/v1/experiments" && !heldJobList.id) {
        heldJobList.id = requestId;
      } else if (fault && request.method === "POST" && request.url === fault.url && !fault.seen) {
        fault.seen = responseStatusCode;
        void command("Fetch.fulfillRequest", {
          requestId, responseCode: 503,
          responseHeaders: [{name: "Content-Type", value: "application/json"}],
          body: Buffer.from('{"code":"fixture-response-failure"}').toString("base64"),
        });
      } else {
        void command("Fetch.continueResponse", {requestId});
      }
    }
    if (msg.method === "Network.responseReceived") {
      const {status, url} = msg.params.response;
      if (url.startsWith(`http://127.0.0.1:${port}/`) && status >= 400) {
        statuses.set(status, (statuses.get(status) ?? 0) + 1);
      }
    }
  });
  async function failNextResponse(path) {
    fault = {url: new URL(path, destination).href};
    await command("Fetch.enable", {patterns: [{urlPattern: fault.url, requestStage: "Response"}]});
  }
  async function assertAcceptedBeforeFailure(status) {
    assert.equal(fault.seen, status, "The real service accepted the submission before response failure");
    await command("Fetch.disable");
  }
  async function copyId(selector, label) {
    const target = selector.startsWith("#studio") ? "#studio" : "#playground";
    await until(() => evaluate(() => document.querySelector("#status").hidden), "view finished loading before copy");
    const id = await evaluate((css, expected) => [...document.querySelectorAll(css + " dt")]
      .find((item) => item.textContent.toLowerCase() === expected)?.nextElementSibling.textContent, target, label.toLowerCase());
    assert.match(id, /^ui-[0-9a-f-]{36}$/);
    await command("Page.bringToFront");
    const point = await evaluate((css, text) => {
      const control = [...document.querySelectorAll(css)].find((item) => item.textContent === text);
      control.scrollIntoView({block: "center"});
      const rect = control.getBoundingClientRect();
      return {x: rect.left + rect.width / 2, y: rect.top + rect.height / 2};
    }, selector, "Copy " + label);
    for (const type of ["mousePressed", "mouseReleased"]) {
      await command("Input.dispatchMouseEvent", {...point, type, button: "left", clickCount: 1});
    }
    const copied = await until(async () => {
      if (await includes(target, label + " copied.")) return "clipboard";
      if (await includes(target, "Select and copy " + id)) return "manual";
    }, label + " copy feedback");
    if (copied === "clipboard") assert.equal(await evaluate(() => navigator.clipboard.readText()), id);
    return id;
  }
  for (const domain of ["Page", "Runtime", "Network"]) await command(domain + ".enable");
  await command("Browser.grantPermissions", {origin: new URL(destination).origin,
    permissions: ["clipboardReadWrite", "clipboardSanitizedWrite"]});
  await command("Emulation.setFocusEmulationEnabled", {enabled: true});
  await command("Emulation.setDeviceMetricsOverride", {width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false});
  const navigation = await command("Page.navigate", {url: destination});
  assert(!navigation.errorText, "Dashboard navigation failed: " + navigation.errorText);
  await signIn(owner, "Owner");
  await waitText("#environment-mode", "Fixture environment");
  await waitText("#provider-mode", providerMode ? "Fixture provider execution" : "Provider execution disabled");
  await nav("projects");
  await nav("overview");
  assert(await evaluate(() => location.hash === "#view/overview"));
  await evaluate(() => history.back());
  await waitText("#view-title", "Projects");
  await evaluate(() => history.forward());
  await waitText("#view-title", "Overview");


  if (cliMode) {
    await nav("system");
    await waitText("#system", "Recent heartbeat");
    await nav("playground");
    await set("#playground select", "0", "change");
    await click("#playground button", "Load fictional CV");
    await click("#playground button", "Validate and preview");
    await waitText("#playground", "Server-selected strategy");
    await click("#playground button", "Execute reviewed request");
    await waitText("#playground", "Structured output");
    const [id, authorization] = await evaluate(() => ["Request ID", "Authorization"].map(label =>
      [...document.querySelectorAll("#playground dt")]
        .find(node => node.textContent === label).nextElementSibling.textContent));
    assert(/^ui-[a-f0-9-]{36}$/.test(id));
    await click("#playground button", "Retrieve durable receipt");
    await waitText("#playground", "Loaded persisted execution receipt");
    await capture("cli-fixture-execution");

    const prior = JSON.parse(manage("key", "list")).find(item => item.status === "active");
    assert.equal(prior.role, "owner");
    manage("key", "renew", prior.key_id, "--copy", "--ttl", "8h");
    const replacement = readManagedClipboard();
    assert.equal(await protectedStatus(owner, "/v1/session"), 401);
    assert.equal(await protectedStatus(replacement, "/v1/session"), 200);
    const listed = JSON.parse(manage("key", "list"));
    assert(listed.some(item => item.key_id === prior.key_id && item.status === "revoked"));
    assert(listed.some(item => item.status === "active" && item.role === prior.role));

    const restarted = JSON.parse(manage("restart"));
    assert.equal(restarted.api, "ready");
    assert.equal(restarted.worker, "recent");
    await command("Page.reload");
    await signIn(replacement, "Owner");
    await nav("decisions");
    await set("#receipt-task", "0", "change");
    await set("#receipt-id", id);
    await set("#receipt-grant", authorization);
    await click("#find-receipt");
    await waitText("#receipt-detail", id);

    const archive = join(directory, "fixture-backup.zip");
    manage("backup", "--output", archive);
    assert(JSON.parse(manage("backup", "--verify", archive)).database);
    const originalWorkspace = managedWorkspace;
    try {
      managedWorkspace = join(directory, "restored");
      manage("restore", archive, "--yes");
      assert(JSON.parse(manage("key", "list")).every(item => item.status === "revoked"));
    } finally { managedWorkspace = originalWorkspace; }
    assert.equal(JSON.parse(manage("stop")).api, "stopped");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS Windows aolab CLI: init, process ownership, clipboard sign-in, execution, receipt, rotation, restart, backup, restore and stop.");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (productMode) {
    // Product acceptance on the shipped CLI provider-fixture profile: no-suite
    // remediation, tabbed optimizer, executive summary, dataset diagnostics,
    // evaluator verdicts, held-out confirmation, Overview, Analytics, Memory,
    // and prompt-bound strategy registration through a guided project revision.
    const steps = [];
    const step = (name) => { steps.push(name); console.log("product step " + steps.length + ": " + name); };
    const area = "#provider-optimization";
    async function choose(selector, label) {
      const value = await until(() => evaluate((css, text) =>
        [...(document.querySelector(css)?.options ?? [])].find((item) => item.textContent.includes(text))?.value, selector, label), label);
      await set(selector, value, "change");
    }
    const visible = (selector) => evaluate((css) => Boolean(document.querySelector(css)?.getClientRects().length), selector);
    const fetchJson = (path) => evaluate(async (token, route) =>
      (await fetch(route, {headers: {Authorization: "Bearer " + token}, cache: "no-store"})).json(), owner, path);

    step("an empty research project explains the first action");
    await choose("#project", "fixture-optimization");
    await nav("overview");
    await waitText("#overview", "Ready for your first experiment");
    await waitText("#overview", "Completed research runs");
    await waitText("#overview", "No research has been recorded in this project revision yet.");
    await capture("product-01-overview-empty");

    step("a project without a suite offers compatible projects and never switches silently");
    await choose("#project", "fixture-anthropic");
    await nav("optimizer");
    await waitText(area, "has no development suite yet");
    await waitText(area, "Switch to fixture-optimization v1");
    assert(!(await includes(area, "deterministic")), "No unavailable workflow is suggested");
    assert(!(await includes(area, "Compare strategies instead")), "Comparison also needs a suite, so it is not offered");
    assert.equal(await evaluate(() => document.querySelector("#project").selectedOptions[0].textContent.includes("fixture-anthropic")), true);
    await capture("product-02-no-suite");
    await click(area + " button", "Switch to fixture-optimization v1");
    await waitText("#scope-project", "fixture-optimization v1");

    step("the selected workflow decides which panels are shown");
    await waitText(area, "Allowed candidate operations");
    assert.equal(await visible("#provider-study"), false, "Comparison hidden on the AI-assisted tab");
    assert.equal(await visible("#optimization-inspect-id"), false, "History hidden on the AI-assisted tab");
    await evaluate(() => document.querySelector('#optimizer-tabs [data-tab="compare"]').click());
    await until(() => visible("#provider-study"), "comparison tab");
    assert.equal(await visible("#optimization-objective"), false);
    await evaluate(() => document.querySelector('#optimizer-tabs [data-tab="ai"]').click());
    await until(() => visible("#optimization-objective"), "AI-assisted tab");
    await capture("product-03-optimizer-tabs");

    step("an insufficient budget is refused at preflight");
    await set("#optimization-max-cost-usd", "0.00001");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "worst-case reservation is larger than the cost limit");
    await set("#optimization-max-cost-usd", "1");
    await set("#optimization-max-iterations", "1");
    await set("#optimization-max-candidates", "1");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "Resource review");
    await waitText(area, "Worst-case requests");
    await capture("product-04-resource-review");

    step("approval moves to History & reports and follows the run");
    await click(area + " button", "Approve and queue optimization");
    await waitText(area, "Optimization queued");
    await until(() => visible("#optimization-inspect-id"), "history tab after approval");
    assert.equal(await evaluate(() => document.querySelector('#optimizer-tabs [data-tab="history"]').getAttribute("aria-selected")), "true");
    await until(async () => (await includes(area + " .progress-state", "Completed")), "optimization completion", 120_000);
    await click(area + " button", "Show report");

    step("the report opens with an executive summary and comparison");
    await waitText(area + " .executive-summary", "What was tested");
    await waitText(area + " .executive-summary", "Did it improve?");
    await waitText(area + " .executive-summary", "Held-out status");
    await waitText(area + " .executive-summary", "Synthetic fixture evidence");
    const summary = await evaluate(() => document.querySelector(".executive-summary").innerText);
    const headlineText = await evaluate(() => document.querySelector(".executive-summary .headline").textContent);
    // Metric-aware: the fixture candidate passes cases the baseline fails, and
    // no held-out evaluation exists yet. Parts stay separated when copied.
    assert.match(headlineText, /^Higher development accuracy( with fewer tokens)? · held-out not yet evaluated\. Synthetic fixture evidence/, "Headline: " + headlineText);
    assert(!/lower the (quality|reliability)|tune .*held-out/i.test(summary), "No gate lowering or held-out tuning is suggested");
    const optimizationId = await evaluate(() => document.querySelector("#optimization-inspect-id").value);
    assert.match(optimizationId, /^optimization-/);
    // The job list read at page load refreshes when the run changes state.
    await waitText("#job-list", optimizationId);
    await until(() => includes("#job-list", "completed"), "completed job listed without a reload");
    await evaluate(() => document.querySelector(".executive-summary").scrollIntoView({block: "start"}));
    await capture("product-05-executive-summary");

    step("an invalid dataset import explains rows and fields without content");
    await nav("datasets");
    await click("#datasets button", "New dataset");
    await set("#datasets-title", "Fictional held-out cases");
    assert.equal(await evaluate(() => document.querySelector("#datasets-identity").value), "fictional-held-out-cases");
    const secretInput = "Confidential fictional input 9431";
    await set("#dataset-import-content", JSON.stringify([
      {case_id: "held-1", split: "held-out", input: secretInput, expected: {answer: "fixture"}},
      {case_id: "held-1", split: "evaluation", input: "Second fictional input", expected: {answer: "fixture"}},
    ]));
    assert.equal(await evaluate(() => [...document.querySelectorAll("#datasets select")].find(item => [...item.options].some(o => o.textContent === "jsonl")).selectedOptions[0].textContent), "json", "Format follows the pasted content");
    await click("#datasets button", "Import into draft");
    await waitText("#datasets .issues", "What to fix");
    assert(!(await includes("#datasets .issues", secretInput)), "Diagnostics never echo dataset content");
    await evaluate(() => document.querySelector("#datasets .issues").scrollIntoView({block: "center"}));
    await capture("product-06-import-diagnostics");

    step("duplicate inputs are refused with a row diagnostic");
    await set("#dataset-import-content", JSON.stringify([
      {case_id: "held-1", split: "evaluation", input: "Same fictional input", expected: {answer: "fixture"}},
      {case_id: "held-2", split: "evaluation", input: "Same fictional input", expected: {answer: "fixture"}},
    ]));
    await click("#datasets button", "Import into draft");
    await waitText("#datasets .issues", "Row");
    await until(async () => /repeats the input of case 1/.test(await evaluate(() => document.querySelector("#datasets .issues")?.innerText ?? "")), "duplicate input diagnostic");

    step("a valid import shows searchable cases by split and publishes");
    await set("#dataset-import-content", JSON.stringify([
      {case_id: "held-1", split: "evaluation", input: "Fictional held-out question one", expected: {answer: "fixture"}},
      {case_id: "held-2", split: "evaluation", input: "Fictional held-out question two", expected: {answer: "fixture"}},
      {case_id: "dev-unused", split: "development", input: "Unrelated fictional development input", expected: {answer: "fixture"}},
    ]));
    await click("#datasets button", "Import into draft");
    await waitText("#datasets", "Imported 3 validated cases.");
    await waitText("#datasets .count-chips", "Held-out (evaluation)");
    await set('#datasets input[type="search"]', "held-2");
    await until(async () => (await evaluate(() => document.querySelector("#datasets .toolbar").nextElementSibling.querySelectorAll("tbody tr").length)) === 1, "case search");
    await set('#datasets input[type="search"]', "");
    await click("#datasets button", "Publish dataset revision");
    await waitText("#datasets", "Published fictional-held-out-cases v1");
    await capture("product-07-dataset-cases");

    step("the evaluator workflow shows only relevant controls and a clear verdict");
    await nav("evaluators");
    await click("#evaluators button", "New evaluator");
    await set("#evaluators-title", "Exact answer");
    assert.equal(await evaluate(() => document.querySelector("#evaluators-identity").value), "exact-answer");
    assert.equal(await visible("#evaluator-fields"), false, "No JSON field input for exact match");
    await click('#evaluators [data-method="json-fields"]');
    await until(() => visible("#evaluator-fields"), "field input for JSON fields");
    await click('#evaluators [data-method="exact-match"]');
    await click("#evaluators button", "Save evaluator draft");
    await waitText("#evaluators", "Saved evaluator draft edit 1");
    await click("#evaluators button", "Publish evaluator revision");
    await waitText("#evaluators", "Published exact-answer v1");
    await set('#evaluators [data-asset-value="sample-actual-output"]', "fixture");
    await set('#evaluators [data-asset-value="sample-expected-output"]', "something else");
    await click("#evaluators button", "Evaluate sample");
    await waitText("#evaluators .result-card.fail", "FAIL");
    await waitText("#evaluators .result-card", "Sample failed.");
    await set('#evaluators [data-asset-value="sample-expected-output"]', "fixture");
    await click("#evaluators button", "Evaluate sample");
    await waitText("#evaluators .result-card.pass", "PASS");
    await set("#evaluator-preview-source", "1", "change");
    await set("#evaluator-preview-case", "0", "change");
    await waitText("#evaluators", "Case input:");
    assert.equal(await evaluate(() => document.querySelectorAll("#evaluators .result-card").length), 0, "A changed sample clears the earlier verdict");
    await click("#evaluators button", "Evaluate sample");
    await waitText("#evaluators .result-card.fail", "FAIL");
    await waitText("#evaluators .result-card", "actual is text but expected is an object");
    await evaluate(() => document.querySelector("#evaluators .result-card").scrollIntoView({block: "center"}));
    await capture("product-08-evaluator-verdict");

    step("the recommended candidate is confirmed on held-out cases");
    await nav("optimizer");
    await until(() => visible("#optimization-inspect-id"), "history tab remembered");
    await click(area + " button", "Show report");
    await click(area + " button", "Prepare independent held-out evaluation");
    await choose("#holdout-dataset", "fictional-held-out-cases");
    await choose("#holdout-evaluator", "exact-answer");
    await click(area + " button", "Preflight held-out evaluation");
    await waitText(area, "First use of this dataset");
    await click(area + " button", "Separately approve held-out evaluation");
    await waitText(area, "Held-out evaluation queued");
    await until(async () => {
      if (await includes(area, "Held-out report")) return true;
      await click(area + " button", "Show held-out report").catch(() => {});
      await delay(500);
      return includes(area, "Held-out report");
    }, "held-out report", 120_000);
    await waitText(area, "Supported");
    await click(area + " button", "Show report");
    await waitText(area + " .executive-summary", "Higher held-out accuracy");
    await waitText(area + " .executive-summary", "not a statistical test of non-inferiority");
    assert(!(await includes(area + " .executive-summary", "Improved on")), "No ambiguous improvement claim");
    await waitText("#optimization-diagnosis", "Recommended, held-out evaluation reported");

    step("Overview shows the completed research, separate from application activity");
    await nav("overview");
    await waitText("#overview", "Recent research");
    await until(() => evaluate((id) => [...document.querySelectorAll("#overview [title]")].some(node => node.title === id), optimizationId), "optimization in recent research");
    await waitText("#overview", "Held-out evaluation");
    await waitText("#overview", "Application activity");
    assert(!(await includes("#overview", "No research evidence has been recorded")));
    await capture("product-09-overview-research");

    step("Analytics summarizes one run per evidence kind with report links");
    await nav("analytics");
    await waitText("#analytics", "Research overview");
    await waitText("#analytics", "Synthetic fixture");
    await waitText("#analytics", "Development versus held-out accuracy");
    await waitText("#analytics", "Generation overhead");
    await waitText("#analytics", "Models used in research");
    await capture("product-10-analytics");

    step("Experiment Memory finds both reports with default filters");
    await nav("evidence");
    await waitText("#research-memory", optimizationId);
    await waitText("#research-memory", "Held-out evaluation");
    await waitText("#research-memory", "2 of 2 research records");
    await set("#memory-search", "no-such-run");
    await waitText("#research-memory", "No research matches these filters");
    await set("#memory-search", "");
    await capture("product-11-memory");
    await click("#research-memory button", "Open authoritative report");
    await waitText("#view-title", "Optimizer");
    await waitText(area, "Optimization report");
    // The newest record is the held-out evaluation: its own report is shown.
    await waitText("#opened-holdout-report", "Held-out report");
    await waitText("#opened-holdout-report", "First use of this dataset");

    step("a never-rotated credential shows no rotation in progress");
    await nav("providers");
    await choose("#providers select", "Fictional optimization fixture");
    await waitText("#credential-rotation", "No credential rotation in progress");
    assert(!(await includes("#credential-rotation", "· Complete")), "An unrotated credential shows no completed rotation steps");

    step("a fully registered project offers a guided project revision");
    await nav("prompts");
    await set("#prompt-identity", "fictional-answerer");
    await set("#prompt-title", "Fictional answerer");
    await set("#prompt-template", "Answer the fictional {{topic}} question with the single word fixture.");
    await click("#prompts button", "Save prompt draft");
    await waitText("#prompts", "Saved draft edit 1");
    await click("#prompts button", "Publish prompt revision");
    await waitText("#prompts", "Published fictional-answerer v1");
    await nav("registry");
    await waitText("#registry", "Guided strategy registration");
    await waitText("#registry", "permits are registered");
    assert(!(await includes("#registry", "No matching evidence")));
    assert.equal(await evaluate(() => [...document.querySelectorAll("#registry details")].find(node => node.querySelector("summary")?.textContent === "Prepare a project revision that permits a new strategy")?.open), true, "The only way forward is open");
    await set("#revision-strategy-id", "prompt-candidate");
    await click("#registry button", "Review the new project revision");
    await waitText("#registry", "The new revision starts without them");
    await click("#registry button", "Register project revision 2");
    await click("#registry button", "Switch to fixture-optimization v2");
    await waitText("#scope-project", "fixture-optimization v2");

    step("a strategy binds the exact published prompt revision");
    await nav("registry");
    await waitText("#registry", "Instructions source");
    await choose("#strategy-wizard-role", "Candidate");
    await choose("#strategy-wizard-revision", "prompt-candidate");
    await set("#strategy-wizard-model", "0", "change");
    await choose("#strategy-wizard-prompt-source", "Fictional answerer");
    await until(() => visible("#strategy-wizard-prompt-revision"), "prompt revision picker");
    await evaluate(() => {
      const input = document.querySelector("#strategy-wizard .guided-fields input:not([id])");
      input.value = "geography";
      input.dispatchEvent(new Event("change", {bubbles: true}));
    });
    await waitText("#strategy-wizard", "Answer the fictional geography question with the single word fixture.");
    await click("#strategy-wizard button", "Review strategy");
    await waitText("#strategy-wizard", "Prompt Studio fictional-answerer v1 (exact immutable revision");
    await waitText("#strategy-wizard", "Pricing provenance");
    await capture("product-12-prompt-binding");
    await click("#strategy-wizard button", "Register strategy");
    const bindings = await until(async () => {
      const rows = await fetchJson("/v1/research-assets/prompt-bindings?project_id=fixture-optimization&project_version=2");
      return Array.isArray(rows) && rows.length ? rows : null;
    }, "prompt binding recorded");
    await waitText("#registry", "fictional-answerer v1");
    assert(bindings.some(row => row.strategy.strategy_id === "prompt-candidate" && row.prompt.identity === "fictional-answerer" && row.prompt.revision === 1),
      "The strategy is bound to the exact published prompt revision");
    const earlier = await fetchJson("/v1/research-history?project_id=fixture-optimization&project_version=1");
    assert.equal(earlier.items.filter(item => item.report_available).length, 2, "Earlier revision's research is unchanged");

    step("responsive light and dark layouts without horizontal overflow");
    await choose("#project", "fixture-optimization v1");
    for (const [view, name] of [["overview", "overview"], ["optimizer", "optimizer"], ["analytics", "analytics"], ["evidence", "memory"], ["evaluators", "evaluators"], ["datasets", "datasets"]]) {
      await nav(view);
      await waitText("#view-title", {overview: "Overview", optimizer: "Optimizer", analytics: "Analytics", evidence: "Experiment Memory", evaluators: "Evaluators", datasets: "Datasets"}[view]);
      await until(() => evaluate(() => document.querySelector("#status").hidden), view + " loaded");
      for (const [width, label] of [[1440, "desktop"], [1024, "tablet"], [430, "mobile"]]) {
        await command("Emulation.setDeviceMetricsOverride", {width, height: 900, deviceScaleFactor: 1, mobile: false});
        for (const theme of ["light", "dark"]) {
          if ((await evaluate(() => document.documentElement.dataset.theme ?? "light")) !== theme) await click("#theme");
          await evaluate(() => window.scrollTo(0, 0));
          assert(await evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No horizontal overflow: " + view + " at " + width);
          await capture("product-13-" + name + "-" + label + "-" + theme);
        }
      }
      await command("Emulation.setDeviceMetricsOverride", {width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false});
      // Widening the window re-expands the navigation through the media query listener.
      await until(() => evaluate(() => !document.querySelector("#navigation").hidden), "navigation expanded at desktop width");
    }
    step("accessible names, tab semantics and no stored secrets");
    assert(await evaluate(() => [...document.querySelectorAll("button")].filter(b => b.getClientRects().length).every(b => (b.textContent.trim() || b.getAttribute("aria-label")))), "Every visible button has a name");
    await nav("optimizer");
    assert.equal(await evaluate(() => document.querySelectorAll('#optimizer-tabs [role="tab"][aria-selected="true"]').length), 1);
    assert(await evaluate(() => !(JSON.stringify({...localStorage}) + JSON.stringify({...sessionStorage})).match(/fake-|sk-/)));
    assert.equal(JSON.parse(manage("stop")).api, "stopped");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS product acceptance on the shipped CLI provider-fixture: " + steps.length + " steps.");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (cliProviderMode) {
    // The CLI provider-fixture profile: preset model discovery, failed-discovery
    // step states, resume, credential replacement and guided rotation.
    const setup = "#setup";
    const wizard = "#provider-setup";
    const fill = (label, value, scope = setup) => evaluate((css, expected, content) => {
      const host = [...document.querySelectorAll(css + " label")]
        .find(node => node.getClientRects().length && node.firstChild?.textContent === expected);
      if (!host) throw new Error("No visible field labelled " + expected);
      const control = host.querySelector("input, select, textarea");
      control.value = content;
      control.dispatchEvent(new Event("input", {bubbles: true}));
    }, scope, label, value);
    const checkAll = (scope) => evaluate((css) => [...document.querySelectorAll(css + ' input[type="checkbox"]')]
      .filter(control => control.getClientRects().length && !control.checked).forEach(control => control.click()), scope);
    const atStep = (name) => until(async () => (await evaluate(() =>
      document.querySelector('#setup .journey-steps li[aria-current="step"] .step-name')?.textContent ?? "")) === name, "journey step " + name);
    async function choose(selector, label) {
      const value = await until(() => evaluate((css, text) =>
        [...(document.querySelector(css)?.options ?? [])].find((item) => item.textContent.includes(text))?.value, selector, label), label);
      await set(selector, value, "change");
    }
    const stepStates = (scope) => evaluate((css) => [...document.querySelectorAll(css + " .provider-steps li")].map(node => node.textContent), scope);
    const noStoredSecret = () => evaluate(() => !(JSON.stringify({...localStorage}) + JSON.stringify({...sessionStorage})).match(/fake-|sk-not/));
    const connections = async () => JSON.parse(await evaluate(async (token) =>
      JSON.stringify(await (await fetch("/v1/provider-connections", {headers: {Authorization: "Bearer " + token}, cache: "no-store"})).json()), owner));

    await click("#overview button", "Start a research project");
    await atStep("Name the project and research question");
    await fill("Project ID", "cli-preview");
    await fill("Research question", "Does a stricter instruction raise answer accuracy?");
    await click(setup + " button", "Continue");
    await atStep("Choose the model and project budget");
    await click(setup + " button", "Use Mistral Ministral 3 3B (25.12)");
    await fill("Project request limit", "200");
    await fill("Call timeout", "20");
    await fill("Project cost limit", "5.00");
    await click(setup + " button", "Register project");
    await atStep("Connect the provider and verify the model");

    // A non-fictional key is refused by the fixture as an authentication failure.
    await waitText(wizard, "Provider setup wizard");
    await set(wizard + ' input[maxlength="150"]', "CLI Mistral");
    await set(wizard + ' input[maxlength="90"]', "cli-mistral");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Fixture workspace: no provider is contacted.");
    await set(wizard + ' input[type="password"]', "sk-not-fictional");
    await click(wizard + " button", "Next");
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Discovery failed: Check the provider credential and replace it if necessary.");
    assert.deepEqual(await stepStates(wizard), ["Connection · Complete", "Credential · Complete", "Discovery · Failed",
      "Capabilities and pricing · Blocked", "Execution limits · Blocked", "Review and activation · Blocked"]);
    await click(wizard + " button", "Next");
    await waitText(wizard, "Discovery failed, so the credential is not verified.");
    assert.equal(await evaluate(() => document.querySelector("#provider-setup h3").textContent), "Discovery");
    await evaluate((css) => document.querySelector(css)?.scrollIntoView({block: "start"}), "#provider-setup");
    await capture("cli-provider-01-discovery-failed");

    // Resume after reload: the stored key is verified again, nothing is marked complete beyond it.
    await command("Page.reload");
    await signIn(owner, "Owner");
    await nav("setup");
    await atStep("Connect the provider and verify the model");
    await click(wizard + " button", "Resume CLI Mistral · mistral");
    await waitText(wizard, "Resumed the unfinished setup of cli-mistral.");
    assert.deepEqual((await stepStates(wizard)).slice(2), ["Discovery · Current",
      "Capabilities and pricing · Blocked", "Execution limits · Blocked", "Review and activation · Blocked"]);
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Discovery failed: Check the provider credential");
    await click(wizard + " button", "Replace the credential");
    await waitText(wizard, "Pinned credential");
    await click(wizard + " summary", "Replace this credential");
    await set(wizard + ' input[type="password"]', "fake-key-cli-preview");
    await click(wizard + " button", "Store replacement credential");
    await waitText(wizard, "Replacement credential stored and pinned. Verify it with discovery.");
    assert(await noStoredSecret(), "No credential may be stored in the browser");
    let rows = (await connections()).filter(row => row.ref.identity === "cli-mistral");
    assert.deepEqual(rows.map(row => [row.ref.revision, row.credential.revision, row.enabled]), [[1, 1, false], [2, 2, false]]);
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Credential verified · 2 models found.");
    await set(wizard + " select", await evaluate(() => [...document.querySelector("#provider-setup select").options]
      .find(option => option.textContent.startsWith("ministral-3b-2512")).value), "change");
    await click(wizard + " button", "Next");
    await waitText(wizard, "preset mistral-ministral-3b-2512 v1");
    await click(wizard + " button", "Apply verified preset");
    // Unconfirmed statements are marked inline, not only in the summary.
    await click(wizard + " button", "Next");
    await waitText(wizard, "Owner verification: confirm both statements");
    assert.equal(await evaluate((css) => [...document.querySelectorAll(css + ' input[aria-invalid="true"][type="checkbox"]')].length, wizard), 2);
    assert.equal(await evaluate((css) => [...document.querySelectorAll(css + " .error-text")].filter(node => node.getClientRects().length && node.textContent.startsWith("Required: confirm")).length, wizard), 2);
    await checkAll(wizard);
    assert.equal(await evaluate((css) => document.querySelectorAll(css + ' input[aria-invalid="true"]').length, wizard), 0);
    await click(wizard + " button", "Next");
    await fill("Maximum output tokens per request", "512", wizard);
    await fill("Maximum lifetime requests", "100", wizard);
    await fill("Maximum lifetime cost", "5.00", wizard);
    await waitText(wizard, "USD 0.0262656 at the maximum output");
    await click(wizard + " button", "Next");
    await click(wizard + ' input[type="checkbox"]');
    await click(wizard + " button", "Confirm setup");
    await waitText(wizard, "Provider setup complete");
    rows = (await connections()).filter(row => row.ref.identity === "cli-mistral");
    assert.deepEqual(rows.at(-1).credential, {identity: "cli-mistral-credential", revision: 2});
    assert(rows.at(-1).enabled && rows.at(-1).allowed_models.includes("ministral-3b-2512"));
    await click(wizard + " button", "Continue to strategies");
    await atStep("Register the baseline strategy");
    await set("#strategy-wizard-prompt", "Answer as JSON.");
    await click("#strategy-wizard button", "Review strategy");
    await click("#strategy-wizard button", "Register strategy");
    await atStep("Register a candidate strategy");
    await evaluate((css) => document.querySelector(css)?.scrollIntoView({block: "start"}), "#strategy-wizard");
    await capture("cli-provider-02-baseline-registered");

    // Guided rotation of the enabled connection.
    await nav("providers");
    await choose("#providers select", "CLI Mistral");
    // Discovery ran on the disabled setup revision; the enabled revision shows
    // where, with which credential, and that it is not recorded for itself.
    await waitText("#providers", "Not run on this revision · verified on revision");
    await waitText("#providers", "This revision pins the same, unrevoked credential");
    const rotation = "#credential-rotation";
    await waitText(rotation, "Retire the previous credential · Current");
    await click(rotation + " summary", "Start a credential rotation");
    await set(rotation + ' input[type="password"]', "fake-key-rotated");
    await click(rotation + " button", "Store replacement credential");
    await waitText(rotation, "Review the replacement revision · Current");
    await waitText(rotation, "changes only the credential, from cli-mistral-credential v2 to cli-mistral-credential v3");
    await click(rotation + " button", "Register the replacement revision");
    await waitText(rotation, "Verify the new credential · Current");
    await click(rotation + " button", "Verify the new credential");
    await waitText(rotation, "Activate the new revision · Current");
    await waitText(rotation, "Affected strategy bindings · 1");
    await click(rotation + " button", "Activate the new revision");
    await waitText(rotation, "Retire the previous credential · Current");
    for (const revision of [1, 2]) {
      await click(rotation + " button", "Revoke cli-mistral-credential v" + revision);
      await waitText("#providers", "Previous credential revoked.");
    }
    await waitText(rotation, "Last rotation complete. The connection pins the current credential cli-mistral-credential v3.");
    rows = (await connections()).filter(row => row.ref.identity === "cli-mistral");
    assert.deepEqual(rows.slice(-2).map(row => [row.credential.revision, row.enabled]), [[3, false], [3, true]]);
    assert(!(await includes("#providers", "fake-key")));
    await evaluate((css) => document.querySelector(css)?.scrollIntoView({block: "start"}), "#credential-rotation");
    await capture("cli-provider-03-rotation-complete");
    assert.deepEqual(consoleErrors, []);
    console.log("PASS CLI provider-fixture profile: preset discovery, failed-discovery states, resume, replacement and rotation.");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (uatMode) {
    async function chooseLabel(selector, label) {
      const value = await until(() => evaluate((css, expected) => [...(document.querySelector(css)?.options ?? [])]
        .find(option => option.textContent.includes(expected))?.value, selector, label), label);
      await set(selector, value, "change");
    }
    const project = "fixture-openai";
    await click("#sign-out");
    await set("#key", "invalid-fictional-key");
    await click("#connect");
    await waitText("#sign-in-status", "did not recognize the API key");
    const expiredKey = issue("owner", "browser-expiring", 1);
    await delay(1200);
    await set("#key", expiredKey);
    await click("#connect");
    await waitText("#sign-in-status", "key has expired");
    await signIn(owner, "Owner");
    await chooseLabel("#project", project);
    await nav("providers");
    await chooseLabel("#providers select", "Fixture · openai");
    await click("#providers button", "Verify authentication and discover models");
    await waitText("#providers", "Already registered");
    assert(!(await evaluate(() => [...document.querySelectorAll("#providers button")].some(control =>
      control.textContent === "Register sample-001"))));
    await evaluate(() => [...document.querySelectorAll("#providers h2")].find(node => node.textContent === "Model discovery")
      .scrollIntoView({block: "start"}));
    await capture("uat-registered-model-discovery");

    await click("#providers button", "Start provider setup");
    const wizard = "#provider-setup";
    const wizardFields = wizard + " input";
    const fillLabel = (label, value) => evaluate((expected, content) => {
      const host = [...document.querySelectorAll("#provider-setup label")]
        .find(node => node.getClientRects().length && node.firstChild?.textContent === expected);
      const control = host.querySelector("input, select");
      control.value = control.tagName === "SELECT" ?
        [...control.options].find(option => option.textContent === content).value : content;
      control.dispatchEvent(new Event(control.tagName === "SELECT" ? "change" : "input", {bubbles: true}));
    }, label, value);
    const checkAll = () => evaluate(() => [...document.querySelectorAll('#provider-setup input[type="checkbox"]')]
      .filter(control => !control.closest("label")?.textContent.startsWith("Reasoning model") && control.getClientRects().length && !control.checked).forEach(control => control.click()));
    await set(wizardFields + '[maxlength="150"]', "Fictional onboarding");
    await set(wizardFields + '[maxlength="90"]', "uat-onboarding");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Write-only provider API key");
    await click(wizard + " button", "Previous");
    assert.equal(await evaluate(css => document.querySelector(css).value, wizardFields + '[maxlength="150"]'), "Fictional onboarding");
    await click(wizard + " button", "Next");
    await set(wizardFields + '[type="password"]', "fake-browser-credential-value");
    await click(wizard + " button", "Next");
    // Discovery is the primary action; the picker stays hidden until results arrive.
    await waitText(wizard, "Not checked yet");
    assert(!(await includes(wizard, "Search discovered model identities")) ||
      !(await evaluate(() => [...document.querySelectorAll("#provider-setup label")]
        .some(node => node.getClientRects().length && node.firstChild?.textContent === "Search discovered model identities"))));
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Catalogue access verified");
    await waitText(wizard, "model");
    await chooseLabel(wizard + " select", "sample-001");
    await click(wizard + " button", "Next");
    await waitText(wizard, "No verified preset exists for sample-001");
    // No fixture defaults: capability fields start empty.
    assert(await evaluate(() => [...document.querySelectorAll("#provider-setup label")]
      .find(node => node.firstChild?.textContent === "Model context tokens").querySelector("input").value === ""));
    await click(wizard + " button", "Next");
    await waitText(wizard, "Capability and pricing source: enter an HTTPS address.");
    await fillLabel("Capability and pricing source (HTTPS)", "https://example.invalid/fixture-rates");
    await fillLabel("Pricing assumptions", "Synthetic rates for the fixture");
    await fillLabel("Model context tokens", "512");
    await fillLabel("Model input tokens", "256");
    await fillLabel("Input USD per million", "1");
    await fillLabel("Output USD per million", "2");
    await fillLabel("Cached read USD per million", "1");
    await waitText(wizard, "Time zone:");
    await checkAll();
    await click(wizard + " button", "Next");
    await waitText(wizard, "These are your spending and safety choices");
    await fillLabel("Maximum output tokens per request", "32");
    await fillLabel("Maximum lifetime requests", "1");
    await fillLabel("Maximum lifetime cost", "0.01");
    // (256 × 1 + 32 × 2) / 1,000,000, exact and without scientific notation.
    await waitText(wizard, "USD 0.00032 at the maximum output");
    await waitText(wizard, "not a latency measurement");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Review and activation");
    await click(wizard + ' input[type="checkbox"]');
    await waitText(wizard, "Enabled");
    await click(wizard + ' input[type="checkbox"]');
    await waitText(wizard, "Disabled");
    await capture("uat-provider-activation-review");
    await click(wizard + " button", "Confirm setup");
    await waitText(wizard, "Connection registered but disabled");
    assert(await includes(wizard, "Disabled"));
    assert(await includes(wizard, "Same profile (documented input limit)"));
    assert(await evaluate(async (token) => {
      const query = "?connection_id=uat-onboarding";
      const headers = {Authorization: "Bearer " + token};
      const read = path => fetch(path + query, {headers}).then(response => response.json());
      const [models, prices] = await Promise.all([read("/v1/provider-models"), read("/v1/provider-prices")]);
      return models.length === 1 && models.some(model => model.capabilities.reasoning === false && model.capabilities.cache_write_billing === "none") &&
        prices.some(price => Number(price.tiers[0].cached_read) === 1);
    }, owner));

    // A Mistral snapshot can use a verified combined context bound without a separate input limit.
    await nav("providers");
    await click("#providers button", "Start provider setup");
    await fillLabel("Provider", "mistral");
    await set(wizardFields + '[maxlength="150"]', "Fictional Mistral context bound");
    await set(wizardFields + '[maxlength="90"]', "uat-mistral-context");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Write-only provider API key");
    // Leave after registration, reload the view and resume without a duplicate.
    await nav("overview");
    await nav("providers");
    await click("#providers button", "Start provider setup");
    await click(wizard + " button", "Resume Fictional Mistral context bound · mistral");
    await waitText(wizard, "Resumed the unfinished setup of uat-mistral-context");
    await waitText(wizard, "Write-only provider API key");
    await set(wizardFields + '[type="password"]', "fake-browser-credential-value");
    await click(wizard + " button", "Next");
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Catalogue access verified");
    await chooseLabel(wizard + " select", "sample-001");
    await click(wizard + " button", "Next");
    assert(!(await includes(wizard, "Combined context source")));
    await fillLabel("Capability and pricing source (HTTPS)", "https://example.invalid/fixture-rates");
    await fillLabel("Pricing assumptions", "Synthetic rates for the fixture");
    await fillLabel("Input USD per million", "0.1");
    await fillLabel("Output USD per million", "0.1");
    await fillLabel("Cached read USD per million", "0.1");
    await fillLabel("Input bound", "Verified combined context bound");
    await waitText(wizard, "Combined context source");
    await waitText(wizard, "uat-mistral-context-model-object attests structured object requests");
    assert(!(await evaluate(() => [...document.querySelectorAll("#provider-setup label")]
      .some(node => node.getClientRects().length && node.firstChild?.textContent === "Model input tokens"))));
    await fillLabel("Model context tokens", "262144");
    await evaluate(() => [...document.querySelectorAll("#provider-setup label.check-field")]
      .find(node => node.textContent.startsWith("I verified the snapshot")).querySelector("input").click());
    await click(wizard + " button", "Next");
    await waitText(wizard, "Enter an HTTPS source for the combined context bound");
    await fillLabel("Combined context source (HTTPS)", "https://example.invalid/fixture-context-bound");
    await checkAll();
    await capture("uat-mistral-combined-context-bound");
    await click(wizard + " button", "Next");
    await waitText(wizard, "262,144 tokens (the whole combined context)");
    await fillLabel("Maximum output tokens per request", "512");
    await fillLabel("Maximum lifetime requests", "15");
    await fillLabel("Maximum lifetime cost", "0.50");
    await waitText(wizard, "USD 0.0262656 at the maximum output");
    await waitText(wizard, "Requests the cost limit covers at worst case");
    await capture("uat-provider-reservation");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Review and activation");
    await click(wizard + " button", "Confirm setup");
    // Left disabled: the status is truthful and enabling is an explicit choice.
    await waitText(wizard, "Connection registered but disabled");
    await waitText(wizard, "Not enabled");
    assert(!(await includes(wizard, "Provider setup complete")), "A disabled connection is not reported as complete");
    assert(await evaluate((css) => [...document.querySelectorAll(css + " button")].some(node => node.textContent === "Enable this connection"), wizard));
    assert(await evaluate(async (token) => {
      const query = "?connection_id=uat-mistral-context";
      const headers = {Authorization: "Bearer " + token};
      const read = path => fetch(path, {headers}).then(response => response.json());
      const [models, connections] = await Promise.all([read("/v1/provider-models" + query), read("/v1/provider-connections")]);
      const text = models.find(item => item.ref.identity === "uat-mistral-context-model");
      const object = models.find(item => item.ref.identity === "uat-mistral-context-model-object");
      const bound = text?.context_bound;
      const latest = connections.filter(item => item.ref.identity === "uat-mistral-context");
      return models.length === 2 && text.capabilities.max_input_tokens === null &&
        text.capabilities.max_context_tokens === 262144 && text.capabilities.max_output_tokens === 512 &&
        bound?.request_contract === "mistral-chat-completions-stateless-text-v1" && bound.max_context_tokens === 262144 &&
        object?.context_bound?.request_contract === "mistral-chat-completions-stateless-object-v1" &&
        bound.model === "sample-001" && bound.source_url === "https://example.invalid/fixture-context-bound" &&
        latest.length === 2 && latest.at(-1).limits.max_input_tokens === 262144 &&
        latest.at(-1).limits.max_output_tokens === 512 && latest.at(-1).limits.max_cost_usd === "0.50";
    }, owner));

    await nav("playground");
    await set("#playground select", "0", "change");
    await waitText("#playground", "No usable authorization");
    await waitText("#playground", "gemini-candidate v1");
    const runtimeOptions = await evaluate(() => ({
      strategies: [...document.querySelector("#playground-authorization-route").options].map(option => option.textContent),
      grants: [...document.querySelector("#playground-runtime-authorization").options].map(option => [option.textContent, option.disabled]),
    }));
    assert(!runtimeOptions.strategies.some(label => label.includes("gemini-candidate")), JSON.stringify(runtimeOptions));
    assert(runtimeOptions.grants.some(([label, disabled]) => disabled && label.includes("expired")), JSON.stringify(runtimeOptions));
    assert(runtimeOptions.grants.some(([label, disabled]) => disabled && label.includes("no runtime-eligible binding")), JSON.stringify(runtimeOptions));
    assert.equal(await evaluate(() => document.querySelector("#playground-runtime-authorization").value), "");
    await set("#playground-provider-input", "Fictional request for runtime recovery");
    await click("#playground button", "Prepare runtime authorization");
    const grant = "#playground details[open]:has(input[placeholder='Optional short authorization ID'])";
    await waitText(grant, "Review a replacement for authorize-openai");
    assert(await evaluate(css => [...document.querySelectorAll(css + " select")][1].selectedOptions[0].textContent.includes("standard v1"), grant));
    await capture("uat-expired-authorization-recovery");
    await click(grant + " button", "Review configuration");
    await waitText(grant, "Confirm registration");
    await click(grant + " button", "Confirm issue runtime authorization");
    await waitText("#playground", "Authorization issued");
    assert(!(await includes("#playground", "No usable authorization")));
    await click("#playground button", "Validate and preview");
    await waitText("#playground", "Server-selected strategy");
    await waitText("#playground", "standard v1");
    await evaluate(() => [...document.querySelectorAll("#playground h2")].find(node => node.textContent === "Reviewed decision")
      .scrollIntoView({block: "start"}));
    await capture("uat-server-selected-baseline");
    await click("#playground button", "Execute reviewed request");
    await waitText("#playground", "Structured output");
    await evaluate(() => [...document.querySelectorAll("#playground h2, #playground h3")].find(node => node.textContent === "Structured output")
      .scrollIntoView({block: "center"}));
    await capture("uat-runtime-output");

    await nav("registry");
    await waitText("#registry", "gemini-candidate v1");
    await click('#registry button[data-strategy="gemini-candidate"]', "View details");
    await waitText("#strategy-detail", "Research candidate");
    await capture("uat-strategy-roles");
    await click("#registry button", "Open development studies");
    await waitText("#provider-study", "Provider research study");
    await waitText("#provider-study", "gemini-candidate v1");
    assert(await evaluate(() => document.querySelector("#project").selectedOptions[0].textContent.includes("fixture-openai")));

    // Visit each module with the same workspace project and wait for its first meaningful state.
    const modules = [
      ["overview", "#overview", "Research workspace"], ["projects", "#projects", "Project"],
      ["playground", "#playground", "Research Playground"], ["jobs", "#provider-study", "Provider research study"],
      ["prompts", "#prompts", "Prompt"], ["datasets", "#datasets", "Project datasets"],
      ["evaluators", "#evaluators", "Project evaluators"], ["optimizer", "#workspace-tabs", "AI-assisted optimization"],
      ["evidence", "#evidence-list", "Legacy experiment records"], ["analytics", "#analytics", "Compare compatible experiments"],
      ["providers", "#providers", "Provider connections"], ["registry", "#registry", "Registered strategy versions"],
      ["access", "#access", "Runtime authorizations"], ["decisions", "#receipt-form", "Request"], ["system", "#system", "Worker liveness"],
    ];
    for (const [view, selector, expected] of modules) {
      await nav(view);
      await waitText(selector, expected);
      assert(await evaluate(() => document.querySelector("#project").selectedOptions[0].textContent.includes("fixture-openai")));
    }
    await waitText("#system", "No heartbeat observed");
    const worker = start(python, [...fixture, "work"]);
    try {
      await until(async () => evaluate(async (token) => {
        const response = await fetch("/v1/worker-status", {headers: {Authorization: "Bearer " + token}});
        return response.ok && (await response.json()).state === "recent";
      }, owner), "running worker heartbeat");
      await refreshView("#system");
      await waitText("#system", "Recent heartbeat");
      await capture("uat-worker-readiness");
    } finally { await stop(worker); }
    await command("Page.reload");
    await until(() => evaluate(() => document.querySelector("#sign-in")?.open), "fresh authentication after reload");
    await signIn(owner, "Owner");
    assert(await evaluate(() => document.querySelector("#project").selectedOptions[0].textContent.includes("fixture-openai") &&
      !JSON.stringify(sessionStorage).includes("browser-owner.")));

    await nav("projects");
    await click("#projects summary", "Register project version");
    await click("#projects button", "Review configuration");
    await click("#projects button", "Confirm register project version");
    await waitText("#project-context", "FIXTURE-OPENAI V2");
    await click("#projects summary", "Register task version");
    await chooseLabel("#projects details[open] .fields select", "fixture-openai v1");
    await chooseLabel("#projects details[open] .fields div label select", "answer v1");
    await click("#projects details[open] button", "Review configuration");
    await click("#projects button", "Confirm register task version");
    await waitText("#projects", "answer v1");

    await nav("registry");
    await click("#registry summary", "Register strategy version");
    await chooseLabel("#strategy-allowed-revision", "standard v1");
    await chooseLabel("#strategy-provider-binding", "fixture-openai v2");
    const strategyForm = "#registry details[open] ";
    await set(strategyForm + '[data-config-field="registration.option.task_families"]', "answer", "change");
    await set(strategyForm + '[data-config-field="provider.system_prompt"]', "Return a fictional answer as JSON.", "change");
    await set(strategyForm + '[data-config-field="registration.option.estimated_cost_usd"]', "0.001", "change");
    await set(strategyForm + '[data-config-field="registration.option.estimated_latency_ms"]', "12", "change");
    await click("#registry button", "Review configuration");
    await waitText("#registry", "Confirm registration");
    assert(await evaluate(() => [...document.querySelectorAll("#registry details[open] select")]
      .some(picker => picker.selectedOptions[0]?.textContent === "provider-structured-text")));
    await evaluate(() => [...document.querySelectorAll("#registry h3")].find(node => node.textContent === "Confirm registration")
      .scrollIntoView({block: "center"}));
    await capture("uat-guided-strategy-registration");
    await click("#registry button", "Confirm register strategy version");
    await waitText("#registry", "Eligible for runtime review");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS isolated UAT: authentication, retained project, provider wizard, candidate exclusion, expired grant recovery, runtime receipt, all-module navigation and worker liveness.");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (journeyMode) {
    // Empty workspace to optimizer report through "Start a research project".
    const setup = "#setup";
    const steps = [];
    const step = (name) => { steps.push(name); console.log("journey step " + steps.length + ": " + name); };
    const fill = (label, value, scope = setup) => evaluate((css, expected, content) => {
      const host = [...document.querySelectorAll(css + " label")]
        .find(node => node.getClientRects().length && node.firstChild?.textContent === expected);
      if (!host) throw new Error("No visible field labelled " + expected);
      const control = host.querySelector("input, select, textarea");
      control.value = control.tagName === "SELECT" ?
        [...control.options].find(option => option.textContent === content).value : content;
      control.dispatchEvent(new Event(control.tagName === "SELECT" ? "change" : "input", {bubbles: true}));
    }, scope, label, value);
    const checkAll = (scope) => evaluate((css) => [...document.querySelectorAll(css + ' input[type="checkbox"]')]
      .filter(control => control.getClientRects().length && !control.checked).forEach(control => control.click()), scope);
    const current = () => evaluate(() => document.querySelector('#setup .journey-steps li[aria-current="step"] .step-name')?.textContent ?? "");
    const atStep = (name) => until(async () => (await current()) === name, "journey step " + name);
    const noStoredSecret = () => evaluate(() => {
      const stored = JSON.stringify({...localStorage}) + JSON.stringify({...sessionStorage});
      return !stored.includes("fake-") && !stored.includes("billing-once");
    });

    step("empty workspace offers the journey");
    await waitText("#overview", "Start a workspace");
    await click("#overview button", "Start a research project");
    await waitText(setup, "Set up a complete study or optimization from an empty workspace.");
    await capture("journey-01-empty-workspace");

    step("project and research question, with field-specific validation");
    await atStep("Name the project and research question");
    await fill("Project ID", "bad id");
    await fill("Research question", "Does a stricter instruction raise answer accuracy?");
    await click(setup + " button", "Continue");
    await waitText(setup, "Project ID: use letters, digits");
    await fill("Project ID", "journey-lab");
    await click(setup + " button", "Continue");

    step("model and project budget");
    await atStep("Choose the model and project budget");
    await click(setup + " button", "Use Mistral Ministral 3 3B (25.12)");
    await fill("Project request limit", "200");
    await fill("Call timeout", "20");
    await click(setup + " button", "Register project");
    await waitText(setup, "Project cost limit: enter a USD amount");
    await fill("Project cost limit", "5.00");
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-02-model-budget");
    await click(setup + " button", "Register project");
    await atStep("Connect the provider and verify the model");

    step("reload resumes from server state without storing secrets");
    await command("Page.reload");
    await signIn(owner, "Owner");
    await nav("setup");
    await atStep("Connect the provider and verify the model");
    assert(await noStoredSecret(), "No credential may be stored in the browser");

    step("provider connection and write-only credential");
    const wizard = "#provider-setup";
    await waitText(wizard, "Provider setup wizard");
    assert.equal(await evaluate(() => document.querySelector("#provider-setup select").selectedOptions[0].textContent), "mistral");
    await set(wizard + ' input[maxlength="150"]', "Journey Mistral");
    await set(wizard + ' input[maxlength="90"]', "journey-mistral");
    await click(wizard + " button", "Next");
    await set(wizard + ' input[type="password"]', "fake-journey-billing-once");
    await click(wizard + " button", "Next");
    assert(await noStoredSecret(), "No credential may be stored in the browser");

    step("discovery shows a classified HTTP 402 failure, then succeeds on retry");
    await click(wizard + " button", "Verify credential and discover models");
    await waitText(wizard, "Discovery failed: The provider refused the request for billing reasons.");
    await capture("journey-03-discovery-billing-error");
    await click(wizard + " button", "Try discovery again");
    await waitText(wizard, "Credential verified · 2 models found.");
    await set(wizard + " select", await evaluate(() => [...document.querySelector("#provider-setup select").options]
      .find(option => option.textContent.startsWith("ministral-3b-2512")).value), "change");
    await click(wizard + " button", "Next");

    step("verified preset with provenance fills documented capabilities and pricing");
    await waitText(wizard, "preset mistral-ministral-3b-2512 v1 · verified 2026-12-06");
    await click(wizard + " button", "Apply verified preset");
    await waitText(wizard, "Preset applied");
    assert.equal(await evaluate(() => [...document.querySelectorAll("#provider-setup label")]
      .find(node => node.firstChild?.textContent === "Model context tokens").querySelector("input").value), "262144");
    await waitText(wizard, "journey-mistral-model-object attests structured object requests");
    await checkAll(wizard);
    await capture("journey-04-verified-preset");
    await click(wizard + " button", "Next");

    step("execution limits with the automatic worst-case reservation");
    await fill("Maximum output tokens per request", "512", wizard);
    await fill("Maximum lifetime requests", "100", wizard);
    await fill("Maximum lifetime cost", "5.00", wizard);
    await waitText(wizard, "USD 0.0262656 at the maximum output");
    await capture("journey-05-reservation");
    await click(wizard + " button", "Next");
    await waitText(wizard, "Review and activation");
    await click(wizard + ' input[type="checkbox"]');
    await waitText(wizard, "Enabled");
    await click(wizard + " button", "Confirm setup");
    await waitText(wizard, "Provider setup complete");
    await click(wizard + " button", "Continue to strategies");
    await atStep("Register the baseline strategy");

    step("baseline strategy: only text-compatible profiles are offered");
    const strategy = "#strategy-wizard";
    await waitText(strategy, "Hidden because their attested contract does not match this role: journey-mistral-model-object.");
    await waitText(strategy, "not a measured latency");
    await set("#strategy-wizard-prompt", "Answer as JSON.");
    await click(strategy + " button", "Review strategy");
    await waitText(strategy, "Reservation and registered estimate");
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-06-baseline-review");
    await click(strategy + " button", "Register strategy");
    await atStep("Register a candidate strategy");

    step("candidate strategy");
    await set("#strategy-wizard-prompt", "Answer briefly as JSON.");
    await set("#strategy-wizard-output", "32");
    await click(strategy + " button", "Review strategy");
    await click(strategy + " button", "Register strategy");
    await atStep("Register the optimizer generator");

    step("generator: object profile only and the canonical proposal schema");
    await waitText(strategy, "Hidden because their attested contract does not match this role: journey-mistral-model.");
    await waitText(strategy, "operation · string · one of revise-instructions");
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-07-generator-schema");
    await click(strategy + " button", "Review strategy");
    await waitText(strategy, "Canonical proposal object");
    await click(strategy + " button", "Register strategy");
    await atStep("Add development and held-out cases");

    step("dataset: import validation, duplicate inputs, then manual cases with both splits");
    await fill("Entry", "Import JSON, JSONL or CSV");
    await fill("Format", "CSV");
    await set(setup + " textarea", "case_id,question\nx,y\n");
    await click(setup + " button", "Save and publish dataset");
    await waitText(setup, "The import could not be read.");
    await fill("Entry", "Enter cases here");
    await fill("Input 1", "Fictional question one");
    await fill("Expected answer 1", "fixture");
    await fill("Input 2", "Fictional question one");
    await fill("Expected answer 2", "fixture");
    await fill("Input 3", "Fictional held-out question");
    await fill("Expected answer 3", "fixture");
    await click(setup + " button", "Save and publish dataset");
    await waitText(setup, "Cases: every input must be unique across splits.");
    await fill("Input 2", "Fictional question two");
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-08-dataset");
    await click(setup + " button", "Save and publish dataset");
    await atStep("Choose, preview and publish the evaluator");

    step("evaluator preview and publication");
    await click(setup + " button", "Preview comparison");
    await waitText(setup, "Pass: this answer would be accepted.");
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-09-evaluator-preview");
    await click(setup + " button", "Publish evaluator");
    await atStep("Register the evaluated task");

    step("task revision with the published dataset and evaluator digests");
    await waitText(setup, "Dataset digest");
    await click(setup + " button", "Register task");
    await atStep("Link the development suite");

    step("linked suite requires the synthetic declaration, then registers task v2");
    await click(setup + " button", "Link suite");
    await waitText(setup, "Confirm that the development split contains fictional fixtures");
    await checkAll(setup);
    await click(setup + " button", "Link suite");
    await atStep("Register the candidate-generation task");

    step("candidate-generation task with the suite digests");
    await click(setup + " button", "Register generation task");
    await atStep("Run a study or the optimizer");
    const digests = await evaluate(async (token) => {
      const headers = {Authorization: "Bearer " + token};
      const tasks = await (await fetch("/v1/tasks?project_id=journey-lab&project_version=1", {headers})).json();
      return tasks.items.map(row => [row.scope.task_id, row.scope.task_version, row.decision.dataset_sha256, row.decision.evaluator_sha256]);
    }, owner);
    assert.equal(digests.length, 3, JSON.stringify(digests));
    assert(digests.every(([, , dataset, evaluator]) => !/^0+$/.test(dataset) && !/^0+$/.test(evaluator)), "No placeholder digests");
    const suiteTask = digests.find(([id, version]) => id === "answer" && version === 2);
    const generationTask = digests.find(([id]) => id === "answer-generation");
    assert.deepEqual(generationTask.slice(2), suiteTask.slice(2));
    await evaluate(() => document.querySelector("#setup .panel > div > h3")?.scrollIntoView({block: "start"}));
    await capture("journey-10-handoff");

    step("handoff to the Optimizer with the research question as objective");
    await click(setup + " button", "Open the Optimizer");
    const area = "#provider-optimization";
    await waitText(area, "Provider-assisted optimization");
    assert.equal(await evaluate(() => document.querySelector("#optimization-objective").value), "Does a stricter instruction raise answer accuracy?");

    step("insufficient budget is refused before any run");
    await set("#optimization-max-cost-usd", "0.01");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "worst-case reservation is larger than the cost limit");
    await set("#optimization-max-cost-usd", "2");
    await set("#optimization-max-iterations", "2");
    await set("#optimization-max-candidates", "2");
    await evaluate(() => document.querySelector('[data-optimization-operation="adjust-output-limit"]').click());
    // Fewer development cases mean fewer requests: run on one of the two.
    await evaluate(() => { document.querySelector(".advanced-limits").open = true; });
    await evaluate(() => document.querySelector('[data-optimization-case="case-002"]').click());
    await click(area + " button", "Preflight optimization");
    await waitText(area, "Resource review");
    await capture("journey-11-optimizer-review");

    step("duplicate approval queues one run, which waits for an unavailable worker");
    await evaluate(() => {
      const approve = [...document.querySelectorAll("#provider-optimization button")].find(item => item.textContent === "Approve and queue optimization");
      approve.click();
      approve.click();
    });
    await waitText(area, "Optimization queued");
    await waitText(area, "Waiting for a worker to claim the job.");
    const queued = await evaluate(async (token) => {
      const headers = {Authorization: "Bearer " + token};
      const work = await (await fetch("/v1/workspace?project_id=journey-lab&project_version=1", {headers})).json();
      return work.recent_jobs.length;
    }, owner);
    assert.equal(queued, 1, "A double click must queue exactly one run");

    step("worker runs the plan; the report explains the invalid proposal and offending field");
    const journeyWorker = start(python, [...fixture, "work"]);
    await until(() => includes(area, "Iteration limit reached"), "journey optimization", 90_000);
    await click(area + " button", "Show report");
    await waitText("#optimization-diagnosis", "Offending fields");
    await waitText("#optimization-diagnosis", "system_prompt");
    await waitText(area, "Input and output tokens come from verified provider receipts.");
    await waitText(area, "1 of 1");
    await evaluate(() => document.querySelector("#optimization-diagnosis").scrollIntoView({block: "start"}));
    await capture("journey-12-diagnosis");
    await stop(journeyWorker);

    step("responsive light and dark layouts of the journey");
    await nav("setup");
    await atStep("Run a study or the optimizer");
    for (const [width, label] of [[1440, "desktop"], [1024, "tablet"], [430, "mobile"]]) {
      await command("Emulation.setDeviceMetricsOverride", {width, height: 900, deviceScaleFactor: 1, mobile: false});
      for (const theme of ["light", "dark"]) {
        if ((await evaluate(() => document.documentElement.dataset.theme ?? "light")) !== theme) await click("#theme");
        await evaluate(() => window.scrollTo(0, 0));
        assert(await evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No horizontal overflow at " + width);
        await capture("journey-13-" + label + "-" + theme);
      }
    }
    await command("Emulation.setDeviceMetricsOverride", {width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false});
    assert(await noStoredSecret(), "No credential may be stored in the browser");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS empty-workspace journey: " + steps.length + " steps from an empty workspace to a diagnosed optimizer report.");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (optimizationMode) {
    async function choose(selector, label) {
      const value = await until(() => evaluate((css, text) => {
        return [...(document.querySelector(css)?.options ?? [])].find((item) => item.textContent.includes(text))?.value;
      }, selector, label), label);
      await set(selector, value, "change");
    }
    const area = "#provider-optimization";
    const reveal = (text) => evaluate((css, value) => {
      const found = [...document.querySelectorAll(css + " h2, " + css + " h3, " + css + " dt, " + css + " summary")]
        .filter((item) => item.textContent.includes(value)).at(-1);
      found?.scrollIntoView({block: "start"});
      return Boolean(found);
    }, area, text);
    await choose("#project", "fixture-optimization");
    await nav("optimizer");
    await waitText(area, "Provider-assisted optimization");
    await waitText(area, "Allowed candidate operations");
    assert.equal(await evaluate(() => document.querySelector("#optimization-generator").selectedOptions[0].textContent.startsWith("generator")), true);
    // The workflow tabs decide what is shown: only the AI-assisted configuration is visible.
    await waitText("#workspace-tabs", "AI-assisted optimization");
    assert.equal(await evaluate(() => document.querySelector("#provider-study").hidden), true, "Strategy comparison is hidden on the AI-assisted tab");
    assert(!(await includes("#jobs", "Find a job")), "Job lookup belongs to History & reports");
    assert.equal(await evaluate(() => document.querySelector(".advanced-limits").open), false, "Advanced limits start collapsed");
    // Unsupported operations and invalid limits are explained before any run.
    await evaluate(() => document.querySelector('[data-optimization-operation="adjust-reasoning"]').click());
    await click(area + " button", "Preflight optimization");
    await waitText(area, "does not accept reasoning settings");
    await evaluate(() => document.querySelector('[data-optimization-operation="adjust-reasoning"]').click());
    await set("#optimization-min-quality", "150");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "Minimum quality must be a percentage from 0 to 100.");
    await set("#optimization-min-quality", "50");
    await set("#optimization-max-cost-usd", "0.01");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "worst-case reservation is larger than the cost limit");
    assert(!(await includes(area, "does not have permission")));
    await set("#optimization-max-cost-usd", "1");
    await evaluate(() => document.querySelector('[data-optimization-operation="adjust-output-limit"]').click());
    await set("#optimization-max-iterations", "2");
    await set("#optimization-max-candidates", "2");
    await capture("optimization-configuration");
    await click(area + " button", "Preflight optimization");
    await waitText(area, "Resource review");
    await waitText(area, "Synthetic fixture evidence");
    await waitText(area, "Minimum for one iteration");
    assert.equal(await reveal("Resource review"), true);
    await capture("optimization-resource-review");
    await click(area + " button", "Approve and queue optimization");
    await waitText(area, "Optimization queued");
    // Progress follows the queued run without another click.
    await waitText(area, "Waiting for a worker to claim the job.");
    let worker = start(python, [...fixture, "work"]);
    await until(() => includes(area, "Iteration limit reached"), "live optimization progress", 60_000);
    await waitText(area + " .progress-state", "Completed");
    await waitText(area, "Remaining budget");
    assert.equal(await reveal("Optimization progress"), true);
    await capture("optimization-progress");
    await click(area + " button", "Show report");
    await waitText(area, "Optimization report");
    await waitText(area, "Recommend candidate");
    await waitText(area, "unexpected-field-change");
    await waitText(area, "Development evidence only");
    await waitText(area, "Not performed; no automatic promotion");
    await waitText(area, "Baseline versus recommended candidate");
    await waitText(area, "Not defined (baseline is 0)");
    await waitText(area, "+100 percentage points");
    // The derived diagnosis explains the outcome, the offending field and the token split.
    await waitText("#optimization-diagnosis", "Recommended, awaiting held-out evaluation");
    await waitText("#optimization-diagnosis", "Offending fields");
    await waitText("#optimization-diagnosis", "Approve a separate held-out evaluation of the candidate.");
    await waitText(area, "Input tokens, all cases");
    await waitText(area, "Input and output tokens come from verified provider receipts.");
    assert.equal(await reveal("Optimization report"), true);
    await capture("optimization-report");
    assert.equal(await reveal("Diagnosis"), true);
    await capture("optimization-diagnosis");
    await click(area + " button", "Prepare independent held-out evaluation");
    await set("#holdout-dataset", "0", "change");
    await set("#holdout-evaluator", "0", "change");
    await click(area + " button", "Preflight held-out evaluation");
    await waitText(area, "Paired requests");
    await waitText(area, "First use of this dataset");
    await click(area + " button", "Separately approve held-out evaluation");
    await waitText(area, "Held-out evaluation queued");
    await until(async () => {
      if (await includes(area, "Held-out report")) return true;
      await click(area + " button", "Show held-out report");
      await delay(300);
      return includes(area, "Held-out report");
    }, "held-out report", 60_000);
    await waitText(area, "Supported");
    await waitText(area, "Independent held-out evaluation");
    assert.equal(await reveal("Held-out report"), true);
    await capture("holdout-report");
    await set("#research-playground-input", "Fictional playground question");
    await click(area + " button", "Preview research execution");
    await waitText(area, "Preview digest");
    await evaluate(() => document.querySelector("#research-playground-confirm").click());
    await click(area + " button", "Execute research candidate");
    await waitText(area, "Receipt digest");
    await waitText(area, "Not available from the research playground");
    assert.equal(await reveal("Receipt digest"), true);
    await capture("research-playground");
    await nav("access");
    await waitText("#access", "Research authorizations on this page");
    assert.equal(await evaluate(() => [...document.querySelectorAll("#access details.drawer")]
      .find(item => item.querySelector("summary")?.textContent.startsWith("Research authorizations"))
      ?.innerHTML.includes("Prepare replacement")), false, "Research grants are not replaceable");
    await nav("optimizer");
    await stop(worker);
    await stop(api);
    api = serve(port);
    await until(listeningPort, "restarted optimization API");
    worker = start(python, [...fixture, "work"]);
    await command("Page.reload");
    await signIn(owner, "Owner");
    await choose("#project", "fixture-optimization");
    await nav("optimizer");
    await waitText(area, "Inspect an optimization");
    await click(area + " button", "Show report");
    await waitText(area, "Recommend candidate");
    await click("#optimizer-tabs-compare");
    const comparisonArea = "#comparative-research";
    await click(comparisonArea + " summary", "Prepare a comparison");
    const comparison = {
      draft: {
        comparison_id: "browser-comparison",
        experiment: {identity: "synthetic-comparative", revision: 1},
        scope: {project_id: "fixture-optimization", project_version: 1, task_id: "answer", task_version: 1},
        baseline: {strategy_id: "standard", version: "v1"},
        development_suite: {identity: "synthetic-optimization-suite", revision: 1},
        finalists: ["baseline", "manual"].map(method => ({
          arm_id: method, method, method_version: "v1", run_id: method,
          system_prompt: method === "manual" ? "Answer with the word fixture." : null,
          selection_sha256: "a".repeat(64), search_budget: {}, search_used: {},
        })),
        labels: ["fixture", "unknown"], seed: 42, max_requests: 4, max_cost_usd: "1",
        deadline: new Date(Date.now() + 300_000).toISOString(),
      },
      held_out: {title: "Fictional browser comparison", cases: ["fixture", "unknown"].map(label => ({
        case_id: "comparative-" + label, split: "evaluation",
        input: "Separate fictional comparative case " + label, expected: label,
      }))},
    };
    await evaluate((css, value) => {
      const field = document.querySelector(css + " input[type=file]");
      const transfer = new DataTransfer();
      transfer.items.add(new File([JSON.stringify(value)], "comparison.json", {type: "application/json"}));
      field.files = transfer.files;
      field.dispatchEvent(new Event("change", {bubbles: true}));
    }, comparisonArea, comparison);
    await click(comparisonArea + " button", "Preflight JSON");
    await waitText(comparisonArea, "4 requests · Reserve USD");
    await click(comparisonArea + " button", "Freeze reviewed comparison");
    await set("#comparison-approval-id", "browser-comparison-holdout");
    await click(comparisonArea + " button", "Approve held-out execution");
    await waitText(comparisonArea, "Queued for the research worker.");
    await until(async () => {
      await click(comparisonArea + " button", "Inspect comparison");
      await delay(250);
      return includes(comparisonArea, "Complete paired schedule");
    }, "comparative report", 30_000);
    await waitText(comparisonArea, "Macro F1");
    await waitText(comparisonArea, "synthetic-fixture");
    await click(comparisonArea + " button", "Load comparison history");
    await waitText(comparisonArea, "verified");
    await evaluate((css) => {
      const panel = document.querySelector(css);
      panel.querySelector("details").open = false;
      panel.scrollIntoView({block: "start"});
    }, comparisonArea);
    await capture("comparative-report");
    for (const view of ["evidence", "analytics"]) {
      await nav(view);
      await click("#" + view + " button", "Load verified comparisons");
      await click("#" + view + " button", "browser-comparison");
      await waitText("#" + view, "browser-comparison · synthetic-fixture");
    }
    console.log("PASS Comparative Workstation: preflight, freeze, approval, paired report and verified history.");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS native Chromium optimization mode: configuration, resource review, approval, bounded iterations, rejection, recommendation, separate held-out approval, research playground and restart");
    console.log("Screenshots and isolated fixture state:", directory);
  } else if (providerMode) {
    const providerKinds = ["openai", "anthropic", "gemini", "mistral"];
    const secret = "fake-browser-credential-value";
    async function choose(selector, label) {
      const value = await until(() => evaluate((css, text) => {
        return [...(document.querySelector(css)?.options ?? [])].find((item) => item.textContent.includes(text))?.value;
      }, selector, label), label);
      await set(selector, value, "change");
    }
    await choose("#project", "fixture-openai");
    for (const provider of providerKinds) {
      await nav("providers");
      await click("#providers summary", "Register connection");
      const name = "Browser " + provider;
      const identity = "browser-" + provider;
      if (provider === "openai") {
        for (const [fieldPath, value] of [
          ["ref.identity", identity], ["display_name", name], ["credential.identity", identity + "-vault"],
          ["allowed_models", "sample-001"], ["limits.max_requests", "2"], ["limits.max_cost_usd", "0.01"],
          ["limits.max_input_tokens", "256"], ["limits.max_output_tokens", "32"],
        ]) {
          await set(`#providers details[open] [data-config-field="${fieldPath}"]`, value, "change");
        }
        await evaluate(() => document.querySelector("#providers details[open]").scrollIntoView());
        await capture("provider-guided-connection");
      } else {
        await click("#providers .advanced-config summary", "Advanced configuration JSON");
        await set("#providers details[open] textarea", JSON.stringify({
          ref: {identity, revision: 1}, display_name: name, provider, authentication: "api-key",
          credential: {identity: identity + "-vault", revision: 1}, projects: ["fixture-openai"],
          allowed_models: ["sample-001"], enabled: false,
          limits: {max_requests: 2, max_cost_usd: "0.01", max_input_tokens: 256, max_output_tokens: 32},
        }));
      }
      await click("#providers details[open] button", "Review configuration");
      await click("#providers details[open] button", "Confirm register connection");
      await choose("#providers select", name);
      if (provider === "openai") {
        await waitText("#providers", "Provider management is global");
        await click("#providers button", "Verify authentication and discover models");
        await waitText("#providers", "Discovery failed. Store a credential");
        await evaluate(() => [...document.querySelectorAll("#providers h2")]
          .find(heading => heading.textContent === "Model discovery").scrollIntoView({block: "start"}));
        await capture("provider-discovery-failed");
      }
      await set("#providers input[type=password]", secret);
      await click("#providers button", "Save API key");
      await waitText("#providers", "Credential revision stored");
      assert.equal(await evaluate(() => document.querySelector("#providers input[type=password]")?.value ?? ""), "");
      await click("#providers button", "Verify authentication and discover models");
      await waitText("#providers", "Checking authentication and retrieving models");
      assert(!(await includes("#providers", "Credential revision stored")));
      assert(await evaluate(() => Boolean(document.querySelector("#providers [aria-busy=true]"))));
      await waitText("#providers", "Discovery succeeded. Retrieved 1 model.");
      await waitText("#providers", "Retrieved at");
      await waitText("#providers", "sample-001");
      assert(!(await includes("#providers", secret)));
      if (provider === "openai") {
        await evaluate(() => [...document.querySelectorAll("#providers h2")]
          .find(heading => heading.textContent === "Model discovery").scrollIntoView({block: "start"}));
        await capture("provider-discovery-succeeded");
        await failNextResponse("/v1/provider-connections/" + identity + "/revisions/1/diagnostic");
        await click("#providers button", "Verify authentication and discover models");
        await waitText("#providers", "Discovery failed. Check provider connectivity");
        await assertAcceptedBeforeFailure(200);
        await refreshView("#providers");
        assert(await evaluate(() => document.querySelector("#providers select").selectedOptions[0].textContent.includes("Browser openai")));
        await waitText("#providers", "Discovery succeeded. Retrieved 1 model.");
      }
      assert(await includes("#providers", "Unverified"));
    }
    const identity = "browser-mistral";
    await choose("#project", "fixture-anthropic");
    await waitText("#providers", "browser-mistral v1");
    assert(await evaluate(() => document.querySelector("#project-context").textContent === "Global provider management"));
    assert(await includes("#providers", "Permitted projects"));
    await choose("#project", "fixture-openai");
    await waitText("#providers", "browser-mistral v1");
    await click("#providers summary", "Register connection revision");
    await click("#providers details[open] button", "Review configuration");
    await click("#providers details[open] button", "Confirm register connection revision");
    await waitText("#providers", "Discovery has not been run");
    assert(await evaluate(() => document.querySelector("#providers select").selectedOptions[0].textContent.includes("Browser mistral")));
    await click("#providers button", "Verify authentication and discover models");
    await waitText("#providers", "Discovery succeeded. Retrieved 1 model.");
    const verifiedAt = new Date(Date.now() - 1000).toISOString();
    await click("#providers summary", "Register pricing profile");
    await click("#providers details[open] .advanced-config summary", "Advanced configuration JSON");
    await set("#providers details[open] textarea", JSON.stringify({
      ref: {identity: identity + "-rate", revision: 1}, connection_id: identity, provider: "mistral",
      requested_model: "sample-001", source_url: "https://example.invalid/fictional-prices",
      verified_at: verifiedAt, expires_at: new Date(Date.now() + 3600000).toISOString(),
      reasoning_billing: "included-in-output",
      tiers: [{up_to_input_tokens: null, input: "2", output: "4", cached_read: "1"}],
      assumptions: "Synthetic browser pricing fixture",
    }));
    await click("#providers details[open] button", "Review configuration");
    await click("#providers details[open] button", "Confirm register pricing profile");
    await until(() => evaluate((label) => [...document.querySelectorAll("#providers summary")]
      .some((item) => item.textContent === label), identity + "-rate v1"), "persisted pricing profile");
    await click("#providers button", "Register sample-001");
    const prefilled = await evaluate(() => JSON.parse(document.querySelector("#providers details[open] textarea").value));
    assert.equal(prefilled.requested_model, "sample-001");
    assert.equal(prefilled.enabled, false);
    await evaluate(() => document.querySelector("#providers details[open]").scrollIntoView());
    await capture("provider-guided-model");
    await click("#providers details[open] button", "Review configuration");
    await click("#providers details[open] button", "Confirm register model profile");
    await until(() => evaluate((label) => [...document.querySelectorAll("#providers summary")]
      .some((item) => item.textContent === label), identity + "-model v1"), "persisted model profile");
    assert(await evaluate(() => Object.keys(localStorage).every((key) => key === "aolab-theme") &&
      Object.keys(sessionStorage).every((key) => key === "aolab-project") &&
      !JSON.stringify(sessionStorage).includes("browser-owner.")));

    await nav("playground");
    await set("#playground select", "0", "change");
    await set("#playground-provider-input", "Fictional browser answer");
    await waitText("#playground", "Filter grants by strategy");
    await capture("playground-workstation");
    await click("#playground button", "Validate and preview");
    await waitText("#playground", "Provider request digest");
    const requestId = await copyId("#playground button", "request ID");
    await click("#playground button", "Execute reviewed request");
    await waitText("#playground", "Structured output");
    await waitText("#playground", "Accounting status");
    await waitText("#playground", "estimated");
    await capture("provider-receipt");
    await set("#playground-provider-input", "Fictional uncertain response");
    await click("#playground button", "Validate and preview");
    await waitText("#playground", "Input contract passed");
    const uncertainId = await copyId("#playground button", "request ID");
    await failNextResponse("/v1/executions");
    await click("#playground button", "Execute reviewed request");
    await waitText("#playground", "Look up the original receipt");
    await assertAcceptedBeforeFailure(200);
    const original = submissions.at(-1);
    assert.equal(JSON.parse(original).request.request_id, uncertainId);
    await nav("overview");
    await nav("playground");
    await waitText("#playground", uncertainId);
    await refreshView("#playground");
    await waitText("#playground", uncertainId);
    await click("#playground button", "Retry same request");
    await waitText("#playground", "replayed");
    assert.equal(submissions.at(-1), original);

    await choose("#project", "fixture-mistral");
    await nav("jobs");
    await waitText("#provider-study", "A development study needs a published synthetic dataset");
    await choose("#project", "fixture-openai");
    if (!studyCapacityMode) {
      await createEvidenceAssets();
      await nav("datasets");
      await click("#datasets summary", "Link a development study suite");
      const selectors = await until(async () => evaluate(() => {
        const panel = [...document.querySelectorAll("#datasets details[open]")]
          .find(item => item.querySelector("summary")?.textContent === "Link a development study suite");
        const fields = panel?.querySelectorAll("select");
        if (fields?.length < 3 || !fields?.length) return null;
        return [...fields].map((field, index) => {
          field.id = "test-managed-suite-" + index;
          return "#" + field.id;
        });
      }), "managed suite registration fields");
      for (const selector of selectors) await set(selector, "0", "change");
      await until(() => evaluate(() => {
        const panel = document.querySelector("#test-managed-suite-2")?.closest("details");
        const picker = [...(panel?.querySelectorAll("select") ?? [])].at(3);
        if (!picker) return false;
        picker.id = "test-managed-evaluator-revision";
        return true;
      }), "published evaluator list");
      await set("#test-managed-evaluator-revision", "0", "change");
      await click("#managed-suite-synthetic");
      await click("#datasets button", "Register scoped development suite");
      await waitText("#datasets", "Open Experiments to select it.");
      await nav("jobs");
      await set("#provider-study select", "1", "change");
      await waitText("#provider-study", "managed-");
      assert(!(await includes("#provider-study", "fixture-held-out")));
    }
    await set("#provider-study select", "0", "change");
    await click("#provider-study button", "Preflight study");
    await waitText("#provider-study", "Enter a hypothesis of 1 to 1,000 characters.");
    assert(await evaluate(() => document.activeElement === document.querySelector("#provider-study input[aria-invalid=true]")));
    await set("#study-hypothesis", "Synthetic provider comparison");
    await set('#provider-study [data-study-note="title"]', "Fixture comparison");
    const draft = await evaluate(() => JSON.parse(document.querySelector("#provider-study .advanced-config textarea").value));
    assert.match(draft.hypothesis, /Fixture comparison[\s\S]+Synthetic provider comparison/);
    await waitText("#provider-study", "Planned requests and maximum model calls");
    await capture("guided-experiment");
    if (studyCapacityMode) {
      await set('#provider-study [data-config-field="repetitions"]', "2", "change");
      await click("#provider-study button", "Preflight study");
      await waitText("#provider-study", "Insufficient capacity");
      await waitText("#provider-study", "needs 4 requests; 3 remaining");
      assert(!(await includes("#provider-study", "Freeze study plan")));
    }
    await set('#provider-study [data-config-field="repetitions"]', "1", "change");
    await click("#provider-study button", "Preflight study");
    await waitText("#provider-study", "Preflight complete");
    await waitText("#provider-study", "Remaining at preflight");
    await evaluate(() => [...document.querySelectorAll("#provider-study dt")]
      .find(node => node.textContent === "Plan digest").scrollIntoView({block: "center"}));
    await capture("guided-experiment-preflight");
    await click("#provider-study button", "Freeze study plan");
    await click("#provider-study button", "Approve and queue study");
    await waitText("#job-detail", "queued");
    if (studyCapacityMode) {
      await nav("playground");
      await set("#playground select", "0", "change");
      for (const input of ["Concurrent application one", "Concurrent application two"]) {
        await set("#playground-provider-input", input);
        await click("#playground button", "Validate and preview");
        await click("#playground button", "Execute reviewed request");
        await waitText("#playground", "Structured output");
      }
      await nav("jobs");
      await set("#studio input", draft.study_id);
      await click("#studio button", "Find job receipt");
      await waitText("#job-detail", "queued");
    }
    let worker = start(python, [...fixture, "work", ...(studyCapacityMode ? [] : ["--slow-study"])]);
    if (!studyCapacityMode) {
      await until(() => evaluate(() => {
        const values = Object.fromEntries([...document.querySelectorAll("#job-detail dt")]
          .map(label => [label.textContent, label.nextElementSibling.textContent]));
        return values.Status === "running" && values["Scientific outcome"] === "Pending" &&
          values["Planned attempts"] === "2" && values.Attempted === "1" &&
          values.Successful === "1" && values.Scored === "1" &&
          values.Refused === "0" && values.Uncertain === "0";
      }), "running study shows one of two attempted and scored");
      await evaluate(() => document.querySelector("#job-detail").scrollIntoView({block: "start"}));
      await capture("provider-study-progress");
    }
    await waitText("#job-result", "Provider study artifact");
    await waitText("#job-result", "gemini-candidate");
    await waitText("#job-result", "Differences from baseline");
    await waitText("#job-result", "Hypothesis");
    assert(await includes("#job-result", "Fixture comparison"));
    if (!studyCapacityMode) {
      await click("#job-detail button", "Recover study report");
      await waitText("#job-detail", "Recovered the study report");
    }
    const comparison = await evaluate(() => [...document.querySelector("#job-result table").rows]
      .map(row => [...row.cells].map(cell => cell.textContent)));
    assert.deepEqual(comparison[0].slice(1, 8),
      ["Scored coverage", "Quality", "Input tokens", "Output tokens", "Total tokens", "Estimated cost", "Average latency"]);
    assert.deepEqual(comparison[1].slice(1, 6), ["1 / 1", "100%", "20", "5", "25"]);
    if (!studyCapacityMode) {
      assert.deepEqual(comparison[2].slice(1, 6), ["1 / 1", "100%", "20", "5", "25"]);
      assert(comparison[2][6].startsWith("USD ") && comparison[2][7].endsWith(" ms"));
    }
    if (studyCapacityMode) {
      const details = await evaluate(() => Object.fromEntries([...document.querySelectorAll("#job-detail dt")]
        .map((label) => [label.textContent, label.nextElementSibling.textContent])));
      assert.equal(details.Status, "completed");
      assert.equal(details["Scientific outcome"], "inconclusive");
      assert.equal(details["Planned attempts"], "2");
      assert.equal(details.Refused, "1");
      assert.equal(details.Scored, "1");
      await waitText("#job-result", "abstain");
      await click("#job-result summary", "Observations and effective selection");
      const decision = await evaluate(() => JSON.parse(document.querySelector("#job-result details[open] pre").textContent));
      assert.equal(decision.effective_outcome, "inconclusive");
      assert.equal(decision.effective_selection.action, "abstain");
      assert.equal(decision.recorded_artifact, undefined);
      await click("#job-result summary", "Recorded artifact for reference");
      await waitText("#job-result", "Use the effective decision above.");
      assert.equal(statuses.get(409), 1);
      console.log("PASS study capacity: preflight rejected insufficient remaining quota; later contention produced an inconclusive comparison.");
    }
    await evaluate(() => document.querySelector("#job-result").scrollIntoView({block: "start"}));
    await waitText("#job-result", "Scored coverage by arm");
    await waitText("#job-result", "Estimated cost by arm");
    await capture("provider-study");
    if (!studyCapacityMode) {
      await evaluate(() => [...document.querySelectorAll("#job-result figcaption")]
        .find(node => node.textContent === "Scored coverage by arm").scrollIntoView({block: "center"}));
      await capture("provider-study-charts");
    }


    await click("#sign-out");
    await signIn(reader, "Research");
    await nav("providers");
    await waitText("#providers", "requires a global owner key");
    await click("#sign-out");
    await stop(worker);
    await stop(api);
    api = serve(port);
    await until(listeningPort, "restarted provider API");
    worker = start(python, [...fixture, "work"]);
    await command("Page.reload");
    await signIn(owner, "Owner");
    await choose("#project", "fixture-openai");
    await nav("decisions");
    await set("#receipt-task", "0", "change");
    await set("#receipt-id", requestId);
    await set("#receipt-grant", "authorize-openai");
    await click("#find-receipt");
    await waitText("#receipt-detail", "Provider response ID");
    await nav("jobs");
    await set("#studio input", draft.study_id);
    await click("#studio button", "Find job receipt");
    await waitText("#job-result", "Provider study artifact");
    assert.deepEqual(consoleErrors, []);
    assert.deepEqual(failedRequests, []);
    console.log("PASS native Chromium provider mode: four credential workflows, discovery, pricing, model registration, reviewed inference, uncertain replay, study, roles, and restart");
    console.log("Screenshots and isolated fixture state:", directory);
  } else {
  await waitText("#overview", "No application executions");
  await capture("overview-light");

  await nav("prompts");
  await set("#prompt-identity", "fixture-qa");
  await set("#prompt-title", "Fictional QA prompt");
  await set("#prompt-template", "Answer using the supplied evidence for {{topic}}.");
  await click("#prompts button", "Save prompt draft");
  await waitText("#prompts", "Saved draft edit 1");
  await click("#prompts button", "Publish prompt revision");
  await waitText("#prompts", "Published fixture-qa v1");
  await set("#prompt-template", "Cite the evidence for {{topic}}.");
  await click("#prompts button", "Save prompt draft");
  await waitText("#prompts", "Saved draft edit 2");
  await click("#prompts button", "Publish prompt revision");
  await waitText("#prompts", "Published fixture-qa v2");
  await set("#prompts .panel .guided-fields input:not([id])", "fictional archives");
  await click("#prompts button", "Resolve preview");
  await waitText("#prompts", "Cite the evidence for fictional archives.");
  await set("#prompt-baseline", "1", "change");
  await set("#prompt-candidate", "0", "change");
  await waitText("#prompts", "Baseline · fixture-qa v1");
  await evaluate(() => document.querySelector("#prompts").scrollIntoView());
  await capture("prompt-studio");
  await click("#prompts button", "Clone revision 1");
  await set("#prompt-identity", "fixture-qa-clone");
  await click("#prompts button", "Save prompt draft");
  await waitText("#prompts", "Based on");
  await createEvidenceAssets(true);

  await nav("playground");
  await set("#playground select", "0", "change");
  await click("#playground summary", "Advanced input JSON");
  await set("#playground-request-json", "{");
  await click("#playground button", "Validate and preview");
  await waitText("#playground", "Enter valid JSON");
  await set("#playground-request-json", '{"document":"A","document":"B"}');
  await click("#playground button", "Validate and preview");
  await waitText("#playground", "unique keys");
  await set("#playground-request-json", "{}");
  await click("#playground button", "Validate and preview");
  await waitText("#playground", "did not pass its installed contract");
  await click("#playground button", "Load fictional CV");
  await click("#playground button", "Validate and preview");
  await waitText("#playground", "Input contract passed");
  const executionId = await copyId("#playground button", "request ID");
  await refreshView("#playground");
  await waitText("#playground", executionId);
  await click("#playground button", "Execute reviewed request");
  await waitText("#playground", "Structured output");
  await waitText("#playground", "Rowan Vale");
  await click("#playground button", "Retrieve durable receipt");
  await waitText("#playground", "Loaded persisted execution receipt");
  await evaluate(() => [...document.querySelectorAll("#playground h2")]
    .find((heading) => heading.textContent === "Execution result").scrollIntoView({block: "start"}));
  await capture("playground-receipt");
  await set("#playground select", "0", "change");
  await set("#playground-document",
    "Name: Rowan Vale\nCurrent role: <img data-control-center-probe>\nSkills: Writing");
  await click("#playground button", "Validate and preview");
  await waitText("#playground", "Input contract passed");
  await click("#playground button", "Execute reviewed request");
  await waitText("#playground", "<img data-control-center-probe>");
  assert(await evaluate(() => document.querySelector("[data-control-center-probe]") === null));

  await click("#playground button", "Validate and preview");
  await waitText("#playground", "Input contract passed");
  const lostExecutionId = await copyId("#playground button", "request ID");
  await failNextResponse("/v1/executions");
  await click("#playground button", "Execute reviewed request");
  await waitText("#playground", "Look up the original receipt");
  await assertAcceptedBeforeFailure(200);
  const originalExecution = submissions.at(-1);
  assert.equal(JSON.parse(originalExecution).request.request_id, lostExecutionId);
  await nav("overview");
  await waitText("#overview", "cv-local-parser");
  assert(await includes("#overview", "USD 0"));
  await capture("research-overview");
  await click("#overview button", lostExecutionId);
  await waitText("#receipt-detail", lostExecutionId);
  assert(await evaluate(() => location.hash === "#view/decisions"));
  await nav("playground");
  await waitText("#playground", lostExecutionId);
  await refreshView("#playground");
  await waitText("#playground", lostExecutionId);
  await click("#playground button", "Retry same request");
  await waitText("#playground", "replayed");
  assert.equal(submissions.at(-1), originalExecution);
  await click("#playground button", "Retrieve durable receipt");
  await waitText("#playground", "Loaded persisted execution receipt");

  async function submit(view, label) {
    await nav(view);
    await set("#studio select", "0", "change");
    const prepared = await copyId("#studio button", "job ID");
    await click("#studio button", label);
    await waitText("#studio", "Job accepted");
    await waitText("#job-detail", "queued");
    return prepared;
  }
  const canceledId = await submit("jobs", "Submit benchmark");
  await click("#job-detail button", "Cancel job");
  await waitText("#job-detail", "cancelled");
  await click("#studio button", "Prepare another job");
  const benchmarkId = await copyId("#studio button", "job ID");
  assert.notEqual(benchmarkId, canceledId);
  await failNextResponse("/v1/experiments");
  await click("#studio button", "Submit benchmark");
  await waitText("#studio", "Look up the original job ID");
  await assertAcceptedBeforeFailure(202);
  const originalJob = submissions.at(-1);
  assert.equal(JSON.parse(originalJob).job_id, benchmarkId);
  await nav("overview");
  await nav("jobs");
  await waitText("#studio", benchmarkId);
  await refreshView("#studio");
  await waitText("#studio", benchmarkId);
  await click("#studio button", "Retry same job");
  await waitText("#studio", "Job accepted");
  assert.equal(submissions.at(-1), originalJob);
  await click("#studio button", "Retrieve job receipt");
  await waitText("#job-detail", "queued");
  let worker = start(python, [...fixture, "work"]);
  await waitText("#job-result", "Evidence artifacts");
  assert(await includes("#job-result", "synthetic"));
  await stop(worker);
  await nav("optimizer");
  await set("#studio select", "0", "change");
  await set("#optimizer-max_candidates", "5");
  await set("#optimizer-max_attempts", "9");
  await set("#optimizer-max_cost_usd", "0.009");
  await click("#studio button", "Review optimization plan");
  const optimizerId = await copyId("#studio button", "job ID");
  await failNextResponse("/v1/fixture-optimizations");
  await click("#studio button", "Submit optimization");
  await waitText("#studio", "Look up the original job ID");
  await assertAcceptedBeforeFailure(202);
  const originalOptimization = submissions.at(-1);
  assert.equal(JSON.parse(originalOptimization).max_attempts, 9);
  await click("#studio button", "Retry same job");
  // An accepted optimizer job opens History & reports, where its progress and results live.
  await until(() => evaluate(() => document.querySelector('#optimizer-tabs [data-tab="history"]')?.getAttribute("aria-selected") === "true"), "history tab after acceptance");
  assert(await evaluate(() => document.querySelector("#studio").textContent.includes("Job accepted")));
  assert.equal(submissions.at(-1), originalOptimization);
  await waitText("#job-detail", "queued");
  failedRequests.length = 0;
  worker = start(python, [...fixture, "work"]);
  await waitText("#job-result", "Optimization results");
  await waitText("#job-result", "Rejected proposals");
  await waitText("#job-result", "recommend");
  assert(await includes("#job-result", "Quality versus cost"));
  assert(await includes("#job-list", "completed"));
  await click("#job-result summary", "Frozen limits and evidence");
  await waitText("#job-result", "Request limit");
  await click("#job-result summary", "Frozen limits and evidence");
  await click("#job-result button", "Select held-out revisions");
  await set("#held-out-dataset", "0", "change");
  await set("#held-out-evaluator", "0", "change");
  await click("#job-result button", "Prepare held-out review");
  await waitText("#job-result", "awaiting-authorization");
  assert(!(await includes("#job-result", " Oak ")));
  await evaluate(() => document.querySelector("#job-result > :last-child").scrollIntoView({block: "start"}));
  await capture("optimizer-held-out");
  if (await includes("#theme", "Dark theme")) await click("#theme");
  assert.equal(await evaluate(() => document.documentElement.dataset.theme), "dark");
  await evaluate(() => document.querySelector("#job-result").scrollIntoView({block: "start"}));
  await capture("optimizer-dark");
  await command("Emulation.setDeviceMetricsOverride", {width: 1024, height: 900, deviceScaleFactor: 1, mobile: false});
  await nav("overview");
  await waitText("#overview", "Recent research");
  assert(await evaluate(() => innerWidth === 1024 && document.documentElement.scrollWidth <= innerWidth));
  assert(await evaluate(() => !document.querySelector("#navigation").hidden));
  await evaluate(() => window.scrollTo(0, 0));
  await capture("overview-tablet-dark");
  await command("Emulation.setDeviceMetricsOverride", {width: 430, height: 900, deviceScaleFactor: 1, mobile: false});
  await nav("system");
  await waitText("#system", "Benchmark catalog");
  await waitText("#system", "Worker liveness");
  assert(await evaluate(() => [...document.querySelectorAll("#system summary")].some((summary) =>
    summary.innerText.includes("longbench-v2") && summary.innerText.includes("Transmission blocked"))));
  assert(await evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert(await evaluate(() => document.querySelector("#nav-toggle").getAttribute("aria-expanded") === "false"));
  await capture("system-narrow-dark");

  await click("#sign-out");
  await signIn(operator, "Operator");
  await nav("access");
  await waitText("#access", "Runtime authorizations");
  assert(!(await includes("#access", "Issue runtime authorization")));
  assert.equal(await protectedStatus(operator, "/v1/projects", {project_id: "unapproved"}), 422);
  const project = await evaluate(async (key) => (await (await fetch("/v1/projects", {
    headers: {Authorization: "Bearer " + key},
  })).json()).items[0], operator);
  assert.equal(await protectedStatus(operator, "/v1/projects", project), 403);
  await click("#sign-out");
  await signIn(reader, "Research");
  await nav("playground");
  await waitText("#playground", "key is required");
  assert(!(await includes("#playground", "Execute reviewed request")));
  await nav("jobs");
  await set("#studio select", "0", "change");
  await waitText("#studio", "requires an owner or operator key");
  const request = {scope: {project_id: "fictional-cv", project_version: 1, task_id: "extract-profile", task_version: 1},
    request_id: "must-refuse", deadline: new Date(Date.now() + 120000).toISOString(), input: {}};
  assert.equal(await protectedStatus(reader, "/v1/executions", {request}), 403);
  assert.equal(await protectedStatus(reader, "/v1/workspace?project_id=other-project"), 403);
  assert.equal(await protectedStatus(reader, "/v1/experiments", {
    scope: request.scope, job_id: "must-refuse", kind: "experiment", handler_id: "fictional-cv-exact-match",
  }), 403);
  await nav("registry");
  await waitText("#registry", "Runtime review uses the baseline");
  assert(!(await includes("#registry", "Register strategy version")));

  await click("#sign-out");
  await stop(worker);
  await stop(api);
  assert.deepEqual(failedRequests, []);
  await command("Network.setBlockedURLs", {urls: [`http://127.0.0.1:${port}/v1/session`]});
  api = serve(port);
  await until(listeningPort, "restarted API");
  worker = start(python, [...fixture, "work"]);
  await command("Page.reload");
  await set("#key", owner);
  await click("#connect");
  await waitText("#sign-in-status", "Could not reach the API");
  await command("Network.setBlockedURLs", {urls: []});
  assert.equal(failedRequests.length, 1, "One intentional API transport failure");
  failedRequests.length = 0;
  await signIn(owner, "Owner");
  await nav("overview");
  await waitText("#overview", "cv-local-parser");
  await nav("decisions");
  await set("#receipt-task", "0", "change");
  await set("#receipt-id", lostExecutionId);
  await click("#find-receipt");
  await waitText("#receipt-detail", "standard-baseline");
  heldJobList = {};
  await command("Fetch.enable", {patterns: [{
    urlPattern: new URL("/v1/experiments", destination).href + "*", requestStage: "Response",
  }]});
  await nav("jobs");
  const listResponseId = await until(() => heldJobList.id, "paused experiment list");
  await set("#studio input", benchmarkId);
  await click("#studio button", "Find job receipt");
  await waitText("#job-result", "Evidence artifacts");
  await command("Fetch.continueResponse", {requestId: listResponseId});
  heldJobList = null;
  await command("Fetch.disable");
  await waitText("#job-list", canceledId);
  assert(await includes("#job-result", "Evidence artifacts"), "Late job list cleared the recovered evidence");
  await click("#job-list button", canceledId);
  await waitText("#job-detail", "cancelled");
  await nav("optimizer");
  await click("#job-list button", optimizerId);
  await waitText("#job-result", "Optimization results");
  await waitText("#job-result", "awaiting-authorization");
  await nav("evidence");
  await set("#evidence-list input", "does-not-match");
  await waitText("#evidence-list", "No evidence matches");
  await set("#evidence-list input", "normalization");
  await waitText("#evidence-list", "normalization-fixture");
  await nav("analytics");
  await waitText("#analytics", "Execution latency");

  await nav("projects");
  await click("#projects summary", "Register project version");
  await click("#projects button", "Review configuration");
  await click("#projects button", "Confirm register project version");
  await waitText("#project-context", "FICTIONAL-CV V2");
  await click("#projects summary", "Register task version");
  await set("#projects details[open] .fields select", "0", "change");
  await set("#projects details[open] .fields div label select", "0", "change");
  await click("#projects details[open] button", "Review configuration");
  await click("#projects button", "Confirm register task version");
  await waitText("#projects", "extract-profile v1");
  await nav("registry");
  await click("#registry summary", "Register strategy version");
  await set("#registry details[open] .fields select", "0", "change");
  await set("#registry details[open] .fields div label select", "0", "change");
  await click("#registry button", "Review configuration");
  await click("#registry button", "Confirm register strategy version");
  await waitText("#registry", "cv-compact v1");
  await nav("access");
  await waitText("#access", "No strategy is currently eligible for runtime review");
  await nav("registry");
  await click("#registry summary", "Register strategy version");
  await set("#registry details[open] .fields select", "0", "change");
  await set("#registry details[open] .fields div label select", "1", "change");
  await click("#registry button", "Review configuration");
  await click("#registry button", "Confirm register strategy version");
  await waitText("#registry", "cv-standard v1");
  await nav("access");
  await click("#access summary", "Issue runtime authorization");
  await click("#access button", "Review configuration");
  await click("#access button", "Confirm issue runtime authorization");
  await waitText("#access", "Issued");
  await click("#access button", "Revoke");
  await waitText("#access", "Revoked");
  assert.deepEqual(consoleErrors, []);
  assert.deepEqual(failedRequests, []);
  assert.deepEqual([...statuses.keys()].sort(), [400, 403, 422, 503]);
  assert.equal(statuses.get(503), 3);
  const version = await command("Browser.getVersion");
  console.log("PASS " + version.product + ": execution, benchmark, optimization, roles, restart, themes, narrow viewport, project/task/strategy registration, runtime grant issue and revocation");
  console.log("Three accepted submissions survived response failures, navigation, refresh, identical retries, and full-reload receipt lookup.");
  console.log("No JavaScript exceptions or unexpected network failures.");
  console.log("Screenshots and isolated fixture state:", directory);
  }
} catch (error) {
  acceptanceError = error;
  if (socket?.readyState === WebSocket.OPEN) {
    try {
      const details = await Promise.race([
        evaluate(() => ({title: document.title, ready: document.readyState,
          script: Boolean(document.querySelector("script[src]")), signIn: document.querySelector("#sign-in")?.open})),
        delay(1_000, "Browser did not respond", {ref: false}),
      ]);
      console.error("Browser state", details, {consoleErrors, failedRequests, statuses: [...statuses]});
    } catch (diagnosticsError) {
      console.error("Browser state unavailable", diagnosticsError);
    }
  }
  throw error;
} finally {
  socket?.close();
  const cleanup = [...children].map(stop);
  if (managedMode && managedWorkspace) cleanup.push(Promise.resolve().then(() => manage("stop")));
  const errors = (await Promise.allSettled(cleanup))
    .filter((result) => result.status === "rejected").map((result) => result.reason);
  if (errors.length) {
    if (acceptanceError) errors.unshift(acceptanceError);
    throw new AggregateError(errors, "Acceptance cleanup failed");
  }
}
