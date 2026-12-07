"use strict";

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { setTimeout: delay } = require("node:timers/promises");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "v12-chrome-verification-"));
const portFile = path.join(profile, "DevToolsActivePort");
const base = process.argv[2] || "http://127.0.0.1:" + fs.readFileSync(path.join(__dirname, "candidate.port"), "utf8").trim();
const verify = new URL("/verify/" + (process.argv[3] || "0"), base).href;
const binary = process.env.V12_CHROME_BINARY || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const chrome = spawn(binary, ["--headless", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
  "--user-data-dir=" + profile, verify], { stdio: "ignore" });
const closed = once(chrome, "close");

async function waitFor(callback, milliseconds) {
  const deadline = Date.now() + milliseconds;
  while (Date.now() < deadline) {
    const value = await callback();
    if (value) return value;
    await delay(85);
  }
  throw new Error("Timed out waiting for isolated Chrome.");
}

(async () => {
  const port = await waitFor(() => fs.existsSync(portFile) && fs.readFileSync(portFile, "utf8").split("\n")[0], 10000);
  const target = await waitFor(async () => {
    const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    return tabs.find(tab => tab.type === "page" && tab.url === verify);
  }, 10000);
  const cdp = new WebSocket(target.webSocketDebuggerUrl);
  await once(cdp, "open");
  let id = 0;
  const evaluate = (expression) => new Promise((resolve, reject) => {
    const request = ++id;
    const receive = ({ data }) => {
      const object = JSON.parse(data);
      if (object.id !== request) return;
      cdp.removeEventListener("message", receive);
      if (object.error) reject(new Error(object.error.message));
      else resolve(object.result.result.value);
    };
    cdp.addEventListener("message", receive);
    cdp.send(JSON.stringify({ id: request, method: "Runtime.evaluate", params: { expression } }));
  });
  try {
    const outcome = await waitFor(async () => {
      const state = await evaluate("document.getElementById('result')?.textContent");
      return state && !state.startsWith("WORKING") ? state : null;
    }, 540000);
    console.log(outcome);
    if (!outcome.startsWith("PASS")) process.exitCode = 1;
  } finally {
    cdp.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(async () => {
  chrome.kill();
  await closed;
  fs.rmSync(profile, { recursive: true, force: true });
});
