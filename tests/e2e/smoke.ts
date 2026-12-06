/**
 * Smoke test for the production build: serves dist/ under the GitHub Pages
 * project base, checks module-worker loading (reference + benchmark workers),
 * runs a tiny SA/BO/Random benchmark and verifies the results table.
 *
 * Usage: pnpm build && pnpm smoke
 * Env: CHROMIUM_PATH (optional executable), SCREENSHOT=path.png (optional).
 */
import { spawn } from "node:child_process";
import { setTimeout as sleep } from "node:timers/promises";
import { chromium } from "playwright";

const PORT = 4179;
const BASE = "/phase-optimization-poc/";
const url = `http://127.0.0.1:${PORT}${BASE}`;

const server = spawn(
  "node_modules/.bin/vp",
  ["preview", "--port", String(PORT), "--strictPort", "--host", "127.0.0.1"],
  {
    stdio: ["ignore", "pipe", "pipe"],
    detached: true, // own process group so the whole server tree can be stopped
  },
);
const stopServer = () => {
  try {
    if (server.pid) process.kill(-server.pid, "SIGTERM");
  } catch {
    server.kill();
  }
};
let serverLog = "";
server.stdout.on("data", (d) => (serverLog += d));
server.stderr.on("data", (d) => (serverLog += d));

async function waitForServer(): Promise<void> {
  for (let i = 0; i < 100; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      /* not up yet */
    }
    await sleep(200);
  }
  throw new Error(`preview server did not start:\n${serverLog}`);
}

const errors: string[] = [];
let exitCode = 0;
try {
  await waitForServer();
  const browser = await chromium.launch(
    process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {},
  );
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  await page.getByRole("heading", { name: /Phase Optimization/ }).waitFor();

  // Reference worker: exact optimum appears in the config rail.
  await page
    .getByText(/f\* = -2\.200/)
    .first()
    .waitFor({ timeout: 30_000 });

  // Small benchmark: 2 seeds, budget 32 with default SA/BO/Random.
  await page.getByLabel("Run seeds").fill("2");
  await page.getByLabel("Budget (evals)").selectOption("32");
  await page.getByRole("button", { name: "Start" }).click();
  await page.getByText(/done · 6\/6 runs/).waitFor({ timeout: 60_000 });

  const results = page.locator("#results-title").locator("xpath=ancestor::section[1]");
  const rows = await results.locator("table").first().locator("tbody tr").count();
  if (rows !== 3) throw new Error(`expected 3 ranking rows, got ${rows}`);
  // Performance profile: one row per algorithm.
  await results.getByText("Performance profile").click();
  const profileRows = await results.locator("table").nth(1).locator("tbody tr").count();
  if (profileRows !== 3) throw new Error(`expected 3 profile rows, got ${profileRows}`);
  for (const name of ["Simulated annealing", "Bayesian optimization", "Random"]) {
    await page.locator("tbody").getByText(name).first().waitFor();
  }
  // S6: random phase system, one problem instance per run seed.
  await page.getByLabel("Landscape").selectOption("S6");
  if (!(await page.getByLabel(/New instance per run seed/).isChecked()))
    throw new Error("S6 should default to one instance per run seed");
  await page.getByRole("button", { name: "Start" }).click();
  // The note only exists for S6 results (the S1 runs above used one instance).
  await page.getByText(/2 problem instances/).waitFor({ timeout: 60_000 });
  await page.getByText(/done · 6\/6 runs/).waitFor({ timeout: 60_000 });
  const s6rows = await results.locator("table").first().locator("tbody tr").count();
  if (s6rows !== 3) throw new Error(`S6: expected 3 ranking rows, got ${s6rows}`);

  // S7: composition + synthesis temperature; the CSV-visible runs carry levels.
  await page.getByLabel("Landscape").selectOption("S7");
  await page
    .getByText(/f\* = -2\.200/)
    .first()
    .waitFor({ timeout: 60_000 });
  await page.getByRole("button", { name: "Start" }).click();
  await page.getByText(/done · 6\/6 runs/).waitFor({ timeout: 90_000 });

  // Phase-diagram sections: pseudo-binary T–x, then an isothermal pseudo-ternary.
  const sections = page.locator("#sections-title").locator("xpath=ancestor::section[1]");
  await sections.getByText(/^[\d,]+ equilibria$/).waitFor({ timeout: 90_000 });
  await sections.getByText(/Regions \(\d+\)/).click();
  const regionRows = await sections.locator("details tbody tr").count();
  if (regionRows < 3) throw new Error(`T–x section: expected several regions, got ${regionRows}`);
  // Li3PS4–Li4GeS4 in S7 has several invariant reactions (solid-state, LGPS formation, peritectics).
  const invariantRows = await sections
    .getByRole("table", { name: "Invariant reactions" })
    .locator("tbody tr")
    .count();
  if (invariantRows < 3)
    throw new Error(`T–x section: expected invariant reactions, got ${invariantRows}`);
  await sections.getByRole("button", { name: /Pseudo-ternary/ }).click();
  await sections.getByLabel("End member C").fill("GeS2");
  await sections.getByRole("img", { name: /Isothermal section/ }).waitFor({ timeout: 30_000 });
  await sections.getByText(/^[\d,]+ equilibria$/).waitFor({ timeout: 60_000 });

  const canvas = await page.locator("canvas").count();
  console.log(`canvas elements: ${canvas}`);
  if (process.env.SCREENSHOT)
    await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });
  await browser.close();
  if (errors.length) throw new Error(`console errors:\n${errors.join("\n")}`);
  console.log(
    "smoke: OK (base path, workers, benchmark run, ranking table, performance profile, S6 instances, S7 temperature runs, phase sections, invariant reactions)",
  );
} catch (e) {
  console.error("smoke: FAILED", e);
  exitCode = 1;
} finally {
  stopServer();
}
process.exit(exitCode);
