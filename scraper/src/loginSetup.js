// src/loginSetup.js
// EK BAAR chalao: node src/loginSetup.js
//
// Ye ek visible browser kholega. Usme tum MANUALLY Myntra pe login karoge
// (phone/OTP ya email/password — jo bhi tumhara tareeka hai).
// Login ho jaane ke baad, is terminal mein wapas aake Enter dabao.
// Session save ho jayega "myntra-auth.json" mein, aur scraper agli baar
// se automatically isi logged-in session ko use karega.

import { chromium } from "playwright";
import path from "path";
import readline from "readline";
import { fileURLToPath } from "url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const AUTH_PATH = path.join(REPO_ROOT, "myntra-auth.json");

async function main() {
  const browser = await chromium.launch({ headless: false, slowMo: 50 });
  const context = await browser.newContext();
  const page = await context.newPage();

  await page.goto("https://www.myntra.com/login");

  console.log("\n👉 Is browser window mein Myntra pe manually login kar lo.");
  console.log("👉 Login complete hone ke baad, YAHAN wapas aake Enter dabao...\n");

  await new Promise((resolve) => {
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    rl.question("Login ho gaya? Enter dabao: ", () => {
      rl.close();
      resolve();
    });
  });

  await context.storageState({ path: AUTH_PATH });
  console.log(`\n✅ Session save ho gaya (${AUTH_PATH}). Ab scraper isi login ka use karega.`);
  console.log("⚠️  Is file ko .gitignore mein add kar dena — isme tumhari login cookies hain.");

  await browser.close();
}

main().catch(console.error);
