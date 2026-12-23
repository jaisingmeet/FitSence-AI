// src/browser.js

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { CONFIG } from "./config.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

export async function launchBrowser() {
    let chromiumLauncher;

    if (CONFIG.STEALTH_MODE) {
        const { chromium } = await import("playwright-extra");
        const StealthPlugin = (await import("puppeteer-extra-plugin-stealth")).default;
        chromium.use(StealthPlugin());
        chromiumLauncher = chromium;
        console.log("🥷 Stealth mode ON (playwright-extra + stealth plugin)");
    } else {
        const { chromium } = await import("playwright");
        chromiumLauncher = chromium;
        console.log("🌐 Stealth mode OFF (plain playwright)");
    }

    const browser = await chromiumLauncher.launch({
        headless: CONFIG.HEADLESS,
        slowMo: CONFIG.SLOW_MO
    });

    return browser;
}

/**
 * Naya browser context banata hai — consistent User-Agent ke saath,
 * aur agar "myntra-auth.json" mile (loginSetup.js se save hui hai),
 * toh wahi logged-in session bhi load karega.
 */
export async function newContext(browser) {
    const options = {
        userAgent: CONFIG.USER_AGENT,
        viewport: { width: 1366, height: 768 }
    };

    const authPath = path.join(REPO_ROOT, "myntra-auth.json");
    if (fs.existsSync(authPath)) {
        options.storageState = authPath;
        console.log("🔑 Logged-in Myntra session load ho raha hai (myntra-auth.json)");
    } else {
        console.log("ℹ️  Koi saved login nahi mila — anonymous session use ho raha hai. (npm run login chalao login karne ke liye)");
    }

    return await browser.newContext(options);
}
