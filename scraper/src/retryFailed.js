// src/retryFailed.js
// Run: npm run retry-failed
// Sirf un URLs ko dobara try karta hai jo pehle fail ho gaye the (logs/failed_urls.txt se)

import fs from "fs";
import { launchBrowser, newContext } from "./browser.js";
import { CONFIG } from "./config.js";
import { scrapeMyntraDetails } from "./scrapers/myntraDetail.js";

function readFailedUrls() {
    const logPath = "./logs/failed_urls.txt";
    if (!fs.existsSync(logPath)) {
        console.log("✅ Koi failed_urls.txt nahi mili — kuch bhi retry karne ko nahi hai.");
        return [];
    }

    const lines = fs.readFileSync(logPath, "utf-8").split("\n").filter(Boolean);
    // Format: "timestamp | url | errorMessage" — bas url nikaal lo, duplicates hata do
    const urls = [...new Set(lines.map(line => line.split(" | ")[1]).filter(Boolean))];
    return urls;
}

async function main() {
    const urls = readFailedUrls();
    if (urls.length === 0) return;

    console.log(`🔁 ${urls.length} failed URL(s) mile, retry kar rahe hain...`);

    // Purani failed_urls.txt clear kar do — is run ke fail hue naye sirf isme aayenge
    fs.writeFileSync("./logs/failed_urls.txt", "");

    const browser = await launchBrowser();
    const context = await newContext(browser);
    const page = await context.newPage();
    page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);

    try {
        await scrapeMyntraDetails(page, urls);
    } finally {
        await browser.close();
        console.log("\n🎉 Retry run complete! Agar phir bhi kuch fail hua, wo naye failed_urls.txt me hoga.");
    }
}

main().catch(console.error);
