// src/scrapeSizeGuide.js
// EK BAAR chalao: node src/scrapeSizeGuide.js
// Myntra ke official general size-chart page (myntra.com/size-chart) ko
// scrape karke data/raw/myntra_official_size_guide.json mein save karta hai.
// Ye per-product size chart se ALAG hai — ye Myntra ka general reference hai.

import fs from "fs";
import { launchBrowser, newContext } from "./browser.js";

async function main() {
    const browser = await launchBrowser();
    const context = await newContext(browser);
    const page = await context.newPage();

    console.log("🌐 Myntra size-chart page khol rahe hain...");
    await page.goto("https://www.myntra.com/size-chart", { waitUntil: "domcontentloaded" });
    await page.waitForTimeout(2000);

    // Page pe jitni bhi tables hain sab nikal lo
    const tables = await page.evaluate(() => {
        const allTables = Array.from(document.querySelectorAll("table"));
        return allTables.map((table, idx) => {
            const headers = Array.from(table.querySelectorAll("th")).map(th => th.innerText.trim());
            const rows = Array.from(table.querySelectorAll("tr")).map(tr =>
                Array.from(tr.querySelectorAll("td")).map(td => td.innerText.trim())
            ).filter(r => r.length > 0);
            return { tableIndex: idx, headers, rows };
        });
    });

    if (tables.length === 0) {
        console.log("⚠️ Koi table nahi mili is page pe. Screenshot le rahe hain debug ke liye...");
        await page.screenshot({ path: "./screenshots/size_guide_page.png", fullPage: true }).catch(() => {});
        console.log("   Screenshot: ./screenshots/size_guide_page.png — ye bhejna agar table na mile");
    } else {
        console.log(`✅ ${tables.length} table(s) mili.`);
    }

    if (!fs.existsSync("./data/raw")) fs.mkdirSync("./data/raw", { recursive: true });
    fs.writeFileSync("./data/raw/myntra_official_size_guide.json", JSON.stringify(tables, null, 2));
    console.log("💾 Saved: data/raw/myntra_official_size_guide.json");

    await browser.close();
}

main().catch(console.error);
