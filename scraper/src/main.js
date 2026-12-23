// src/main.js

import { launchBrowser, newContext } from "./browser.js";
import { CONFIG } from "./config.js";
import { scrapeMyntraListingViaClicks } from "./scrapers/myntraListingClick.js";
import { scrapeMyntraDetails } from "./scrapers/myntraDetail.js";
import { readExistingDetailIds } from "./storage/csvStorage.js";
import fs from "fs";
import csv from "csv-parser";

function readLinksFromCsv(filePath) {
    return new Promise((resolve, reject) => {
        const results = [];
        if (!fs.existsSync(filePath)) return resolve([]);
        fs.createReadStream(filePath)
            .pipe(csv())
            .on("data", (data) => results.push(data))
            .on("end", () => resolve(results.map(row => row.link).filter(Boolean)))
            .on("error", (err) => reject(err));
    });
}

async function main() {
    console.log("🚀 Ensuring folder structures exist...");
    ["./data/raw", "./logs", "./screenshots"].forEach(dir => {
        if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
    });

    try {
        // STAGE 1: click-based pagination (URL-jump wala ~11-page wall par rukta
        // tha, ye asli "Next" button click karta hai — tested, kaam karta hai)
        console.log("\n=================== STAGE 1: LISTING SCRAPER ===================");
        await scrapeMyntraListingViaClicks(CONFIG.NUM_LISTING_PAGES);

        const linksPath = "./data/raw/shirts_links.csv";
        const links = await readLinksFromCsv(linksPath);
        console.log(`\n📖 Successfully read ${links.length} links from ${linksPath}`);

        if (links.length === 0) {
            console.warn("⚠️ No links found to scrape details for.");
            return;
        }

        const alreadyScraped = await readExistingDetailIds();
        const seenIdsThisRun = new Set();
        const remainingLinks = links.filter(link => {
            const id = link.match(/\/(\d+)\/buy/)?.[1];
            if (!id || alreadyScraped.has(id)) return false;
            if (seenIdsThisRun.has(id)) return false; // FIX: links.csv ke andar duplicate rows ko bhi dedupe karo
            seenIdsThisRun.add(id);
            return true;
        });
        console.log(`♻️  ${links.length - remainingLinks.length} already scraped (skipping), ${remainingLinks.length} remaining.`);

        const batch = remainingLinks.slice(0, CONFIG.DETAIL_BATCH_SIZE);
        console.log(`🧪 Processing ${batch.length} of ${remainingLinks.length} remaining product(s) this run.`);

        // STAGE 2: ab apna browser khud manage karta hai (periodic restart ke saath)
        console.log("\n=================== STAGE 2: DETAIL SCRAPER ===================");
        await scrapeMyntraDetails(batch);

    } catch (error) {
        console.error("❌ Orchestrator Error:", error);
    } finally {
        console.log("\n🎉 Pipeline Execution Finished (is run ke liye)!");
    }
}

main().catch(console.error);
