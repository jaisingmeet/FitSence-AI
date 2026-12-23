// src/storage/csvStorage.js

import { createObjectCsvWriter } from "csv-writer";
import fs from "fs";
import path from "path";
import csv from "csv-parser";

function ensureDirectoryExistence(filePath) {
    const dirname = path.dirname(filePath);
    if (!fs.existsSync(dirname)) {
        fs.mkdirSync(dirname, { recursive: true });
    }
}

export async function writeLinks(records, append = false) {
    const filePath = "./data/raw/shirts_links.csv";
    ensureDirectoryExistence(filePath);

    if (!append && fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
    }

    // FIX: duplicate links CSV mein dobara add na hon (existing file check karo)
    let dedupedRecords = records;
    if (append && fs.existsSync(filePath)) {
        const existingLinks = await new Promise((resolve) => {
            const links = new Set();
            fs.createReadStream(filePath)
                .pipe(csv())
                .on("data", (row) => { if (row.link) links.add(row.link); })
                .on("end", () => resolve(links))
                .on("error", () => resolve(links));
        });
        dedupedRecords = records.filter(r => !existingLinks.has(r.link));
    }

    if (dedupedRecords.length === 0) return;

    const csvWriter = createObjectCsvWriter({
        path: filePath,
        header: [
            { id: "brand", title: "brand" },
            { id: "name", title: "name" },
            { id: "price", title: "price" },
            { id: "originalPrice", title: "originalPrice" },
            { id: "discount", title: "discount" },
            { id: "link", title: "link" }
        ],
        append: append && fs.existsSync(filePath)
    });

    await csvWriter.writeRecords(dedupedRecords);
}

export async function writeDetails(records, append = true) {
    const filePath = "./data/raw/shirts_details.csv";
    ensureDirectoryExistence(filePath);

    if (!append && fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
    }

    const csvWriter = createObjectCsvWriter({
        path: filePath,
        header: [
            { id: "productId", title: "productId" },
            { id: "brand", title: "brand" },
            { id: "title", title: "title" },
            { id: "gender", title: "gender" },
            { id: "category", title: "category" },
            { id: "price", title: "price" },
            { id: "originalPrice", title: "originalPrice" },
            { id: "discount", title: "discount" },
            { id: "fabric", title: "fabric" },
            { id: "fit", title: "fit" },
            { id: "pattern", title: "pattern" },
            { id: "sleeve", title: "sleeve" },
            { id: "rating", title: "rating" },
            { id: "reviewCount", title: "reviewCount" },
            { id: "fitFeedbackPercent", title: "fitFeedbackPercent" },
            { id: "availableSizes", title: "availableSizes" },
            { id: "outOfStockSizes", title: "outOfStockSizes" },
            { id: "sizeChartJson", title: "sizeChartJson" },
            { id: "primaryImageUrl", title: "primaryImageUrl" },
            { id: "galleryImageUrls", title: "galleryImageUrls" },
            { id: "productUrl", title: "productUrl" }
        ],
        append: append && fs.existsSync(filePath)
    });

    await csvWriter.writeRecords(records);
}

export function readExistingDetailIds() {
    return new Promise((resolve) => {
        const filePath = "./data/raw/shirts_details.csv";
        const ids = new Set();
        if (!fs.existsSync(filePath)) {
            return resolve(ids);
        }
        fs.createReadStream(filePath)
            .pipe(csv())
            .on("data", (row) => {
                if (row.productId) ids.add(row.productId);
            })
            .on("end", () => resolve(ids))
            .on("error", () => resolve(ids));
    });
}

export function logFailedUrl(url, errorMessage) {
    const logPath = "./logs/failed_urls.txt";
    ensureDirectoryExistence(logPath);
    const line = `${new Date().toISOString()} | ${url} | ${errorMessage}\n`;
    fs.appendFileSync(logPath, line);
}

// NEW: Stage 1 (listing) ke liye resume-tracking — kaunse pages har query ke
// liye already scrape ho chuke hain, aur kya us query ka end mil chuka hai
const LISTING_PROGRESS_PATH = "./data/raw/.listing_progress.json";

export function readListingProgress() {
    if (!fs.existsSync(LISTING_PROGRESS_PATH)) return {};
    try {
        return JSON.parse(fs.readFileSync(LISTING_PROGRESS_PATH, "utf-8"));
    } catch {
        return {};
    }
}

export function saveListingProgress(progress) {
    ensureDirectoryExistence(LISTING_PROGRESS_PATH);
    fs.writeFileSync(LISTING_PROGRESS_PATH, JSON.stringify(progress, null, 2));
}
