// src/scrapers/myntraListingClick.js
// NAYA APPROACH: URL "?p=N" jump karne ke bajaye, asli "Next" button click karta
// hai — jaisa ek real user karta hai. Tumhara screenshot dikhata hai ki Myntra
// ka page bar mein URL nahi badalta jab tum "Next" click karte ho — matlab wo
// internal JS/API call se data laata hai, seedhe URL-jump se nahi.
//
// EXPERIMENTAL hai — "Next" button ka exact selector live verify nahi kar
// paya, isliye agar pehli baar fail ho, debug screenshot milega jisse fix
// karenge.

import { writeLinks } from "../storage/csvStorage.js";
import { launchBrowser, newContext } from "../browser.js";
import { CONFIG } from "../config.js";
import fs from "fs";

function randomDelay(min, max) {
    const ms = Math.floor(Math.random() * (max - min + 1)) + min;
    return new Promise(resolve => setTimeout(resolve, ms));
}

function cleanPrice(val) {
    if (!val) return "";
    return val.replace(/[^\d]/g, "") || "";
}

async function autoScroll(page) {
    await page.evaluate(async () => {
        await new Promise((resolve) => {
            let totalHeight = 0;
            const distance = 400;
            const timer = setInterval(() => {
                const scrollHeight = document.body.scrollHeight;
                window.scrollBy(0, distance);
                totalHeight += distance;
                if (totalHeight >= scrollHeight - window.innerHeight) {
                    clearInterval(timer);
                    resolve();
                }
            }, 100);
        });
    });
    await page.waitForTimeout(500);
}

async function scrapeCurrentPage(page) {
    const pageItems = await page.$$eval("li.product-base", (elements) => {
        return elements.map(el => {
            const brand = el.querySelector(".product-brand")?.innerText?.trim() || "";
            const name = el.querySelector(".product-product")?.innerText?.trim() || "";
            const discountedPriceEl = el.querySelector(".product-discountedPrice");
            const priceEl = el.querySelector(".product-price");
            let priceRaw = "";
            if (discountedPriceEl) priceRaw = discountedPriceEl.innerText?.trim() || "";
            else if (priceEl) priceRaw = priceEl.innerText?.trim() || "";
            const originalPriceRaw = el.querySelector(".product-strike")?.innerText?.trim() || "";
            const discountRaw = el.querySelector(".product-discount")?.innerText?.trim() || "";
            const relativeHref = el.querySelector("a")?.getAttribute("href") || "";
            const link = relativeHref.startsWith("http")
                ? relativeHref
                : `https://www.myntra.com/${relativeHref.replace(/^\//, "")}`;
            return { brand, name, price: priceRaw, originalPrice: originalPriceRaw, discount: discountRaw, link };
        });
    });

    return pageItems.map(item => ({
        brand: item.brand,
        name: item.name,
        price: cleanPrice(item.price),
        originalPrice: cleanPrice(item.originalPrice) || cleanPrice(item.price),
        discount: item.discount.replace(/[()]/g, "").trim(),
        link: item.link
    }));
}

/**
 * "Next" button dhoondh ke click karta hai, aur wait karta hai jab tak page ka
 * pehla product badal na jaye (confirm karta hai ki naya data genuinely aa gaya).
 * Return: true agar successfully next page pe gaye, false agar Next button hi
 * nahi mila/disabled tha (matlab genuinely last page).
 */
async function clickNextAndWait(page) {
    const beforeFirstHref = await page.locator("li.product-base a").first()
        .getAttribute("href").catch(() => null);

    // Kai possible "Next" button patterns try karo
    const candidates = [
        page.getByRole("button", { name: /^next$/i }),
        page.getByRole("link", { name: /^next$/i }),
        page.getByText(/^next$/i),
    ];

    let clicked = false;
    for (const candidate of candidates) {
        const btn = candidate.first();
        const visible = await btn.isVisible({ timeout: 2000 }).catch(() => false);
        if (!visible) continue;

        const disabled = await btn.isDisabled().catch(() => false);
        if (disabled) return false; // Next dikh raha hai par disabled — genuinely last page

        await btn.scrollIntoViewIfNeeded({ timeout: 3000 }).catch(() => {});
        await btn.click({ timeout: 5000 }).catch(() => {});
        clicked = true;
        break;
    }

    if (!clicked) return false; // Next button hi nahi mila — last page

    // Naya content load hone ka wait — pehla product ka link badalna chahiye
    const changed = await page.waitForFunction(
        (prevHref) => {
            const first = document.querySelector("li.product-base a");
            return first && first.getAttribute("href") !== prevHref;
        },
        beforeFirstHref,
        { timeout: 15000 }
    ).then(() => true).catch(() => false);

    return changed;
}

const PROGRESS_PATH = "./data/raw/.listing_click_progress.json";

function readProgress() {
    if (!fs.existsSync(PROGRESS_PATH)) return { pagesScraped: 0 };
    try { return JSON.parse(fs.readFileSync(PROGRESS_PATH, "utf-8")); }
    catch { return { pagesScraped: 0 }; }
}
function saveProgress(p) {
    fs.writeFileSync(PROGRESS_PATH, JSON.stringify(p, null, 2));
}

/**
 * Click-based pagination se scrape karta hai. Resume: agar pehle N pages ho
 * chuke hain, unhe (bina data save kiye, sirf fast click-through se) skip
 * karke seedha N+1 se scraping continue karta hai.
 */
export async function scrapeMyntraListingViaClicks(maxPages = 5329) {
    console.log(`🖱️  Click-based pagination shuru — Next button use karenge (URL-jump nahi)`);

    const progress = readProgress();
    let alreadyDone = progress.pagesScraped || 0;

    const browser = await launchBrowser();
    const context = await newContext(browser);
    const page = await context.newPage();
    page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);

    let totalNew = 0;

    try {
        console.log(`🌐 Base page khol rahe hain: ${CONFIG.PRIMARY_LISTING_URL}`);
        await page.goto(CONFIG.PRIMARY_LISTING_URL, { waitUntil: "domcontentloaded" });
        await page.waitForSelector("li.product-base", { timeout: 15000 });
        await autoScroll(page);

        // Agar pehle kuch pages ho chuke hain, unhe fast-forward karo (data save
        // kiye bina, sirf position tak pahunchne ke liye)
        if (alreadyDone > 0) {
            console.log(`⏩ Pichli progress: ${alreadyDone} pages already scraped. Fast-forward kar rahe hain...`);
            for (let i = 0; i < alreadyDone; i++) {
                const moved = await clickNextAndWait(page);
                if (!moved) {
                    console.log(`⚠️  Fast-forward ke dauraan Next nahi mila (page ${i + 1} pe) — shayad total pages kam ho gaye. Yahin se continue karte hain.`);
                    break;
                }
                await randomDelay(300, 700); // halka delay, fast-forward mein bhi
            }
            console.log(`✅ Fast-forward complete.`);
        } else {
            // Page 1 ka data scrape karo (fast-forward nahi hua toh page 1 abhi tak nahi bacha)
            const items = await scrapeCurrentPage(page);
            await writeLinks(items, true);
            totalNew += items.length;
            alreadyDone = 1;
            saveProgress({ pagesScraped: alreadyDone });
            console.log(`✅ Page 1: ${items.length} products (total is run mein: ${totalNew})`);
        }

        // Ab aage badhte jao
        while (alreadyDone < maxPages) {
            await randomDelay(CONFIG.LISTING_DELAY_MIN_MS, CONFIG.LISTING_DELAY_MAX_MS);

            const moved = await clickNextAndWait(page);
            if (!moved) {
                console.log(`🏁 "Next" button nahi mila ya disabled tha — total ${alreadyDone} pages scrape hue. Ye catalog ka real end lagta hai.`);
                break;
            }

            await autoScroll(page);
            const items = await scrapeCurrentPage(page);
            await writeLinks(items, true);

            alreadyDone++;
            totalNew += items.length;
            saveProgress({ pagesScraped: alreadyDone });
            console.log(`✅ Page ${alreadyDone}: ${items.length} products (is run mein naye: ${totalNew}, total pages ab tak: ${alreadyDone})`);
        }

    } catch (error) {
        console.error("❌ Click-pagination error:", error.message);
        const screenshotPath = `./screenshots/next_button_debug.png`;
        await page.screenshot({ path: screenshotPath }).catch(() => {});
        console.log(`   [DEBUG] Screenshot: ${screenshotPath} — agar "Next" button nahi mila toh ye bhejna`);
    } finally {
        await browser.close();
    }

    console.log(`\n💾 Is run mein ${totalNew} naye links CSV mein add hue (click-based).`);
    return totalNew;
}
