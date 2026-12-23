// src/scrapers/myntraListing.js

import { writeLinks, readListingProgress, saveListingProgress } from "../storage/csvStorage.js";
import { launchBrowser, newContext } from "../browser.js";
import { CONFIG } from "../config.js";

function randomDelay(min, max) {
    const ms = Math.floor(Math.random() * (max - min + 1)) + min;
    return new Promise(resolve => setTimeout(resolve, ms));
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

function cleanPrice(val) {
    if (!val) return "";
    return val.replace(/[^\d]/g, "") || "";
}

async function tryScrapePage(page, url, pageNum) {
    try {
        await page.goto(url, { waitUntil: "domcontentloaded" });

        const bodyText = await page.evaluate(() => document.body.innerText).catch(() => "");
        if (/couldn.?t find any matches|no results found|no products found/i.test(bodyText)) {
            return { noMoreResults: true };
        }

        await page.waitForSelector("li.product-base", { timeout: 15000 });
        await autoScroll(page);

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

        const items = pageItems.map(item => ({
            brand: item.brand,
            name: item.name,
            price: cleanPrice(item.price),
            originalPrice: cleanPrice(item.originalPrice) || cleanPrice(item.price),
            discount: item.discount.replace(/[()]/g, "").trim(),
            link: item.link
        }));

        return { items };

    } catch (error) {
        console.error(`❌ Error scraping listing page ${pageNum}: ${error.message}`);
        return null;
    }
}

export async function scrapeMyntraListing(maxPages = 1) {
    const queries = [CONFIG.PRIMARY_LISTING_URL, ...(CONFIG.EXTRA_LISTING_QUERIES || [])];
    console.log(`🔍 ${queries.length} quer(y/ies) se scrape karenge, har ek se up to ${maxPages} page(s)...`);

    let totalNewThisRun = 0;
    const progress = readListingProgress();
    const MAX_SESSION_ATTEMPTS = 50;

    for (const queryUrl of queries) {
        console.log(`\n===== Query: ${queryUrl} =====`);
        const queryState = progress[queryUrl] || { completedPages: [], endReached: false };
        const completedSet = new Set(queryState.completedPages);

        if (queryState.endReached) {
            console.log(`   ✅ Is query ka scraping pehle hi complete ho chuka hai (${completedSet.size} pages).`);
            continue;
        }

        let sessionAttempt = 0;

        while (sessionAttempt < MAX_SESSION_ATTEMPTS) {
            sessionAttempt++;
            console.log(`\n   🔄 Session #${sessionAttempt} — naya browser context khol rahe hain...`);

            const browser = await launchBrowser();
            const context = await newContext(browser);
            const page = await context.newPage();
            page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);

            let sessionMadeProgress = false;
            let sessionHitWall = false;

            for (let pageNum = 1; pageNum <= maxPages; pageNum++) {
                if (completedSet.has(pageNum)) continue;

                if (sessionMadeProgress) {
                    await randomDelay(CONFIG.LISTING_DELAY_MIN_MS, CONFIG.LISTING_DELAY_MAX_MS);
                }

                const url = `${queryUrl}${queryUrl.includes("?") ? "&" : "?"}p=${pageNum}`;
                const displayUrl = pageNum === 1 ? queryUrl : url;
                console.log(`   🌐 Page ${pageNum}: ${displayUrl}`);

                let result = await tryScrapePage(page, pageNum === 1 ? queryUrl : url, pageNum);

                if (result === null) {
                    console.log(`   ⏳ Network error — 10s wait karke ek retry...`);
                    await new Promise(r => setTimeout(r, 10000));
                    result = await tryScrapePage(page, pageNum === 1 ? queryUrl : url, pageNum);
                }

                if (result === null || result.noMoreResults) {
                    console.log(`   🚧 Is session ka limit lag gaya page ${pageNum} pe. Fresh session try karenge.`);
                    sessionHitWall = true;
                    break;
                }

                await writeLinks(result.items, true);
                completedSet.add(pageNum);
                queryState.completedPages = [...completedSet];
                progress[queryUrl] = queryState;
                saveListingProgress(progress);

                totalNewThisRun += result.items.length;
                sessionMadeProgress = true;
                console.log(`   ✅ Page ${pageNum}: ${result.items.length} products (is run mein ab tak: ${totalNewThisRun})`);
            }

            await browser.close();

            if (!sessionHitWall) {
                console.log(`   🏁 Saari ${maxPages} pages ho gayi is query ke liye.`);
                queryState.endReached = true;
                progress[queryUrl] = queryState;
                saveListingProgress(progress);
                break;
            }

            if (!sessionMadeProgress) {
                console.log(`   🏁 Fresh session bhi turant fail hua — ye query genuinely yahin khatam hoti hai.`);
                queryState.endReached = true;
                progress[queryUrl] = queryState;
                saveListingProgress(progress);
                break;
            }

            console.log(`   ☕ Agle session se pehle 15s cooldown...`);
            await new Promise(r => setTimeout(r, 15000));
        }

        if (sessionAttempt >= MAX_SESSION_ATTEMPTS) {
            console.log(`   ⚠️  ${MAX_SESSION_ATTEMPTS} session attempts ho gaye is run mein — agli baar 'npm start' se aage continue hoga.`);
        }
    }

    console.log(`\n💾 Is run mein ${totalNewThisRun} naye links CSV mein add hue.`);
    return totalNewThisRun;
}
