// src/scrapers/myntraDetail.js

import { writeDetails, logFailedUrl } from '../storage/csvStorage.js';
import { launchBrowser, newContext } from '../browser.js';
import { CONFIG } from '../config.js';

function randomDelay(min, max) {
  const ms = Math.floor(Math.random() * (max - min + 1)) + min;
  return new Promise(resolve => setTimeout(resolve, ms));
}

const FABRIC_KEYWORDS = [
  'Pure Cotton', 'Cotton Blend', 'Cotton', 'Polyester', 'Linen', 'Denim', 'Silk',
  'Wool', 'Rayon', 'Viscose', 'Nylon', 'Lycra', 'Spandex', 'Fleece', 'Corduroy',
  'Chambray', 'Flannel', 'Modal', 'Khadi', 'Poly Cotton'
];
const PATTERN_KEYWORDS = [
  'Striped', 'Checked', 'Checks', 'Solid', 'Printed', 'Floral', 'Plaid',
  'Polka Dot', 'Geometric', 'Tie-Dye', 'Camouflage', 'Graphic', 'Colorblock',
  'Ombre', 'Textured', 'Self-Design', 'Melange', 'Tartan', 'Opaque'
];

function extractFromTitle(title, keywords) {
  if (!title) return '';
  const found = [];
  for (const kw of keywords) {
    if (title.toLowerCase().includes(kw.toLowerCase())) found.push(kw);
  }
  return found.join(', ');
}

// FIX (BIG speed bug): pehle in sab locators mein explicit timeout nahi tha,
// isliye jab element genuinely missing hota (jaise no-discount product mein
// ".pdp-mrp s" ya fitFeedbackPercent jo HAMESHA empty aata hai), Playwright
// page.setDefaultTimeout() wale 30-SECOND default tak wait karta tha, chup-chaap.
// 2-3 aisi missing cheezein = 60-90 second wasted, HAR product ke liye.
// Ab har jagah { timeout: 1500 } explicit diya hai — missing element 1.5s mein
// hi fail ho jayega, 30s nahi.
const QUICK = { timeout: 1500 };

let sizeChartDebugCount = 0;

const RESTART_EVERY = 150; // FIX: lambi session slow ho jaati hai, har 150 pe fresh browser

export async function scrapeMyntraDetails(productUrls) {
  let successCount = 0;
  let failCount = 0;

  let browser, context, page;

  async function freshSession() {
    if (browser) await browser.close().catch(() => {});
    browser = await launchBrowser();
    context = await newContext(browser);
    page = await context.newPage();
    page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);
  }

  await freshSession();

  for (let i = 0; i < productUrls.length; i++) {
    if (i > 0 && i % RESTART_EVERY === 0) {
      console.log(`\n🔄 ${RESTART_EVERY} products ho gaye — browser fresh restart (speed maintain karne ke liye)...`);
      await freshSession();
    }

    const url = productUrls[i];
    console.log(`\n[${i + 1}/${productUrls.length}] Opening: ${url}`);

    try {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
      await page.waitForTimeout(1200);

      const productId = url.match(/\/(\d+)\/buy/)?.[1] || '';

      const brand = await page.locator('.pdp-title').innerText(QUICK).catch(() => '');
      const title = await page.locator('.pdp-name').innerText(QUICK).catch(() => '');
      const price = await page.locator('.pdp-price strong').innerText(QUICK).catch(() => '');
      const originalPrice = await page.locator('.pdp-mrp s').innerText(QUICK).catch(() => price);
      const discount = await page.locator('.pdp-discount').innerText(QUICK).catch(() => '0%');

      const rating = await page.locator('.index-overallRating div').first().innerText(QUICK).catch(() => '');
      const reviewCount = await page.locator('.index-ratingsCount').innerText(QUICK).catch(() => '0');

      const sizesData = await page.$$eval('[class*="size-buttons-size-button"]', buttons =>
        buttons.map(b => {
          const label = (b.innerText || '').split('\n')[0].trim();
          const cls = (b.className || '').toLowerCase();
          const ariaDisabled = b.getAttribute('aria-disabled') === 'true';
          const isOutOfStock = cls.includes('disable') || cls.includes('notselectable') ||
                                cls.includes('not-selectable') || ariaDisabled;
          return { label, isOutOfStock };
        }).filter(s => s.label)
      ).catch(() => []);

      const dedupe = (arr) => [...new Set(arr)];
      const availableSizes = dedupe(sizesData.filter(s => !s.isOutOfStock).map(s => s.label)).join(', ');
      const outOfStockSizes = dedupe(sizesData.filter(s => s.isOutOfStock).map(s => s.label)).join(', ');
      console.log(`   [DEBUG] Sizes: ${sizesData.length} total (in-stock: "${availableSizes}", out-of-stock: "${outOfStockSizes}")`);

      const expandBtn = page.locator('text=/read more|view more|product details/i').first();
      if (await expandBtn.isVisible().catch(() => false)) {
        await expandBtn.click(QUICK).catch(() => {});
        await page.waitForTimeout(400);
      }

      const specs = await page.$$eval('.index-row', rows => {
        const map = {};
        rows.forEach(row => {
          const key = row.querySelector('.index-rowKey')?.innerText.trim() || '';
          const value = row.querySelector('.index-rowValue')?.innerText.trim() || '';
          if (key) map[key.toLowerCase()] = value;
        });
        return map;
      }).catch(() => ({}));

      console.log('   [DEBUG] Raw specs found:', JSON.stringify(specs));

      const findSpec = (keywords) => {
        for (const k of Object.keys(specs)) {
          if (keywords.some(kw => k.includes(kw))) return specs[k];
        }
        return '';
      };

      const fabric = findSpec(['fabric', 'material']) || extractFromTitle(title, FABRIC_KEYWORDS);
      const fit = findSpec(['fit']);
      const pattern = findSpec(['pattern', 'print']) || extractFromTitle(title, PATTERN_KEYWORDS);
      const sleeve = findSpec(['sleeve']);

      // FIX: ye hamesha empty aata tha aur 30s waste karta tha — ab quick timeout
      const fitFeedbackPercent = await page.locator('.index-fitPercent').innerText(QUICK).catch(() => '');

      let sizeChartJson = '';
      try {
        const sizeChartBtn = page.getByText(/^size chart$/i).first();
        await sizeChartBtn.scrollIntoViewIfNeeded({ timeout: 2000 }).catch(() => {});
        await sizeChartBtn.click({ timeout: 3000 });
        await page.waitForTimeout(1800);

        const hasTable = await page.locator('table').first().isVisible({ timeout: 3000 }).catch(() => false);

        if (hasTable) {
          sizeChartJson = await page.evaluate(() => {
            const table = document.querySelector('table');
            if (!table) return '';
            let headers = Array.from(table.querySelectorAll('th')).map(th => th.innerText.trim());
            const allRows = Array.from(table.querySelectorAll('tr'));
            if (headers.length === 0 && allRows.length > 0) {
              headers = Array.from(allRows[0].querySelectorAll('td')).map(td => td.innerText.trim());
            }
            const dataRows = headers.length > 0 && allRows[0].querySelector('th') ? allRows : allRows.slice(1);
            const parsedData = [];
            dataRows.forEach(row => {
              const cells = Array.from(row.querySelectorAll('td')).map(td => td.innerText.trim());
              if (cells.length > 0) {
                const rowObj = {};
                cells.forEach((cell, idx) => { rowObj[headers[idx] || `col_${idx}`] = cell; });
                parsedData.push(rowObj);
              }
            });
            return JSON.stringify(parsedData);
          }).catch(() => '');
        }
        await page.keyboard.press('Escape').catch(() => {});
      } catch (e) {
        // click hi fail hua — neeche debug
      }

      if (!sizeChartJson) {
        console.log('   [DEBUG] Size chart nahi mila.');
        if (sizeChartDebugCount < 3) {
          sizeChartDebugCount++;
          const sizeTexts = await page.$$eval('button, a, span, div', els =>
            els.filter(el => el.children.length === 0 && /size/i.test(el.innerText || '') && el.innerText.trim().length < 60)
               .slice(0, 20)
               .map(el => el.innerText.trim())
          ).catch(() => []);
          console.log('   [DEBUG] Page pe "size" wale text elements:', JSON.stringify(sizeTexts));
          const screenshotPath = `./screenshots/no_sizechart_${productId}.png`;
          await page.screenshot({ path: screenshotPath }).catch(() => {});
          console.log(`   [DEBUG] Screenshot saved: ${screenshotPath}`);
        }
      }

      const galleryImageUrls = await page.$$eval('.image-grid-image', imgs =>
        imgs.map(img => img.style.backgroundImage.replace(/url\("?|"?\)/g, '')).filter(Boolean).join(', ')
      ).catch(() => '');
      const primaryImageUrl = galleryImageUrls.split(', ')[0] || '';

      const productRecord = {
        productId, brand, title, gender: 'Men', category: 'Shirts',
        price, originalPrice, discount, fabric, fit, pattern, sleeve,
        rating, reviewCount, fitFeedbackPercent, availableSizes, outOfStockSizes,
        sizeChartJson, primaryImageUrl, galleryImageUrls, productUrl: url
      };

      await writeDetails([productRecord], true);
      console.log(`   ✅ Saved: ${brand} — ${title?.slice(0, 50)}...`);
      successCount++;

    } catch (err) {
      console.error(`   ❌ Error on ${url}:`, err.message);
      logFailedUrl(url, err.message);
      failCount++;
    }

    if (i < productUrls.length - 1) {
      await randomDelay(CONFIG.DELAY_MIN_MS, CONFIG.DELAY_MAX_MS);
    }
  }

  console.log(`\n📊 Stage 2 Summary: ${successCount} succeeded, ${failCount} failed. (Failed URLs → logs/failed_urls.txt)`);
  await browser.close().catch(() => {});
}
