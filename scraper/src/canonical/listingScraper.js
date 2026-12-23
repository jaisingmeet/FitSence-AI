import fs from 'fs';
import { launchBrowser, newContext } from '../browser.js';
import { CONFIG } from '../config.js';
import { CANONICAL_CONFIG, categoryRoutes } from './config.js';
import { categoryLabel } from './categoryMap.js';
import {
  ensureStorage, appendLink, appendRun, appendFailure,
  existingLinkUrls, readProgress, writeProgress
} from './storage.js';

function delay(min, max) {
  const ms = Math.floor(Math.random() * (max - min + 1)) + min;
  return new Promise(resolve => setTimeout(resolve, ms));
}

function normalize(value) {
  return String(value || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

function matchesBrand(actual, target) {
  const a = normalize(actual);
  const t = normalize(target);
  if (!a || !t) return false;
  if (a === t) return true;
  if (!CANONICAL_CONFIG.includeRelatedBrands) return false;
  if (a.includes(t) || t.includes(a)) return true;
  return t === 'roadster' && a.includes('roadster');
}

function numericPrice(value) {
  const digits = String(value || '').replace(/[^0-9]/g, '');
  return digits ? Number(digits) : null;
}

async function scrollToEnd(page) {
  await page.evaluate(async () => {
    await new Promise(resolve => {
      let total = 0;
      const timer = setInterval(() => {
        const distance = 500;
        window.scrollBy(0, distance);
        total += distance;
        if (total >= document.body.scrollHeight - window.innerHeight) {
          clearInterval(timer);
          resolve();
        }
      }, 100);
    });
  });
  await page.waitForTimeout(400);
}

async function openRoute(page, category) {
  let lastError = null;
  for (const url of categoryRoutes(category)) {
    try {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: CANONICAL_CONFIG.routeTimeoutMs });
      await page.waitForTimeout(1800);
      if (await page.locator('li.product-base').count().catch(() => 0)) return page.url();
      lastError = new Error(`No product cards found at ${page.url()}`);
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError || new Error(`No working route for ${category}`);
}

async function clickNext(page) {
  const firstBefore = await page.locator('li.product-base a').first().getAttribute('href').catch(() => null);
  const candidates = [
    page.getByRole('button', { name: /^next$/i }),
    page.getByRole('link', { name: /^next$/i }),
    page.getByText(/^next$/i)
  ];
  for (const candidate of candidates) {
    const button = candidate.first();
    if (!await button.isVisible({ timeout: 1200 }).catch(() => false)) continue;
    if (await button.isDisabled().catch(() => false)) return false;
    await button.scrollIntoViewIfNeeded({ timeout: 2500 }).catch(() => {});
    await button.click({ timeout: 5000 }).catch(() => {});
    return await page.waitForFunction(previous => {
      const first = document.querySelector('li.product-base a');
      return first && first.getAttribute('href') !== previous;
    }, firstBefore, { timeout: 15000 }).then(() => true).catch(() => false);
  }
  return false;
}

async function readCards(page, category, sourceRoute) {
  const rows = await page.$$eval('li.product-base', (cards, meta) => cards.map(card => {
    const href = card.querySelector('a')?.getAttribute('href') || '';
    const productUrl = href.startsWith('http') ? href : `https://www.myntra.com/${href.replace(/^\//, '')}`;
    const discounted = card.querySelector('.product-discountedPrice')?.innerText?.trim() || '';
    const price = card.querySelector('.product-price')?.innerText?.trim() || '';
    return {
      product_url: productUrl,
      brand: card.querySelector('.product-brand')?.innerText?.trim() || '',
      title: card.querySelector('.product-product')?.innerText?.trim() || '',
      price_listing: (() => { const match = String(discounted || price).replace(/,/g, '').match(/\d+/); return match ? Number(match[0]) : null; })(),
      mrp_listing: (() => { const match = String(card.querySelector('.product-strike')?.innerText?.trim() || '').replace(/,/g, '').match(/\d+/); return match ? Number(match[0]) : null; })(),
      discount_listing: card.querySelector('.product-discount')?.innerText?.trim() || '',
      category: meta.category,
      listing_route: meta.sourceRoute,
      discovered_at_utc: new Date().toISOString()
    };
  }), { category: categoryLabel(category), sourceRoute });
  return rows.filter(row => matchesBrand(row.brand, CANONICAL_CONFIG.brand) && row.product_url.includes('/buy'));
}

export async function scrapeCanonicalListings() {
  ensureStorage();
  const startedAt = new Date().toISOString();
  const progress = readProgress();
  const knownUrls = existingLinkUrls();
  const browser = await launchBrowser();
  const context = await newContext(browser);
  const page = await context.newPage();
  page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);
  let newLinks = 0;
  let failures = 0;

  try {
    for (const category of CANONICAL_CONFIG.categories) {
      const state = progress[category] || { pages_scraped: 0, status: 'pending' };
      let sourceRoute = '';
      let pagesScraped = Number(state.pages_scraped) || 0;
      try {
        sourceRoute = await openRoute(page, category);
        if (pagesScraped > 0) {
          for (let index = 0; index < pagesScraped; index += 1) {
            if (!await clickNext(page)) break;
            await delay(300, 700);
          }
        } else {
          const firstRows = await readCards(page, category, sourceRoute);
          if (!firstRows.length) throw new Error(`No target-brand cards found on first page for ${categoryLabel(category)}`);
          for (const row of firstRows) {
            if (!knownUrls.has(row.product_url)) {
              appendLink(row);
              knownUrls.add(row.product_url);
              newLinks += 1;
            }
          }
          pagesScraped = 1;
          progress[category] = { pages_scraped: pagesScraped, status: 'running', source_route: sourceRoute };
          writeProgress(progress);
          console.log(`✅ ${categoryLabel(category)} page 1: ${firstRows.length} target-brand cards`);
        }

        while (pagesScraped < CANONICAL_CONFIG.maxPagesPerRoute) {
          await delay(CANONICAL_CONFIG.navigationDelayMinMs, CANONICAL_CONFIG.navigationDelayMaxMs);
          if (!await clickNext(page)) break;
          await scrollToEnd(page);
          const rows = await readCards(page, category, sourceRoute);
          for (const row of rows) {
            if (!knownUrls.has(row.product_url)) {
              appendLink(row);
              knownUrls.add(row.product_url);
              newLinks += 1;
            }
          }
          pagesScraped += 1;
          progress[category] = { pages_scraped: pagesScraped, status: 'running', source_route: sourceRoute };
          writeProgress(progress);
          console.log(`✅ ${categoryLabel(category)} page ${pagesScraped}: ${rows.length} target-brand cards`);
        }
        progress[category] = { pages_scraped: pagesScraped, status: 'complete', source_route: sourceRoute };
        writeProgress(progress);
      } catch (error) {
        failures += 1;
        progress[category] = { ...(progress[category] || {}), status: 'failed', error: error.message };
        writeProgress(progress);
        appendFailure({ stage: 'listing', category, error: error.message, at_utc: new Date().toISOString() });
        console.error(`❌ ${categoryLabel(category)} failed: ${error.message}`);
      }
    }
  } finally {
    await browser.close().catch(() => {});
  }

  appendRun({
    stage: 'listing', brand: CANONICAL_CONFIG.brand, started_at_utc: startedAt,
    finished_at_utc: new Date().toISOString(), new_links: newLinks, route_failures: failures,
    categories: CANONICAL_CONFIG.categories, scraper_version: CANONICAL_CONFIG.scraperVersion
  });
  return { newLinks, failures };
}
