import { launchBrowser, newContext } from '../browser.js';
import { CONFIG } from '../config.js';
import { CANONICAL_CONFIG } from './config.js';
import { PATHS } from './storage.js';
import { categoryFromUrl } from './categoryMap.js';
import {
  ensureStorage, appendProduct, appendSizeRow, appendAttribute,
  appendRun, appendFailure, readJsonl, existingProductIds, stableId
} from './storage.js';

const QUICK = { timeout: 1800 };

function delay(min, max) {
  const ms = Math.floor(Math.random() * (max - min + 1)) + min;
  return new Promise(resolve => setTimeout(resolve, ms));
}

function text(value) { return String(value || '').replace(/\s+/g, ' ').trim(); }
function number(value) {
  const match = String(value ?? '').replace(/,/g, '').match(/-?\d+(?:\.\d+)?/);
  return match ? Number(match[0]) : null;
}
function arrayJson(value) { return JSON.stringify(Array.isArray(value) ? value : []); }
function normalizedKey(value) { return text(value).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, ''); }
function cleanPercent(value) { return number(value); }

function valueByHeader(row, patterns) {
  for (const [key, value] of Object.entries(row || {})) {
    const normalized = normalizedKey(key);
    if (patterns.some(pattern => normalized.includes(pattern))) return value;
  }
  return null;
}

function normalizeSizeRow(raw, productId, rowIndex) {
  const sizeLabel = valueByHeader(raw, ['size']) ?? raw.col_0 ?? null;
  const unit = Object.keys(raw).some(key => /\(cm\)|centimeter/i.test(key)) ? 'cm'
    : Object.keys(raw).some(key => /\(in\)|inch/i.test(key)) ? 'in' : null;
  const measurement = (...names) => number(valueByHeader(raw, names));
  return {
    product_id: productId,
    size_row_id: stableId(`${productId}:${rowIndex}:${JSON.stringify(raw)}`),
    size_label: text(sizeLabel),
    size_code: text(raw.col_0 ?? valueByHeader(raw, ['size_code', 'sizecode'])),
    brand_size: text(valueByHeader(raw, ['brand_size', 'brandsize'])),
    measurement_unit: unit,
    chest_in: measurement('chest'),
    waist_in: measurement('waist'),
    hip_in: measurement('hip'),
    front_length_in: measurement('front_length', 'length'),
    across_shoulder_in: measurement('across_shoulder', 'shoulder'),
    sleeve_length_in: measurement('sleeve_length', 'sleeve'),
    inseam_in: measurement('inseam'),
    outseam_in: measurement('outseam'),
    thigh_in: measurement('thigh'),
    bottom_opening_in: measurement('bottom_opening', 'leg_opening'),
    stock_status: null,
    raw_size_row_json: JSON.stringify(raw),
    size_chart_source: 'size-chart-modal',
    scraped_at_utc: new Date().toISOString()
  };
}

async function structuredProductPayload(page) {
  const scripts = await page.$$eval('script[type="application/ld+json"]', elements => elements
    .map(element => element.textContent || '')
    .filter(Boolean)).catch(() => []);
  const parsed = [];
  for (const script of scripts) {
    try { parsed.push(JSON.parse(script)); } catch { /* preserve only valid JSON */ }
  }
  return parsed;
}

async function scrapeSizeChart(page, productId) {
  const button = page.getByText(/^size chart$/i).first();
  if (!await button.isVisible().catch(() => false)) return { rows: [], raw: [] };
  await button.scrollIntoViewIfNeeded({ timeout: 2500 }).catch(() => { });
  await button.click({ timeout: 4000 }).catch(() => { });
  await page.waitForTimeout(1200);
  const rawRows = await page.evaluate(() => {
    const table = document.querySelector('table');
    if (!table) return [];
    const trs = Array.from(table.querySelectorAll('tr'));
    let headers = Array.from(table.querySelectorAll('th')).map(cell => cell.innerText.trim());
    if (!headers.length && trs.length) headers = Array.from(trs[0].querySelectorAll('td')).map(cell => cell.innerText.trim());
    const dataRows = trs[0]?.querySelector('th') ? trs : trs.slice(1);
    return dataRows.flatMap(tr => {
      const cells = Array.from(tr.querySelectorAll('td')).map(cell => cell.innerText.trim());
      if (!cells.length) return [];
      const row = {};
      cells.forEach((cell, index) => { row[headers[index] || `col_${index}`] = cell; });
      return [row];
    });
  }).catch(() => []);
  await page.keyboard.press('Escape').catch(() => { });
  return { raw: rawRows, rows: rawRows.map((row, index) => normalizeSizeRow(row, productId, index)) };
}

async function scrapeProduct(page, link) {
  const productUrl = link.product_url;
  const productId = productUrl.match(/\/(\d+)\/buy/)?.[1] || stableId(productUrl);
  await page.goto(productUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(1200);

  const brand = text(await page.locator('.pdp-title').innerText(QUICK).catch(() => link.brand));
  const title = text(await page.locator('.pdp-name').innerText(QUICK).catch(() => link.title));
  const priceCurrentText = text(await page.locator('.pdp-price strong').innerText(QUICK).catch(() => ''));
  const priceMrpText = text(await page.locator('.pdp-mrp s').innerText(QUICK).catch(() => priceCurrentText));
  const discountText = text(await page.locator('.pdp-discount').innerText(QUICK).catch(() => ''));
  const ratingText = text(await page.locator('.index-overallRating div').first().innerText(QUICK).catch(() => ''));
  const reviewText = text(await page.locator('.index-ratingsCount').innerText(QUICK).catch(() => ''));
  const description = text(await page.locator('.pdp-productDescriptionContent, .pdp-product-description-content').innerText(QUICK).catch(() => ''));

  const sizeButtons = await page.$$eval('[class*="size-buttons-size-button"]', buttons => buttons.map(button => {
    const label = (button.innerText || '').split('\n')[0].trim();
    const className = (button.className || '').toLowerCase();
    const disabled = button.getAttribute('aria-disabled') === 'true' || className.includes('disable') || className.includes('notselectable') || className.includes('not-selectable');
    return label ? { label, disabled } : null;
  }).filter(Boolean)).catch(() => []);

  const expand = page.locator('text=/read more|view more|product details/i').first();
  if (await expand.isVisible().catch(() => false)) {
    await expand.click(QUICK).catch(() => { });
    await page.waitForTimeout(300);
  }

  const specs = await page.$$eval('.index-row', rows => rows.flatMap(row => {
    const key = row.querySelector('.index-rowKey')?.innerText?.trim() || '';
    const value = row.querySelector('.index-rowValue')?.innerText?.trim() || '';
    return key ? [{ key, value }] : [];
  })).catch(() => []);
  const specMap = Object.fromEntries(specs.map(item => [normalizedKey(item.key), item.value]));

  const galleryImageUrls = await page.$$eval('.image-grid-image', images => images
    .map(image => image.style.backgroundImage.replace(/url\("?|"?\)/g, ''))
    .filter(Boolean)).catch(() => []);
  const payload = await structuredProductPayload(page);
  const chart = await scrapeSizeChart(page, productId);
  const category = link.category || categoryFromUrl(productUrl, 'Unknown');
  const now = new Date().toISOString();
  const status = title && brand && productUrl ? (chart.rows.length ? 'complete' : 'partial') : 'partial';

  const product = {
    product_id: productId,
    brand,
    brand_normalized: brand.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim(),
    gender: 'Men',
    category,
    subcategory: specMap.subcategory || specMap.type || '',
    title,
    description,
    product_url: productUrl,
    brand_collection_url: `https://www.myntra.com/${category.toLowerCase().replace(/[^a-z0-9]+/g, '-')}/${encodeURIComponent(brand).replace(/%20/g, '+')}`,
    listing_route: link.listing_route || '',
    price_current: number(priceCurrentText) ?? link.price_listing ?? null,
    price_mrp: number(priceMrpText) ?? link.mrp_listing ?? null,
    discount_percent: cleanPercent(discountText || link.discount_listing),
    currency: 'INR',
    availability_status: sizeButtons.length ? (sizeButtons.some(size => !size.disabled) ? 'in_stock' : 'out_of_stock') : 'unknown',
    available_sizes: arrayJson(sizeButtons.filter(size => !size.disabled).map(size => size.label)),
    out_of_stock_sizes: arrayJson(sizeButtons.filter(size => size.disabled).map(size => size.label)),
    fabric: specMap.fabric || specMap.material || '',
    fit: specMap.fit || '',
    pattern: specMap.pattern || specMap.print || '',
    sleeve: specMap.sleeve || '',
    collar: specMap.collar || '',
    neck: specMap.neck || '',
    waist_rise: specMap.waist_rise || specMap.rise || '',
    closure: specMap.closure || '',
    occasion: specMap.occasion || '',
    size_model_info: text(await page.locator('.pdp-sizeFitDesc, .sizeFitDesc').innerText(QUICK).catch(() => '')),
    rating: number(ratingText),
    review_count: number(reviewText),
    fit_feedback: text(await page.locator('.index-fitPercent').innerText(QUICK).catch(() => '')),
    primary_image_url: galleryImageUrls[0] || '',
    gallery_image_urls: JSON.stringify(galleryImageUrls),
    image_count: galleryImageUrls.length,
    raw_specifications_json: JSON.stringify(specs),
    raw_product_json: JSON.stringify(payload),
    scraped_at_utc: now,
    scraper_version: CANONICAL_CONFIG.scraperVersion,
    record_status: status
  };

  return {
    product, sizeRows: chart.rows, attributes: specs.map(item => ({
      product_id: productId,
      attribute_name: item.key,
      attribute_value: item.value,
      scraped_at_utc: now
    }))
  };
}

export async function scrapeCanonicalDetails() {
  ensureStorage();
  const links = readJsonl(PATHS.links);
  const existing = existingProductIds();
  const remaining = links.filter(link => {
    const id = link.product_url?.match(/\/(\d+)\/buy/)?.[1];
    return id && !existing.has(id);
  }).slice(0, CANONICAL_CONFIG.detailLimit);
  const startedAt = new Date().toISOString();
  let successes = 0;
  let failures = 0;
  if (!remaining.length) {
    appendRun({ stage: 'details', brand: CANONICAL_CONFIG.brand, started_at_utc: startedAt, finished_at_utc: new Date().toISOString(), products_success: 0, products_failed: 0, note: 'No remaining links' });
    return { successes, failures };
  }

  let browser;
  let page;
  async function freshSession() {
    if (browser) await browser.close().catch(() => { });
    browser = await launchBrowser();
    const context = await newContext(browser);
    page = await context.newPage();
    page.setDefaultTimeout(CONFIG.DEFAULT_TIMEOUT);
  }

  await freshSession();
  try {
    for (let index = 0; index < remaining.length; index += 1) {
      if (index > 0 && index % CANONICAL_CONFIG.restartEvery === 0) await freshSession();
      const link = remaining[index];
      try {
        const result = await scrapeProduct(page, link);
        appendProduct(result.product);
        result.sizeRows.forEach(appendSizeRow);
        result.attributes.forEach(appendAttribute);
        successes += 1;
        console.log(`✅ [${index + 1}/${remaining.length}] ${result.product.brand} | ${result.product.category} | ${result.product.title.slice(0, 60)}`);
      } catch (error) {
        failures += 1;
        appendFailure({ stage: 'detail', product_url: link.product_url, error: error.message, at_utc: new Date().toISOString() });
        console.error(`❌ [${index + 1}/${remaining.length}] ${link.product_url}: ${error.message}`);
      }
      if (index < remaining.length - 1) await delay(CANONICAL_CONFIG.detailDelayMinMs, CANONICAL_CONFIG.detailDelayMaxMs);
    }
  } finally {
    await browser?.close().catch(() => { });
  }

  appendRun({ stage: 'details', brand: CANONICAL_CONFIG.brand, started_at_utc: startedAt, finished_at_utc: new Date().toISOString(), products_success: successes, products_failed: failures, scraper_version: CANONICAL_CONFIG.scraperVersion });
  return { successes, failures };
}
