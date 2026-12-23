import path from 'path';
import { fileURLToPath } from 'url';
import { categoryLabel } from './categoryMap.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

function resolveOutputDir(rawDir) {
  const candidate = path.resolve(REPO_ROOT, (rawDir || 'scraper_output').trim());
  const rel = path.relative(REPO_ROOT, candidate);
  if (rel.startsWith('..') || path.isAbsolute(rel)) {
    throw new Error(`CATALOG_OUTPUT_DIR must stay inside the repository root (${REPO_ROOT}). Got: ${rawDir}`);
  }
  return candidate;
}

const DEFAULT_CATEGORIES = [
  'shirts', 'tshirts', 'trousers', 'jeans', 'jackets', 'hoodies',
  'sweatshirts', 'shorts', 'track-pants', 'blazers', 'kurtas', 'tracksuits'
];

function positiveInt(value, fallback) {
  const parsed = Number.parseInt(value ?? '', 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function categoriesFromEnv() {
  const raw = process.env.CATALOG_CATEGORIES || DEFAULT_CATEGORIES.join(',');
  const categories = raw.split(',').map(item => item.trim().toLowerCase()).filter(Boolean);
  return [...new Set(categories.length ? categories : DEFAULT_CATEGORIES)];
}

const brandSlug = (process.env.CATALOG_BRAND || 'Roadster')
  .trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

export const CANONICAL_CONFIG = {
  brand: process.env.CATALOG_BRAND?.trim() || 'Roadster',
  brandSlug,
  categories: categoriesFromEnv(),
  maxPagesPerRoute: positiveInt(process.env.CATALOG_MAX_PAGES, 250),
  detailLimit: positiveInt(process.env.CATALOG_DETAIL_LIMIT, 1000000),
  routeTimeoutMs: positiveInt(process.env.CATALOG_ROUTE_TIMEOUT_MS, 20000),
  navigationDelayMinMs: positiveInt(process.env.CATALOG_DELAY_MIN_MS, 1200),
  navigationDelayMaxMs: positiveInt(process.env.CATALOG_DELAY_MAX_MS, 2600),
  detailDelayMinMs: positiveInt(process.env.CATALOG_DETAIL_DELAY_MIN_MS, 1500),
  detailDelayMaxMs: positiveInt(process.env.CATALOG_DETAIL_DELAY_MAX_MS, 3200),
  restartEvery: positiveInt(process.env.CATALOG_RESTART_EVERY, 100),
  includeRelatedBrands: process.env.CATALOG_INCLUDE_RELATED !== 'false',
  outputDir: resolveOutputDir(process.env.CATALOG_OUTPUT_DIR || 'scraper_output'),
  userAgent: process.env.CATALOG_USER_AGENT || undefined,
  scraperVersion: process.env.CATALOG_SCRAPER_VERSION || 'canonical-v1.0.0',
  categoryLabel
};

export function categoryRoutes(category) {
  const brand = CANONICAL_CONFIG.brandSlug;
  const encodedBrand = encodeURIComponent(CANONICAL_CONFIG.brand);
  return [
    `https://www.myntra.com/${brand}-men-${category}`,
    `https://www.myntra.com/men-${category}-${brand}`,
    `https://www.myntra.com/men-${category}?f=Brand:${encodedBrand}`,
    `https://www.myntra.com/${category}/${brand}`
  ];
}
