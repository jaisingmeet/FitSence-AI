import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { CANONICAL_CONFIG } from './config.js';

export const PATHS = {
  root: CANONICAL_CONFIG.outputDir,
  links: path.join(CANONICAL_CONFIG.outputDir, 'discovered_links.jsonl'),
  products: path.join(CANONICAL_CONFIG.outputDir, 'products.jsonl'),
  sizes: path.join(CANONICAL_CONFIG.outputDir, 'product_sizes.jsonl'),
  attributes: path.join(CANONICAL_CONFIG.outputDir, 'product_attributes.jsonl'),
  runs: path.join(CANONICAL_CONFIG.outputDir, 'scrape_runs.jsonl'),
  progress: path.join(CANONICAL_CONFIG.outputDir, '.progress.json'),
  failed: path.join(CANONICAL_CONFIG.outputDir, 'failed_urls.jsonl')
};

function ensureParent(filePath) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
}

export function ensureStorage() {
  fs.mkdirSync(PATHS.root, { recursive: true });
}

export function appendJsonl(filePath, value) {
  ensureParent(filePath);
  fs.appendFileSync(filePath, `${JSON.stringify(value)}\n`, 'utf8');
}

export function readJsonl(filePath) {
  if (!fs.existsSync(filePath)) return [];
  return fs.readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .filter(Boolean)
    .flatMap(line => {
      try { return [JSON.parse(line)]; } catch { return []; }
    });
}

export function writeProgress(progress) {
  ensureParent(PATHS.progress);
  fs.writeFileSync(PATHS.progress, JSON.stringify(progress, null, 2), 'utf8');
}

export function readProgress() {
  if (!fs.existsSync(PATHS.progress)) return {};
  try { return JSON.parse(fs.readFileSync(PATHS.progress, 'utf8')); } catch { return {}; }
}

export function appendLink(record) { appendJsonl(PATHS.links, record); }
export function appendProduct(record) { appendJsonl(PATHS.products, record); }
export function appendSizeRow(record) { appendJsonl(PATHS.sizes, record); }
export function appendAttribute(record) { appendJsonl(PATHS.attributes, record); }
export function appendRun(record) { appendJsonl(PATHS.runs, record); }
export function appendFailure(record) { appendJsonl(PATHS.failed, record); }

export function existingProductIds() {
  return new Set(readJsonl(PATHS.products).map(row => row.product_id).filter(Boolean));
}

export function existingLinkUrls() {
  return new Set(readJsonl(PATHS.links).map(row => row.product_url).filter(Boolean));
}

export function stableId(input) {
  return crypto.createHash('sha1').update(String(input)).digest('hex').slice(0, 16);
}
