import { scrapeCanonicalListings } from './canonical/listingScraper.js';
import { scrapeCanonicalDetails } from './canonical/detailScraper.js';
import { CANONICAL_CONFIG } from './canonical/config.js';
import { PATHS } from './canonical/storage.js';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { spawnSync } from 'child_process';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

function stage() {
  const index = process.argv.indexOf('--stage');
  return index >= 0 ? process.argv[index + 1] : 'all';
}

function exportWorkbook() {
  const exporter = path.join(REPO_ROOT, 'ml', 'export_canonical.py');
  if (!fs.existsSync(exporter)) {
    throw new Error(
      `Optional exporter ml/export_canonical.py is not included in this repository. ` +
      `JSONL outputs are already written under: ${PATHS.root}`
    );
  }
  const result = spawnSync('python', [exporter, '--input-dir', PATHS.root], { stdio: 'inherit' });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Canonical export failed with exit code ${result.status}`);
}

async function main() {
  const selected = stage();
  if (!['all', 'listings', 'details', 'export'].includes(selected)) {
    throw new Error('--stage must be all, listings, details or export');
  }
  console.log(`FashionAI canonical pipeline: brand=${CANONICAL_CONFIG.brand}, stage=${selected}`);
  if (selected === 'all' || selected === 'listings') await scrapeCanonicalListings();
  if (selected === 'all' || selected === 'details') await scrapeCanonicalDetails();
  if (selected === 'all' || selected === 'export') exportWorkbook();
  console.log('Canonical pipeline completed. Existing legacy shirts files were not overwritten.');
}

main().catch(error => {
  console.error(`Canonical pipeline failed: ${error.message}`);
  process.exitCode = 1;
});
