# Myntra Catalog Scraper (Optional, Node.js + Playwright)

This optional pipeline collects brand product listings, product details, and size-chart rows into JSONL files. **Running the FitSense AI web app does not require Node.js or running this scraper.**

> **Responsible Use Disclaimer:** Provided **strictly for educational and research reference**. Respect Myntra's **Terms of Service** and `robots.txt`. Never commit scraped data, cookies, or login session files (`myntra-auth.json`), and do not redistribute scraped datasets.

## What Each Stage Does (From Source Code)

Entry point: `scraper/src/canonicalMain.js` (`--stage all | listings | details | export`).

1. **`npm run canonical-listings`** (`scraper/src/canonical/listingScraper.js`)
   - For each category in `CATALOG_CATEGORIES`, tries up to 4 Myntra route URLs (`/<slug>-men-<cat>`, `/men-<cat>-<slug>`, `/men-<cat>?f=Brand:<encoded>`, `/<cat>/<slug>`).
   - Filters `li.product-base` cards to the target brand (`CATALOG_BRAND`, plus substring matches unless `CATALOG_INCLUDE_RELATED=false`) with `/buy` links.
   - Deduplicates against `discovered_links.jsonl`, saves progress per category in `.progress.json` (`pages_scraped`, `status`, `source_route`) so interrupted runs resume by clicking `Next` past already-scraped pages, and logs failures/runs to `failed_urls.jsonl` and `scrape_runs.jsonl`.
2. **`npm run canonical-details`** (`scraper/src/canonical/detailScraper.js`)
   - Reads `discovered_links.jsonl`, skips any `product_id` already present in `products.jsonl` (automatic resume), and processes up to `CATALOG_DETAIL_LIMIT` products.
   - Visits each product page, reads title/brand/prices/discount/rating/description/specs/gallery images/JSON-LD, clicks the `Size Chart` modal if visible, and normalizes table rows.
   - Closes and relaunches the browser context every **`CATALOG_RESTART_EVERY`** products (`freshSession()`) to limit memory growth on long runs.
   - Appends rows to `products.jsonl`, `product_sizes.jsonl`, `product_attributes.jsonl`, `failed_urls.jsonl`, and `scrape_runs.jsonl`.
3. **`npm run canonical-export`** (`scraper/src/canonicalMain.js`)
   - Attempts to invoke `ml/export_canonical.py --input-dir <outputDir>` to build CSV/XLSX workbooks.
   - **Note:** `ml/export_canonical.py` is **not included** in this repository, so `canonical-export` prints a clear message pointing to the JSONL outputs already saved under `CATALOG_OUTPUT_DIR`.

## Prerequisites & Install

- **Node.js >= 20** (required by `playwright@1.62.1` per its `package.json`).
- From the **repository root**:
  ```powershell
  npm install
  npx playwright install chromium
  ```

### Optional One-Time Login (`myntra-auth.json`)
`scraper/src/loginSetup.js` opens a visible Chromium window at `https://www.myntra.com/login` so you can sign in manually, then writes Playwright `storageState` to **`<repo root>/myntra-auth.json`**. `scraper/src/browser.js` automatically loads it if present; otherwise it runs anonymously. `myntra-auth.json` (and `*auth*.json`, `.auth/`, `*cookies*`, `*storage-state*`, `*storageState*`) are all gitignored.
```powershell
npm run login
```

## Environment Variables (Verified From `scraper/src/canonical/config.js`)

| Variable | Default | Meaning |
|---|---|---|
| `CATALOG_BRAND` | `Roadster` | Target brand name to match and slugify for URLs. |
| `CATALOG_CATEGORIES` | `shirts,tshirts,trousers,jeans,jackets,hoodies,sweatshirts,shorts,track-pants,blazers,kurtas,tracksuits` | Comma-separated category slugs. |
| `CATALOG_OUTPUT_DIR` | `scraper_output` | Output directory (relative paths resolve from repo root; paths escaping outside the repo root throw an error). |
| `CATALOG_MAX_PAGES` | `250` | Maximum listing pages scraped per category. |
| `CATALOG_DETAIL_LIMIT` | `1000000` | Maximum number of product detail pages scraped per run. |
| `CATALOG_RESTART_EVERY` | `100` | Restart browser session every N detail pages. |
| `CATALOG_ROUTE_TIMEOUT_MS` | `20000` | Timeout (ms) when trying each listing route URL. |
| `CATALOG_DELAY_MIN_MS` | `1200` | Minimum random delay (ms) between listing pages. |
| `CATALOG_DELAY_MAX_MS` | `2600` | Maximum random delay (ms) between listing pages. |
| `CATALOG_DETAIL_DELAY_MIN_MS` | `1500` | Minimum random delay (ms) between detail pages. |
| `CATALOG_DETAIL_DELAY_MAX_MS` | `3200` | Maximum random delay (ms) between detail pages. |
| `CATALOG_INCLUDE_RELATED` | `true` (anything except `'false'`) | If `'false'`, requires exact normalized brand match. |
| `CATALOG_USER_AGENT` | *(unset)* | Optional custom User-Agent override. |
| `CATALOG_SCRAPER_VERSION` | `canonical-v1.0.0` | Version tag written to scraped records. |

## Usage Examples

### PowerShell (Windows)
```powershell
cd "<path-to-FitSence-AI_repo>"
$env:CATALOG_BRAND = "Flying Machine"
$env:CATALOG_OUTPUT_DIR = "scraper_output\FLYING_MACHINE"
$env:CATALOG_CATEGORIES = "shirts,tshirts,polos,trousers,jeans,jackets,blazers,hoodies,sweatshirts,shorts,track-pants,kurtas,tracksuits,overshirts,coats,waistcoats,nehru-jackets,activewear"
$env:CATALOG_MAX_PAGES = "250"
$env:CATALOG_RESTART_EVERY = "100"

npm run canonical-listings
npm run canonical-details
npm run canonical-export   # note: requires optional ml/export_canonical.py (not in this repo)
```

### Bash (Linux / macOS / Git Bash)
```bash
cd "<path-to-FitSence-AI_repo>"
export CATALOG_BRAND="Flying Machine"
export CATALOG_OUTPUT_DIR="scraper_output/FLYING_MACHINE"
export CATALOG_CATEGORIES="shirts,tshirts,polos,trousers,jeans,jackets,blazers,hoodies,sweatshirts,shorts,track-pants,kurtas,tracksuits,overshirts,coats,waistcoats,nehru-jackets,activewear"
export CATALOG_MAX_PAGES="250"
export CATALOG_RESTART_EVERY="100"

npm run canonical-listings
npm run canonical-details
npm run canonical-export   # note: requires optional ml/export_canonical.py (not in this repo)
```

## Output Folder Structure (Gitignored)

All files are written inside `CATALOG_OUTPUT_DIR` (default `scraper_output/`):
- `discovered_links.jsonl` — unique discovered product URLs and listing prices.
- `products.jsonl` — scraped product metadata, specs, ratings, images, and raw JSON-LD.
- `product_sizes.jsonl` — normalized size-chart modal rows (`chest_in`, `waist_in`, `hip_in`, etc.).
- `product_attributes.jsonl` — flattened key/value specification rows per product.
- `scrape_runs.jsonl` — run timestamps, counts, and categories.
- `failed_urls.jsonl` — listing/detail failures with error message and UTC timestamp.
- `.progress.json` — per-category pagination state used for resuming listings.

*(Legacy scripts `npm start`, `npm run retry-failed`, and `npm run size-guide` write under `scraper_output/legacy_raw`.)*

## Troubleshooting (Derived From Code)

- **No saved login warning:** If `myntra-auth.json` does not exist at the repo root, `browser.js` falls back to an anonymous context (may hit stricter pagination or login walls). Run `npm run login` once if needed.
- **Empty category / `No target-brand cards found`:** All 4 fallback route patterns returned zero matching cards. Check `CATALOG_BRAND` spelling, or leave `CATALOG_INCLUDE_RELATED` enabled; failed categories are recorded in `failed_urls.jsonl` and `.progress.json`.
- **Long detail runs / high memory:** Lower `CATALOG_RESTART_EVERY` (e.g. `50`) to recycle Chromium more often, or cap a run with `CATALOG_DETAIL_LIMIT`. Re-running resumes automatically from `products.jsonl`.
- **`CATALOG_OUTPUT_DIR must stay inside the repository root`:** Use a relative path inside the repo (e.g. `scraper_output\MY_BRAND`).
- **`canonical-export` says `ml/export_canonical.py` is missing:** Expected in this public repo; consume the `.jsonl` files directly with Python/pandas or your own exporter.

## Rate Limiting & Dependencies

- Listing delay: random **`1200–2600 ms`** between pages (`CATALOG_DELAY_MIN_MS` / `CATALOG_DELAY_MAX_MS`).
- Detail delay: random **`1500–3200 ms`** between product pages (`CATALOG_DETAIL_DELAY_MIN_MS` / `CATALOG_DETAIL_DELAY_MAX_MS`), plus `1200 ms` waits after navigation/modal click.
- Keep request rates conservative and never run aggressive parallel scrapers.
- Dependencies include `playwright-extra` and `puppeteer-extra-plugin-stealth` (included neutrally as packages referenced by `scraper/src/browser.js` when `CONFIG.STEALTH_MODE` is `true` in `scraper/src/config.js`).
