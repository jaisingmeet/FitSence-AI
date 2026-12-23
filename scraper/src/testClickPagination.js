// src/testClickPagination.js
// Isse ALAG se test karo (main.js ko abhi disturb nahi karta):
// node src/testClickPagination.js
//
// Agar ye kaam kare (page 11 se aage badhe), toh main.js mein isse wire kar denge.

import { scrapeMyntraListingViaClicks } from "./scrapers/myntraListingClick.js";
import { CONFIG } from "./config.js";

async function main() {
    // Pehle sirf 15-20 pages tak test karo — dekhna hai ki page 12+ mil raha hai ya nahi
    await scrapeMyntraListingViaClicks(20);
}

main().catch(console.error);
