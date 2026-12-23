// src/config.js

export const CONFIG = {
    HEADLESS: true,     // FIX: background/multi-day run ke liye — resources kam lagenge
    SLOW_MO: 0,     // FIX: headless hai, visual debugging ki zaroorat nahi — pehle 100ms har action pe waste ho raha tha
    DEFAULT_TIMEOUT: 30000,

    OUTPUT_FOLDER: "./scraper_output/legacy_raw",

    WEBSITE: {
        MYNTRA: "https://www.myntra.com"
    },

    // FIX: naya URL — /men-shirts mein artificial ~11-page cap tha.
    // Ye "shirts-for-men" wala Myntra ka POORA shirts catalog hai
    // (5329 pages tak — user ne khud dhoondha), isliye ab isi se scrape karenge
    PRIMARY_LISTING_URL: "https://www.myntra.com/shirts-for-men?rawQuery=Shirts%20For%20Men",

    // Har query (category/filter) se max kitne pages try karein.
    // Myntra ka real cap ~11 pages nikla hai per plain query — isse zyada rakhna
    // harmless hai kyunki ab code khud "no matches" pe turant ruk jata hai.
    NUM_LISTING_PAGES: 5329,   // user ne khud confirm kiya — Myntra ka real max is query ke liye

    EXTRA_LISTING_QUERIES: [
        // Extra filter/sort URLs yahan add kar sakte ho agar future mein chahiye
    ],

    // "Jitna ho sake" — koi artificial cap nahi, resume support ke bharose
    DETAIL_BATCH_SIZE: Infinity,

    DELAY_MIN_MS: 800,
    DELAY_MAX_MS: 1500,

    // FIX (speed up): user login hai + har session sirf ~11 pages leta hai,
    // isliye delay kam kar sakte hain
    LISTING_DELAY_MIN_MS: 1000,
    LISTING_DELAY_MAX_MS: 2000,

    STEALTH_MODE: true,

    USER_AGENT: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
};
