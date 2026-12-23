"""Lists every product photo the shop can show (all sizes, all categories) -> data/product_images.json."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import app as A  # loads the catalogue
seen = {}
for size in ["XS", "S", "M", "L", "XL", "XXL", "XXXL", "4XL"]:
    prods, _ = A.find_matching_products(size_label=size, category="all", selected_brand=None, limit=None)
    for p in prods:
        u = p.get("primary_image_url") or ""
        if u.startswith("http") and u not in seen:
            seen[u] = {"title": p.get("title", ""), "category": p.get("category", "")}
(HERE / "data" / "product_images.json").write_text(json.dumps(seen, ensure_ascii=False, indent=0), encoding="utf-8")
print("images:", len(seen))
