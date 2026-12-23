const LABELS = {
  shirts: 'Shirts',
  tshirts: 'T-Shirts',
  trousers: 'Trousers',
  jeans: 'Jeans',
  jackets: 'Jackets',
  hoodies: 'Hoodies',
  sweatshirts: 'Sweatshirts',
  shorts: 'Shorts',
  'track-pants': 'Track Pants',
  blazers: 'Blazers',
  kurtas: 'Kurtas',
  tracksuits: 'Tracksuits'
};

export function categoryLabel(slug) {
  return LABELS[slug] || String(slug || '')
    .split('-')
    .filter(Boolean)
    .map(word => word[0].toUpperCase() + word.slice(1))
    .join(' ');
}

export function categoryFromUrl(url, fallback = 'Unknown') {
  const value = String(url || '').toLowerCase();
  const match = Object.keys(LABELS).find(slug => value.includes(`/${slug}/`) || value.includes(`/${slug}-`));
  return match ? LABELS[match] : fallback;
}
