const { test, expect, setAvailableRuns } = require('../fixtures/dashboard');

const run = 'phase2/M4_13';
const query = { user: 901, run, day: 6, k: 5 };
const products = [501, 502, 503, 504, 505];
const response = {
  user: query.user,
  model: 'M4',
  cutoff: '2017-12-01T00:00:00+08:00',
  items: products,
  fallback: false,
  history: [{ day: 3, item: 501, behavior: 'cart' }],
};

test('shows ranked products and filters the history by date', async ({ page, dashboard }) => {
  await setAvailableRuns(page, [run]);
  await page.route('**/api/recommend?*', route => route.fulfill({ json: response }));
  await dashboard.open();
  const request = page.waitForRequest(req => new URL(req.url()).pathname === '/api/recommend');
  const recommendation = dashboard.recommendations;
  await recommendation.request(query);

  const params = new URL((await request).url()).searchParams;
  expect(Object.fromEntries(params)).toEqual({ run, user: '901', day: '6', k: '5' });
  await expect(recommendation.products).toHaveText(products.map(String));
  await expect(recommendation.history.getByText(/501.*thêm giỏ/)).toBeVisible();
  await recommendation.showEarliestHistory();
  await expect(recommendation.emptyHistory).toBeVisible();
  await expect(recommendation.products).toHaveText(products.map(String));
});

test('labels the popularity fallback for a user outside Train', async ({ page, dashboard }) => {
  await setAvailableRuns(page, [run]);
  await page.route('**/api/recommend?*', route => route.fulfill({
    json: { ...response, fallback: true, history: [] },
  }));
  await dashboard.open();
  await dashboard.recommendations.request(query);
  await expect(dashboard.recommendations.fallback).toBeVisible();
  await expect(dashboard.recommendations.products).toHaveText(products.map(String));
});

test('reports a failed recommendation without keeping prior rankings', async ({ page, dashboard }) => {
  await setAvailableRuns(page, [run]);
  await page.route('**/api/recommend?*', route => route.fulfill({ json: response }), { times: 1 });
  await dashboard.open();
  const recommendation = dashboard.recommendations;
  await recommendation.request(query);
  await expect(recommendation.products).toHaveCount(5);

  await page.route('**/api/recommend?*', route => route.fulfill({ status: 404, json: {} }));
  await recommendation.request(query);
  await expect(recommendation.error).toContainText('Không tải được dữ liệu');
  await expect(recommendation.products).toHaveCount(0);
});

test('guides users when no local checkpoint is available', async ({ page, dashboard }) => {
  await setAvailableRuns(page, []);
  await dashboard.open();
  await expect(dashboard.recommendations.missingCheckpoint).toBeVisible();
  await expect(dashboard.recommendations.submit).toHaveCount(0);
});
