const { test, expect } = require('../fixtures/dashboard');

test('renders the exact top 10 returned by a real checkpoint', async ({ page, dashboard }) => {
  test.skip(process.env.CDTN_LIVE_CHECKPOINT !== '1', 'Requires the local M4 checkpoint and Parquet data');
  await dashboard.open();
  const pending = page.waitForResponse(r => new URL(r.url()).pathname === '/api/recommend');
  await dashboard.recommendations.request({ user: 138, run: 'phase2/M4_13', day: 6, k: 10 });
  const response = await pending;
  expect(response.ok()).toBe(true);
  const result = await response.json();
  expect(result.items).toHaveLength(10);
  expect(result.fallback).toBe(false);
  await expect(dashboard.recommendations.products).toHaveText(result.items.map(String));
});
