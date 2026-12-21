const { test, expect } = require('../fixtures/dashboard');

const decimal = new Intl.NumberFormat('vi-VN', {
  minimumFractionDigits: 6,
  maximumFractionDigits: 6,
});

test('switches to Test at K=10 and displays the matching metric', async ({ page, dashboard }) => {
  const validation = { 'NDCG@20': { mean: 0.15, std: null }, 'Recall@20': { mean: 0.19 }, 'HR@20': { mean: 0.21 } };
  const testAt10 = { 'NDCG@10': { mean: 0.09, std: null }, 'Recall@10': { mean: 0.11 }, 'HR@10': { mean: 0.13 } };
  const testAt20 = { 'NDCG@20': { mean: 0.10, std: null }, 'Recall@20': { mean: 0.12 }, 'HR@20': { mean: 0.14 } };
  await page.route('**/api/results', route => route.fulfill({ json: {
    runs: [], metrics: { phase2: { M4: { validation, test: { ...testAt10, ...testAt20 } } } },
  } }));
  await dashboard.open();
  await dashboard.showResults();
  await expect(dashboard.results.heading).toBeVisible();

  const m4Row = dashboard.results.rows.filter({ has: page.getByRole('cell', { name: 'M4', exact: true }) });
  await expect(m4Row).toContainText(decimal.format(validation['NDCG@20'].mean));
  await dashboard.results.selectMetrics('test', 10);
  await expect(m4Row).toContainText(decimal.format(testAt10['NDCG@10'].mean));
});

test('opens the benchmark and ablation views', async ({ dashboard }) => {
  await dashboard.open();
  await expect(dashboard.title).toBeVisible();
  await dashboard.showVerification();
  await expect(dashboard.verificationHeading).toBeVisible();
  await expect(dashboard.benchmarkHeading).toBeVisible();
  await dashboard.showAblation();
  await expect(dashboard.ablationHeading).toBeVisible();
});
