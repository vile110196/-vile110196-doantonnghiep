const { test: base, expect } = require('@playwright/test');
const { DashboardPage } = require('../pages/dashboard-page');

const test = base.extend({
  dashboard: async ({ page }, use) => {
    await use(new DashboardPage(page));
  },
});

async function setAvailableRuns(page, runs) {
  await page.route('**/api/results', async route => {
    const response = await route.fetch();
    const results = await response.json();
    await route.fulfill({ json: { ...results, runs } });
  });
}

module.exports = { test, expect, setAvailableRuns };
