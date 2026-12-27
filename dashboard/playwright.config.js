const path = require('node:path');
const { defineConfig } = require('@playwright/test');

const dashboardUrl = process.env.DATN_DASHBOARD_URL;
const executablePath = process.env.DATN_CHROME;
const localUrl = 'http://127.0.0.1:8775';

module.exports = defineConfig({
  testDir: './e2e/specs',
  use: {
    baseURL: dashboardUrl || localUrl,
    browserName: 'chromium',
    launchOptions: executablePath ? { executablePath } : {},
    trace: 'retain-on-failure',
  },
  webServer: dashboardUrl ? undefined : {
    command: 'node e2e/start-server.js',
    cwd: path.resolve(__dirname),
    url: localUrl,
    timeout: 30_000,
  },
});
