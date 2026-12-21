class ResultsPage {
  constructor(page) {
    this.heading = page.getByRole('heading', { name: 'Kết quả trên 5.000 người dùng' });
    this.split = page.getByLabel('Tập đánh giá');
    this.topK = page.getByRole('combobox', { name: 'K', exact: true });
    this.rows = page.getByRole('main').getByRole('table').locator('tbody').getByRole('row');
  }

  async selectMetrics(split, k) {
    await this.split.selectOption(split);
    await this.topK.selectOption(String(k));
  }
}

module.exports = { ResultsPage };
