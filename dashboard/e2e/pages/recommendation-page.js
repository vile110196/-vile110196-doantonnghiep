class RecommendationPage {
  constructor(page) {
    this.user = page.getByLabel('Mã người dùng');
    this.run = page.getByLabel('Mô hình và seed');
    this.day = page.getByLabel('Dự đoán đầu ngày');
    this.topK = page.getByLabel('Top-K');
    this.submit = page.getByRole('button', { name: 'Xem gợi ý' });
    this.products = page.getByRole('main').getByRole('table').locator('tbody tr td:nth-child(2)');
    this.slider = page.getByRole('slider');
    this.history = page.getByRole('heading', { name: 'Đồ thị lịch sử' }).locator('..');
    this.fallback = page.getByText('Dùng độ phổ biến vì thiếu lịch sử', { exact: false });
    this.emptyHistory = page.getByText('Chưa có tương tác ở mốc này.');
    this.missingCheckpoint = page.getByText('Cần checkpoint cục bộ để tạo gợi ý.');
    this.error = page.getByRole('alert');
  }

  async request({ user, run, day, k }) {
    await this.user.fill(String(user));
    await this.run.selectOption(run);
    await this.day.selectOption(String(day));
    await this.topK.selectOption(String(k));
    await this.submit.click();
  }

  async showEarliestHistory() {
    await this.slider.press('Home');
  }
}

module.exports = { RecommendationPage };
