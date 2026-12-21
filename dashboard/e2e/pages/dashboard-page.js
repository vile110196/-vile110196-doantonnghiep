const { RecommendationPage } = require('./recommendation-page');
const { ResultsPage } = require('./results-page');

class DashboardPage {
  constructor(page) {
    this.page = page;
    this.title = page.getByRole('heading', { name: 'Gợi ý mua hàng trên Taobao' });
    this.navigation = page.getByRole('navigation');
    this.recommendations = new RecommendationPage(page);
    this.results = new ResultsPage(page);
    this.verificationHeading = page.getByRole('heading', { name: /RetailRocket/ });
    this.benchmarkHeading = page.getByRole('heading', { name: 'Benchmark Taobao trên CPU' });
    this.ablationHeading = page.getByRole('heading', { name: 'Đối chứng theo thành phần' });
  }

  async open() {
    await this.page.goto('/');
  }

  async showResults() {
    await this.navigation.getByRole('button', { name: 'Kết quả mô hình' }).click();
  }

  async showVerification() {
    await this.navigation.getByRole('button', { name: 'Kiểm chứng' }).click();
  }

  async showAblation() {
    await this.navigation.getByRole('button', { name: 'Ablation' }).click();
  }
}

module.exports = { DashboardPage };
