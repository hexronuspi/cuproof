#pragma once
#include <algorithm>

namespace cuproof {

class OverheadBudget {
 public:
  explicit OverheadBudget(double max_pct) : budget_(max_pct / 100.0) {}

  double duty() const { return duty_; }

  bool update(double load) {
    if (load > budget_) {
      if (!shed_) return shed_ = true;
      duty_ = std::max(duty_ * 0.5, kMinDuty);
    } else if (load < 0.7 * budget_) {
      const double headroom = load > 0 ? duty_ * (budget_ / load - 1.0) : kStep;
      duty_ = std::min(1.0, duty_ + std::min(kStep, headroom));
    }
    return false;
  }

 private:
  static constexpr double kMinDuty = 0.01, kStep = 0.05;
  double budget_;
  double duty_ = 1.0;
  bool shed_ = false;
};

}
