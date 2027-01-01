#include <cassert>
#include <cmath>

#include "inject/budget.h"

using cuproof::OverheadBudget;

static double average_load(double full_load, double max_pct, int windows) {
  OverheadBudget b(max_pct);
  double sum = 0;
  for (int i = 0; i < windows; ++i) {
    const double load = full_load * b.duty();
    if (i >= windows / 2) sum += load;
    b.update(load);
  }
  return 100.0 * sum / (windows - windows / 2);
}

int main() {
  OverheadBudget b(1.0);
  assert(b.duty() == 1.0);
  assert(b.update(0.05) && b.duty() == 1.0);
  assert(!b.update(0.05) && b.duty() == 0.5);
  assert(!b.update(0.05) && b.duty() == 0.25);
  assert(!b.update(0.008) && b.duty() == 0.25);
  b.update(0.0);
  assert(std::abs(b.duty() - 0.30) < 1e-9);
  b.update(0.0065);
  assert(b.duty() <= 0.35 + 1e-9);
  for (int i = 0; i < 100; ++i) b.update(1.0);
  assert(b.duty() == 0.01);
  for (int i = 0; i < 100; ++i) b.update(0.0);
  assert(b.duty() == 1.0);
  for (double load : {0.02, 0.06, 0.3, 0.9}) {
    const double pct = average_load(load, 1.0, 2000);
    assert(pct <= 1.0 && pct > 0.4);
  }
  assert(std::abs(average_load(0.005, 1.0, 100) - 0.5) < 1e-9);
}
