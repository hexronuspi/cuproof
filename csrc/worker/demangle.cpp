#include "worker/demangle.h"

#include <cxxabi.h>

#include <cstdlib>
#include <memory>
#include <mutex>
#include <regex>
#include <unordered_map>

namespace cuproof {

namespace {
constexpr size_t kMaxDisplay = 80;

std::string cutlass_name(const std::string& s) {
  static const std::regex shape(
      R"((?:GemmShape|cute::Shape|cute::tuple)<[^0-9<>]*(?:<int, )?(\d+)>?, (?:[^0-9<>]*<int, )?(\d+))");
  static const std::regex elem(R"([<, ](float|double|cutlass::half_t|cutlass::bfloat16_t|cutlass::float_e[a-z0-9]+_t)[,>])");
  static const std::regex layout(R"(cutlass::layout::(Row|Column)Major)");
  static const std::regex legacy(R"(cutlass_\d+_(?:[a-z]+_)*?([a-z0-9]*(?:gemm|conv)[a-z0-9]*_\d+x\d+)\w*?(_[nt]{2})?(?:_align\d+)?[>,])");
  std::smatch m;
  if (std::regex_search(s, m, legacy)) return "cutlass::" + m[1].str() + m[2].str();
  std::string out = "cutlass::";
  if (std::regex_search(s, m, elem)) {
    const std::string t = m[1];
    out += t == "float" ? "s" : t == "double" ? "d" : t == "cutlass::half_t" ? "h" : t == "cutlass::bfloat16_t" ? "bf16_" : "fp8_";
  }
  out += s.find("conv") != std::string::npos && s.find("gemm::kernel") == std::string::npos ? "conv" : "gemm";
  if (std::regex_search(s, m, shape)) out += "_" + m[1].str() + "x" + m[2].str();
  std::string order;
  for (std::sregex_iterator it(s.begin(), s.end(), layout), end; it != end && order.size() < 2; ++it)
    order += (*it)[1] == "Column" ? 'n' : 't';
  return order.size() == 2 ? out + "_" + order : out;
}

std::string shorten(const std::string& s) {
  if (s.starts_with("void cutlass::") || s.starts_with("cutlass::")) {
    if (s.find("gemm") != std::string::npos || s.find("conv") != std::string::npos) return cutlass_name(s);
  }
  static constexpr std::string_view kAnon = "(anonymous namespace)::";
  std::string with, without;
  with.reserve(s.size());
  without.reserve(s.size());
  int depth = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s.compare(i, kAnon.size(), kAnon) == 0) {
      i += kAnon.size() - 1;
      continue;
    }
    const char c = s[i];
    if (c == '(' && !depth && !with.empty()) break;
    if (c == ' ' && !depth) {
      with.clear();
      without.clear();
      continue;
    }
    if (c == '>') --depth;
    with += c;
    if (!depth && c != '>') without += c;
    if (c == '<') ++depth;
  }
  if (with.empty()) return s;
  if (with.size() <= kMaxDisplay) return with;
  std::string tidy;
  tidy.reserve(without.size() + 16);
  for (char c : without) {
    if (c == '<') tidy += "<...>";
    else tidy.push_back(c);
  }
  return tidy;
}

struct SvHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
};
}

const SymbolName& symbol_name(std::string_view mangled) {
  static std::mutex mu;
  static std::unordered_map<std::string, SymbolName, SvHash, std::equal_to<>> cache;
  std::lock_guard<std::mutex> lk(mu);
  if (auto it = cache.find(mangled); it != cache.end()) return it->second;
  auto [it, _] = cache.emplace(std::string(mangled), SymbolName{});
  int rc = -1;
  std::unique_ptr<char, decltype(&std::free)> d(
      mangled.starts_with("_Z") ? abi::__cxa_demangle(it->first.c_str(), nullptr, nullptr, &rc) : nullptr, &std::free);
  it->second.full = rc == 0 && d ? d.get() : it->first;
  it->second.display = rc == 0 && d ? shorten(it->second.full) : it->first;
  return it->second;
}

}
