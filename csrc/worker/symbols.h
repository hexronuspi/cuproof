#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace cuproof {

class ProcessSymbols {
 public:
  explicit ProcessSymbols(uint32_t pid) : pid_(pid) {}
  const std::string& name(uint64_t ip);
  void refresh();

 private:
  struct Mapping {
    uint64_t end, offset;
    std::string path;
  };
  struct Symbol {
    uint64_t start, end;
    std::string name;
  };
  using Table = std::vector<Symbol>;
  const Table& table(const std::string& path);
  static Table load_elf(const std::string& path);
  static Table load_perf_map(uint32_t pid);
  static const Symbol* find(const Table& t, uint64_t addr);

  uint32_t pid_;
  std::map<uint64_t, Mapping> maps_;
  std::unordered_map<std::string, Table> tables_;
  std::unordered_map<uint64_t, std::string> cache_;
};

}
