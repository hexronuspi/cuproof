#pragma once
#include <string>
#include <string_view>

namespace cuproof {

struct SymbolName {
  std::string full;
  std::string display;
};

const SymbolName& symbol_name(std::string_view mangled);

}
