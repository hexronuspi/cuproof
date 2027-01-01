#pragma once
#include <string>

namespace cuproof {

bool seal_log(const std::string& path);
bool check_seal(const std::string& path, std::string& signer);

}
