#include <cassert>
#include <string>

#include "ipc/fatbin.h"

using namespace cuproof;

static std::string entry(uint16_t kind, const std::string& payload, uint32_t header = 80) {
  std::string e(header, '\0');
  const FatEntry h{kind, 257, header, payload.size()};
  std::memcpy(e.data(), &h, sizeof(h));
  return e + payload;
}

static std::string fatbin(const std::string& body) {
  const FatHeader h{kFatMagic, 1, 16, body.size()};
  return std::string(reinterpret_cast<const char*>(&h), sizeof(h)) + body;
}

int main() {
  const std::string low = entry(1, "ptx for 80"), high = entry(1, "ptx for 90"), sass = entry(2, "machine code", 104);
  const std::string both = fatbin(low + sass + high);
  assert(extract_ptx(both.data()) == fatbin(low + high));
  assert(extract_ptx(extract_ptx(both.data()).data()) == fatbin(low + high));

  const FatWrapper w{kFatWrapperMagic, 1, both.data(), nullptr};
  assert(extract_ptx(&w) == fatbin(low + high));

  assert(extract_ptx(fatbin(sass).data()).empty());
  assert(extract_ptx(nullptr).empty());
  assert(extract_ptx("\177ELF.version").empty());
  assert(extract_ptx("//\n.version 8.0\n.target sm_80\n") == "//\n.version 8.0\n.target sm_80\n");
  assert(extract_ptx("not a module").empty());

  std::string broken = low;
  const uint64_t huge = ~0ull - 40;
  std::memcpy(broken.data() + 8, &huge, 8);
  assert(extract_ptx(fatbin(broken).data()).empty());
  std::string looping = low;
  const uint32_t zero = 0;
  std::memcpy(looping.data() + 4, &zero, 4);
  assert(extract_ptx(fatbin(looping).data()).empty());
}
