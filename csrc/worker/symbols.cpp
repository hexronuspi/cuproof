#include "worker/symbols.h"

#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "worker/demangle.h"

namespace cuproof {

void ProcessSymbols::refresh() {
  std::ifstream f("/proc/" + std::to_string(pid_) + "/maps");
  for (std::string line; std::getline(f, line);) {
    uint64_t lo, hi, off;
    char perm[5];
    int at = 0;
    if (std::sscanf(line.c_str(), "%" SCNx64 "-%" SCNx64 " %4s %" SCNx64 " %*s %*s %n", &lo, &hi, perm, &off, &at) < 4 || perm[2] != 'x') continue;
    auto it = maps_.find(lo);
    if (it != maps_.end() && it->second.end == hi && it->second.offset == off) continue;
    maps_[lo] = {hi, off, at && static_cast<size_t>(at) < line.size() ? line.substr(static_cast<size_t>(at)) : ""};
  }
  if (auto it = tables_.find(""); it != tables_.end()) it->second = load_perf_map(pid_);
}

ProcessSymbols::Table ProcessSymbols::load_perf_map(uint32_t pid) {
  Table t;
  std::ifstream f("/tmp/perf-" + std::to_string(pid) + ".map");
  for (std::string line; std::getline(f, line);) {
    uint64_t start, size;
    int at = 0;
    if (std::sscanf(line.c_str(), "%" SCNx64 " %" SCNx64 " %n", &start, &size, &at) == 2 && at) {
      std::string n = line.substr(static_cast<size_t>(at));
      if (n.starts_with("py::")) n = n.substr(4, n.find(':', 4) - 4);
      t.push_back({start, start + size, std::move(n)});
    }
  }
  std::sort(t.begin(), t.end(), [](const Symbol& a, const Symbol& b) { return a.start < b.start; });
  return t;
}

ProcessSymbols::Table ProcessSymbols::load_elf(const std::string& path) {
  Table t;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st{};
  if (fd < 0) return t;
  if (fstat(fd, &st) || static_cast<size_t>(st.st_size) < sizeof(Elf64_Ehdr)) return ::close(fd), t;
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  void* m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (m == MAP_FAILED) return t;
  const auto* base = static_cast<const char*>(m);
  const auto fits = [&](uint64_t off, uint64_t len) { return off <= size && len <= size - off; };
  const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(base);
  if (!std::memcmp(eh->e_ident, ELFMAG, SELFMAG) && eh->e_ident[EI_CLASS] == ELFCLASS64 &&
      fits(eh->e_shoff, uint64_t{eh->e_shnum} * sizeof(Elf64_Shdr)) && fits(eh->e_phoff, uint64_t{eh->e_phnum} * sizeof(Elf64_Phdr))) {
    const auto* sh = reinterpret_cast<const Elf64_Shdr*>(base + eh->e_shoff);
    const auto* ph = reinterpret_cast<const Elf64_Phdr*>(base + eh->e_phoff);
    const auto file_offset = [&](uint64_t va) {
      for (int i = 0; i < eh->e_phnum; ++i)
        if (ph[i].p_type == PT_LOAD && va >= ph[i].p_vaddr && va < ph[i].p_vaddr + ph[i].p_filesz)
          return va - ph[i].p_vaddr + ph[i].p_offset;
      return uint64_t{0};
    };
    for (int i = 0; i < eh->e_shnum; ++i) {
      if ((sh[i].sh_type != SHT_SYMTAB && sh[i].sh_type != SHT_DYNSYM) || sh[i].sh_link >= eh->e_shnum) continue;
      const auto& str = sh[sh[i].sh_link];
      if (!fits(sh[i].sh_offset, sh[i].sh_size) || !fits(str.sh_offset, str.sh_size)) continue;
      const auto* sym = reinterpret_cast<const Elf64_Sym*>(base + sh[i].sh_offset);
      const uint64_t nsyms = sh[i].sh_size / sizeof(Elf64_Sym);
      t.reserve(t.size() + static_cast<size_t>(nsyms / 4));
      for (uint64_t k = 0; k < nsyms; ++k) {
        if (ELF64_ST_TYPE(sym[k].st_info) != STT_FUNC || !sym[k].st_value || sym[k].st_name >= str.sh_size) continue;
        const char* n = base + str.sh_offset + sym[k].st_name;
        const uint64_t off = file_offset(sym[k].st_value);
        t.push_back({off, off + std::max<uint64_t>(sym[k].st_size, 1), std::string(n, strnlen(n, str.sh_size - sym[k].st_name))});
      }
    }
  }
  munmap(m, size);
  std::sort(t.begin(), t.end(), [](const Symbol& a, const Symbol& b) { return a.start < b.start; });
  return t;
}

const ProcessSymbols::Table& ProcessSymbols::table(const std::string& path) {
  auto [it, fresh] = tables_.try_emplace(path);
  if (fresh) it->second = path.empty() ? load_perf_map(pid_) : path[0] == '/' ? load_elf("/proc/" + std::to_string(pid_) + "/root" + path) : Table{};
  if (fresh && it->second.empty() && !path.empty() && path[0] == '/') it->second = load_elf(path);
  return it->second;
}

const ProcessSymbols::Symbol* ProcessSymbols::find(const Table& t, uint64_t addr) {
  auto it = std::upper_bound(t.begin(), t.end(), addr, [](uint64_t a, const Symbol& s) { return a < s.start; });
  return it != t.begin() && addr < (--it)->end ? &*it : nullptr;
}

const std::string& ProcessSymbols::name(uint64_t ip) {
  auto [it, fresh] = cache_.try_emplace(ip);
  if (!fresh) return it->second;
  auto m = maps_.upper_bound(ip);
  if (m == maps_.begin() || ip >= std::prev(m)->second.end) return it->second = "[unknown]";
  --m;
  const auto& map = m->second;
  const bool file = !map.path.empty() && map.path[0] == '/';
  const Symbol* s = find(table(file ? map.path : ""), file ? ip - m->first + map.offset : ip);
  if (s) return it->second = symbol_name(s->name).display;
  return it->second = file ? map.path.substr(map.path.rfind('/') + 1) : "[unknown]";
}

}
