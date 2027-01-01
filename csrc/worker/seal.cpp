#include "worker/seal.h"

#include <fcntl.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace cuproof {

namespace {
constexpr char kSealMagic[8] = {'C', 'P', 'S', 'E', 'A', 'L', '0', '1'};

struct Seal {
  char magic[8];
  uint8_t key[32];
  uint8_t sig[64];
};
static_assert(sizeof(Seal) == 104);

struct Message {
  char magic[8];
  uint8_t digest[32];
};

using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Ctx = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
using File = std::unique_ptr<FILE, decltype([](FILE* f) { std::fclose(f); })>;

std::string hex(const uint8_t (&key)[32]) {
  std::string out;
  for (uint8_t b : key) {
    out += "0123456789abcdef"[b >> 4];
    out += "0123456789abcdef"[b & 15];
  }
  return out;
}

bool make_message(std::ifstream& f, uint64_t size, Message& msg) {
  Ctx ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  std::vector<char> buf(1 << 20);
  std::memcpy(msg.magic, kSealMagic, sizeof(kSealMagic));
  if (!f.seekg(0) || !ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) return false;
  while (size) {
    const size_t n = size < buf.size() ? size : buf.size();
    if (!f.read(buf.data(), static_cast<std::streamsize>(n)) || EVP_DigestUpdate(ctx.get(), buf.data(), n) != 1) return false;
    size -= n;
  }
  return EVP_DigestFinal_ex(ctx.get(), msg.digest, nullptr) == 1;
}

bool create_key(const std::string& path) {
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
  const std::string tmp = path + "." + std::to_string(getpid());
  const int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  Key key(EVP_PKEY_Q_keygen(nullptr, nullptr, "ED25519"), EVP_PKEY_free);
  FILE* f = ::fdopen(fd, "w");
  bool ok = key && f && PEM_write_PrivateKey(f, key.get(), nullptr, nullptr, 0, nullptr, nullptr) == 1;
  ok = (f ? std::fclose(f) : ::close(fd)) == 0 && ok;
  ok = ok && ::link(tmp.c_str(), path.c_str()) == 0;
  ::unlink(tmp.c_str());
  if (ok) std::fprintf(stderr, "cuproof: created log signing key %s\n", path.c_str());
  return ok;
}

Key load_key() {
  const char *env = std::getenv("CUPROOF_SIGNING_KEY"), *home = std::getenv("HOME");
  const std::string path = env && *env ? env : std::string(home ? home : "") + "/.config/cuproof/signing_key.pem";
  if (::access(path.c_str(), F_OK) != 0) create_key(path);
  File f(std::fopen(path.c_str(), "re"));
  char no_passphrase[] = "";
  return Key(f ? PEM_read_PrivateKey(f.get(), nullptr, nullptr, no_passphrase) : nullptr, EVP_PKEY_free);
}
bool trusted_contains(const char* list, const std::string& key) {
  if (key.empty()) return false;
  const char* p = list;
  while (*p) {
    while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    const char* s = p;
    while (*p && *p != ',') ++p;
    const char* e = p;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r')) --e;
    if (static_cast<size_t>(e - s) == key.size()) {
      bool eq = true;
      for (size_t i = 0; i < key.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'F') c = static_cast<char>(c - 'A' + 'a');
        if (c != key[i]) {
          eq = false;
          break;
        }
      }
      if (eq) return true;
    }
  }
  return false;
}
}

bool seal_log(const std::string& path) {
  ::chmod(path.c_str(), 0600);
  const Key key = load_key();
  Seal seal{};
  std::memcpy(seal.magic, kSealMagic, sizeof(kSealMagic));
  size_t key_len = sizeof(seal.key), sig_len = sizeof(seal.sig);
  if (!key || EVP_PKEY_get_id(key.get()) != EVP_PKEY_ED25519 ||
      EVP_PKEY_get_raw_public_key(key.get(), seal.key, &key_len) != 1) {
    std::fprintf(stderr, "warning: no usable Ed25519 signing key, so %s is not signed; set CUPROOF_SIGNING_KEY\n", path.c_str());
    const char* explicit_key = std::getenv("CUPROOF_SIGNING_KEY");
    return !(explicit_key && *explicit_key);
  }
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  Message msg;
  Ctx ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!in || !make_message(in, static_cast<uint64_t>(in.tellg()), msg) || !ctx ||
      EVP_DigestSignInit(ctx.get(), nullptr, nullptr, nullptr, key.get()) != 1 ||
      EVP_DigestSign(ctx.get(), seal.sig, &sig_len, reinterpret_cast<const uint8_t*>(&msg), sizeof(msg)) != 1)
    return false;
  std::ofstream out(path, std::ios::binary | std::ios::app);
  return static_cast<bool>(out.write(reinterpret_cast<const char*>(&seal), sizeof(seal)).flush());
}

bool check_seal(const std::string& path, std::string& signer) {
  signer.clear();
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const auto size = static_cast<uint64_t>(f.tellg());
  Seal seal{};
  if (size > sizeof(seal) && (!f.seekg(static_cast<std::streamoff>(size - sizeof(seal))) ||
                              !f.read(reinterpret_cast<char*>(&seal), sizeof(seal))))
    return false;
  if (!std::memcmp(seal.magic, kSealMagic, sizeof(kSealMagic))) {
    Message msg;
    const Key key(EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, seal.key, sizeof(seal.key)), EVP_PKEY_free);
    Ctx ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!make_message(f, size - sizeof(seal), msg) || !key || !ctx ||
        EVP_DigestVerifyInit(ctx.get(), nullptr, nullptr, nullptr, key.get()) != 1 ||
        EVP_DigestVerify(ctx.get(), seal.sig, sizeof(seal.sig), reinterpret_cast<const uint8_t*>(&msg), sizeof(msg)) != 1) {
      std::fprintf(stderr, "error: %s was changed after it was recorded: its signature does not match\n", path.c_str());
      return false;
    }
    signer = hex(seal.key);
  }
  const char* trusted = std::getenv("CUPROOF_TRUSTED_KEYS");
  if (trusted && *trusted && !trusted_contains(trusted, signer)) {
    std::fprintf(stderr, "error: %s is %s\n", path.c_str(),
                 signer.empty() ? "not signed" : ("signed by an untrusted key " + signer).c_str());
    return false;
  }
  if (signer.empty()) std::fprintf(stderr, "warning: %s is not signed, so changes to it cannot be detected\n", path.c_str());
  return true;
}

}
