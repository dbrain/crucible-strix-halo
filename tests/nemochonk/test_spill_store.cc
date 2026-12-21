#include "../../engine/runtime/kv_spill_io.h"
#include <cstdio>
#include <filesystem>
#include <unistd.h>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
using namespace crucible;
using namespace crucible::nemochonk;
namespace fs = std::filesystem;
constexpr uint64_t kPayload = 1000;
constexpr uint64_t kFile = 144 + kPayload + 32;
constexpr uint64_t kDay = 20261219;

PageKey Key(int i) {
  PageKey k{};
  k.tenant[0] = 7;
  k.prefix_block_hash[0] = uint8_t(i);
  k.prefix_block_hash[1] = uint8_t(i >> 8);
  return k;
}

PageKey Tail(int i) {
  PageKey k = Key(100 + i);
  k.image_digest[0] = uint8_t(i);
  return k;
}

std::vector<uint8_t> Payload(int i) { return std::vector<uint8_t>(kPayload, uint8_t(i)); }

KvPageSpillStore Open(const fs::path& dir, uint64_t files) {
  SpillStoreConfig cfg;
  cfg.state_dir = dir;
  cfg.max_disk_bytes = files * kFile;
  cfg.page_payload_bytes = kPayload;
  cfg.runtime_identity[0] = 1;
  return KvPageSpillStore(std::move(cfg));
}

bool Reads(KvPageSpillStore& store, int i) {
  std::vector<uint8_t> out(kPayload);
  return store.TryReloadPage(Key(i), out.data(), out.size()) && out == Payload(i);
}

std::vector<fs::path> Files(const fs::path& dir, std::string_view ext) {
  std::vector<fs::path> out;
  for (auto& e : fs::recursive_directory_iterator(dir))
    if (e.path().extension() == ext) out.push_back(e.path());
  return out;
}

void Budget(const fs::path& dir) {
  {
    auto store = Open(dir, 4);
    for (int i = 0; i < 6; ++i) {
      REQUIRE(store.EnqueuePersist(SpillKind::Page, Key(i), Payload(i), SpillTicket{}, kDay));
      store.Flush();
      // Distinct mtimes: the kernel's file timestamps are coarser than these writes.
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    REQUIRE(store.DiskFileCount() == 4 && store.DiskUsedBytes() <= 4 * kFile);
    REQUIRE(!Reads(store, 0) && !Reads(store, 1) && Reads(store, 2));
  }
  {
    auto store = Open(dir, 4);
    REQUIRE(store.DiskFileCount() == 4);
    REQUIRE(store.EnqueuePersist(SpillKind::Page, Key(6), Payload(6), SpillTicket{}, kDay));
    store.Flush();
    REQUIRE(Reads(store, 2) && !Reads(store, 3) && Reads(store, 4) && Reads(store, 6));
  }
  fs::remove_all(dir);
}

void Corrupt(const fs::path& dir) {
  {
    auto store = Open(dir, 16);
    for (int i = 0; i < 2; ++i) REQUIRE(store.EnqueuePersist(SpillKind::Page, Key(i), Payload(i), SpillTicket{}, kDay));
    REQUIRE(store.EnqueueOffGrid(Key(9), Tail(3), 5, Payload(9), SpillTicket{}, kDay));
    store.Flush();
  }
  auto pages = Files(dir, ".kvp");
  REQUIRE(pages.size() == 2);
  fs::resize_file(pages[0], fs::file_size(pages[0]) - 7);
  {
    std::FILE* f = std::fopen(pages[1].c_str(), "r+b");
    std::fseek(f, 500, SEEK_SET);
    std::fputc(0x5a, f);
    std::fclose(f);
  }
  auto store = Open(dir, 16);
  REQUIRE(!Reads(store, 0) && !Reads(store, 1));
  REQUIRE(Files(dir, ".kvp").empty());
  const PageKey parent = Key(9);
  const auto lens = store.OffGridLengths(parent);
  REQUIRE(lens.size() == 1 && lens[0] == 5);
  std::vector<uint8_t> out;
  REQUIRE(!store.TryReloadOffGrid(parent, Tail(4), 5, kPayload, out));
  REQUIRE(!store.TryReloadOffGrid(parent, Tail(3), 6, kPayload, out));
  REQUIRE(store.TryReloadOffGrid(parent, Tail(3), 5, kPayload, out) && out == Payload(9));
  REQUIRE(store.EnqueueOffGrid(parent, Tail(4), 5, Payload(8), SpillTicket{}, kDay));
  store.Flush();
  REQUIRE(store.OffGridLengths(parent) == std::vector<uint32_t>({5, 5}));
  REQUIRE(store.TryReloadOffGrid(parent, Tail(4), 5, kPayload, out) && out == Payload(8));
  for (auto& f : Files(dir, ".ogc")) fs::resize_file(f, 100);
  REQUIRE(!store.TryReloadOffGrid(parent, Tail(3), 5, kPayload, out));
  REQUIRE(!store.TryReloadOffGrid(parent, Tail(4), 5, kPayload, out));
  REQUIRE(store.OffGridLengths(parent).empty() && Files(dir, ".ogc").empty());
  fs::remove_all(dir);
}
}  // namespace

int main() {
  const fs::path base = fs::temp_directory_path() / ("crucible-spill-store-" + std::to_string(::getpid()));
  fs::remove_all(base);
  Budget(base / "budget");
  Corrupt(base / "corrupt");
  fs::remove_all(base);
  std::puts("spill store persistence, budget and corruption test passed");
}
