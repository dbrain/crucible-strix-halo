// Opt-in silicon gate for the restart-persistent prefix cache: every hit must reproduce the cold logits bit for bit.
#include "../../engine/ffi/backend.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace {
using namespace crucible::ffi;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr int kSteps = 8;
struct Result {
  std::vector<int> tokens;
  std::vector<float> logits;
  double ttft = 0;
};

Result Generate(EngineBackend& engine, SessionBackend& session, const OpenRequest& r, size_t cached, const char* label) {
  Result result;
  const int vocab = engine.Info().vocab;
  const auto start = Clock::now();
  const auto open = session.Open(1, r).at(0);
  if (open.cached_tokens != cached)
    throw std::runtime_error(std::string(label) + ": cached " + std::to_string(open.cached_tokens) + ", want " + std::to_string(cached));
  for (;;) {
    const bool prefill = result.tokens.empty();
    auto events = prefill ? session.PrefillBatch({1}) : session.SpecStep(1);
    if (events.empty()) continue;
    if (prefill) result.ttft = std::chrono::duration<double>(Clock::now() - start).count();
    const auto first = result.tokens.size();
    for (auto& e : events) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) result.tokens.push_back(e.token);
      else if (e.kind != CRUCIBLE_EVENT_DONE) throw std::runtime_error("bad event");
    }
    const int rows = int(result.tokens.size() - first);
    result.logits.resize(result.tokens.size() * vocab);
    engine.CopyLogits(0, rows, result.logits.data() + first * vocab);
    if (events.back().kind != CRUCIBLE_EVENT_DONE) continue;
    std::printf("%-14s prompt=%zu cached=%zu ttft=%.3f capture=%.3f restore=%.3f\n", label, r.ids.size(), cached,
                result.ttft, events.back().capture_seconds, events.back().restore_seconds);
    std::fflush(stdout);
    return result;
  }
}

void Compare(const Result& hot, const Result& cold, const char* label) {
  if (hot.tokens != cold.tokens || hot.logits.size() != cold.logits.size() ||
      std::memcmp(hot.logits.data(), cold.logits.data(), hot.logits.size() * sizeof(float)))
    throw std::runtime_error(std::string(label) + ": logits differ from the cold run");
}

OpenRequest Prompt(int n, int seed) {
  OpenRequest r;
  r.ids = {1, 17};
  for (int i = 2; i < n - 4; ++i) r.ids.push_back(1000 + (i * 719 + seed * 7919) % 13000);
  r.ids.insert(r.ids.end(), {18, 3, 1032, 4});
  r.max_tokens = kSteps;
  r.default_stop = false;
  r.spec = 3;
  return r;
}

std::unique_ptr<SessionBackend> Session(EngineBackend& engine, const fs::path& dir, int cache_mib) {
  SessionConfig cfg;
  cfg.cache_mib = cache_mib;
  cfg.state_dir = dir;
  cfg.state_disk_gib = 8;
  return engine.CreateSession(cfg);
}

void Damage(const fs::path& dir, std::string_view ext) {
  for (auto& e : fs::recursive_directory_iterator(dir))
    if (e.path().extension() == ext) fs::resize_file(e.path(), fs::file_size(e.path()) / 2);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) return 2;
  const fs::path dir = argv[2];
  fs::remove_all(dir);
  const auto r = Prompt(17500, 0);
  const size_t n = r.ids.size();
  Result cold;
  {
    // A 64 MiB host cache holds two recurrent checkpoints, so two other prompts evict this one.
    auto engine = LoadEngineBackend({argv[1], 32768, 16, -1});
    auto session = Session(*engine, dir, 64);
    cold = Generate(*engine, *session, r, 0, "cold");
    Compare(Generate(*engine, *session, r, n, "ram-hit"), cold, "ram-hit");
    for (int seed = 1; seed <= 2; ++seed) Generate(*engine, *session, Prompt(300, seed), 0, "evict");
    Compare(Generate(*engine, *session, r, n, "ram-evicted"), cold, "ram-evicted");
  }
  {
    auto engine = LoadEngineBackend({argv[1], 32768, 16, -1});
    auto session = Session(*engine, dir, 2048);
    Compare(Generate(*engine, *session, r, n, "restart-hit"), cold, "restart-hit");
  }
  Damage(dir, ".ogc");
  {
    auto engine = LoadEngineBackend({argv[1], 32768, 16, -1});
    auto session = Session(*engine, dir, 2048);
    Compare(Generate(*engine, *session, r, 0, "corrupt-miss"), cold, "corrupt-miss");
  }
  fs::remove_all(dir);
  std::puts("PASS restart-persistent prefix cache: ram, disk, evicted, restart, corrupt");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "Nano persist: %s\n", e.what());
  return 1;
}
