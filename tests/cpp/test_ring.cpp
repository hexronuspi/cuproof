#include <sched.h>
#include <sys/wait.h>

#include <cassert>
#include <string>
#include <vector>

#include "ipc/ring.h"

using namespace cuproof;

static void read_all(const char* shm, uint64_t capacity, uint64_t total) {
  alarm(30);
  auto ring = SingleWriterRing::open(shm);
  assert(ring);
  EventRecord e;
  for (uint64_t seen = 0; seen + ring->dropped() < total;) {
    if (!ring->pop(e)) {
      sched_yield();
      continue;
    }
    ++seen;
    assert(e.correlation_id == e.event_id * 3 && e.duration_ns == uint32_t(e.event_id));
    assert(ring->names().get(e.name_id) == (e.event_id % 2 ? "gemm" : "flash_attn"));
  }
  assert(total > capacity || ring->dropped() == 0);
  _exit(0);
}

static void run(uint64_t capacity, uint64_t total, bool batched) {
  std::string shm = "/cuproof-test-" + std::to_string(getpid());
  auto ring = SingleWriterRing::create(shm.c_str(), capacity, RingMode::Record);
  assert(ring && ring->claim_producer(static_cast<uint32_t>(getpid())));
  assert(!ring->claim_producer(static_cast<uint32_t>(getpid() + 1)));
  assert(ring->header().multi_process_skipped.load() == 0);
  pid_t child = fork();
  assert(child >= 0);
  if (!child) read_all(shm.c_str(), capacity, total);
  NameWriter names(ring->names());
  const char* k0 = "flash_attn";
  const char* k1 = "gemm";
  std::vector<EventRecord> batch;
  batch.reserve(256);
  for (uint64_t i = 0; i < total; ++i) {
    EventRecord e{};
    e.correlation_id = i * 3;
    e.duration_ns = uint32_t(i);
    e.name_id = names.intern_cstr(i % 2 ? k1 : k0);
    e.kind = EventKind::Kernel;
    if (batched) {
      batch.push_back(e);
      if (batch.size() == 256) {
        ring->push_batch(batch);
        batch.clear();
      }
    } else {
      ring->push(e);
    }
  }
  if (!batch.empty()) ring->push_batch(batch);
  ring->mark_closed();
  int status;
  assert(waitpid(child, &status, 0) == child);
  shm_unlink(shm.c_str());
  assert(status == 0);
  assert(ring->overwritten() == (total > capacity ? total - capacity : 0));
}

static void test_small_capacity_batch_clamp() {
  std::string shm = "/cuproof-cap64-" + std::to_string(getpid());
  auto ring = SingleWriterRing::create(shm.c_str(), 64, RingMode::FlightRecorder);
  assert(ring);
  std::vector<EventRecord> batch(256);
  for (uint32_t i = 0; i < 256; ++i) {
    batch[i] = EventRecord{};
    batch[i].duration_ns = i;
  }
  ring->push_batch(batch);
  ring->seek_to_window(64);
  EventRecord e;
  uint32_t n = 0;
  while (ring->pop(e)) {
    assert(e.event_id == 192 + n && e.duration_ns == 192 + n);
    ++n;
  }
  assert(n == 64);
  shm_unlink(shm.c_str());
}

static void test_batch_writer() {
  std::string shm = "/cuproof-bw-" + std::to_string(getpid());
  auto ring = SingleWriterRing::create(shm.c_str(), 64, RingMode::Record);
  assert(ring);
  auto bw = ring->begin_batch(64);
  for (uint32_t i = 0; i < 50; ++i) {
    bw.write_raw(1000ull + i, 2000ull + i, i + 1, 5, 3, 7, 11, 13 + i, 2, EventKind::Kernel,
                 kFlagGraphNode, 300 + i);
  }
  bw.commit();
  auto bw2 = ring->begin_batch(64);
  for (uint32_t i = 50; i < 90; ++i) {
    bw2.write_raw(1000ull + i, 2000ull + i, i + 1, 5, 3, 7, 11, 13 + i, 2, EventKind::Kernel,
                  kFlagGraphNode, 300 + i);
  }
  bw2.commit();
  ring->seek_to_window(64);
  EventRecord e;
  uint32_t count = 0;
  while (ring->pop(e)) {
    uint32_t i = 26 + count;
    assert(e.event_id == i && e.timestamp_ns == 1000ull + i && e.correlation_id == 2000ull + i);
    assert(e.name_id == i + 1 && e.stream_id == 7 && e.graph_id == 11 && e.graph_node_id == 13 + i);
    assert(e.device_id == 2 && e.kind == EventKind::Kernel && e.flags == kFlagGraphNode);
    assert(e.duration_ns == 300 + i);
    ++count;
  }
  assert(count == 64);
  shm_unlink(shm.c_str());
}

int main() {
  run(1 << 16, 1 << 15, false);
  run(1 << 16, 1 << 15, true);
  run(1 << 10, 1 << 20, true);
  test_small_capacity_batch_clamp();
  test_batch_writer();
}
