#pragma once
#include <cstdint>
#include <type_traits>

namespace cuproof {

enum class EventKind : uint16_t { Kernel = 1, Telemetry = 2, Alloc = 3, Free = 4, Memcpy = 5, Sync = 6 };

enum EventFlags : uint32_t {
  kFlagNone = 0,
  kFlagDurationOverflow = 1u << 0,
  kFlagTriggered = 1u << 1,
  kFlagGraphNode = 1u << 2,
};

struct alignas(64) EventRecord {
  uint64_t event_id;
  uint64_t timestamp_ns;
  uint64_t correlation_id;
  uint32_t name_id;
  uint32_t payload_index;
  uint32_t node_id;
  uint32_t pid;
  uint32_t stream_id;
  uint32_t graph_node_id;
  uint32_t graph_id;
  uint16_t device_id;
  EventKind kind;
  uint32_t flags;
  uint32_t duration_ns;
};
struct InjectedEvent {
  uint64_t ts, corr;
  uint32_t step, layer_id, index, value;
};
static_assert(sizeof(EventRecord) == 64 && std::is_trivially_copyable_v<EventRecord>);

}
