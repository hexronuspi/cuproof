#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ipc/ring.h"

namespace cuproof {

inline constexpr uint32_t kCplogVersion = 12;

struct CplogHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t mode;
  uint32_t cupti_status;
  uint32_t multi_process_skipped;
  uint32_t unclean_exit;
  uint32_t worker_restarted;
  uint32_t sample_pct;
  uint32_t capture_status;
  int32_t rank;
  uint32_t hist_overflow_count;
  uint32_t name_overflow_count;
  uint32_t proc_count;
  uint64_t dropped_events;
  uint64_t overwritten_events;
  uint64_t cupti_dropped;
  uint64_t cupti_missing_buffers;
  uint64_t dropped_triggers;
  uint32_t name_count;
  uint32_t hist_count;
  uint64_t event_count;
  EnvSnapshot env;
  AllocSnapshot alloc;
  float effective_sample_pct;
  uint32_t budget_throttled_ms;
  uint64_t telemetry_count;
  uint64_t cupti_cpu_ns;
  uint64_t cupti_buffers_requested;
  uint64_t cupti_buffers_completed;
  uint64_t active_device_mask;
  uint64_t ring_capacity;
  int64_t clock_offset_ns;
};

struct CplogHistEntry {
  uint32_t name_id;
  uint32_t pad;
  KernelHist hist;
};

struct CplogProcEntry {
  uint32_t pid;
  uint32_t ppid;
};

struct CplogData {
  CplogHeader header{};
  std::vector<std::string> names;
  std::vector<CplogHistEntry> hists;
  std::vector<KernelMeta> metas;
  std::vector<CplogProcEntry> procs;
  std::vector<EventRecord> events;
  std::string signer;
};

struct CplogEventCursor {
  CplogData meta;
  void* impl = nullptr;
  CplogEventCursor() = default;
  ~CplogEventCursor();
  CplogEventCursor(const CplogEventCursor&) = delete;
  CplogEventCursor& operator=(const CplogEventCursor&) = delete;
  bool open(const std::string& path);
  size_t next_batch(EventRecord* out, size_t max_n);
};

float effective_pct(const RingHeader& rh);
bool write_cplog(const std::string& path, const SingleWriterRing& ring,
                 std::span<const EventRecord> events);
bool write_cplog_from_spill(const std::string& path, const SingleWriterRing& ring,
                            const std::string& spill_path, uint64_t event_count);
bool write_cplog_data(const std::string& path, const CplogData& data);
bool merge_cplogs(const std::vector<std::string>& paths, const std::string& out_path);
bool read_cplog_meta(const std::string& path, CplogData& out, uint64_t* events_offset = nullptr);
bool read_cplog(const std::string& path, CplogData& out);
bool export_perfetto_json(const CplogData& log, const std::string& path);
bool export_perfetto_json_file(const std::string& cplog_path, const std::string& out_path);
void append_kernel_names(std::string& out, std::string_view symbol);
void append_kernel_extra(std::string& out, const KernelHist& kh, const KernelMeta* km);
std::string cplog_summary_json(const CplogData& log);

}
