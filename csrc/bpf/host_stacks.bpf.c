#include "vmlinux.h"

#include <bpf/bpf_core_read.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

#include "host_stacks.h"

const volatile __u32 target_tgid = 0;
const volatile __u64 min_block_ns = 1000000;
const volatile __u64 sample_period_ns = 10101010;

struct {
  __uint(type, BPF_MAP_TYPE_RINGBUF);
  __uint(max_entries, 4 << 20);
} events SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_LRU_HASH);
  __uint(max_entries, 8192);
  __type(key, __u32);
  __type(value, struct host_stack);
} blocked SEC(".maps");

struct {
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __uint(max_entries, 1);
  __type(key, __u32);
  __type(value, struct host_stack);
} scratch SEC(".maps");

static __always_inline struct host_stack* fill(void* ctx, __u32 off_cpu) {
  __u32 zero = 0;
  __u64 id = bpf_get_current_pid_tgid();
  struct host_stack* s = bpf_map_lookup_elem(&scratch, &zero);
  if (!s || id >> 32 != target_tgid) return 0;
  s->pid = id >> 32;
  s->tid = (__u32)id;
  s->off_cpu = off_cpu;
  s->end_ns = bpf_ktime_get_ns();
  s->bytes = bpf_get_stack(ctx, s->ips, sizeof(s->ips), BPF_F_USER_STACK);
  return s;
}

SEC("tp_btf/sched_switch")
int BPF_PROG(on_switch, bool preempt, struct task_struct* prev, struct task_struct* next) {
  __u32 tid = BPF_CORE_READ(next, pid);
  struct host_stack* was = bpf_map_lookup_elem(&blocked, &tid);
  if (was) {
    __u64 now = bpf_ktime_get_ns();
    if (now - was->end_ns >= min_block_ns) {
      struct host_stack* out = bpf_ringbuf_reserve(&events, sizeof(*out), 0);
      if (out) {
        __builtin_memcpy(out, was, sizeof(*out));
        out->dur_ns = now - was->end_ns;
        out->end_ns = now;
        bpf_ringbuf_submit(out, 0);
      }
    }
    bpf_map_delete_elem(&blocked, &tid);
  }
  if (preempt) return 0;
  struct host_stack* s = fill(ctx, 1);
  if (s) bpf_map_update_elem(&blocked, &s->tid, s, BPF_ANY);
  return 0;
}

SEC("perf_event")
int on_sample(struct bpf_perf_event_data* ctx) {
  struct host_stack* s = fill(ctx, 0);
  if (!s) return 0;
  s->dur_ns = sample_period_ns;
  bpf_ringbuf_output(&events, s, sizeof(*s), 0);
  return 0;
}

char LICENSE[] SEC("license") = "GPL";
