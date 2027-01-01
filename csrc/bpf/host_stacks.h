#pragma once

#define HOST_STACK_DEPTH 64

struct host_stack {
  unsigned long long end_ns;
  unsigned long long dur_ns;
  unsigned int pid;
  unsigned int tid;
  int bytes;
  unsigned int off_cpu;
  unsigned long long ips[HOST_STACK_DEPTH];
};
