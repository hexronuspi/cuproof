#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CUPROOF_PLUGIN_ABI_VERSION 1

typedef struct CuproofCauseNodeC {
  const char* analyzer;
  const char* summary;
  const char* confidence;
  const char* evidence_json;
} CuproofCauseNodeC;

typedef struct CuproofAnalyzer {
  uint32_t abi_version;
  const char* name;
  const char* cost_tier;
  int (*analyze)(const char* summary_json, const char* baseline_json, CuproofCauseNodeC* out_nodes,
                 uint32_t max_nodes, uint32_t* out_count);
} CuproofAnalyzer;

typedef const CuproofAnalyzer* (*CuproofPluginInitFn)(void);

#ifdef __cplusplus
}
#endif
