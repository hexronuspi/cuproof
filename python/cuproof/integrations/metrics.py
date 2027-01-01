from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def render_prometheus(s: dict) -> str:
    env = s.get("env", {})
    alloc = s.get("alloc", {})
    lines = [
        "# HELP cuproof_event_count Total recorded GPU events",
        "# TYPE cuproof_event_count counter",
        f'cuproof_event_count {s.get("event_count", 0)}',
        "# HELP cuproof_dropped_events Ring buffer dropped events",
        "# TYPE cuproof_dropped_events counter",
        f'cuproof_dropped_events {s.get("dropped_events", 0)}',
        "# HELP cuproof_cupti_dropped CUPTI dropped records",
        "# TYPE cuproof_cupti_dropped counter",
        f'cuproof_cupti_dropped {s.get("cupti_dropped", 0)}',
        "# HELP cuproof_effective_sample_pct Share of the run that was recorded",
        "# TYPE cuproof_effective_sample_pct gauge",
        f'cuproof_effective_sample_pct {s.get("effective_sample_pct", 100)}',
        "# HELP cuproof_gpu_temp_celsius Peak GPU temperature in Celsius",
        "# TYPE cuproof_gpu_temp_celsius gauge",
        f'cuproof_gpu_temp_celsius {env.get("temp_c", 0)}',
        "# HELP cuproof_gpu_power_mw Peak GPU power draw in milliwatts",
        "# TYPE cuproof_gpu_power_mw gauge",
        f'cuproof_gpu_power_mw {env.get("power_mw", 0)}',
        "# HELP cuproof_gpu_sm_clock_mhz Average GPU SM clock in MHz",
        "# TYPE cuproof_gpu_sm_clock_mhz gauge",
        f'cuproof_gpu_sm_clock_mhz {env.get("sm_clock_mhz", 0)}',
        "# HELP cuproof_alloc_peak_bytes Peak GPU memory allocation in bytes",
        "# TYPE cuproof_alloc_peak_bytes gauge",
        f'cuproof_alloc_peak_bytes {alloc.get("peak_bytes", 0)}',
    ]
    if s.get("kernels"):
        lines.extend([
            "# HELP cuproof_kernel_count Kernel launch count",
            "# TYPE cuproof_kernel_count counter",
            "# HELP cuproof_kernel_p50_ns Kernel median duration in nanoseconds",
            "# TYPE cuproof_kernel_p50_ns gauge",
            "# HELP cuproof_kernel_p95_ns Kernel p95 duration in nanoseconds",
            "# TYPE cuproof_kernel_p95_ns gauge",
            "# HELP cuproof_kernel_p99_ns Kernel p99 duration in nanoseconds",
            "# TYPE cuproof_kernel_p99_ns gauge",
        ])
    for k, v in s.get("kernels", {}).items():
        ek = _esc(k)
        disp = v.get("display")
        if disp and disp != k:
            ek += f'",name="{_esc(str(disp))}'
        lines.append(f'cuproof_kernel_count{{kernel="{ek}"}} {v.get("count", 0)}')
        lines.append(f'cuproof_kernel_p50_ns{{kernel="{ek}"}} {v.get("p50_ns", 0)}')
        lines.append(f'cuproof_kernel_p95_ns{{kernel="{ek}"}} {v.get("p95_ns", 0)}')
        lines.append(f'cuproof_kernel_p99_ns{{kernel="{ek}"}} {v.get("p99_ns", 0)}')
    return "\n".join(lines) + "\n"


def serve_metrics(render, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        timeout = 5.0

        def do_GET(self):
            code, body = 404, b""
            if self.path in ("/metrics", "/"):
                try:
                    code, body = 200, render().encode()
                except Exception as exc:
                    code, body = 503, f"{exc}\n".encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
