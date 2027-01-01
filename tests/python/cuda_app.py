import ctypes

PTX = b""".version 8.0
.target sm_80
.address_size 64
.visible .entry _Z12scale_kernelIfEvPT_f(.param .u64 p, .param .f32 a) {
.reg .b64 %rd<2>; .reg .f32 %f<4>;
.loc 1 42 0
ld.param.u64 %rd1, [p]; ld.param.f32 %f1, [a];
ld.global.f32 %f2, [%rd1]; mul.f32 %f3, %f2, %f1; st.global.f32 [%rd1], %f3; ret;
}
.file 1 "/src/scale.cu"
"""


class Gpu:
    def __init__(self, device=0):
        self.cu = ctypes.CDLL("libcuda.so.1")
        ctx, mod, self.fn, self.buf, dev = (ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_int())
        self.call("cuInit", 0)
        self.call("cuDeviceGet", ctypes.byref(dev), device)
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(ctx), dev)
        self.call("cuCtxSetCurrent", ctx)
        self.call("cuModuleLoadData", ctypes.byref(mod), PTX)
        self.call("cuModuleGetFunction", ctypes.byref(self.fn), mod, b"_Z12scale_kernelIfEvPT_f")
        self.call("cuMemAlloc_v2", ctypes.byref(self.buf), ctypes.c_size_t(4096))
        self.call("cuMemsetD8_v2", self.buf, 0, ctypes.c_size_t(4096))

    def call(self, name, *args):
        rc = getattr(self.cu, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")

    def scale(self, a=2.0):
        f = ctypes.c_float(a)
        params = (ctypes.c_void_p * 2)(ctypes.addressof(self.buf), ctypes.addressof(f))
        self.call("cuLaunchKernel", self.fn, 1, 1, 1, 1, 1, 1, 0, None, params, None)

    def sync(self):
        self.call("cuCtxSynchronize")
