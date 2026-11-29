//! CUDA backend (enabled with the `cuda` cargo feature).
//!
//! One `CudaDevice` per GPU ordinal is created lazily and cached. Kernels are
//! written once in CUDA C with a placeholder element type `T`, and compiled with
//! NVRTC at first use for each Rust element type (f32 -> `float`, i32 -> `int`, ...).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::compile_ptx;

/// Element types that can live on the GPU. Implemented for every `Element`.
pub trait DeviceElement: DeviceRepr + ValidAsZeroBits + Sized {
    /// The matching CUDA C type name, substituted into the kernel source.
    const CUDA_TY: &'static str;

    /// `c[n,k] = a[n,m] @ b[m,k]`, all row-major and contiguous.
    /// Only f32 / f64 have a cuBLAS path.
    fn gemm(
        _dev: &CudaDevice,
        _a: &CudaSlice<Self>,
        _b: &CudaSlice<Self>,
        _c: &mut CudaSlice<Self>,
        _n: usize,
        _m: usize,
        _k: usize,
    ) {
        panic!("matmul on CUDA is only supported for f32 and f64, not {}", Self::CUDA_TY);
    }
}

macro_rules! impl_device_int {
    ($($t:ty => $c:expr),*) => { $(impl DeviceElement for $t { const CUDA_TY: &'static str = $c; })* };
}
impl_device_int!(
    i8 => "signed char", i16 => "short", i32 => "int", i64 => "long long",
    isize => "long long", i128 => "__int128",
    u8 => "unsigned char", u16 => "unsigned short", u32 => "unsigned int",
    u64 => "unsigned long long", usize => "unsigned long long", u128 => "unsigned __int128"
);

macro_rules! impl_device_float {
    ($($t:ty => $c:expr),*) => { $(
        impl DeviceElement for $t {
            const CUDA_TY: &'static str = $c;
            fn gemm(dev: &CudaDevice, a: &CudaSlice<$t>, b: &CudaSlice<$t>, c: &mut CudaSlice<$t>,
                    n: usize, m: usize, k: usize) {
                // cuBLAS is column-major. A row-major matrix is its transpose in
                // column-major, so compute C^T = B^T · A^T: pass B first, then A.
                let cfg = GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_N,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: k as i32, n: n as i32, k: m as i32,
                    alpha: 1.0, lda: k as i32, ldb: m as i32,
                    beta: 0.0, ldc: k as i32,
                };
                unsafe { dev.blas.gemm(cfg, b, a, c) }.expect("cuBLAS gemm failed");
            }
        }
    )* };
}
impl_device_float!(f32 => "float", f64 => "double");

/// Kernel source; `T` is defined per element type before compiling.
const KERNELS: &str = r#"
// Gathers a strided view into a contiguous buffer.
// meta = [shape(ndim) | strides(ndim) | offset]
extern "C" __global__ void strided_copy(const T* src, T* dst, unsigned long long n,
                                        unsigned long long ndim, const unsigned long long* meta) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long rem = i, p = meta[2 * ndim];
    for (long long d = (long long)ndim - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        p += (rem % dim) * meta[ndim + d];
        rem /= dim;
    }
    dst[i] = src[p];
}

// op: 0 = add, 1 = sub, 2 = mul
extern "C" __global__ void binary(const T* a, const T* b, T* out, unsigned long long n, int op) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    T x = a[i], y = b[i];
    out[i] = op == 0 ? (T)(x + y) : op == 1 ? (T)(x - y) : (T)(x * y);
}

// Each block sums up to 2*256 elements into out[blockIdx.x].
extern "C" __global__ void reduce_sum(const T* in, T* out, unsigned long long n) {
    __shared__ T s[256];
    unsigned int t = threadIdx.x;
    unsigned long long i = blockIdx.x * 512ULL + t;
    T v = (T)0;
    if (i < n) v = in[i];
    if (i + 256 < n) v = v + in[i + 256];
    s[t] = v;
    __syncthreads();
    for (unsigned int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) s[t] = s[t] + s[t + stride];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}
"#;

/// One GPU: its context, stream, cuBLAS handle and compiled kernels.
pub struct CudaDevice {
    pub ordinal: usize,
    pub stream: Arc<CudaStream>,
    blas: CudaBlas,
    modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
    ctx: Arc<CudaContext>,
}

impl fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CudaDevice({})", self.ordinal)
    }
}

impl CudaDevice {
    /// Cached handle for GPU `ordinal`, created on first use.
    pub fn get(ordinal: usize) -> Arc<CudaDevice> {
        static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<CudaDevice>>>> = OnceLock::new();
        let mut map = DEVICES.get_or_init(Default::default).lock().unwrap();
        map.entry(ordinal)
            .or_insert_with(|| {
                let ctx = CudaContext::new(ordinal)
                    .unwrap_or_else(|e| panic!("cannot open CUDA device {ordinal}: {e:?}"));
                let stream = ctx.default_stream();
                let blas = CudaBlas::new(stream.clone()).expect("cuBLAS init failed");
                Arc::new(CudaDevice { ordinal, stream, blas, modules: Default::default(), ctx })
            })
            .clone()
    }

    /// Number of visible CUDA GPUs (0 if the driver cannot be loaded).
    pub fn count() -> usize {
        std::panic::catch_unwind(|| CudaContext::device_count().unwrap_or(0) as usize).unwrap_or(0)
    }

    fn func<T: DeviceElement>(&self, name: &str) -> CudaFunction {
        let mut mods = self.modules.lock().unwrap();
        let module = mods.entry(T::CUDA_TY).or_insert_with(|| {
            let src = format!("typedef {} T;\n{}", T::CUDA_TY, KERNELS);
            let ptx = compile_ptx(src).expect("NVRTC failed to compile tensor kernels");
            self.ctx.load_module(ptx).expect("failed to load CUDA module")
        });
        module.load_function(name).expect("kernel not found")
    }

    pub fn upload<T: DeviceElement>(&self, host: &[T]) -> CudaSlice<T> {
        self.stream.clone_htod(host).expect("host -> device copy failed")
    }

    pub fn download<T: DeviceElement>(&self, dev: &CudaSlice<T>) -> Vec<T> {
        self.stream.clone_dtoh(dev).expect("device -> host copy failed")
    }

    /// Copies a strided view into a fresh contiguous buffer of `n` elements.
    pub fn contiguous<T: DeviceElement>(
        &self, src: &CudaSlice<T>, shape: &[usize], strides: &[usize], offset: usize,
    ) -> CudaSlice<T> {
        let n: usize = shape.iter().product();
        let mut dst = self.stream.alloc_zeros::<T>(n.max(1)).expect("cuda alloc failed");
        if n == 0 {
            return dst;
        }
        let mut meta: Vec<u64> = shape.iter().chain(strides).map(|&x| x as u64).collect();
        meta.push(offset as u64);
        let meta = self.stream.clone_htod(&meta).expect("upload failed");
        let (n64, nd) = (n as u64, shape.len() as u64);
        let f = self.func::<T>("strided_copy");
        let mut l = self.stream.launch_builder(&f);
        l.arg(src).arg(&mut dst).arg(&n64).arg(&nd).arg(&meta);
        unsafe { l.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("strided_copy launch failed");
        dst
    }

    /// Elementwise op over two contiguous buffers of length `n`.
    pub fn binary<T: DeviceElement>(&self, a: &CudaSlice<T>, b: &CudaSlice<T>, n: usize, op: BinOp) -> CudaSlice<T> {
        let mut out = self.stream.alloc_zeros::<T>(n.max(1)).expect("cuda alloc failed");
        if n == 0 {
            return out;
        }
        let (n64, op) = (n as u64, op as i32);
        let f = self.func::<T>("binary");
        let mut l = self.stream.launch_builder(&f);
        l.arg(a).arg(b).arg(&mut out).arg(&n64).arg(&op);
        unsafe { l.launch(LaunchConfig::for_num_elems(n as u32)) }.expect("binary launch failed");
        out
    }

    /// Sums `n` contiguous elements into a 1-element buffer (repeated block reduction).
    pub fn sum<T: DeviceElement>(&self, x: &CudaSlice<T>, n: usize) -> CudaSlice<T> {
        let f = self.func::<T>("reduce_sum");
        let mut cur: Option<CudaSlice<T>> = None;
        let mut len = n;
        loop {
            let blocks = len.div_ceil(512).max(1);
            let mut out = self.stream.alloc_zeros::<T>(blocks).expect("cuda alloc failed");
            let len64 = len as u64;
            let input = cur.as_ref().unwrap_or(x);
            let mut l = self.stream.launch_builder(&f);
            l.arg(input).arg(&mut out).arg(&len64);
            let cfg = LaunchConfig { grid_dim: (blocks as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { l.launch(cfg) }.expect("reduce_sum launch failed");
            if blocks == 1 {
                return out;
            }
            cur = Some(out);
            len = blocks;
        }
    }

    pub fn alloc<T: DeviceElement>(&self, n: usize) -> CudaSlice<T> {
        self.stream.alloc_zeros::<T>(n.max(1)).expect("cuda alloc failed")
    }
}

#[derive(Clone, Copy)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
}

/// A GPU buffer plus the device that owns it.
pub struct CudaBuf<T> {
    pub slice: CudaSlice<T>,
    pub dev: Arc<CudaDevice>,
    /// Downloads a (possibly strided) view of this buffer to the host.
    pub gather: fn(&CudaBuf<T>, &[usize], &[usize], usize) -> Vec<T>,
}

impl<T> fmt::Debug for CudaBuf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CudaBuf(cuda:{}, len {})", self.dev.ordinal, self.slice.len())
    }
}
