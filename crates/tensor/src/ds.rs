use std::fmt::Debug;
use std::ops::{Add, Mul, Sub};
use std::sync::Arc;

use rayon::prelude::*;

use rand;

#[cfg(feature = "cuda")]
use crate::cuda::{BinOp, CudaBuf, CudaDevice};
#[cfg(feature = "cuda")]
pub use crate::cuda::DeviceElement;

/// Without the `cuda` feature, no GPU requirements are placed on elements.
#[cfg(not(feature = "cuda"))]
pub trait DeviceElement {}
#[cfg(not(feature = "cuda"))]
impl<T> DeviceElement for T {}

/// Where a tensor's data lives. Chosen by the user via `Tensor::to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// GPU by ordinal (0 = first GPU). Needs the `cuda` feature.
    Cuda(usize),
}

impl Device {
    /// `Cuda(0)` if the crate was built with `cuda` and a GPU is visible, else `Cpu`.
    pub fn cuda_if_available() -> Device {
        #[cfg(feature = "cuda")]
        if CudaDevice::count() > 0 {
            return Device::Cuda(0);
        }
        Device::Cpu
    }
}

/// The backing buffer. Views share it through the `Arc`.
#[derive(Debug)]
enum Storage<T> {
    Cpu(Arc<Vec<T>>),
    #[cfg(feature = "cuda")]
    Cuda(Arc<CudaBuf<T>>),
}

impl<T> Clone for Storage<T> {
    fn clone(&self) -> Self {
        match self {
            Storage::Cpu(d) => Storage::Cpu(Arc::clone(d)),
            #[cfg(feature = "cuda")]
            Storage::Cuda(b) => Storage::Cuda(Arc::clone(b)),
        }
    }
}

/// Numeric element types that support tensor arithmetic.
/// `Send + Sync` lets matmul split work across threads.
pub trait Element:
    Copy + Debug + PartialEq + Send + Sync + DeviceElement
    + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
}

macro_rules! impl_element {
    ($zero:expr, $one:expr => $($t:ty),*) => {
        $(impl Element for $t {
            const ZERO: Self = $zero;
            const ONE: Self = $one;
        })*
    };
}
impl_element!(0, 1 => i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
impl_element!(0.0, 1.0 => f32, f64);

/// Floating-point elements: what `randn` needs.
pub trait Float: Element {
    /// Two independent N(0, 1) samples (Box–Muller produces them in pairs).
    fn standard_normal_pair() -> (Self, Self);
}

macro_rules! impl_float {
    ($($t:ident),*) => {
        $(impl Float for $t {
            fn standard_normal_pair() -> (Self, Self) {
                // 1 - u maps [0,1) to (0,1], so ln never sees 0.
                let u1: $t = 1.0 - rand::random::<$t>();
                let u2: $t = rand::random::<$t>();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::$t::consts::PI * u2;
                (r * theta.cos(), r * theta.sin())
            }
        })*
    };
}
impl_float!(f32, f64);

/// N-dimensional tensor over element type `T` (f32 unless stated).
/// Layout and view ops work for any `Copy` type; arithmetic needs `Element`.
#[derive(Debug)]
pub struct Tensor<T = f32> {
    storage: Storage<T>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize
}

impl<T: Copy> Tensor<T> {
    // constructors
    pub fn new(data: Vec<T>, shape: Vec<usize>) -> Self{
        let n: usize = Self::numel_of(&shape);
        assert_eq!(
            data.len(), 
            n, 
            "data length {} does not match with the shape {:?} (expected {})",
            data.len(),
            shape,
            n
        );

        let strides: Vec<usize> = Self::_strides(&shape);

        Self{
            storage: Storage::Cpu(Arc::new(data)),
            shape,
            strides,
            offset: 0
        } 
    }

    /// Tensor of `shape` with every element set to `value`.
    pub fn full(shape: &[usize], value: T) -> Self {
        Self::new(vec![value; Self::numel_of(shape)], shape.to_vec())
    }
}

impl<T: Element> Tensor<T> {
    pub fn zeros(s: &[usize]) -> Self{
        Self::full(s, T::ZERO)
    }

    pub fn ones(s: &[usize]) -> Self{
        Self::full(s, T::ONE)
    }
}

impl<T: Float> Tensor<T> {
    /// Standard normal N(0, 1) samples, for weight init.
    pub fn randn(shape: &[usize]) -> Self{
        let n = Self::numel_of(shape);
        let mut data: Vec<T> = Vec::with_capacity(n);
        while data.len() < n {
            let (a, b) = T::standard_normal_pair();
            data.push(a);
            if data.len() < n {
                data.push(b);
            }
        }
        Self::new(data, shape.to_vec())
    }
}


impl<T: Copy> Tensor<T>{
    // info
    pub fn shape(&self) -> &[usize]{
        &self.shape
    }
    pub fn numel(&self) -> usize{
        Self::numel_of(&self.shape)
    }            // total element count

    /// Elements in logical (row-major) order, regardless of the underlying layout.
    pub fn to_vec(&self) -> Vec<T> {
        #[cfg(feature = "cuda")]
        if let Storage::Cuda(b) = &self.storage {
            return (b.gather)(b, &self.shape, &self.strides, self.offset);
        }
        let n = self.numel();
        if self.is_contiguous() {
            return self.cpu()[self.offset..self.offset + n].to_vec();
        }
        let mut out = Vec::with_capacity(n);
        self.walk(|p| out.push(self.cpu()[p]));
        out
    }
    

    
}


impl<T: Copy> Tensor<T> {
    // device

    /// Which device this tensor's data lives on.
    pub fn device(&self) -> Device {
        match &self.storage {
            Storage::Cpu(_) => Device::Cpu,
            #[cfg(feature = "cuda")]
            Storage::Cuda(b) => Device::Cuda(b.dev.ordinal),
        }
    }

    pub fn is_cuda(&self) -> bool {
        self.device() != Device::Cpu
    }

    /// Copies the tensor to the CPU (no-op clone of the view if already there).
    pub fn to_cpu(&self) -> Self {
        match &self.storage {
            Storage::Cpu(_) => self.view_clone(),
            #[cfg(feature = "cuda")]
            Storage::Cuda(_) => Self::new(self.to_vec(), self.shape.clone()),
        }
    }

    /// Cheap clone: shares the buffer.
    fn view_clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: self.offset,
        }
    }

    /// The CPU buffer. Panics with a helpful message for GPU tensors, used by
    /// ops (closures like `map`) that only have a CPU implementation.
    fn cpu(&self) -> &Arc<Vec<T>> {
        match &self.storage {
            Storage::Cpu(d) => d,
            #[cfg(feature = "cuda")]
            Storage::Cuda(_) => panic!(
                "this op only runs on the CPU, but the tensor is on {:?}; call .to_cpu() first",
                self.device()
            ),
        }
    }

    fn assert_same_device(&self, other: &Tensor<T>, op: &str) {
        assert_eq!(
            self.device(), other.device(),
            "{op}: tensors are on different devices ({:?} vs {:?})",
            self.device(), other.device()
        );
    }
}

impl<T: Element> Tensor<T> {
    /// Moves the tensor to `device`. Returns a shared view if it is already there.
    /// `Tensor::randn(&[512, 512]).to(Device::Cuda(0))`
    pub fn to(&self, device: Device) -> Self {
        if self.device() == device {
            return self.view_clone();
        }
        match device {
            Device::Cpu => self.to_cpu(),
            #[cfg(feature = "cuda")]
            Device::Cuda(i) => {
                let dev = CudaDevice::get(i);
                let host = self.to_vec(); // contiguous, from CPU or another GPU
                Self::from_cuda(dev.upload(&host), dev, self.shape.clone())
            }
            #[cfg(not(feature = "cuda"))]
            Device::Cuda(_) => panic!(
                "Device::Cuda requested, but the tensor crate was built without the `cuda` feature"
            ),
        }
    }

    #[cfg(feature = "cuda")]
    fn from_cuda(slice: cudarc::driver::CudaSlice<T>, dev: Arc<CudaDevice>, shape: Vec<usize>) -> Self {
        // Remembers how to bring this buffer back to the host, so that
        // `to_vec` works without needing GPU bounds on `T: Copy`.
        fn gather<T: Element>(b: &CudaBuf<T>, shape: &[usize], strides: &[usize], offset: usize) -> Vec<T> {
            let n: usize = shape.iter().product();
            let mut v = b.dev.download(&b.dev.contiguous(&b.slice, shape, strides, offset));
            v.truncate(n);
            v
        }
        let strides = Self::_strides(&shape);
        Self {
            storage: Storage::Cuda(Arc::new(CudaBuf { slice, dev, gather: gather::<T> })),
            shape,
            strides,
            offset: 0,
        }
    }

    /// Runs `f` on a contiguous GPU buffer holding this tensor's elements,
    /// copying the view into one first if needed.
    #[cfg(feature = "cuda")]
    fn with_cuda<R>(&self, f: impl FnOnce(&Arc<CudaDevice>, &cudarc::driver::CudaSlice<T>) -> R) -> R {
        let Storage::Cuda(b) = &self.storage else { unreachable!() };
        if self.is_contiguous() && self.offset == 0 && b.slice.len() == self.numel() {
            f(&b.dev, &b.slice)
        } else {
            f(&b.dev, &b.dev.contiguous(&b.slice, &self.shape, &self.strides, self.offset))
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_binary(&self, other: &Tensor<T>, op: BinOp) -> Self {
        assert_eq!(self.shape, other.shape, "shape mismatch: {:?} vs {:?}", self.shape, other.shape);
        let n = self.numel();
        self.with_cuda(|dev, a| {
            other.with_cuda(|_, b| Self::from_cuda(dev.binary(a, b, n, op), dev.clone(), self.shape.clone()))
        })
    }
}


impl<T: Copy> Tensor<T>{
    // access
    /// Element at a multi-dimensional index, resolved through offset + idx·strides.
    pub fn get(&self, idx: &[usize]) -> T {
        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            // Fine for debugging; slow in loops (one GPU round trip per call).
            return self.to_cpu().get(idx);
        }
        assert_eq!(
            idx.len(),
            self.shape.len(),
            "get: index {:?} has wrong rank for shape {:?}",
            idx,
            self.shape
        );
        let mut p = self.offset;
        for (d, (&i, &n)) in idx.iter().zip(&self.shape).enumerate() {
            assert!(i < n, "get: index {:?} out of bounds for shape {:?} (dim {})", idx, self.shape, d);
            p += i * self.strides[d];
        }
        self.cpu()[p]
    }
    fn numel_of(shape: &[usize]) -> usize{
        shape.iter().product()
    }

    fn _strides(shape: &[usize]) -> Vec<usize>{
        let mut strides: Vec<usize> = vec![1; shape.len()];
        for i in (0 .. shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        } 
        strides
    }
}


impl<T: Copy> Tensor<T>{
    // shape ops
    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(Self::numel_of(shape), self.numel(), "reshape: element count mismatch");
        assert!(self.is_contiguous(), "reshape on a non-contiguous view: copy it first");
        Self {
            storage: self.storage.clone(),
            shape: shape.to_vec(),
            strides: Self::_strides(shape),
            offset: self.offset,
        }
    }

    /// Row-major contiguity check without allocating. Size-1 dims are ignored
    /// since their stride never affects addressing.
    fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        for (&s, &d) in self.strides.iter().zip(&self.shape).rev() {
            if d != 1 && s != expected {
                return false;
            }
            expected *= d;
        }
        true
    }

    /// Applies `f` elementwise to two same-shaped tensors. Shared by add, mul, etc.
    pub fn zip_with<U: Copy>(&self, other: &Tensor<T>, f: impl Fn(T, T) -> U) -> Tensor<U> {
        assert_eq!(self.shape, other.shape, "shape mismatch: {:?} vs {:?}", self.shape, other.shape);
        let n = self.numel();

        // Fast path: both contiguous -> straight slice loop the compiler can vectorise.
        if self.is_contiguous() && other.is_contiguous() {
            let a = &self.cpu()[self.offset..self.offset + n];
            let b = &other.cpu()[other.offset..other.offset + n];
            let out: Vec<U> = a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect();
            return Tensor::new(out, self.shape.clone());
        }

        // Strided path: odometer over outer dims, plain loop over the last dim.
        let mut out = Vec::with_capacity(n);
        walk2(
            &self.shape,
            (self.offset, &self.strides),
            (other.offset, &other.strides),
            |pa, pb| out.push(f(self.cpu()[pa], other.cpu()[pb])),
        );

        Tensor::new(out, self.shape.clone())
    }

    /// Applies `f` to every element (activations: relu, exp, etc.).
    /// Output type may differ, so this also casts: `t.map(|x| x as f64)`.
    pub fn map<U: Copy>(&self, f: impl Fn(T) -> U) -> Tensor<U>{
        let out: Vec<U> = if self.is_contiguous() {
            // Fast path: map straight over the slice, one allocation.
            let n = self.numel();
            self.cpu()[self.offset..self.offset + n].iter().map(|&x| f(x)).collect()
        } else {
            // View: walk it in logical order.
            let mut v = Vec::with_capacity(self.numel());
            self.walk(|p| v.push(f(self.cpu()[p])));
            v
        };
        Tensor::new(out, self.shape.clone())
    }

    pub fn transpose(&self) -> Self {
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.reverse();
        strides.reverse();
        Self { storage: self.storage.clone(), shape, strides, offset: self.offset }
    }
}
    
    
impl<T: Element> Tensor<T>{
    // math
    pub fn add(&self, other: &Tensor<T>) -> Self{
        self.assert_same_device(other, "add");
        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            return self.cuda_binary(other, BinOp::Add);
        }
        self.zip_with(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Tensor<T>) -> Self{
        self.assert_same_device(other, "sub");
        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            return self.cuda_binary(other, BinOp::Sub);
        }
        self.zip_with(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Tensor<T>) -> Self{
        self.assert_same_device(other, "mul");
        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            return self.cuda_binary(other, BinOp::Mul);
        }
        self.zip_with(other, |x, y| x  * y)
    } // elementwise

    pub fn matmul(&self, other: &Tensor<T>) -> Self{
        self.assert_same_device(other, "matmul");
        // (n x m) x (m x k) = n x k
        assert_eq!(self.shape.len(), 2, "matmul: lhs must be 2-D, got {:?}", self.shape);
        assert_eq!(other.shape.len(), 2, "matmul: rhs must be 2-D, got {:?}", other.shape);
        let (n, m) = (self.shape[0], self.shape[1]);
        let (m2, k) = (other.shape[0], other.shape[1]);
        assert_eq!(m, m2, "matmul: inner dims differ: {:?} x {:?}", self.shape, other.shape);

        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            return self.with_cuda(|dev, a| {
                other.with_cuda(|_, b| {
                    let mut c = dev.alloc::<T>(n * k);
                    if n > 0 && k > 0 && m > 0 {
                        T::gemm(dev, a, b, &mut c, n, m, k);
                    }
                    Self::from_cuda(c, dev.clone(), vec![n, k])
                })
            });
        }

        let mut out = vec![T::ZERO; n * k];
        if n == 0 || k == 0 || m == 0 {
            return Self::new(out, vec![n, k]);
        }

        // B is streamed n times, so make it contiguous once (O(mk)) rather than
        // paying strided, bounds-checked loads in the hot loop (O(nmk)).
        let b_owned;
        let b: &[T] = if other.is_contiguous() {
            &other.cpu()[other.offset..other.offset + m * k]
        } else {
            b_owned = other.to_vec();
            &b_owned
        };

        let (as0, as1) = (self.strides[0], self.strides[1]);
        let a = &self.cpu()[..];
        let a_off = self.offset;

        // Computes a block of output rows starting at row `i0`. Loops are tiled
        // over p (KC) and j (NC) so the KC x NC tile of B stays in cache while
        // every row of the block reuses it. Inner loop is i-p-j: sequential
        // walks over a row of B and a row of out, which vectorise.
        let kernel = |i0: usize, out_block: &mut [T]| {
            let rows = out_block.len() / k;
            for pb in (0..m).step_by(KC) {
                let pe = (pb + KC).min(m);
                for jb in (0..k).step_by(NC) {
                    let je = (jb + NC).min(k);
                    for r in 0..rows {
                        let i = i0 + r;
                        let out_row = &mut out_block[r * k + jb..r * k + je];
                        for p in pb..pe {
                            let a_ip = a[a_off + i * as0 + p * as1];
                            let b_row = &b[p * k + jb..p * k + je];
                            for (o, &bv) in out_row.iter_mut().zip(b_row) {
                                *o = *o + a_ip * bv;
                            }
                        }
                    }
                }
            }
        };

        // Threads only pay off once there is real work; tiny matmuls stay serial.
        if n * m * k >= PAR_THRESHOLD {
            out.par_chunks_mut(MR * k)
                .enumerate()
                .for_each(|(blk, chunk)| kernel(blk * MR, chunk));
        } else {
            for (blk, chunk) in out.chunks_mut(MR * k).enumerate() {
                kernel(blk * MR, chunk);
            }
        }

        Self::new(out, vec![n, k])
    }
    
    /// Sums every element into a 0-d (scalar) tensor with shape [].
    pub fn sum(&self) -> Self{
        let n = self.numel();

        #[cfg(feature = "cuda")]
        if self.is_cuda() {
            return self.with_cuda(|dev, x| Self::from_cuda(dev.sum(x, n), dev.clone(), vec![]));
        }

        let total: T = if self.is_contiguous() {
            // Fast path: 8 independent accumulators so the adds can run in
            // parallel / vectorise (a single float accumulator is a serial chain).
            let s = &self.cpu()[self.offset..self.offset + n];
            let mut acc = [T::ZERO; 8];
            let chunks = s.chunks_exact(8);
            let rem = chunks.remainder();
            for c in chunks {
                for i in 0..8 {
                    acc[i] = acc[i] + c[i];
                }
            }
            let tail = rem.iter().fold(T::ZERO, |s, &x| s + x);
            acc.iter().fold(tail, |s, &x| s + x)
        } else {
            let mut acc = T::ZERO;
            self.walk(|p| acc = acc + self.cpu()[p]);
            acc
        };

        Self::new(vec![total], vec![])
    }
}



impl<T: Copy> Tensor<T> {
    // in-place ops (avoid allocating a new output each step, e.g. in training)

    /// Gives mutable access to this tensor's elements as one contiguous slice.
    /// A view (offset, transposed, or a window of a bigger buffer) is first
    /// materialised; a buffer shared with other tensors is copied on write,
    /// so those other tensors are never affected.
    fn data_mut(&mut self) -> &mut [T] {
        let n = self.numel();
        if !self.is_contiguous() || self.offset != 0 || self.cpu().len() != n {
            self.storage = Storage::Cpu(Arc::new(self.to_vec()));
            self.strides = Self::_strides(&self.shape);
            self.offset = 0;
        }
        #[allow(irrefutable_let_patterns)]
        let Storage::Cpu(data) = &mut self.storage else { unreachable!() };
        Arc::make_mut(data).as_mut_slice()
    }

    /// Elementwise `self = f(self, other)` in place.
    pub fn zip_with_inplace(&mut self, other: &Tensor<T>, f: impl Fn(T, T) -> T) {
        assert_eq!(self.shape, other.shape, "shape mismatch: {:?} vs {:?}", self.shape, other.shape);
        let n = other.numel();
        let b_owned;
        let b: &[T] = if other.is_contiguous() {
            &other.cpu()[other.offset..other.offset + n]
        } else {
            b_owned = other.to_vec();
            &b_owned
        };
        for (x, &y) in self.data_mut().iter_mut().zip(b) {
            *x = f(*x, y);
        }
    }

    /// Applies `f` to every element in place.
    pub fn map_inplace(&mut self, f: impl Fn(T) -> T) {
        self.data_mut().iter_mut().for_each(|x| *x = f(*x));
    }
}


impl<T: Element> Tensor<T> {
    // On the GPU these allocate a fresh output and swap it in.
    pub fn add_assign(&mut self, other: &Tensor<T>) {
        if self.is_cuda() || other.is_cuda() {
            *self = self.add(other);
            return;
        }
        self.zip_with_inplace(other, |a, b| a + b)
    }

    pub fn mul_assign(&mut self, other: &Tensor<T>) {
        if self.is_cuda() || other.is_cuda() {
            *self = self.mul(other);
            return;
        }
        self.zip_with_inplace(other, |a, b| a * b)
    }
}


impl<T: Copy + PartialEq> PartialEq for Tensor<T>{
    /// Logical equality: same shape and same elements in row-major order,
    /// regardless of memory layout (views compare equal to their copies).
    fn eq(&self, other: &Tensor<T>) -> bool{
        if self.shape != other.shape {
            return false;
        }
        // Same buffer, same view: skip the element walk.
        // Different devices (or GPU tensors): compare host copies.
        #[allow(irrefutable_let_patterns)]
        let (Storage::Cpu(a), Storage::Cpu(b)) = (&self.storage, &other.storage) else {
            return self.to_vec() == other.to_vec();
        };
        if Arc::ptr_eq(a, b)
            && self.offset == other.offset
            && self.strides == other.strides
        {
            return true;
        }
        if self.is_contiguous() && other.is_contiguous() {
            let n = self.numel();
            return self.cpu()[self.offset..self.offset + n]
                == other.cpu()[other.offset..other.offset + n];
        }
        self.to_vec() == other.to_vec()
    }

}


/// matmul tiling: rows per parallel task, and p / j tile sizes (B tile = KC*NC elements).
const MR: usize = 8;
const KC: usize = 256;
const NC: usize = 256;
/// Below this many multiply-adds, matmul runs single-threaded.
const PAR_THRESHOLD: usize = 64 * 64 * 64;

impl<T> Tensor<T> {
    /// Calls `f(pos)` with the buffer position of every element, row-major.
    fn walk(&self, mut f: impl FnMut(usize)) {
        walk2(&self.shape, (self.offset, &self.strides), (self.offset, &self.strides), |p, _| f(p));
    }
}

/// Calls `f(pa, pb)` for every logical element of `shape` in row-major order,
/// where `pa` / `pb` are the buffer positions under two strided layouts.
/// Outer dims advance with an odometer; the last dim is a plain inner loop,
/// so the carry logic runs once per row instead of once per element.
fn walk2(
    shape: &[usize],
    (oa, sa): (usize, &[usize]),
    (ob, sb): (usize, &[usize]),
    mut f: impl FnMut(usize, usize),
) {
    let ndim = shape.len();
    if ndim == 0 {
        f(oa, ob); // 0-d scalar: one element
        return;
    }
    if shape.contains(&0) {
        return;
    }
    let outer = ndim - 1;
    let (len, ia, ib) = (shape[outer], sa[outer], sb[outer]);
    let mut idx = vec![0usize; outer];
    let (mut pa, mut pb) = (oa, ob);
    loop {
        let (mut qa, mut qb) = (pa, pb);
        for _ in 0..len {
            f(qa, qb);
            qa += ia;
            qb += ib;
        }
        // advance odometer over the outer dims, carrying on wrap
        let mut d = outer;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            pa += sa[d];
            pb += sb[d];
            if idx[d] < shape[d] {
                break;
            }
            pa -= sa[d] * shape[d];
            pb -= sb[d] * shape[d];
            idx[d] = 0;
        }
    }
}
