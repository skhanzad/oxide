use std::{fmt::{Debug}};
use std::sync::Arc;

use rayon::prelude::*;

use rand;

#[derive(Debug)]
pub struct Tensor {
    data: Arc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize
}

impl Tensor {
    // constructors
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self{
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

        let offset: usize = 0;

        Self{
            data: Arc::new(data),
            shape,
            strides,
            offset
        } 
    
    }
    pub fn zeros(s: &[usize]) -> Self{
        let data: Vec<f32> = vec![0.; Self::numel_of(&s)];
        Self::new(data, s.to_vec())
    }


    pub fn ones(s: &[usize]) -> Self{
        let data: Vec<f32> = vec![1.; Self::numel_of(&s)];
        Self::new(data, s.to_vec())
    }

    pub fn randn(shape: &[usize]) -> Self{
        // Standard normal N(0, 1) via Box–Muller: two uniforms -> two normals.
        let n = Self::numel_of(&shape);
        let mut data: Vec<f32> = Vec::with_capacity(n);
        while data.len() < n {
            // 1 - u maps [0,1) to (0,1], so ln never sees 0.
            let u1: f32 = 1.0 - rand::random::<f32>();
            let u2: f32 = rand::random::<f32>();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            data.push(r * theta.cos());
            if data.len() < n {
                data.push(r * theta.sin());
            }
        }

        Self::new(data, shape.to_vec())

    }   // for weight init

    
}



impl Tensor{
    // info
    pub fn shape(&self) -> &[usize]{
        &self.shape
    }
    pub fn numel(&self) -> usize{
        Self::numel_of(&self.shape)
    }            // total element count

    /// Elements in logical (row-major) order, regardless of the underlying layout.
    pub fn to_vec(&self) -> Vec<f32> {
        let n = self.numel();
        if self.is_contiguous() {
            return self.data[self.offset..self.offset + n].to_vec();
        }
        let mut out = Vec::with_capacity(n);
        self.walk(|p| out.push(self.data[p]));
        out
    }
    

    
}


impl Tensor{
    // access
    /// Element at a multi-dimensional index, resolved through offset + idx·strides.
    pub fn get(&self, idx: &[usize]) -> f32 {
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
        self.data[p]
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


impl Tensor{
    // shape ops
    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(Self::numel_of(shape), self.numel(), "reshape: element count mismatch");
        assert!(self.is_contiguous(), "reshape on a non-contiguous view: copy it first");
        Self {
            data: Arc::clone(&self.data),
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

    pub fn transpose(&self) -> Self {
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.reverse();
        strides.reverse();
        Self { data: Arc::clone(&self.data), shape, strides, offset: self.offset }
    }
}
    
    
impl Tensor{
    // math
    pub fn add(&self, other: &Tensor) -> Self{
        self.zip_with(other, |a, b| a + b)
    }

    /// Applies `f` elementwise to two same-shaped tensors. Shared by add, mul, etc.
    fn zip_with(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Self {
        assert_eq!(self.shape, other.shape, "shape mismatch: {:?} vs {:?}", self.shape, other.shape);
        let n = self.numel();

        // Fast path: both contiguous -> straight slice loop the compiler can vectorise.
        if self.is_contiguous() && other.is_contiguous() {
            let a = &self.data[self.offset..self.offset + n];
            let b = &other.data[other.offset..other.offset + n];
            let out: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect();
            return Self::new(out, self.shape.clone());
        }

        // Strided path: odometer over outer dims, plain loop over the last dim.
        let mut out = Vec::with_capacity(n);
        walk2(
            &self.shape,
            (self.offset, &self.strides),
            (other.offset, &other.strides),
            |pa, pb| out.push(f(self.data[pa], other.data[pb])),
        );

        Self::new(out, self.shape.clone())
    }

    pub fn mul(&self, other: &Tensor) -> Self{
        self.zip_with(other, |x, y| x  * y)
    } // elementwise
    
    pub fn matmul(&self, other: &Tensor) -> Self{
        // (n x m) x (m x k) = n x k
        assert_eq!(self.shape.len(), 2, "matmul: lhs must be 2-D, got {:?}", self.shape);
        assert_eq!(other.shape.len(), 2, "matmul: rhs must be 2-D, got {:?}", other.shape);
        let (n, m) = (self.shape[0], self.shape[1]);
        let (m2, k) = (other.shape[0], other.shape[1]);
        assert_eq!(m, m2, "matmul: inner dims differ: {:?} x {:?}", self.shape, other.shape);

        let mut out = vec![0.0f32; n * k];
        if n == 0 || k == 0 || m == 0 {
            return Self::new(out, vec![n, k]);
        }

        // B is streamed n times, so make it contiguous once (O(mk)) rather than
        // paying strided, bounds-checked loads in the hot loop (O(nmk)).
        let b_owned;
        let b: &[f32] = if other.is_contiguous() {
            &other.data[other.offset..other.offset + m * k]
        } else {
            b_owned = other.to_vec();
            &b_owned
        };

        let (as0, as1) = (self.strides[0], self.strides[1]);
        let a = &self.data[..];
        let a_off = self.offset;

        // Computes a block of output rows starting at row `i0`. Loops are tiled
        // over p (KC) and j (NC) so the KC x NC tile of B stays in cache while
        // every row of the block reuses it. Inner loop is i-p-j: sequential
        // walks over a row of B and a row of out, which vectorise.
        let kernel = |i0: usize, out_block: &mut [f32]| {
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
                                *o += a_ip * bv;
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

        let total: f32 = if self.is_contiguous() {
            // Fast path: 8 independent accumulators so the adds can run in
            // parallel / vectorise (a single float accumulator is a serial chain).
            let s = &self.data[self.offset..self.offset + n];
            let mut acc = [0.0f32; 8];
            let chunks = s.chunks_exact(8);
            let rem = chunks.remainder();
            for c in chunks {
                for i in 0..8 {
                    acc[i] += c[i];
                }
            }
            acc.iter().sum::<f32>() + rem.iter().sum::<f32>()
        } else {
            let mut acc = 0.0;
            self.walk(|p| acc += self.data[p]);
            acc
        };

        Self::new(vec![total], vec![])
    }
    /// Applies `f` to every element (activations: relu, exp, etc.).
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self{
        let out: Vec<f32> = if self.is_contiguous() {
            // Fast path: map straight over the slice, one allocation.
            let n = self.numel();
            self.data[self.offset..self.offset + n].iter().map(|&x| f(x)).collect()
        } else {
            // View: to_vec already gives a fresh contiguous buffer; map it in place.
            let mut v = self.to_vec();
            v.iter_mut().for_each(|x| *x = f(*x));
            v
        };
        Self::new(out, self.shape.clone())
    }
}



impl Tensor {
    // in-place ops (avoid allocating a new output each step, e.g. in training)

    /// Gives mutable access to this tensor's elements as one contiguous slice.
    /// A view (offset, transposed, or a window of a bigger buffer) is first
    /// materialised; a buffer shared with other tensors is copied on write,
    /// so those other tensors are never affected.
    fn data_mut(&mut self) -> &mut [f32] {
        let n = self.numel();
        if !self.is_contiguous() || self.offset != 0 || self.data.len() != n {
            self.data = Arc::new(self.to_vec());
            self.strides = Self::_strides(&self.shape);
            self.offset = 0;
        }
        Arc::make_mut(&mut self.data).as_mut_slice()
    }

    /// Elementwise `self = f(self, other)` in place.
    fn zip_with_inplace(&mut self, other: &Tensor, f: impl Fn(f32, f32) -> f32) {
        assert_eq!(self.shape, other.shape, "shape mismatch: {:?} vs {:?}", self.shape, other.shape);
        let n = other.numel();
        let b_owned;
        let b: &[f32] = if other.is_contiguous() {
            &other.data[other.offset..other.offset + n]
        } else {
            b_owned = other.to_vec();
            &b_owned
        };
        for (x, &y) in self.data_mut().iter_mut().zip(b) {
            *x = f(*x, y);
        }
    }

    pub fn add_assign(&mut self, other: &Tensor) {
        self.zip_with_inplace(other, |a, b| a + b)
    }

    pub fn mul_assign(&mut self, other: &Tensor) {
        self.zip_with_inplace(other, |a, b| a * b)
    }

    /// Applies `f` to every element in place.
    pub fn map_inplace(&mut self, f: impl Fn(f32) -> f32) {
        self.data_mut().iter_mut().for_each(|x| *x = f(*x));
    }
}


impl PartialEq for Tensor{
    /// Logical equality: same shape and same elements in row-major order,
    /// regardless of memory layout (views compare equal to their copies).
    fn eq(&self, other: &Tensor) -> bool{
        if self.shape != other.shape {
            return false;
        }
        // Same buffer, same view: skip the element walk.
        if Arc::ptr_eq(&self.data, &other.data)
            && self.offset == other.offset
            && self.strides == other.strides
        {
            return true;
        }
        if self.is_contiguous() && other.is_contiguous() {
            let n = self.numel();
            return self.data[self.offset..self.offset + n]
                == other.data[other.offset..other.offset + n];
        }
        self.to_vec() == other.to_vec()
    }

}


/// matmul tiling: rows per parallel task, and p / j tile sizes (B tile = KC*NC floats).
const MR: usize = 8;
const KC: usize = 256;
const NC: usize = 256;
/// Below this many multiply-adds, matmul runs single-threaded.
const PAR_THRESHOLD: usize = 64 * 64 * 64;

impl Tensor {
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
