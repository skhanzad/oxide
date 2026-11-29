use std::{fmt::{Debug}};
use std::rc::Rc;   

use rand;

#[derive(Debug)]
pub struct Tensor {
    data: Rc<Vec<f32>>,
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
            data: Rc::new(data),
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
        let ndim = self.shape.len();
        let mut idx = vec![0usize; ndim];
        let mut p = self.offset;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.data[p]);
            let mut d = ndim;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                p += self.strides[d];
                if idx[d] < self.shape[d] {
                    break;
                }
                p -= self.strides[d] * self.shape[d];
                idx[d] = 0;
            }
        }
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
            data: Rc::clone(&self.data),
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
        Self { data: Rc::clone(&self.data), shape, strides, offset: self.offset }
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

        // Strided path: odometer over the index, updating positions incrementally
        // (one add per step instead of a dot product of idx·strides).
        let mut out = Vec::with_capacity(n);
        let ndim = self.shape.len();
        let mut idx = vec![0usize; ndim];
        let (mut pa, mut pb) = (self.offset, other.offset);

        for _ in 0..n {
            out.push(f(self.data[pa], other.data[pb]));

            // advance odometer, last dim fastest
            let mut d = ndim;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                pa += self.strides[d];
                pb += other.strides[d];
                if idx[d] < self.shape[d] {
                    break;
                }
                // wrap this dim: undo its full travel and carry into the next one
                pa -= self.strides[d] * self.shape[d];
                pb -= other.strides[d] * other.shape[d];
                idx[d] = 0;
            }
        }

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

        let (as0, as1) = (self.strides[0], self.strides[1]);
        let (bs0, bs1) = (other.strides[0], other.strides[1]);
        let a = &self.data;
        let b = &other.data;

        let mut out = vec![0.0f32; n * k];

        // i-p-j loop order: the inner loop walks a row of B and a row of out,
        // both sequential in memory, instead of striding down B's columns.
        for i in 0..n {
            let out_row = &mut out[i * k..(i + 1) * k];
            for p in 0..m {
                let a_ip = a[self.offset + i * as0 + p * as1];
                let b_base = other.offset + p * bs0;
                if bs1 == 1 {
                    // B's row is contiguous: slice loop, vectorises.
                    let b_row = &b[b_base..b_base + k];
                    for (o, &bv) in out_row.iter_mut().zip(b_row) {
                        *o += a_ip * bv;
                    }
                } else {
                    // B is a view (e.g. transposed): step by its stride.
                    for (j, o) in out_row.iter_mut().enumerate() {
                        *o += a_ip * b[b_base + j * bs1];
                    }
                }
            }
        }

        Self::new(out, vec![n, k])
    }
    
    /// Sums every element into a 0-d (scalar) tensor with shape [].
    pub fn sum(&self) -> Self{
        let n = self.numel();

        let total: f32 = if self.is_contiguous() {
            // Fast path: one flat slice.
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
            // Strided path: same odometer as zip_with, one input.
            let ndim = self.shape.len();
            let mut idx = vec![0usize; ndim];
            let mut p = self.offset;
            let mut acc = 0.0;
            for _ in 0..n {
                acc += self.data[p];
                let mut d = ndim;
                while d > 0 {
                    d -= 1;
                    idx[d] += 1;
                    p += self.strides[d];
                    if idx[d] < self.shape[d] {
                        break;
                    }
                    p -= self.strides[d] * self.shape[d];
                    idx[d] = 0;
                }
            }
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



impl PartialEq for Tensor{
    /// Logical equality: same shape and same elements in row-major order,
    /// regardless of memory layout (views compare equal to their copies).
    fn eq(&self, other: &Tensor) -> bool{
        if self.shape != other.shape {
            return false;
        }
        // Same buffer, same view: skip the element walk.
        if Rc::ptr_eq(&self.data, &other.data)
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
