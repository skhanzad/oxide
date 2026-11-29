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
        let mut data: Vec<f32> = vec![0.; Self::numel_of(&shape)];
        data.fill_with(|| rand::random());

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
    

    
}


impl Tensor{
    // access
    pub fn get(&self, idx: &[usize]) -> f32 {todo!()}// uses strides to find the offset
    
    fn numel_of(shape: &[usize]) -> usize{
        shape.iter().product()
    }

    fn _strides(shape: &[usize]) -> Vec<usize>{
        let mut strides: Vec<usize> = vec![1; shape.len()];
        for i in (0 ..  shape.len() - 1).rev() {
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

    fn is_contiguous(&self) -> bool {
        self.strides == Self::_strides(&self.shape)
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
    pub fn matmul(&self, other: &Tensor) -> Self{todo!()}
    
    pub fn sum(&self) -> Self{
        todo!()
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self{todo!()} // for activations
}



impl PartialEq for Tensor{
    fn eq(&self, other: &Tensor) -> bool{
        if self.data == other.data && self.shape == other.shape 
         && self.strides == other.strides && self.offset == other.offset{
            true
        }else{
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_contiguous() {
        let a = Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]);
        let b = Tensor::new(vec![10., 20., 30., 40.], vec![2, 2]);
        assert_eq!(*a.add(&b).data, vec![11., 22., 33., 44.]);
    }

    #[test]
    fn add_transposed_view() {
        // a = [[1,2,3],[4,5,6]], a^T = [[1,4],[2,5],[3,6]]
        let a = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).transpose();
        let b = Tensor::zeros(&[3, 2]);
        let c = a.add(&b);
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(*c.data, vec![1., 4., 2., 5., 3., 6.]);
    }
}
