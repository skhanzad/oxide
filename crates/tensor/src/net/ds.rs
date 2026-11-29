use std::{fmt::{Debug}};
use rand::{Rng, RngExt};

#[derive(Debug)]
pub struct Tensor {
    data: Vec<f32>,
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
            data,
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
    pub fn reshape(&self, shape: &[usize]) -> Self{todo!()}
    pub fn transpose(&self) -> Self{todo!()}
    
}
    
impl Tensor{
    // math
    pub fn add(&self, other: &Tensor) -> Self{todo!()}
    pub fn mul(&self, other: &Tensor) -> Self{todo!()} // elementwise
    pub fn matmul(&self, other: &Tensor) -> Self{todo!()}
    pub fn sum(&self) -> Self{todo!()}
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
