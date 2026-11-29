
use tensor::net::ds::{Tensor};

#[test]
fn construct_new(){
    let data: Vec<f32> = vec![2.; 10];
    let shape: Vec<usize> = vec![5, 2];
    let t: Tensor = Tensor::new(data, shape);


    t.print();
}