
use tensor::net::ds::{Tensor};

#[test]
fn construct_new(){
    let data: Vec<f32> = vec![1.; 10];
    let shape: Vec<usize> = vec![5, 2];
    let t: Tensor = Tensor::new(data, shape);

    let t2: Tensor = Tensor::ones(&[5, 2]);

    assert_eq!(
        &t, &t2,
        "Tensor 1 does not equal Tensor 2"
    );


    let t3: Tensor = Tensor::randn(&[10, 3]);

    print!("{:?}", t3);
}