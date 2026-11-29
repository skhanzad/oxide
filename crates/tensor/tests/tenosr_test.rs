
use tensor::net::ds::{Tensor};

#[test]
#[cfg(test)]

fn add_contiguous() {
    let a = Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]);
    let b = Tensor::new(vec![10., 20., 30., 40.], vec![2, 2]);
    assert_eq!(a.add(&b).to_vec(), vec![11., 22., 33., 44.]);
}

#[test]
#[cfg(test)]

fn add_transposed_view() {
    // a = [[1,2,3],[4,5,6]], a^T = [[1,4],[2,5],[3,6]]
    let a = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).transpose();
    let b = Tensor::zeros(&[3, 2]);
    let c = a.add(&b);
    assert_eq!(c.shape(), &[3, 2]);
    assert_eq!(c.to_vec(), vec![1., 4., 2., 5., 3., 6.]);
}

#[test]
#[cfg(test)]
fn sum_contiguous_and_view() {
    let a = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
    let s = a.sum();
    assert_eq!(s.shape(), &[] as &[usize]);
    assert_eq!(s.to_vec(), vec![21.]);
    assert_eq!(a.transpose().sum().to_vec(), vec![21.]);
}
#[test]
fn matmul_basic_and_views() {
    // [[1,2,3],[4,5,6]] x [[7,8],[9,10],[11,12]] = [[58,64],[139,154]]
    let a = Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]);
    let b = Tensor::new(vec![7., 8., 9., 10., 11., 12.], vec![3, 2]);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.to_vec(), vec![58., 64., 139., 154.]);

    // B as a transposed (non-contiguous) view
    let bt = Tensor::new(vec![7., 9., 11., 8., 10., 12.], vec![2, 3]).transpose();
    assert_eq!(a.matmul(&bt).to_vec(), vec![58., 64., 139., 154.]);

    // A as a transposed view
    let at = Tensor::new(vec![1., 4., 2., 5., 3., 6.], vec![3, 2]).transpose();
    assert_eq!(at.matmul(&b).to_vec(), vec![58., 64., 139., 154.]);
}

#[test]
fn map_contiguous_and_view() {
    let a = Tensor::new(vec![-1., 2., -3., 4., -5., 6.], vec![2, 3]);
    let relu = |x: f32| x.max(0.);
    assert_eq!(a.map(relu).to_vec(), vec![0., 2., 0., 4., 0., 6.]);

    let t = a.transpose().map(relu);
    assert_eq!(t.shape(), &[3, 2]);
    assert_eq!(t.to_vec(), vec![0., 4., 2., 0., 0., 6.]);
}
