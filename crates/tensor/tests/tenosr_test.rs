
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

fn naive_matmul(a: &[f32], b: &[f32], n: usize, m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    for i in 0..n {
        for j in 0..k {
            let mut s = 0.0;
            for p in 0..m {
                s += a[i * m + p] * b[p * k + j];
            }
            out[i * k + j] = s;
        }
    }
    out
}

#[test]
fn matmul_large_parallel_and_tiled() {
    // Sizes cross the tile (256) and row-block (8) boundaries and the parallel threshold.
    let (n, m, k) = (77, 300, 270);
    let a = Tensor::randn(&[n, m]);
    let b = Tensor::randn(&[m, k]);
    let want = naive_matmul(&a.to_vec(), &b.to_vec(), n, m, k);
    let got = a.matmul(&b).to_vec();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-3, "{g} vs {w}");
    }
    // Transposed B goes through the copy-to-contiguous path.
    let bt = Tensor::new(b.transpose().to_vec(), vec![k, m]).transpose();
    let got_t = a.matmul(&bt).to_vec();
    for (g, w) in got_t.iter().zip(&want) {
        assert!((g - w).abs() < 1e-3, "{g} vs {w}");
    }
}

#[test]
fn strided_walk_3d() {
    // 3-D tensor reversed by transpose: element [i][j][l] of t = a[l][j][i]
    let a = Tensor::new((0..24).map(|x| x as f32).collect(), vec![2, 3, 4]);
    let t = a.transpose();
    assert_eq!(t.shape(), &[4, 3, 2]);
    let v = t.to_vec();
    for i in 0..4 { for j in 0..3 { for l in 0..2 {
        assert_eq!(v[i * 6 + j * 2 + l], a.get(&[l, j, i]));
        assert_eq!(t.get(&[i, j, l]), a.get(&[l, j, i]));
    }}}
    assert_eq!(t.sum().to_vec(), vec![276.]);
    assert_eq!(t.add(&t).to_vec(), v.iter().map(|x| 2. * x).collect::<Vec<_>>());
}

#[test]
fn inplace_ops_copy_on_write() {
    let a = Tensor::new(vec![1., 2., 3., 4.], vec![2, 2]);
    let mut b = a.reshape(&[2, 2]); // shares a's buffer
    b.add_assign(&Tensor::ones(&[2, 2]));
    assert_eq!(b.to_vec(), vec![2., 3., 4., 5.]);
    assert_eq!(a.to_vec(), vec![1., 2., 3., 4.]); // untouched

    let mut t = a.transpose(); // view -> materialised on write
    t.mul_assign(&a.transpose());
    assert_eq!(t.to_vec(), vec![1., 9., 4., 16.]);
    t.map_inplace(|x| x - 1.);
    assert_eq!(t.to_vec(), vec![0., 8., 3., 15.]);
    assert_eq!(a.to_vec(), vec![1., 2., 3., 4.]);
}

#[test]
fn generic_element_types() {
    // integers: exact arithmetic
    let a: Tensor<i32> = Tensor::new(vec![1, 2, 3, 4, 5, 6], vec![2, 3]);
    let b: Tensor<i32> = Tensor::new(vec![7, 8, 9, 10, 11, 12], vec![3, 2]);
    assert_eq!(a.matmul(&b).to_vec(), vec![58, 64, 139, 154]);
    assert_eq!(a.transpose().sum().to_vec(), vec![21]);
    assert_eq!(Tensor::<u8>::ones(&[2, 2]).add(&Tensor::ones(&[2, 2])).to_vec(), vec![2; 4]);

    // f64 + randn
    let r = Tensor::<f64>::randn(&[1000]);
    let mean = r.sum().to_vec()[0] / 1000.0;
    assert!(mean.abs() < 0.2, "mean {mean}");

    // map changes element type (cast / predicate)
    let f: Tensor<f64> = a.map(|x| x as f64 * 0.5);
    assert_eq!(f.to_vec(), vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
    let mask: Tensor<bool> = a.transpose().map(|x| x % 2 == 0);
    assert_eq!(mask.to_vec(), vec![false, true, true, false, false, true]);
    assert_eq!(mask.shape(), &[3, 2]);
}
