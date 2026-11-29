//! GPU tests: every op is checked against the CPU result.
//! Run with `cargo test -p tensor --features cuda`.
#![cfg(feature = "cuda")]

use tensor::ds::{Device, Tensor};

const GPU: Device = Device::Cuda(0);

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * (1.0 + y.abs()), "index {i}: {x} vs {y}");
    }
}

#[test]
fn roundtrip() {
    let t = Tensor::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
    let g = t.to(GPU);
    assert_eq!(g.device(), GPU);
    assert_eq!(g.to_cpu().device(), Device::Cpu);
    assert_eq!(g.to_vec(), t.to_vec());
    assert_eq!(g.get(&[1, 2]), 6.0);
    assert_eq!(g, t);
}

#[test]
fn transposed_view_downloads_in_logical_order() {
    let t = Tensor::new((0..6).map(|x| x as f32).collect(), vec![2, 3]);
    assert_eq!(t.to(GPU).transpose().to_vec(), t.transpose().to_vec());
}

#[test]
fn elementwise_matches_cpu() {
    let a = Tensor::<f32>::randn(&[37, 53]);
    let b = Tensor::<f32>::randn(&[37, 53]);
    let (ga, gb) = (a.to(GPU), b.to(GPU));
    assert_eq!(ga.add(&gb).to_vec(), a.add(&b).to_vec());
    assert_eq!(ga.sub(&gb).to_vec(), a.sub(&b).to_vec());
    assert_eq!(ga.mul(&gb).to_vec(), a.mul(&b).to_vec());
}

#[test]
fn elementwise_on_views_and_ints() {
    let a = Tensor::new((0..12).collect::<Vec<i32>>(), vec![3, 4]);
    let b = Tensor::new((0..12).map(|x| x * 10).collect::<Vec<i32>>(), vec![4, 3]);
    let want = a.add(&b.transpose());
    assert_eq!(a.to(GPU).add(&b.to(GPU).transpose()).to_vec(), want.to_vec());
}

#[test]
fn matmul_matches_cpu() {
    for &(n, m, k) in &[(1, 1, 1), (3, 5, 2), (64, 128, 33), (257, 300, 129)] {
        let a = Tensor::<f32>::randn(&[n, m]);
        let b = Tensor::<f32>::randn(&[m, k]);
        let g = a.to(GPU).matmul(&b.to(GPU));
        assert_eq!(g.shape(), &[n, k]);
        close(&g.to_vec(), &a.matmul(&b).to_vec(), 1e-4);
    }
}

#[test]
fn matmul_transposed_and_f64() {
    let a = Tensor::<f64>::randn(&[40, 30]);
    let b = Tensor::<f64>::randn(&[40, 20]);
    let want = a.transpose().matmul(&b).to_vec();
    let got = a.to(GPU).transpose().matmul(&b.to(GPU)).to_vec();
    for (x, y) in got.iter().zip(&want) {
        assert!((x - y).abs() < 1e-9);
    }
}

#[test]
fn sum_matches_cpu() {
    for &n in &[1usize, 511, 512, 513, 100_000] {
        let a = Tensor::<f32>::randn(&[n]);
        let g = a.to(GPU).sum();
        assert_eq!(g.shape(), &[] as &[usize]);
        close(&g.to_vec(), &a.sum().to_vec(), 1e-3);
    }
    let i = Tensor::new((1..=1000).collect::<Vec<i64>>(), vec![1000]);
    assert_eq!(i.to(GPU).sum().to_vec(), vec![500500]);
}

#[test]
fn add_assign_on_gpu() {
    let mut a = Tensor::<f32>::ones(&[4]).to(GPU);
    a.add_assign(&Tensor::<f32>::ones(&[4]).to(GPU));
    assert_eq!(a.device(), GPU);
    assert_eq!(a.to_vec(), vec![2.0; 4]);
}

#[test]
#[should_panic(expected = "different devices")]
fn mixing_devices_panics() {
    let a = Tensor::<f32>::ones(&[2]);
    a.add(&a.to(GPU));
}

#[test]
#[should_panic(expected = "only runs on the CPU")]
fn closure_ops_panic_on_gpu() {
    Tensor::<f32>::ones(&[2]).to(GPU).map(|x| x * 2.0);
}
