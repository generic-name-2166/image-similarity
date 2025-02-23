use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Bencher, Criterion};
use image::{DynamicImage, GrayImage, ImageBuffer, Rgba};

use core_package::{calculate_ccoeff, calculate_ccoeff_norm, CvLibrary};

const SIGNAL: &[u8] = include_bytes!("../examples/source.data");
const TEMPLATE: &[u8] = include_bytes!("../examples/template.data");

fn signal() -> GrayImage {
    GrayImage::from_vec(2160, 1080, SIGNAL.to_owned()).unwrap()
}

fn template() -> GrayImage {
    GrayImage::from_vec(333, 239, TEMPLATE.to_owned()).unwrap()
}

fn criterion_benchmark(c: &mut Criterion) {
    let dummy: ImageBuffer<Rgba<u8>, Vec<u8>> =
        image::open("examples/source.png").unwrap().into_rgba8();
    let library: CvLibrary = CvLibrary::new();

    let mut grayscale = c.benchmark_group("grayscale");
    grayscale.bench_function("imageproc into_luma8", |b: &mut Bencher<'_>| {
        b.iter(|| DynamicImage::ImageRgba8(black_box(dummy.clone())).into_luma8())
    });
    grayscale.bench_function("convert_luma8_gpu", |b: &mut Bencher<'_>| {
        b.iter(|| library.convert_luma8_gpu(black_box(dummy.clone())))
    });
    grayscale.bench_function("convert_luma8_ocl", |b: &mut Bencher<'_>| {
        b.iter(|| library.convert_luma8_ocl(black_box(&dummy)))
    });
    grayscale.finish();

    let signal: GrayImage = signal();
    let mut ccoeff = c.benchmark_group("ccoeff");
    ccoeff.bench_function("ccoeff", |b| {
        b.iter(|| calculate_ccoeff(black_box(&signal), black_box(&signal)))
    });
    ccoeff.bench_function("normalized", |b| {
        b.iter(|| calculate_ccoeff_norm(black_box(&signal), black_box(&signal)))
    });
    ccoeff.bench_function("gpu", |b| {
        b.iter(|| library.match_template(black_box(signal.clone()), black_box(template())));
    });
    ccoeff.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default();
    targets = criterion_benchmark
);
criterion_main!(benches);
