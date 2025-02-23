#[cfg(test)]
mod test {
    use realfft::{num_complex::Complex, RealFftPlanner};

    #[test]
    fn test_cpu() {
        let mut signal_input: Vec<f32> = vec![0.0, 100.0, 200.0, 300.0];
        let mut template_input: Vec<f32> = vec![0.0, 100.0, 200.0, 300.0];

        let mut planner: RealFftPlanner<f32> = RealFftPlanner::new();
        let fft = planner.plan_fft_forward(signal_input.len());

        let mut signal_output: Vec<Complex<f32>> = fft.make_output_vec();
        let mut template_output: Vec<Complex<f32>> = fft.make_output_vec();

        fft.process(&mut signal_input, &mut signal_output).unwrap();
        fft.process(&mut template_input, &mut template_output)
            .unwrap();

        let mut product_input: Vec<Complex<f32>> = signal_output
            .into_iter()
            .zip(template_output.into_iter())
            .map(|(a, b)| a * b)
            .collect();

        let ifft = planner.plan_fft_inverse(dbg!(product_input.len()));
        let mut product_output: Vec<f32> = ifft.make_output_vec();

        ifft.process(dbg!(&mut product_input), &mut product_output)
            .unwrap();

        assert_eq!(product_output, vec![0.0, 10_000.0, 40_000.0, 90_000.0],);
    }
}
