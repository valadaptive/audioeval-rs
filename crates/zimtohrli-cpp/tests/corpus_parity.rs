//! End-to-end parity checks over the two reference/degraded pairs in
//! `test_corpus`.
//!
//! Run with:
//!
//!   cargo test -p zimtohrli-cpp --test corpus_parity -- --nocapture

use std::path::{Path, PathBuf};

use audioeval_zimtohrli::Zimtohrli;
use zimtohrli_cpp::CppZimtohrli;

const SAMPLE_RATE: usize = 48_000;
const DISTANCE_TOLERANCE: f32 = 1e-5;

fn corpus_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test_corpus")
        .join(name)
}

fn load(path: &Path) -> Vec<Vec<f32>> {
    audio_io::read_audio_file(path, SAMPLE_RATE)
        .unwrap_or_else(|error| panic!("failed to load {}: {error:#}", path.display()))
        .channels
}

/// Scores every channel and combines channel distances with the same RMS
/// aggregation used by the Zimtohrli CLI.
fn assert_pair(reference_name: &str, degraded_name: &str) {
    let reference = load(&corpus_path(reference_name));
    let degraded = load(&corpus_path(degraded_name));
    assert_eq!(
        reference.len(),
        degraded.len(),
        "channel count differs for {reference_name} and {degraded_name}"
    );

    let rust = Zimtohrli::default();
    let cpp = CppZimtohrli::default();
    let mut rust_sum_of_squares = 0.0f64;
    let mut cpp_sum_of_squares = 0.0f64;
    let mut max_channel_difference = 0.0f32;

    for (channel, (reference, degraded)) in reference.iter().zip(&degraded).enumerate() {
        let rust_distance =
            rust.distance(&mut rust.analyze(reference), &mut rust.analyze(degraded));
        let cpp_distance = cpp.distance(&mut cpp.analyze(reference), &mut cpp.analyze(degraded));

        println!(
            "{degraded_name} ch{channel}: rust = {rust_distance:.9}, cpp = {cpp_distance:.9}, diff = {:.3e}",
            (rust_distance - cpp_distance).abs()
        );
        max_channel_difference = max_channel_difference.max((rust_distance - cpp_distance).abs());
        rust_sum_of_squares += f64::from(rust_distance).powi(2);
        cpp_sum_of_squares += f64::from(cpp_distance).powi(2);
    }

    let channels = reference.len() as f64;
    let rust_score = (rust_sum_of_squares / channels).sqrt() as f32;
    let cpp_score = (cpp_sum_of_squares / channels).sqrt() as f32;
    println!(
        "{reference_name} vs {degraded_name}: rust = {rust_score:.9}, cpp = {cpp_score:.9}, diff = {:.3e}",
        (rust_score - cpp_score).abs()
    );
    let score_difference = (rust_score - cpp_score).abs();
    assert!(
        score_difference <= DISTANCE_TOLERANCE && max_channel_difference <= DISTANCE_TOLERANCE,
        "distance mismatch: aggregate diff = {score_difference:e}, max channel diff = {max_channel_difference:e}"
    );
}

#[test]
fn ravel_opus_matches_cpp() {
    assert_pair("ravel48_stereo.wav", "ravel48_stereo_128kbps_opus.wav");
}

#[test]
fn transcoded_speech_matches_cpp() {
    assert_pair("CA01_01.wav", "transcoded_CA01_01.wav");
}
