//! Inference pipeline for text classification.
//!
//! Loads a trained model and its experiment configuration from disk, tokenizes
//! input text samples, runs the model's inference path, and prints predicted
//! class labels with their softmax probabilities.

use crate::{
    data::{BertCasedTokenizer, TextClassificationBatcher, TextClassificationDataset, Tokenizer},
    model::TextClassificationModelConfig,
    training::ExperimentConfig,
};
use burn::{
    data::dataloader::batcher::Batcher,
    prelude::*,
    record::{CompactRecorder, Recorder},
};
use std::sync::Arc;

/// Run inference on a list of text samples.
///
/// # Arguments
///
/// * `device` - Compute device for inference.
/// * `artifact_dir` - Directory containing the saved model and config.
/// * `samples` - Raw text strings to classify.
pub fn infer<B: Backend, D: TextClassificationDataset + 'static>(
    device: B::Device,
    artifact_dir: &str,
    samples: Vec<String>,
) {
    // Load experiment configuration
    let config = ExperimentConfig::load(format!("{artifact_dir}/config.json").as_str())
        .expect("Config file present");

    // Initialize tokenizer
    let tokenizer = Arc::new(BertCasedTokenizer::default());
    let n_classes = D::num_classes();

    // Initialize batcher
    let batcher = Arc::new(TextClassificationBatcher::new(
        tokenizer.clone(),
        config.seq_length,
    ));

    // Load pre-trained model weights
    println!("Loading weights ...");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model weights");

    // Create model and load weights
    println!("Creating model ...");
    let model = TextClassificationModelConfig::new(
        config.transformer,
        n_classes,
        tokenizer.vocab_size(),
        config.seq_length,
    )
    .init::<B>(&device)
    .load_record(record);

    // Run inference
    println!("Running inference ...");
    let item = batcher.batch(samples.clone(), &device);
    let predictions = model.infer(item);

    // Print predictions
    for (i, text) in samples.into_iter().enumerate() {
        #[allow(clippy::single_range_in_vec_init)]
        let prediction = predictions.clone().slice([i..i + 1]);
        let logits = prediction.to_data();
        let class_index = prediction.argmax(1).squeeze_dim::<1>(1).into_scalar();
        let class = D::class_name(class_index.elem::<i32>() as usize);

        println!(
            "\n=== Item {i} ===\n- Text: {text}\n- Logits: {logits}\n- Prediction: \
             {class}\n================"
        );
    }
}
