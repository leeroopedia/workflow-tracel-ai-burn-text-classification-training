//! Training orchestration for text classification.
//!
//! Configures the experiment (transformer architecture, optimizer, scheduler),
//! builds data loaders, sets up metrics, runs [`SupervisedTraining`], and
//! saves the trained model with [`CompactRecorder`].

use crate::{
    data::{BertCasedTokenizer, TextClassificationBatcher, TextClassificationDataset, Tokenizer},
    model::TextClassificationModelConfig,
};
use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::transform::SamplerDataset},
    lr_scheduler::noam::NoamLrSchedulerConfig,
    nn::{attention::SeqLengthOption, transformer::TransformerEncoderConfig},
    optim::AdamConfig,
    prelude::*,
    record::{CompactRecorder, Recorder},
    tensor::backend::AutodiffBackend,
    train::{
        Learner, MultiDeviceOptim, SupervisedTraining,
        metric::{
            AccuracyMetric, CudaMetric, IterationSpeedMetric, LearningRateMetric, LossMetric,
        },
    },
};
use std::sync::Arc;

/// Experiment configuration capturing all hyperparameters.
#[derive(Config, Debug)]
pub struct ExperimentConfig {
    /// Transformer encoder architecture parameters.
    pub transformer: TransformerEncoderConfig,
    /// Adam optimizer configuration.
    pub optimizer: AdamConfig,
    /// Maximum sequence length for tokenized text.
    #[config(default = "SeqLengthOption::Fixed(256)")]
    pub seq_length: SeqLengthOption,
    /// Number of samples per training batch.
    #[config(default = 8)]
    pub batch_size: usize,
    /// Number of training epochs.
    #[config(default = 5)]
    pub num_epochs: usize,
}

/// Run the full training pipeline.
///
/// # Arguments
///
/// * `devices` - Compute devices for training (supports multi-GPU).
/// * `dataset_train` - Training split of the dataset.
/// * `dataset_test` - Test/validation split of the dataset.
/// * `config` - Experiment hyperparameters.
/// * `artifact_dir` - Directory where model weights and config are saved.
pub fn train<B: AutodiffBackend, D: TextClassificationDataset + 'static>(
    devices: Vec<B::Device>,
    dataset_train: D,
    dataset_test: D,
    config: ExperimentConfig,
    artifact_dir: &str,
) {
    // Initialize tokenizer
    let tokenizer = Arc::new(BertCasedTokenizer::default());

    // Initialize batcher
    let batcher = TextClassificationBatcher::new(tokenizer.clone(), config.seq_length);

    // Initialize model
    let model = TextClassificationModelConfig::new(
        config.transformer.clone(),
        D::num_classes(),
        tokenizer.vocab_size(),
        config.seq_length,
    )
    .init::<B>(&devices[0]);

    // Build data loaders with sampling
    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .num_workers(1)
        .build(SamplerDataset::new(dataset_train, 50_000));
    let dataloader_test = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .num_workers(1)
        .build(SamplerDataset::new(dataset_test, 5_000));

    // Initialize optimizer and learning rate scheduler
    let optim = config.optimizer.init();
    let lr_scheduler = NoamLrSchedulerConfig::new(1e-2)
        .with_warmup_steps(1000)
        .with_model_size(config.transformer.d_model)
        .init()
        .unwrap();

    // Build and configure the supervised training pipeline
    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train(CudaMetric::new())
        .metric_valid(CudaMetric::new())
        .metric_train(IterationSpeedMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LearningRateMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .num_epochs(config.num_epochs)
        .summary()
        .with_training_strategy(burn::train::TrainingStrategy::MultiDevice(
            devices,
            MultiDeviceOptim::OptimSharded,
        ));

    // Train the model
    let result = training.launch(Learner::new(model, optim, lr_scheduler));

    // Save configuration and trained weights
    config.save(format!("{artifact_dir}/config.json")).unwrap();
    CompactRecorder::new()
        .record(
            result.model.into_record(),
            format!("{artifact_dir}/model").into(),
        )
        .unwrap();
}
