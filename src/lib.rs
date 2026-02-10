//! # Burn Text Classification
//!
//! A transformer-based text classification library built on the
//! [Burn](https://github.com/tracel-ai/burn) deep learning framework.
//!
//! This crate provides a complete pipeline for training and running inference
//! on text classification tasks such as news categorization (AG News) and
//! topic classification (DB Pedia).

#[macro_use]
extern crate derive_new;

pub mod data;
pub mod inference;
pub mod model;
pub mod training;

pub use data::{AgNewsDataset, DbPediaDataset, TextClassificationDataset};
