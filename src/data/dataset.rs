//! Dataset definitions for text classification tasks.
//!
//! Provides the [`TextClassificationDataset`] trait and concrete implementations
//! for AG News (4-class news categorization) and DB Pedia (14-class topic
//! classification). Datasets are loaded from HuggingFace and cached locally
//! as SQLite databases.

use burn::data::dataset::{Dataset, SqliteDataset, source::huggingface::HuggingfaceDatasetLoader};

/// A single text classification sample.
#[derive(new, Clone, Debug)]
pub struct TextClassificationItem {
    pub text: String,
    pub label: usize,
}

/// Trait that all text classification datasets must implement.
pub trait TextClassificationDataset: Dataset<TextClassificationItem> {
    /// Number of unique classes in the dataset.
    fn num_classes() -> usize;

    /// Human-readable name for a given class label.
    fn class_name(label: usize) -> String;
}

// ---------------------------------------------------------------------------
// AG News dataset (4 classes: World, Sports, Business, Technology)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AgNewsItem {
    pub text: String,
    pub label: usize,
}

/// The AG News dataset for news article classification.
///
/// Contains ~120 000 training and ~7 600 test samples across four categories:
/// World, Sports, Business, and Technology.
pub struct AgNewsDataset {
    dataset: SqliteDataset<AgNewsItem>,
}

impl Dataset<TextClassificationItem> for AgNewsDataset {
    fn get(&self, index: usize) -> Option<TextClassificationItem> {
        self.dataset
            .get(index)
            .map(|item| TextClassificationItem::new(item.text, item.label))
    }

    fn len(&self) -> usize {
        self.dataset.len()
    }
}

impl AgNewsDataset {
    pub fn train() -> Self {
        Self::new("train")
    }

    pub fn test() -> Self {
        Self::new("test")
    }

    pub fn new(split: &str) -> Self {
        let dataset: SqliteDataset<AgNewsItem> = HuggingfaceDatasetLoader::new("ag_news")
            .dataset(split)
            .unwrap();
        Self { dataset }
    }
}

impl TextClassificationDataset for AgNewsDataset {
    fn num_classes() -> usize {
        4
    }

    fn class_name(label: usize) -> String {
        match label {
            0 => "World",
            1 => "Sports",
            2 => "Business",
            3 => "Technology",
            _ => panic!("invalid AG News class label: {label}"),
        }
        .to_string()
    }
}

// ---------------------------------------------------------------------------
// DB Pedia dataset (14 classes)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DbPediaItem {
    pub title: String,
    pub content: String,
    pub label: usize,
}

/// The DB Pedia dataset for topic classification.
///
/// Contains ~560 000 training and ~70 000 test samples across 14 categories.
pub struct DbPediaDataset {
    dataset: SqliteDataset<DbPediaItem>,
}

impl Dataset<TextClassificationItem> for DbPediaDataset {
    fn get(&self, index: usize) -> Option<TextClassificationItem> {
        self.dataset.get(index).map(|item| {
            TextClassificationItem::new(
                format!("Title: {} - Content: {}", item.title, item.content),
                item.label,
            )
        })
    }

    fn len(&self) -> usize {
        self.dataset.len()
    }
}

impl DbPediaDataset {
    pub fn train() -> Self {
        Self::new("train")
    }

    pub fn test() -> Self {
        Self::new("test")
    }

    pub fn new(split: &str) -> Self {
        let dataset: SqliteDataset<DbPediaItem> = HuggingfaceDatasetLoader::new("dbpedia_14")
            .dataset(split)
            .unwrap();
        Self { dataset }
    }
}

impl TextClassificationDataset for DbPediaDataset {
    fn num_classes() -> usize {
        14
    }

    fn class_name(label: usize) -> String {
        match label {
            0 => "Company",
            1 => "EducationalInstitution",
            2 => "Artist",
            3 => "Athlete",
            4 => "OfficeHolder",
            5 => "MeanOfTransportation",
            6 => "Building",
            7 => "NaturalPlace",
            8 => "Village",
            9 => "Animal",
            10 => "Plant",
            11 => "Album",
            12 => "Film",
            13 => "WrittenWork",
            _ => panic!("invalid DB Pedia class label: {label}"),
        }
        .to_string()
    }
}
