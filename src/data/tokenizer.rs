//! Tokenizer trait and BERT implementation for text classification.
//!
//! Defines a common [`Tokenizer`] interface and provides [`BertCasedTokenizer`]
//! which uses the pretrained `bert-base-cased` model from HuggingFace.

/// Common interface for all tokenizer implementations.
///
/// The `Send + Sync` bounds allow tokenizers to be shared across threads
/// (e.g., when used inside `Arc` for data loading workers).
#[allow(dead_code)]
pub trait Tokenizer: Send + Sync {
    /// Encode a text string into a sequence of token IDs.
    fn encode(&self, value: &str) -> Vec<usize>;

    /// Decode a sequence of token IDs back into a text string.
    fn decode(&self, tokens: &[usize]) -> String;

    /// Return the vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Return the padding token ID.
    fn pad_token(&self) -> usize;

    /// Return the string representation of the padding token.
    fn pad_token_value(&self) -> String {
        self.decode(&[self.pad_token()])
    }
}

/// A tokenizer using the BERT cased tokenization strategy.
///
/// Downloads and caches the `bert-base-cased` tokenizer from HuggingFace
/// on first use.
pub struct BertCasedTokenizer {
    tokenizer: tokenizers::Tokenizer,
}

impl Default for BertCasedTokenizer {
    fn default() -> Self {
        Self {
            tokenizer: tokenizers::Tokenizer::from_pretrained("bert-base-cased", None).unwrap(),
        }
    }
}

impl Tokenizer for BertCasedTokenizer {
    fn encode(&self, value: &str) -> Vec<usize> {
        let tokens = self.tokenizer.encode(value, true).unwrap();
        tokens.get_ids().iter().map(|t| *t as usize).collect()
    }

    fn decode(&self, tokens: &[usize]) -> String {
        let tokens = tokens.iter().map(|t| *t as u32).collect::<Vec<u32>>();
        self.tokenizer.decode(&tokens, false).unwrap()
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    fn pad_token(&self) -> usize {
        self.tokenizer.token_to_id("[PAD]").unwrap() as usize
    }
}
