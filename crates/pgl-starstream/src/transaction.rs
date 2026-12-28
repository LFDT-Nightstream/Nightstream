use protogalattice::CompressedReject;

/// Rejection of a native Starstream lane order or its joint argument.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransactionReject {
    /// The zero-based WASM position repeats an earlier coroutine.
    Coroutine { run: usize },
    /// The compressed argument failed verification.
    Proof(CompressedReject),
}
