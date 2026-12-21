//! # Starstream transaction proving
//!
//! [`live::CreateContext::prove_public`] folds each public application and its ordered
//! memory accesses together under DR-038. The proof includes each final RAM image.
//! [`live::CreateVerifier`] reconstructs the lane statements from trusted circuit templates,
//! authenticated programs, initial states and terminal openings.
//!
//! What it is not:
//!
//! - **The rows are not proved.** No Lean theorem states that the rewritten rows mean SuperNeo's,
//!   though each is a `Row` builder of `Implementation/Circuits/Rows/Rows.lean` with its meaning
//!   lemma (the table in [`convert`]).
//! - **Starstream's checks across the runs are the application's** and stay in Rust
//!   ([`transaction`]). Its width-12 Poseidon2 and its record layout are ported from its code and
//!   checked against its commitments, not proved.

pub mod convert;
pub mod export;
pub mod live;
pub mod transaction;

pub use convert::ConvertError;
pub use export::{Form, R1csRow, ReadError, Run, RunEntry, Statement, Transaction};
pub use live::{Fq, MemoryGeometry, OpSlot};
pub use transaction::{Coroutine, EntryCall, InputUtxo, OutputUtxo, TransactionReject, TransactionStatement, prove_transaction, transaction_commitment};
