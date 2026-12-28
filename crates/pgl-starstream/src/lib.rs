//! # Starstream execution adapter
//!
//! Register trusted application templates, then pass native captures to
//! [`live::TransactionRun::push`]. [`live::TransactionVerifier`] checks the
//! ordered execution proof against independently supplied starts. The
//! Starstream ledger authenticates programs, coroutine identities, terminal
//! states and transaction commitments. The caller must enforce those checks
//! before accepting a transaction.
//!
//! Supply only public traces, inputs and memory images. The ordered prover
//! uses data-dependent memory accesses and sorting.

pub mod convert;
pub mod export;
pub mod live;
pub mod transaction;

pub use convert::ConvertError;
pub use export::{Form, R1csRow, Run};
pub use live::{Fq, MemoryGeometry, OpSlot};
pub use transaction::TransactionReject;
