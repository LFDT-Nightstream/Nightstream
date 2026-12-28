//! Trusted application rows, witness layout and program ROM for circuit registration.

use std::ops::Range;

use protogalattice::{Fq, MemoryGeometry};

/// An affine form over a run's variables, `constant + Σ coeff · z[var]`: its terms sorted by
/// variable, each variable once, no coefficient zero.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Form {
    pub terms: Vec<(u32, Fq)>,
    pub constant: Fq,
}

impl Form {
    /// The form of `terms` in any order, repeats summed and zeros dropped.
    pub fn new(mut terms: Vec<(u32, Fq)>, constant: Fq) -> Form {
        terms.sort_unstable_by_key(|&(v, _)| v);
        terms.dedup_by(|a, b| {
            if a.0 != b.0 { return false }
            b.1 += a.1;
            true
        });
        terms.retain(|&(_, c)| c != Fq::ZERO);
        Form { terms, constant }
    }

    /// The constant form `c`.
    pub fn constant(c: Fq) -> Form {
        Form { terms: Vec::new(), constant: c }
    }

    /// `z[v]`.
    pub fn var(v: u32) -> Form {
        Form { terms: vec![(v, Fq::ONE)], constant: Fq::ZERO }
    }

    /// Does it read no variable?
    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    /// `self + k · other`.
    pub fn add_scaled(&self, k: Fq, other: &Form) -> Form {
        let terms = self.terms.iter().copied().chain(other.terms.iter().map(|&(v, c)| (v, k * c))).collect();
        Form::new(terms, self.constant + k * other.constant)
    }

    /// `k · self`.
    pub fn scaled(&self, k: Fq) -> Form {
        Form::default().add_scaled(k, self)
    }

    /// When the form is `α + β·z[x]` with `β ≠ 0`: `(x, α, β)`.
    pub fn single(&self) -> Option<(u32, Fq, Fq)> {
        match self.terms[..] {
            [(x, beta)] => Some((x, self.constant, beta)),
            _ => None,
        }
    }

    /// When the form is exactly `z[x]`: `x`.
    pub fn as_var(&self) -> Option<u32> {
        self.single().filter(|&(_, alpha, beta)| alpha == Fq::ZERO && beta == Fq::ONE).map(|(x, ..)| x)
    }
}

/// A row `(A·z + a0)·(B·z + b0) = C·z + c0` of a run's R1CS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct R1csRow {
    pub a: Form,
    pub b: Form,
    pub c: Form,
}

/// A trusted program template. Each native execution supplies its own
/// initial state, RAM and witness rows through [`crate::live::application::Execution`].
#[derive(Clone, Debug)]
pub struct Run {
    pub name: String,
    pub circuit_rows: usize,
    pub variables: usize,
    /// The `Application rows` phase, in order.
    pub rows: Vec<R1csRow>,
    /// The application's state words in and out (`app_in`, `app_out`) and private words
    /// (`app_aux`), and the operation slots' words (`op_slots`), as variables.
    pub app_in: Range<u32>,
    pub app_out: Range<u32>,
    pub app_aux: Range<u32>,
    pub op_slots: Range<u32>,
    /// Each state word's name, Starstream's carried column in the continuity links' order: the
    /// next step's column's family without `_BEFORE`, then `[i]` in a family of several words, so
    /// `COL_COMM_CHAIN[0]` or `COL_TX_PHASE`.
    pub state: Vec<String>,
    /// For each variable, whether it is an application private word whose column family the
    /// application declares `Boolean`.
    pub declared_boolean: Vec<bool>,
    /// The memory's geometry, and an operation slot's words and its fields' first words: `pad`,
    /// `is_write`, `is_ram`, the address, the read value, the written value, the read stamp and the
    /// difference.
    pub geometry: MemoryGeometry,
    pub op_words: usize,
    pub op_fields: [usize; 8],
    pub rom: Vec<u32>,
}
