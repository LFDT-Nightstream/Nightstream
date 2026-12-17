//! `AppView.env` (`Lifecycle/Nebula/PortApp.lean`) over the wires of `RowExprs.lean`.
//!
//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/nightstream/src/nebula/rows.rs`
//! (Apache-2.0; see `NOTICE`).
//! SPEC.md sections, Lean names and paths in this file are that repository's at that commit.

use crate::FieldOps;
use crate::F;

use super::expr::Expr;
use super::geometry::Geometry;
use super::words::Layout;
use crate::application::Variable;

/// `RowExprs.lean`.
pub(super) struct Sym<'a> {
    geometry: &'a Geometry,
    layout: Layout,
    wires: &'a [Variable],
}

fn c(value: u64) -> Expr {
    Expr::constant(value)
}

fn power_of_two(exponent: usize) -> Expr {
    Expr::Const(F::TWO.exp_u64(exponent as u64))
}

pub(super) fn bit_row(x: Expr) -> Expr {
    x.clone() * (x - c(1))
}

/// `Expr.chunk`.
pub(super) fn chunk(bits: Vec<Expr>) -> Expr {
    let mut bits = bits.into_iter();
    let Some(first) = bits.next() else {
        return c(0);
    };
    bits.enumerate()
        .fold(first, |acc, (k, bit)| acc + power_of_two(k + 1) * bit)
}

impl<'a> Sym<'a> {
    pub(super) fn new(geometry: &'a Geometry, layout: Layout, wires: &'a [Variable]) -> Self {
        Self {
            geometry,
            layout,
            wires,
        }
    }

    /// `MemoryApp.wire`.
    pub(super) fn word(&self, k: usize) -> Expr {
        self.wires
            .get(k)
            .map_or_else(|| c(0), |wire| Expr::Var(*wire))
    }
}

/// The values that an application's rows read (Lean `AppView.env`): its input
/// and output state words, its private words, and each operation slot. Local
/// variable `k` is witness word `Layout::app_var(k)`, so a slot past `B_ops`
/// reads zero, as in Lean. The index sums saturate: an index past the witness
/// reads zero, as a Lean natural number does, and never wraps onto a word.
pub struct View<'a> {
    sym: &'a Sym<'a>,
}

impl<'a> View<'a> {
    pub(super) fn new(sym: &'a Sym<'a>) -> Self {
        Self { sym }
    }

    fn local(&self, k: usize) -> Expr {
        self.sym.word(self.sym.layout.app_var(k))
    }

    fn slot(&self, j: usize, k: usize) -> Expr {
        self.local(self.sym.layout.slot_local(j, k))
    }

    fn slot_bits(&self, j: usize, offset: fn(&Layout, usize) -> usize, count: usize) -> Vec<Expr> {
        (0..count)
            .map(|k| self.slot(j, offset(&self.sym.layout, k)))
            .collect()
    }

    /// Input state word `i`.
    pub fn input(&self, i: usize) -> Expr {
        self.local(i)
    }

    /// Output state word `i`.
    pub fn output(&self, i: usize) -> Expr {
        self.local(self.sym.layout.width().saturating_add(i))
    }

    /// Private word `i`.
    pub fn aux(&self, i: usize) -> Expr {
        self.local((2 * self.sym.layout.width()).saturating_add(i))
    }

    /// The pad bit of operation slot `j`: one for an inactive slot.
    pub fn pad(&self, j: usize) -> Expr {
        self.slot(j, 0)
    }

    pub fn is_write(&self, j: usize) -> Expr {
        self.slot(j, 1)
    }

    pub fn is_ram(&self, j: usize) -> Expr {
        self.slot(j, 2)
    }

    pub(super) fn geometry(&self) -> &Geometry {
        self.sym.geometry
    }

    pub(super) fn addr_bits(&self, j: usize) -> Vec<Expr> {
        self.slot_bits(j, Layout::op_addr, self.sym.geometry.addr_width())
    }

    /// The address of slot `j` from its `μ` bits.
    pub fn addr(&self, j: usize) -> Expr {
        chunk(self.addr_bits(j))
    }

    /// The 32 bits of the value that slot `j` reads, least significant first.
    pub fn vr_bits(&self, j: usize) -> Vec<Expr> {
        self.slot_bits(j, Layout::op_vr, 32)
    }

    /// The value that slot `j` reads.
    pub fn vr(&self, j: usize) -> Expr {
        chunk(self.vr_bits(j))
    }

    /// The value that slot `j` writes.
    pub fn vw(&self, j: usize) -> Expr {
        chunk(self.slot_bits(j, Layout::op_vw, 32))
    }
}
