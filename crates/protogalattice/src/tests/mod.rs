//! In-crate vector tests: the cases that need internals (the recorded patterns, the challenges,
//! a given `F`, a key at a non-step shape). The public-API runs (the honest runs, golden's,
//! the decide rejects) live in `pgl-conformance`, parameterized by backend. The families are
//! `pgl_testvec`'s constants.
//!
//! These tests may declassify to compare with the vectors; `tests/ct_boundary.rs` skips this
//! directory.

mod ajtai;
mod assembly;
#[cfg(feature = "compress")]
mod compress;
#[cfg(feature = "compress")]
mod compress_argument;
#[cfg(feature = "compress")]
mod compress_final;
mod ct_timing;
mod encoding;
mod golden;
mod lane;
mod lane_ivc;
mod package;
mod padding;
mod state;

use std::vec::Vec;

use pgl_arith::{E, Fq, Rq};
use pgl_testvec::Case;

pub(crate) use crate::ccs::r1cs_terms;
use crate::circuit::fprime::assembly::{AssemblyError, LaneAssembly};
use crate::circuit::builder::StepCircuit;
use crate::ccs::{Ccs, Cell, CcsSummary, Term, row};
use crate::folding::{LaneAccInstance, LaneGenerators};
use crate::folding::commitment::PpDigest;
use crate::ccs::shape::{Profile, StepShape};

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[expect(unreachable_pub, reason = "The conformance crate exports these vector checks when built on its own.")]
#[path = "../../../pgl-conformance/src/lib.rs"]
mod conformance;

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#[test]
fn cuda_conformance() {
    if !host_has_an_nvidia_gpu() {
        return;
    }
    let backend = crate::backend::CudaBackend::open(crate::Cpu::default()).unwrap();
    conformance::all(&backend);
    conformance::lane_fs_step_json();
    conformance::lane_fs_step_reject_json();
}

#[cfg(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
fn host_has_an_nvidia_gpu() -> bool {
    std::path::Path::new("/dev/nvidia0").exists()
}

/// `block` attached to `package` on v1's reference layout, every own column a field value on 41
/// lanes (`Block.fields`).
pub(crate) fn on_fields(package: crate::circuit::fprime::package::Package, block: StepCircuit) -> Result<LaneAssembly, AssemblyError> {
    let spans = block.fields();
    LaneAssembly::new(package, block, &spans)
}

pub(crate) fn fq(v: u64) -> Fq {
    Fq::from_canonical(v).expect("vector inputs are canonical")
}

pub(crate) fn fqs(case: &Case, key: &str) -> Vec<Fq> {
    case.words(key).into_iter().map(fq).collect()
}

pub(crate) fn rq(w: [u64; pgl_arith::D]) -> Rq {
    Rq::from_coeffs(w.map(fq))
}

pub(crate) fn rqs(case: &Case, key: &str) -> Vec<Rq> {
    case.rings(key).into_iter().map(rq).collect()
}

pub(crate) fn es(case: &Case, key: &str) -> Vec<E> {
    case.es(key).into_iter().map(|[re, im]| E { re: fq(re), im: fq(im) }).collect()
}

pub(crate) fn e(case: &Case, key: &str) -> E {
    let [re, im] = case.e(key);
    E { re: fq(re), im: fq(im) }
}

/// A case's application, under the key `app`, padded to a square: golden's circuit at its own
/// sizes, whose words the pp digest reads.
pub(crate) fn ccs_of(case: &Case) -> Ccs {
    let app = case.app("app");
    let matrices = app.matrices.iter().map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()).collect();
    let terms = app.terms.iter().map(|t| Term { coeff: fq(t.coeff), mats: t.mats.clone() }).collect();
    Ccs::new(app.rows, app.cols, matrices, terms, app.w).expect("the vectors' applications are valid")
}

/// A case's application at its own sizes, its rows the lane cube's (`app`).
pub(crate) fn lane_ccs_of(case: &Case) -> Ccs {
    let app = case.app("app");
    let matrices = app.matrices.iter().map(|m| m.iter().map(|c| Cell { row: c.row, col: c.col, val: fq(c.val) }).collect()).collect();
    let terms = app.terms.iter().map(|t| Term { coeff: fq(t.coeff), mats: t.mats.clone() }).collect();
    Ccs::unpadded(app.rows, app.cols, matrices, terms, app.w).expect("the vectors' applications are valid")
}

/// A case's pp digest (`pp`).
pub(crate) fn pp_of(case: &Case) -> PpDigest {
    let pp = fqs(case, "pp");
    PpDigest::from_words([pp[0], pp[1], pp[2], pp[3]])
}

/// A square CCS of the row `a·b + s^7 = c` at `size` with state width `w`. `leading` gives the
/// first matrices' cells, `A` first, and the others are empty.
pub(crate) fn row_ccs(size: usize, leading: impl IntoIterator<Item = Vec<Cell>>, w: usize) -> Ccs {
    let mut matrices: Vec<Vec<Cell>> = leading.into_iter().collect();
    matrices.resize(row::MATRICES, Vec::new());
    Ccs::new(size, size, matrices, row::terms(), w).expect("a CCS")
}

/// The profile a case states (`kappa`, `L`, `b`).
pub(crate) fn profile_of(case: &Case) -> Profile {
    Profile::V1.with_kappa(case.u64("kappa") as u32).with_max_folds(case.u64("L") as u32).with_nc_b(case.u64("b") as u32)
}

/// The shape a case states over the given summary, its rows the lane cube's.
pub(crate) fn shape_of(case: &Case, summary: &CcsSummary) -> StepShape {
    StepShape::new(summary, &profile_of(case)).expect("the vectors' shapes are valid")
}

/// A lane accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` (`acc`, `output`, `next_acc`, `final_acc`).
pub(crate) fn lane_acc_of(acc: &Case) -> LaneAccInstance {
    let k = acc.e_lists("K").into_iter().map(|v| core::array::from_fn(|t| E { re: fq(v[t][0]), im: fq(v[t][1]) })).collect();
    let generators = LaneGenerators::new(es(acc, "lam"), e(acc, "mu0"), k);
    LaneAccInstance::new(rqs(acc, "cm"), es(acc, "r"), generators, rqs(acc, "Y"), rqs(acc, "beta"), rq(acc.ring("e")), rq(acc.ring("u")))
}
