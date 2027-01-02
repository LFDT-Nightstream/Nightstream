import ProtogaLattice.Implementation.Folding.TwoSlot.Inverse
import ProtogaLattice.Implementation.Folding.Boot.Computation.Repair

/-! # Materialized v1 openings and balanced reset of the selected slot -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params
open scoped Matrix
set_option maxRecDepth 6000

abbrev Block (m : ℕ) := Vector Word m
abbrev Key (κ m : ℕ) := Vector (Block m) κ

variable {m κ : ℕ}

def bounded (w : Block m) (limit : ℕ) : Bool :=
  decide (∀ j : Fin m, w[j].infNorm ≤ limit)

def commit (A : Key κ m) (w : Block m) : Block κ :=
  Vector.ofFn (RqC.commit (fun i j => A[i][j]) (fun j => w[j]))

def digits (w : Block m) (i : Fin 10) (j : Fin m) : Word :=
  RqC.subDigits 3 1 10 w[j] i

def rebase (coins : Block 10) (w : Block m) : Block m :=
  Vector.ofFn fun j => RqC.sum fun i : Fin 10 => coins[i] * digits w i j

def combine (seed : Block m) (c : Word) (fresh : Block m) : Block m :=
  Vector.ofFn fun j : Fin m => seed[j] + c * fresh[j]

def recover (seed : Block m) (c : Word) (out : Block m) : Block m :=
  let inv := reciprocal c
  Vector.ofFn fun j : Fin m => inv * (out[j] - seed[j])

theorem recover_combine (seed fresh : Block m) (c : Word)
    (short : c.isChallenge = true) (nz : c ≠ 0) :
    recover seed c (combine seed c fresh) = fresh := by
  apply Vector.ext
  intro i hi
  simp only [recover, combine, Vector.getElem_ofFn, Fin.getElem_fin, add_sub_cancel_left,
    ← mul_assoc, reciprocal_mul c short nz, one_mul]

theorem combine_recover (seed out : Block m) (c : Word)
    (short : c.isChallenge = true) (nz : c ≠ 0) :
    combine seed c (recover seed c out) = out := by
  have h : c * reciprocal c = 1 := (mul_comm _ _).trans (reciprocal_mul c short nz)
  apply Vector.ext
  intro i hi
  simp only [recover, combine, Vector.getElem_ofFn, Fin.getElem_fin, ← mul_assoc, h,
    one_mul, add_sub_cancel]

noncomputable def spec (w : Block m) : Protocols.DigitReset.Vec m := fun j => RqC.toRq w[j]

theorem opens (A : Key κ m) (w : Block m) :
    spec (commit A w) = (Matrix.of fun i j => RqC.toRq A[i][j]) *ᵥ spec w := by
  funext i
  simp only [spec, commit, Fin.getElem_fin, Vector.getElem_ofFn]
  exact RqC.toRq_commit (Matrix.of fun i j => A[i][j]) (fun j => w[j]) i

theorem spec_combine (seed fresh : Block m) (c : Word) :
    spec (combine seed c fresh) = spec seed + c.toRq • spec fresh := by
  funext i
  simp only [spec, combine, Fin.getElem_fin, Vector.getElem_ofFn, Pi.add_apply, Pi.smul_apply,
    smul_eq_mul, RqC.toRq_mul, RqC.toRq_add]

noncomputable def columns (w : Block m) (i : Fin 10) : Protocols.DigitReset.Vec m :=
  fun j => RqC.toRq (digits w i j)

theorem spec_rebase (coins : Block 10) (w : Block m) :
    spec (rebase coins w) = Protocols.DigitReset.mix (spec coins) (columns w) := by
  funext j
  simp only [spec, rebase, Fin.getElem_fin, Vector.getElem_ofFn, RqC.sum_eq, Protocols.DigitReset.mix,
    columns, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, ← RqC.equivRq_apply, map_sum, map_mul]

theorem split (w : Block m) (small : bounded w 29524 = true) :
    Protocols.DigitReset.Split (spec w) (columns w) := by
  constructor
  · funext j
    have h := congrArg RqC.equivRq (RqC.sum_subDigits 3 1 9 w[j])
    simp only [Protocols.DigitReset.mix, Protocols.DigitReset.radix, Finset.sum_apply, Pi.smul_apply,
      smul_eq_mul, columns, digits, spec, ← RqC.equivRq_apply]
    simp only [map_sum, map_mul, map_pow, map_natCast] at h
    simp only [Nat.cast_ofNat] at h
    exact h
  · intro i
    apply Protocols.DigitReset.N.vecNorm_le_iff.mpr
    intro j
    change ProtogaLattice.Math.negaInfNorm (RqC.toRq (digits w i j)) ≤ 1
    rw [← RqC.infNorm_eq_negaInfNorm]
    simp only [bounded, decide_eq_true_eq] at small
    have hj : w[j].infNorm ≤ 29524 := small j
    exact RqC.infNorm_subDigits_le (Bs := 3) (Bd := 1) (s := 10) (by decide) (by decide)
      (hj.trans (by decide)) i

end ProtogaLattice.Exec.TwoSlot
