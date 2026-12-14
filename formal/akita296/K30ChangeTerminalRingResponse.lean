import K30ChangeTerminalRingTrace
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Openings.Binding
import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalSpec

/-! # DR-039. Short native responses and the first 32 pages of the setup supply -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 350000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument AkitaTerminalCheck
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (eqAt)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

def response (zs : List ℤ) : Key30.terminal.Source := fun j => ring (ringZ zs j.1)

private theorem sum_norm (zs : List ℤ) :
    AkitaTerminalCheck.normSq zs =
      ∑ i ∈ Finset.range zs.length, (zs.getD i 0).natAbs ^ 2 := by
  induction zs with
  | nil => simp [AkitaTerminalCheck.normSq]
  | cons z zs ih =>
    rw [List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_zero, List.getD_cons_succ, ← ih]
    simp [AkitaTerminalCheck.normSq, add_comm]

theorem norm_le (zs : List ℤ) (len : zs.length = zCoordinateCount) :
    vecNormSq (response zs) ≤ AkitaTerminalCheck.normSq zs := by
  rw [sum_norm, len, show zCoordinateCount = 256 * 64 by rfl, ← Replay.sum_range_mul]
  change (∑ j : Fin 256 × Fin 1, ∑ k ∈ Finset.range 64,
    magnitude (coeff (ring (ringZ zs j.1)) k) ^ 2) ≤ _
  rw [Fintype.sum_prod_type, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [Fin.sum_univ_one]
  refine Finset.sum_le_sum fun k hk => ?_
  have small := Finset.mem_range.mp hk
  erw [ring_coeff _ ⟨k, small⟩, ringZ, RqC.coeff_ofFn, toZ_ofInt]
  simp only [Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getD_eq_getElem?_getD]
  exact Nat.pow_le_pow_left (magnitude_intCast_le _) 2

theorem short {zs : List ℤ} {raw : List UInt8} (found : AkitaTerminalCheck.payload raw = some zs) :
    vecNormSq (response zs) ≤ Key30.normTerminal.limit := by
  obtain ⟨_, _, h, _, _, norm⟩ := (payload_iff raw zs).mp found
  exact (norm_le zs (AkitaTerminalBinding.readZWords_length h)).trans norm

def setupMatrix (s : Supply) : AkitaTerminalCheck.Matrix := fun i j =>
  RqC.ofFn fun k => ofZ (s ⟨(i.val * 256 + j.val) * 64 + k.val, by omega⟩)

theorem matrix_setup (s : Supply) :
    matrix (setupMatrix s) = (Key.ofSetup (supply .v29w29 s) Key30.terminal).inner := by
  funext i j
  let code : Fin (256*1) := finProdFinEquiv j
  have index : code.val = j.1.val := by
    change j.2.val + 1 * j.1.val = j.1.val
    have hj : j.2.val < 1 := j.2.isLt
    omega
  change ring (setupMatrix s i j.1) =
    ofCoeffs fun k => if h : (i.val * (256*1) + code.val)*64+k < 2^23
      then (supply .v29w29 s) ⟨_,h⟩ else 0
  apply ext_coeff
  intro k small
  rw [coeff_ofCoeffs _ small]
  have le : (i.val * (256*1) + code.val)*64+k < 2^23 := by omega
  rw [dite_eq_left le]
  erw [ring_coeff _ ⟨k,small⟩, setupMatrix, RqC.coeff_ofFn, toZ_ofZ]
  unfold supply
  apply congrArg s
  apply Fin.ext
  exact congrArg (fun a => (i.val * 256 + a)*64+k) index.symm

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.response
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.norm_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.short
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.setupMatrix
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.matrix_setup
