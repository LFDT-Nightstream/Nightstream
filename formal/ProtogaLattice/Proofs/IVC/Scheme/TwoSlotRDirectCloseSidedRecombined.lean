import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedRenamed

/-!
# Variant R: a register whose lanes name combinations of their values

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. A lane
of a register names `values` linear forms of the table. When the last checks read some of them
through a combination alone, the lane can name the combination: its weights are a matrix `mat`
times the register's. `Sided.recombined` is that register. It needs three facts:

* `rows`: no row of the batch reads a lane that `mat` changes;
* `ends`: what each sum ends in is the same of the combined values;
* `names`: the first register's named message can hold the true named values of every table.

Its named message is any type: what a cleared table binds does not read the message.

* `Sided.recombine`: the combined values.
* `Sided.recombined`: **the register.**
* `Sided.recombined_fits`: its draws have the first register's sizes.
* `Sided.recombined_clears`: a table clears it exactly when it clears the first register.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

namespace Sided

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

/-- **The combined values of each lane**: the matrix of the lane times its values. -/
def recombine (mat : Fin D.lanes → Fin D.values → Fin D.values → E)
    (v : Fin D.lanes → Fin D.values → E) : Fin D.lanes → Fin D.values → E :=
  fun c e => ∑ e', mat c e e' * v c e'

omit [DecidableEq K] in
/-- The table against the combined forms is the combination of the table against the forms. -/
theorem cubeSum_recombined (mat : Fin D.lanes → Fin D.values → Fin D.values → E) (w : ℕ)
    (W : ℕ → E) (F : Fin D.lanes → Fin D.values → ℕ → E) :
    (fun c e => cubeSum w fun x => W x * ∑ e', mat c e e' * F c e' x) =
      D.recombine mat fun c e => cubeSum w fun x => W x * F c e x := by
  funext c e
  unfold recombine
  simp only [cubeSum_eq_sum_range, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun e' _ => Finset.sum_congr rfl fun x _ => by ring

/-- **The register `D` whose lanes name the combinations `mat` of their values**, with the
named message `Named'`. A table that its checks accept has what `D` binds. -/
def recombined (mat : Fin D.lanes → Fin D.values → Fin D.values → E) (Named' : Type)
    (inhabited : Nonempty Named')
    (named' : R.CompactView Ds Shown E → Named' → Fin D.lanes → Fin D.values → E)
    (rows : ∀ V (w : ℕ) (W : ℕ → E) j i,
      (D.batch V).residual ((D.batch V).lane j) ((D.batch V).columns w W
          fun c e i x => ∑ e', mat c e e' * D.weights V c e' i x) i =
        (D.batch V).residual ((D.batch V).lane j) ((D.batch V).columns w W (D.weights V)) i ∧
      (D.batch V).residual ((D.batch V).ccs j) ((D.batch V).columns w W
          fun c e i x => ∑ e', mat c e e' * D.weights V c e' i x) i =
        (D.batch V).residual ((D.batch V).ccs j) ((D.batch V).columns w W (D.weights V)) i)
    (ends : ∀ V i at' v, D.sideEnd V i at' (D.recombine mat v) = D.sideEnd V i at' v)
    (names : ∀ pl f point m batch' (at' : List E), ∃ msg,
      D.named (S.view pl f point m batch') msg = fun c e => cubeSum S.wVars fun x =>
        S.table f m x * D.forms (S.view pl f point m batch') at' c e x) : S.Sided where
  lanes := D.lanes
  values := D.values
  degree := D.degree
  positive := D.positive
  batch := D.batch
  weights V c e i x := ∑ e', mat c e e' * D.weights V c e' i x
  codec := D.codec
  degrees := D.degrees
  fits := D.fits
  rounds := D.rounds
  forms V point c e x := ∑ e', mat c e e' * D.forms V point c e' x
  forms_lanes V point j e x := by
    rw [mle_finset_sum]
    exact Finset.sum_congr rfl fun e' _ => by rw [mle_mul_left, D.forms_lanes]
  Named := Named'
  named_nonempty := inhabited
  named := named'
  claims := D.claims
  claimed := D.claimed
  sideTruth := D.sideTruth
  sideRound := D.sideRound
  side_rounds := D.side_rounds
  sideEnd := D.sideEnd
  side_end pl f point m batch' i at' full := by
    rw [D.side_end pl f point m batch' i at' full, D.cubeSum_recombined mat, ends]
  binds pl f point m batch' cleared shown starts := by
    obtain ⟨at', -, full, -⟩ := shown
    obtain ⟨msg, held⟩ := names pl f point m batch' at'
    refine D.binds pl f point m batch' (fun j => ⟨fun i row => ?_, fun i row => ?_⟩)
      ⟨at', msg, full, fun c e => by rw [held]⟩ starts
    · rw [← (rows _ _ _ j i).1]
      exact (cleared j).1 i row
    · rw [← (rows _ _ _ j i).2]
      exact (cleared j).2 i row

variable {D} {mat : Fin D.lanes → Fin D.values → Fin D.values → E} {Named' : Type}
  {inhabited : Nonempty Named'}
  {named' : R.CompactView Ds Shown E → Named' → Fin D.lanes → Fin D.values → E}
  {rows : ∀ V (w : ℕ) (W : ℕ → E) j i,
    (D.batch V).residual ((D.batch V).lane j) ((D.batch V).columns w W
        fun c e i x => ∑ e', mat c e e' * D.weights V c e' i x) i =
      (D.batch V).residual ((D.batch V).lane j) ((D.batch V).columns w W (D.weights V)) i ∧
    (D.batch V).residual ((D.batch V).ccs j) ((D.batch V).columns w W
        fun c e i x => ∑ e', mat c e e' * D.weights V c e' i x) i =
      (D.batch V).residual ((D.batch V).ccs j) ((D.batch V).columns w W (D.weights V)) i}
  {ends : ∀ V i at' v, D.sideEnd V i at' (D.recombine mat v) = D.sideEnd V i at' v}
  {names : ∀ pl f point m batch' (at' : List E), ∃ msg,
    D.named (S.view pl f point m batch') msg = fun c e => cubeSum S.wVars fun x =>
      S.table f m x * D.forms (S.view pl f point m batch') at' c e x}

omit [DecidableEq K] in
/-- **The draws of the register with combined values have the first register's sizes.** -/
theorem recombined_fits {ε : ℝ} (fits : D.Fits ε) :
    (D.recombined mat Named' inhabited named' rows ends names).Fits ε :=
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

omit [DecidableEq K] in
/-- **A table clears the register with combined values exactly when it clears the first
register.** -/
theorem recombined_clears (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch' : E) :
    (D.recombined mat Named' inhabited named' rows ends names).Clears pl f point m batch' ↔
      D.Clears pl f point m batch' := by
  constructor
  · intro cleared j
    refine ⟨fun i row => ?_, fun i row => ?_⟩
    · rw [← (rows _ _ _ j i).1]
      exact (cleared j).1 i row
    · rw [← (rows _ _ _ j i).2]
      exact (cleared j).2 i row
  · intro cleared j
    refine ⟨fun i row => ?_, fun i row => ?_⟩
    · exact ((rows _ _ _ j i).1).trans ((cleared j).1 i row)
    · exact ((rows _ _ _ j i).2).trans ((cleared j).2 i row)

end Sided

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
