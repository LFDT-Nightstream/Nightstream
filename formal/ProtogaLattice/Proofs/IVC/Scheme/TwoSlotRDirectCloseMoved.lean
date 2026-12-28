import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSided

/-!
# Variant R: a setup and a register with the cells of the main table in another order

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 15. A setup
reads its packed table through sums over all `2^wVars` cells against weights. Such a sum does
not depend on the order of the cells. So a rearrangement `σ` of the cells gives a setup whose
table holds at cell `x` what the first setup's holds at cell `σ x`, with the weights and the
forms moved alike, and a register on it. Every column of a batch is the same, so the moved
register binds what the first binds, its draws have the same sizes, and it accepts the same
messages.

* `cubeSum_moved`, `columns_moved`, `cleared_moved`: a sum over the cells, a batch's columns
  and its residuals do not depend on the order of the cells.
* `swapCells`, `swapCells_involutive`, `swapPerm`, `swapPerm_within`: **the rearrangement that
  exchanges two runs of `n` cells.**
* `DirectCloseCoin.moved`, `Sided.moved`: **the moved setup and the moved register.**
* `Sided.moved_fits`, `Sided.moved_lossless`, `Sided.moved_clears`, `Sided.moved_starts`: the
  moved register has the first register's sizes and lossless encodings, and a main message
  that clears the first register clears it.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

/-- **A sum over the `2^w` cells does not depend on their order.** -/
theorem cubeSum_moved {M : Type} [AddCommMonoid M] (w : ℕ) (σ : Equiv.Perm ℕ)
    (within : ∀ x, σ x < 2 ^ w ↔ x < 2 ^ w) (g : ℕ → M) :
    cubeSum w (fun x => g (σ x)) = cubeSum w g := by
  rw [cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  exact Finset.sum_equiv σ (fun x => by rw [mem_range, mem_range, within x]) fun _ _ => rfl

/-- **A batch's columns do not depend on the order of the cells**, when the table and the
weights are moved alike. -/
theorem columns_moved {E : Type} [Field E] {k eqs : ℕ} (B : DirectBatch E k eqs) (w : ℕ)
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ w ↔ x < 2 ^ w) (W : ℕ → E)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) :
    B.columns w (fun x => W (σ x)) (fun j e i x => A j e i (σ x)) = B.columns w W A := by
  funext s i
  obtain ⟨j, value⟩ := s
  cases value with
  | none => rfl
  | some e =>
    exact congrArg (B.known (j, some e) i + ·)
      (cubeSum_moved w σ within fun x => W x * A (B.run j) e i x)

/-- **A batch is cleared on the moved table with the moved weights exactly when it is cleared
on the table with the weights.** -/
theorem cleared_moved {E : Type} [Field E] {k eqs : ℕ} (B : DirectBatch E k eqs) (w : ℕ)
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ w ↔ x < 2 ^ w) (W : ℕ → E)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) :
    (∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j)
          (B.columns w (fun x => W (σ x)) fun j e i x => A j e i (σ x)) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j)
          (B.columns w (fun x => W (σ x)) fun j e i x => A j e i (σ x)) i = 0) ↔
      ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
        ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0 := by
  rw [columns_moved B w σ within]

/-- **The cell that a cell goes to when two runs of `n` cells are exchanged**: the run from
`a` and the run from `b`. -/
def swapCells (a b n x : ℕ) : ℕ :=
  if a ≤ x ∧ x < a + n then x - a + b else if b ≤ x ∧ x < b + n then x - b + a else x

theorem swapCells_involutive {a b n : ℕ} (apart : a + n ≤ b) :
    Function.Involutive (swapCells a b n) := fun x => by
  unfold swapCells
  split_ifs <;> omega

/-- **The rearrangement that exchanges the `n` cells from `a` and the `n` cells from `b`.** -/
def swapPerm (a b n : ℕ) (apart : a + n ≤ b) : Equiv.Perm ℕ :=
  (swapCells_involutive apart).toPerm

theorem swapPerm_apply (a b n : ℕ) (apart : a + n ≤ b) (x : ℕ) :
    swapPerm a b n apart x = swapCells a b n x :=
  rfl

/-- **The exchange keeps the cells of a table that holds both runs.** -/
theorem swapPerm_within {a b n w : ℕ} (apart : a + n ≤ b) (inside : b + n ≤ 2 ^ w) (x : ℕ) :
    swapPerm a b n apart x < 2 ^ w ↔ x < 2 ^ w := by
  rw [swapPerm_apply]
  unfold swapCells
  split_ifs <;> omega

theorem swapCells_first {a b n x : ℕ} (inside : a ≤ x ∧ x < a + n) :
    swapCells a b n x = x - a + b :=
  ite_eq_left inside

theorem swapCells_second {a b n x : ℕ} (apart : a + n ≤ b) (inside : b ≤ x ∧ x < b + n) :
    swapCells a b n x = x - b + a := by
  unfold swapCells
  rw [ite_eq_right (by omega), ite_eq_left inside]

theorem swapCells_off {a b n x : ℕ} (first : x < a ∨ a + n ≤ x) (second : x < b ∨ b + n ≤ x) :
    swapCells a b n x = x := by
  unfold swapCells
  rw [ite_eq_right (by omega), ite_eq_right (by omega)]

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The setup `S` with the cells of its table rearranged by `σ`.** Cell `x` of the moved
table holds what cell `σ x` of `S`'s table holds, and the weights and the forms read cell `x`
as `S`'s read cell `σ x`. The messages, the opening, the body and the batch are `S`'s. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    R.DirectCloseCoin Ds Shown O E Paths :=
  { S with
    table := fun f m x => S.table f m (σ x)
    weights := fun V j e i x => S.weights V j e i (σ x)
    forms := fun V point j e x => S.forms V point j e (σ x)
    forms_lanes := fun V point j e x => S.forms_lanes V point j e (σ x)
    bundle_end := fun pl f point m batch' kind at' length present =>
      (S.bundle_end pl f point m batch' kind at' length present).trans
        (congrArg (S.bundleEnd (CompactView.at pl (S.opening f) (S.shown f m) point batch') kind
          at') (funext fun c => funext fun e => (cubeSum_moved S.wVars σ within fun x =>
            S.table f m x *
              S.forms (CompactView.at pl (S.opening f) (S.shown f m) point batch') at' c e
                x).symm))
    binds := fun pl f point m batch' rows shown => by
      obtain ⟨at', msg, full, values⟩ := shown
      exact S.binds pl f point m batch'
        ((cleared_moved (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch'))
          S.wVars σ within (S.table f m)
          (S.weights (CompactView.at pl (S.opening f) (S.shown f m) point batch'))).mp rows)
        ⟨at', msg, full, fun c e =>
        (cubeSum_moved S.wVars σ within fun x => S.table f m x *
          S.forms (CompactView.at pl (S.opening f) (S.shown f m) point batch') at' c e
            x).symm.trans (values c e)⟩ }

namespace Sided

variable {S} (D : S.Sided)

/-- **The register `D` on the moved setup**: its weights and forms read cell `x` as `D`'s read
cell `σ x`. Its batch, encodings, sums and ends are `D`'s. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (S.moved σ within).Sided where
  lanes := D.lanes
  values := D.values
  degree := D.degree
  positive := D.positive
  batch := D.batch
  weights := fun V j e i x => D.weights V j e i (σ x)
  codec := D.codec
  degrees := D.degrees
  fits := D.fits
  rounds := D.rounds
  forms := fun V point j e x => D.forms V point j e (σ x)
  forms_lanes := fun V point j e x => D.forms_lanes V point j e (σ x)
  Named := D.Named
  named_nonempty := D.named_nonempty
  named := D.named
  claims := D.claims
  claimed := D.claimed
  sideTruth := D.sideTruth
  sideRound := D.sideRound
  side_rounds := D.side_rounds
  sideEnd := D.sideEnd
  side_end := fun pl f point m batch' i at' length =>
    (D.side_end pl f point m batch' i at' length).trans
      (congrArg (D.sideEnd (S.view pl f point m batch') i at')
        (funext fun c => funext fun e => (cubeSum_moved S.wVars σ within fun x =>
          S.table f m x * D.forms (S.view pl f point m batch') at' c e x).symm))
  binds := fun pl f point m batch' rows shown starts => by
    obtain ⟨at', msg, full, values⟩ := shown
    exact D.binds pl f point m batch'
      ((cleared_moved (D.batch (S.view pl f point m batch')) S.wVars σ within (S.table f m)
        (D.weights (S.view pl f point m batch'))).mp rows) ⟨at', msg, full, fun c e =>
      (cubeSum_moved S.wVars σ within fun x => S.table f m x *
        D.forms (S.view pl f point m batch') at' c e x).symm.trans (values c e)⟩ starts

variable {D} {σ : Equiv.Perm ℕ} {within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars}

omit [DecidableEq K] in
/-- **The draws of the moved register have the first register's sizes.** -/
theorem moved_fits {ε : ℝ} (fits : D.Fits ε) : (D.moved σ within).Fits ε :=
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

omit [DecidableEq K] in
/-- **A main message that clears the first register clears the moved register.** -/
theorem moved_clears {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {f : S.First}
    {point : Fin ℓz → E} {m : S.Main} {batch' : E} (cleared : D.Clears pl f point m batch') :
    (D.moved σ within).Clears pl f point m batch' := by
  exact (cleared_moved (D.batch (S.view pl f point m batch')) S.wVars σ within (S.table f m)
    (D.weights (S.view pl f point m batch'))).mpr cleared

omit [DecidableEq K] in
/-- **The sums of the moved register start where the first register's start.** -/
theorem moved_starts {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {f : S.First}
    {point : Fin ℓz → E} {m : S.Main} {batch' : E} (starts : D.Starts pl f point m batch') :
    (D.moved σ within).Starts pl f point m batch' :=
  starts

omit [DecidableEq K] in
/-- **The encodings of the moved register lose nothing** when the first register's lose
nothing. -/
theorem moved_lossless (lossless : D.Lossless) : (D.moved σ within).Lossless where
  encodes pl f point m batch' ζ α γ β mix at' short := by
    have encoded := lossless.encodes pl f point m batch' ζ α γ β mix at' short
    rw [← columns_moved _ S.wVars σ within] at encoded
    exact encoded
  names pl f point m batch' at' := by
    obtain ⟨msg, named⟩ := lossless.names pl f point m batch' at'
    exact ⟨msg, named.trans (funext fun c => funext fun e =>
      (cubeSum_moved S.wVars σ within fun x => S.table f m x *
        D.forms (S.view pl f point m batch') at' c e x).symm)⟩

end Sided

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
