import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseReduced
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# Variant R: the second register that an extension of a setup's batch gives

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 3. A setup's
batch has rows of degree 7. An extension of each view's batch (`DirectFresh.Extension`) by
members that hold cubes gives rows of degree 3. Here that extension, with weights for the new
lanes and sums for the bundled claims, is a second register `DirectCloseCoin.Reduced` on the
setup's two tables. Its binding is the setup's: a table that clears the extended batch clears
the setup's batch.

* `DirectCloseCoin.Extra`: **the extension of a setup**: the extension of each view's batch,
  the new lanes' weights and the message of their named values.
* `Extra.Side`: **the sums of the bundled claims** on the extended batch, of degree one more
  than the rows', with the encoding of a round's message.
* `Extra.reduced`: **the second register.**
* `Extra.Side.absent`: the sums of a setup with no hash accumulator, with the quotient encoding.
* `Extra.Side.derived`: the sums with the encoding that sends one element fewer than the
  round polynomial's coefficients.
* `Extra.reduced_clears`: a table that clears the setup's batch and the new members clears the
  second register.
* `Extra.absent_lossless`, `Extra.derived_lossless`: **the encodings lose nothing.**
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

/-- **An extension of the setup `S`** by `extra` members whose rows, with the rows that replace
the batch's, have degree at most `rowDegree`: the extension of each view's batch, the weights
of the new lanes on the packed table, and the message that names their values. -/
structure Extra (S : R.DirectCloseCoin Ds Shown O E Paths) where
  extra : ℕ
  rowDegree : ℕ
  ext : ∀ V, Extension (S.batch V) extra
  cells : R.CompactView Ds Shown E → Fin extra → Fin S.values → ℕ → ℕ → E
  lanes_degree : ∀ V j, ((S.batch V).lane j).totalDegree ≤ rowDegree
  ccs_degree : ∀ V j, ((ext V).ccs j).totalDegree ≤ rowDegree
  newLanes_degree : ∀ V t, ((ext V).lane t).totalDegree ≤ rowDegree
  newRows_degree : ∀ V t, ((ext V).rows t).totalDegree ≤ rowDegree
  Named : Type
  named_nonempty : Nonempty Named
  named : R.CompactView Ds Shown E → Named → Fin extra → Fin S.values → E

namespace Extra

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (Y : S.Extra)

/-- The extended batch of a view, of degree one more than the rows'. -/
noncomputable abbrev batch (V : R.CompactView Ds Shown E) :
    DirectBatch E (S.lanes + Y.extra) S.values :=
  (Y.ext V).extended (Y.rowDegree + 1)

/-- The weights of the extended batch of a view. -/
abbrev weights (V : R.CompactView Ds Shown E) :
    Fin (S.lanes + Y.extra) → Fin S.values → ℕ → ℕ → E :=
  (Y.ext V).weights (S.weights V) (Y.cells V)

/-- **The forms of a view at a point**: the setup's forms on its lanes, and the extension of
the new lanes' weights. -/
noncomputable def forms (V : R.CompactView Ds Shown E) (at' : List E) :
    Fin (S.lanes + Y.extra) → Fin S.values → ℕ → E :=
  Fin.append (S.forms V at') fun t e x => mle at' fun i => Y.cells V t e i x

omit [DecidableEq K] in
theorem forms_lanes (V : R.CompactView Ds Shown E) (at' : List E) (j : Fin (Y.batch V).members)
    (e : Fin S.values) (x : ℕ) :
    Y.forms V at' ((Y.batch V).run j) e x =
      mle at' fun i => Y.weights V ((Y.batch V).run j) e i x := by
  induction j using Fin.addCases with
  | left j =>
    rw [(Y.ext V).run_old (Y.rowDegree + 1) j]
    unfold forms weights Extension.weights
    simp only [Fin.append_left]
    exact S.forms_lanes V at' j e x
  | right t =>
    rw [(Y.ext V).run_new (Y.rowDegree + 1) t]
    unfold forms weights Extension.weights
    simp only [Fin.append_right]

/-- **The sums of the bundled claims on the extended batch**: the encoding of a round's
message, and for each kind a sum with true rounds of degree one more than the rows', what it
ends in of the named values, and its start at the bundled sum for a table that clears the
extended batch. -/
structure Side where
  codec : ∀ V, (Fin (Y.batch V).n → E) → RoundCodec E (Y.rowDegree + 1)
  truth : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → CircuitKind → List K → K
  round : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → CircuitKind → List K → Polynomial K
  rounds : ∀ pl f point m batch' kind, RoundTruth (Y.rowDegree + 1) (ℓ₀ + ℓ₁)
    (truth pl f point m batch' kind) (round pl f point m batch' kind)
  finish : R.CompactView Ds Shown E → CircuitKind → List E →
    (Fin (S.lanes + Y.extra) → Fin S.values → E) → K
  ends : ∀ pl f point m batch' kind (at' : List E),
    at'.length = (Y.batch (S.view pl f point m batch')).n →
    ((S.opening f).first kind).isSome →
    truth pl f point m batch' kind (embed (at'.take (ℓ₀ + ℓ₁))) =
      finish (S.view pl f point m batch') kind at'
        fun c e => cubeSum S.wVars fun x => S.table f m x *
          Y.forms (S.view pl f point m batch') at' c e x
  starts : ∀ pl f point m batch',
    (∀ j, (∀ i < 2 ^ (Y.batch (S.view pl f point m batch')).n,
        (Y.batch (S.view pl f point m batch')).residual
          ((Y.batch (S.view pl f point m batch')).lane j)
          ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (Y.weights (S.view pl f point m batch'))) i = 0) ∧
      ∀ i < 2 ^ (Y.batch (S.view pl f point m batch')).n,
        (Y.batch (S.view pl f point m batch')).residual
          ((Y.batch (S.view pl f point m batch')).ccs j)
          ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (Y.weights (S.view pl f point m batch'))) i = 0) →
    ∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
      truth pl f point m batch' kind [] =
        (R.steps kind).step.system.bundle a.claim.τ a.claim.x w

/-- **The second register of an extension and its sums.** Its lanes are the setup's and the
new ones, its message of named values is the setup's with the new lanes', and it binds what the
setup binds. -/
noncomputable def reduced (side : Y.Side) : S.Reduced where
  lanes := S.lanes + Y.extra
  values := S.values
  degree := Y.rowDegree + 1
  positive := Nat.le_add_left 1 _
  batch := Y.batch
  weights := Y.weights
  codec := side.codec
  degrees V := (Y.ext V).degree (Y.lanes_degree V) (Y.ccs_degree V) (Y.newLanes_degree V)
    (Y.newRows_degree V)
  fits _ := le_rfl
  rounds V := S.rounds V
  forms := Y.forms
  forms_lanes := Y.forms_lanes
  Named := S.Named × Y.Named
  named_nonempty := ⟨⟨S.named_nonempty.some, Y.named_nonempty.some⟩⟩
  named V msg := Fin.append (S.named V msg.1) (Y.named V msg.2)
  sideTruth := side.truth
  sideRound := side.round
  side_rounds := side.rounds
  sideEnd := side.finish
  side_end := side.ends
  binds pl f point m batch' cleared named := by
    obtain ⟨at', msg, full, values⟩ := named
    obtain ⟨lanes, paths, joint⟩ := S.binds pl f point m batch'
      ((Y.ext (S.view pl f point m batch')).cleared_of_extended (Y.rowDegree + 1) S.wVars
        (S.table f m) (S.weights (S.view pl f point m batch'))
        (Y.cells (S.view pl f point m batch')) cleared)
      ⟨at', msg.1, full, fun c e => by
        have value := values (Fin.castAdd Y.extra c) e
        unfold forms at value
        simp only [Fin.append_left] at value
        exact value⟩
    exact ⟨lanes, paths, joint, side.starts pl f point m batch' cleared⟩

omit [DecidableEq K] in
/-- **A table that clears the setup's batch and the new members clears the second
register.** -/
theorem reduced_clears (side : Y.Side) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : S.First) (point : Fin ℓz → E) (m : S.Main) (batch' : E)
    (cleared : S.Clears pl f point m batch')
    (held : ∀ t, ∀ i < 2 ^ (S.batch (S.view pl f point m batch')).n,
      (Y.batch (S.view pl f point m batch')).residual
          ((Y.batch (S.view pl f point m batch')).lane
            (Fin.natAdd (S.batch (S.view pl f point m batch')).members t))
          ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (Y.weights (S.view pl f point m batch'))) i = 0 ∧
        (Y.batch (S.view pl f point m batch')).residual
          ((Y.batch (S.view pl f point m batch')).ccs
            (Fin.natAdd (S.batch (S.view pl f point m batch')).members t))
          ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (Y.weights (S.view pl f point m batch'))) i = 0) :
    (Y.reduced side).Clears pl f point m batch' :=
  (Y.ext (S.view pl f point m batch')).extended_of_cleared (Y.rowDegree + 1) S.wVars
    (S.table f m) (S.weights (S.view pl f point m batch')) (Y.cells (S.view pl f point m batch'))
    cleared held

/-- **The sums of a setup with no hash accumulator**: no sum, and the quotient encoding, whose
message has as many elements as the rows' degree. -/
noncomputable def Side.absent (absent : ∀ f kind, (S.opening f).first kind = none) : Y.Side where
  codec _ α := RoundCodec.quotient (fun i => (List.ofFn α).getD i 0) Y.rowDegree
  truth _ _ _ _ _ _ _ := 0
  round _ _ _ _ _ _ _ := 0
  rounds _ _ _ _ _ _ := RoundTruth.zero _ _
  finish _ _ _ _ := 0
  ends _ _ _ _ _ _ _ _ _ := rfl
  starts _ f _ _ _ _ kind a w c held := by
    rw [absent f kind] at held
    cases held

/-- **The encoding that sends one element fewer than the round polynomial's coefficients**, on
given sums. -/
noncomputable def Side.derived
    (truth : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
      S.Main → E → CircuitKind → List K → K)
    (round : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
      S.Main → E → CircuitKind → List K → Polynomial K)
    (rounds : ∀ pl f point m batch' kind, RoundTruth (Y.rowDegree + 1) (ℓ₀ + ℓ₁)
      (truth pl f point m batch' kind) (round pl f point m batch' kind))
    (finish : R.CompactView Ds Shown E → CircuitKind → List E →
      (Fin (S.lanes + Y.extra) → Fin S.values → E) → K)
    (ends : ∀ pl f point m batch' kind (at' : List E),
      at'.length = (Y.batch (S.view pl f point m batch')).n →
      ((S.opening f).first kind).isSome →
      truth pl f point m batch' kind (embed (at'.take (ℓ₀ + ℓ₁))) =
        finish (S.view pl f point m batch') kind at'
          fun c e => cubeSum S.wVars fun x => S.table f m x *
            Y.forms (S.view pl f point m batch') at' c e x)
    (starts : ∀ pl f point m batch',
      (∀ j, (∀ i < 2 ^ (Y.batch (S.view pl f point m batch')).n,
          (Y.batch (S.view pl f point m batch')).residual
            ((Y.batch (S.view pl f point m batch')).lane j)
            ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (Y.weights (S.view pl f point m batch'))) i = 0) ∧
        ∀ i < 2 ^ (Y.batch (S.view pl f point m batch')).n,
          (Y.batch (S.view pl f point m batch')).residual
            ((Y.batch (S.view pl f point m batch')).ccs j)
            ((Y.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (Y.weights (S.view pl f point m batch'))) i = 0) →
      ∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
        truth pl f point m batch' kind [] =
          (R.steps kind).step.system.bundle a.claim.τ a.claim.x w) : Y.Side :=
  ⟨fun _ _ => RoundCodec.derived Y.rowDegree, truth, round, rounds, finish, ends, starts⟩

/-- **The new lanes' message can hold the table's true values** at each point. -/
def Names : Prop :=
  ∀ pl f point m batch' (at' : List E), ∃ msg,
    Y.named (S.view pl f point m batch') msg = fun t e => cubeSum S.wVars fun x =>
      S.table f m x * mle at' fun i => Y.cells (S.view pl f point m batch') t e i x

omit [DecidableEq K] in
theorem reduced_names (side : Y.Side) (old : S.Lossless) (names : Y.Names)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch' : E) (at' : List E) :
    ∃ msg, (Y.reduced side).named (S.view pl f point m batch') msg = fun c e =>
      cubeSum S.wVars fun x =>
        S.table f m x * (Y.reduced side).forms (S.view pl f point m batch') at' c e x := by
  obtain ⟨first, hfirst⟩ := old.names pl f point m batch' at'
  obtain ⟨second, hsecond⟩ := names pl f point m batch' at'
  refine ⟨(first, second), ?_⟩
  funext c e
  change Fin.append (S.named (S.view pl f point m batch') first)
    (Y.named (S.view pl f point m batch') second) c e = cubeSum S.wVars fun x =>
      S.table f m x * Y.forms (S.view pl f point m batch') at' c e x
  induction c using Fin.addCases with
  | left c =>
    unfold forms
    simp only [Fin.append_left]
    exact congrFun (congrFun hfirst c) e
  | right t =>
    unfold forms
    simp only [Fin.append_right]
    exact congrFun (congrFun hsecond t) e

omit [DecidableEq K] in
/-- **The second register of a setup with no hash accumulator loses nothing**: the quotient
encoding has a message of `rowDegree` elements for each true round polynomial. -/
theorem absent_lossless (absent : ∀ f kind, (S.opening f).first kind = none)
    (old : S.Lossless) (names : Y.Names) : (Y.reduced (Side.absent Y absent)).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_,
    Y.reduced_names _ old names⟩
  have zero : ∀ kind, (Y.reduced (Side.absent Y absent)).truthOf pl f point m batch' kind =
      fun _ => 0 := fun kind => by
    unfold Reduced.truthOf
    rw [absent f kind]
  have silent : ∀ kind, (Y.reduced (Side.absent Y absent)).roundOf pl f point m batch' kind =
      fun _ => 0 := fun kind => by
    unfold Reduced.roundOf
    rw [absent f kind]
  refine quotient_encodes_rounds (d := Y.rowDegree) (fun j => ?_) rfl (fun at'' => ?_)
    (fun at'' => ?_) _ α γ β mix at' inside
  · induction j using Fin.addCases with
    | left j =>
      exact ⟨(Y.ext _).lane_old (Y.rowDegree + 1) j ▸
          (MvPolynomial.totalDegree_rename_le _ _).trans (Y.lanes_degree _ j),
        (Y.ext _).ccs_old (Y.rowDegree + 1) j ▸ Y.ccs_degree _ j⟩
    | right t =>
      exact ⟨(Y.ext _).lane_new (Y.rowDegree + 1) t ▸ Y.newLanes_degree _ t,
        (Y.ext _).ccs_new (Y.rowDegree + 1) t ▸ Y.newRows_degree _ t⟩
  · change S.toCompact.mix ζ (fun kind =>
      (Y.reduced (Side.absent Y absent)).truthOf pl f point m batch' kind (embed at'')) = 0
    unfold DirectCloseCompact.mix
    refine Finset.sum_eq_zero fun j _ => ?_
    simp only [zero, map_zero, mul_zero]
  · change ∑ j : Fin (S.coords + S.coords), C (ζ ^ (j : ℕ)) *
      mapCoeffs (S.coord (S.toCompact.slot j).2)
        ((Y.reduced (Side.absent Y absent)).roundOf pl f point m batch' (S.toCompact.slot j).1
          (embed at'')) = 0
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [silent]
    unfold mapCoeffs
    simp

omit [DecidableEq K] in
/-- **The second register with the derived encoding loses nothing**: a message of
`rowDegree + 1` elements holds each true round polynomial of the batch and the sums. -/
theorem derived_lossless (side : Y.Side)
    (coded : ∀ V α, side.codec V α = RoundCodec.derived Y.rowDegree)
    (old : S.Lossless) (names : Y.Names) : (Y.reduced side).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_, Y.reduced_names _ old names⟩
  have encoded := derived_encodes_rounds ((Y.reduced side).degrees (S.view pl f point m batch'))
    le_rfl ((Y.reduced side).side_truth pl f point m batch' ζ)
    (((Y.reduced side).batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
      ((Y.reduced side).weights (S.view pl f point m batch'))) α γ β mix at' inside
  rw [← coded (S.view pl f point m batch') α] at encoded
  exact encoded

end Extra

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
