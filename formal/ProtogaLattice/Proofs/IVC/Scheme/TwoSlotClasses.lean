import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Saturation
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Tape
import ProtogaLattice.Proofs.Folding.TwoSlot.Reference
import Mathlib.Data.Set.Finite.List

/-!
# Machine classes at which the class hypotheses of the two-slot knowledge theorems hold

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5 (A1, A4), and
`paper/decisions/DR-020-refresh.md`, section 5. `LaneTwoSlotIVC.knowledgeSound`,
`knowledgeSound_of_tree_coverage`, `assumption1_of_tree_coverage` and `LocalWalk.reference_from_a1`
quantify over classes of fold adversaries, stages and extractors and take hypotheses on them. At
an empty class those theorems say nothing. This module names classes of machines at which the
hypotheses hold together and which hold every stage and every fold adversary at some budget.

The classes hold for the reason `tree_coverage_of_kernel` gives: the extractor is the constant
machine that writes one kernel vector of the key, and a break counts as an extraction. They show
that the hypotheses are jointly satisfiable at nonempty classes. They say nothing about an
extractor that has to find its output.

* `stageBounded`: a stage of at most `2 ^ bits` tapes on which every record that openings reach
  encodes within `width` bits.
* `stageBounded.stage`, `stageBounded.nifs`, `stageBounded.next`, `stageBounded_closed`: one
  table machine computes such a stage and its pending fold, an extractor without coins keeps the
  class, so `Closed` holds for it.
* `exists_stageBounded`: every stage is in the class at some `bits` and `width` when the openings
  are finitely many. `exists_foldAdmitted`: one table machine computes any fold adversary.
* `LaneTwoSlotIVC.assumption1_of_kernel`: `Assumption1` with error zero against the fold
  adversaries of any machine budget, for a key with more Boolean inputs than commitments.
* `LaneTwoSlotIVC.knowledge_classes`, `tree_coverage_classes`, `fold_classes`,
  `reference_classes`: for each stage, or each fold adversary, classes that hold it and at which
  the hypotheses hold with error zero.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC

variable {T : Types} (S : Scheme T) (R : Relations T) (base : StageWire T)

/-- A stage of at most `2 ^ bits` tapes on which every record that a list of openings reaches
from a tape's record encodes within `width` bits under `base`, as a stage record and as its
pending fold. -/
def stageBounded (bits width : ℕ) (st : Stage T T.RunningWitness) : Prop :=
  Fintype.card st.Tape ≤ 2 ^ bits ∧
    ∀ (t : st.Tape) (os : List (T.RunningWitness × T.FreshWitness ⊕ T.Break)),
      (base.stage.encode (st.claim t, os.foldl (Pending.advance S R) (st.pending t))).length ≤
          width ∧
        (base.fold.encode (StageProjection.split
          (st.claim t, os.foldl (Pending.advance S R) (st.pending t))).2).length ≤ width

variable {S R base}

/-- The pending fold of a stage's record is its fold adversary's claim. -/
theorem split_stage (st : Stage T T.RunningWitness) (t : st.Tape) :
    (StageProjection.split (st.claim t, st.pending t)).2 = st.nifs.claim t := by
  cases h : st.pending t <;> simp [StageProjection.split, Stage.nifs, h]

/-- A tape of at most `2 ^ bits` elements encodes within `bits` bits on the indexed wire. -/
theorem indexed_length_le {τ : Type} [Fintype τ] {bits : ℕ} (card : Fintype.card τ ≤ 2 ^ bits)
    (t : τ) : (((StageIndexedTape.wire base).tape τ).encode t).length ≤ bits := by
  change ((StageIndexedTape.codec τ).encode t).length ≤ bits
  rw [StageIndexedTape.length_eq]
  exact Nat.clog_le_of_le_pow card

/-- One table machine computes a stage of the class on the indexed wire. -/
theorem stageBounded.stage {bits width : ℕ} {st : Stage T T.RunningWitness}
    (h : stageBounded S R base bits width st) :
    stageAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base)
      st :=
  FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (indexed_length_le h.1)
    fun t => (h.2 t []).1

/-- One table machine computes the pending fold of a stage of the class on the indexed wire. -/
theorem stageBounded.nifs {bits width : ℕ} {st : Stage T T.RunningWitness}
    (h : stageBounded S R base bits width st) :
    foldAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base)
      st.nifs :=
  FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (indexed_length_le h.1)
    fun (t : st.Tape) => by
    have fold := (h.2 t []).2
    rw [List.foldl_nil, split_stage] at fold
    exact fold

/-- An extractor within a profile that draws no coins keeps a stage in the class. -/
theorem stageBounded.next {bits width : ℕ} {st : Stage T T.RunningWitness}
    (h : stageBounded S R base bits width st) {extract : MachineProfile}
    (noCoins : extract.tape.eval 0 = 0) (E : NifsExtractor st.nifs)
    (efficient : extractorEfficient extract (StageIndexedTape.wire base) st.nifs E) :
    stageBounded S R base bits width (st.next S R E) := by
  have coins := StageIndexedTape.coins_le extract (StageIndexedTape.wire base) E efficient
  rw [noCoins, pow_zero] at coins
  refine ⟨?_, fun t os => h.2 t.1 (E.run t.1 t.2 :: os)⟩
  change Fintype.card (st.Tape × E.Coins) ≤ 2 ^ bits
  rw [Fintype.card_prod]
  simpa only [Nat.mul_one] using Nat.mul_le_mul h.1 coins

variable (S R base) in
/-- Lemma 17's composition premise for the class: its stages give fold adversaries that one table
machine computes, and an extractor within a profile that draws no coins keeps the class. -/
theorem stageBounded_closed (bits width : ℕ) {extract : MachineProfile}
    (noCoins : extract.tape.eval 0 = 0) :
    Closed S R
      (foldAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base))
      (stageBounded S R base bits width)
      (extractorEfficient extract (StageIndexedTape.wire base)) :=
  ⟨fun _ h => h.nifs, fun _ E h efficient => h.next noCoins E efficient⟩

variable (S R) in
/-- Openings past a pending record's remaining folds do not change what the record reaches. -/
theorem foldl_advance_take (fuel : ℕ) (p : Pending T)
    (os : List (T.RunningWitness × T.FreshWitness ⊕ T.Break))
    (enough : StageReachSaturation.remaining p ≤ fuel) :
    (os.take fuel).foldl (Pending.advance S R) p = os.foldl (Pending.advance S R) p := by
  induction fuel generalizing os p with
  | zero =>
    cases p with
    | fold i => simp [StageReachSaturation.remaining] at enough
    | done e =>
      rw [List.take_zero, List.foldl_nil]
      induction os with
      | nil => rfl
      | cons o os ih => exact ih
  | succ n ih =>
    cases os with
    | nil => rfl
    | cons o os =>
      have spent := StageReachSaturation.advance_remaining S R p o
      exact ih (p.advance S R o) os (by omega)

variable (S R base) in
/-- With finitely many openings, every stage is in the class at some `bits` and `width`. -/
theorem exists_stageBounded [Finite (T.RunningWitness × T.FreshWitness ⊕ T.Break)]
    (st : Stage T T.RunningWitness) : ∃ bits width, stageBounded S R base bits width st := by
  classical
  let size (r : Claim T T.RunningWitness × Pending T) : ℕ :=
    max (base.stage.encode r).length (base.fold.encode (StageProjection.split r).2).length
  let reach (x : (t : st.Tape) × {os : List (T.RunningWitness × T.FreshWitness ⊕ T.Break) //
      os.length ≤ StageReachSaturation.remaining (st.pending t)}) : ℕ :=
    size (st.claim x.1, x.2.1.foldl (Pending.advance S R) (st.pending x.1))
  have lists (n : ℕ) : Finite {os : List (T.RunningWitness × T.FreshWitness ⊕ T.Break) //
      os.length ≤ n} := (List.finite_length_le _ n).to_subtype
  obtain ⟨width, bound⟩ := (Set.finite_range reach).bddAbove
  refine ⟨Fintype.card st.Tape, width, Nat.lt_two_pow_self.le, fun t os => ?_⟩
  have within := bound ⟨⟨t, os.take _, List.length_take_le _ _⟩, rfl⟩
  change size (st.claim t, (os.take _).foldl (Pending.advance S R) (st.pending t)) ≤ width
    at within
  rw [foldl_advance_take S R _ _ os le_rfl] at within
  exact ⟨(Nat.le_max_left ..).trans within, (Nat.le_max_right ..).trans within⟩

/-- One table machine computes any fold adversary, at a control that depends on it. -/
theorem exists_foldAdmitted (wire : StageWire T) (A : NifsAdversary T) :
    ∃ control : ℕ, foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire A := by
  classical
  let bound := ∑ t, ((wire.tape A.Tape).encode t).length
  have size (t : A.Tape) : ((wire.tape A.Tape).encode t).length ≤ bound :=
    Finset.single_le_sum (fun y _ => Nat.zero_le ((wire.tape A.Tape).encode y).length)
      (Finset.mem_univ t)
  exact ⟨_, FiniteStageAdvance.realizes_of_bound (wire.tape A.Tape) wire.fold A.claim bound size⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The scheme's openings, two accumulator witnesses with a fresh witness or a break, are
finitely many. -/
theorem finite_opening :
    Finite (X.types.RunningWitness × X.types.FreshWitness ⊕ X.types.Break) := by
  have ring : Finite (RqC q N) :=
    Finite.of_injective (fun x : RqC q N => x.coeff) fun _ _ h => RqC.ext_coeff (congrFun h)
  have kinds : Finite CircuitKind :=
    Finite.of_injective (fun kind : CircuitKind => kind = .light) fun a b h => by
      cases a <;> cases b <;> simp_all
  have slots : Finite (Slots (Fin (2 ^ ℓ₁) → RqC q N)) :=
    Finite.of_injective (fun w : Slots (Fin (2 ^ ℓ₁) → RqC q N) => (w.light, w.refresh))
      fun a b h => by
        cases a
        cases b
        simp_all
  change Finite (Slots (Fin (2 ^ ℓ₁) → RqC q N) × (CircuitKind × (Fin (2 ^ ℓ₁) → RqC q N)) ⊕
    (Fin (2 ^ ℓ₁) → RqC q N))
  infer_instance

/-- The fold's knowledge soundness holds with no error once the extractor's control holds a
kernel vector: for a key with more Boolean inputs than commitments and a Module-SIS bound
`β ≥ 1`, against the fold adversaries of any machine budget, some constant-output budget admits
an extractor that writes one break on every tape. -/
theorem assumption1_of_kernel (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) (foldCost : MachineProfile) :
    ∃ n, Assumption1 X.scheme (X.relations βf β lay) (foldAdmitted foldCost wire)
      (extractorEfficient (ConstantOutput.profile n) wire) 0 := by
  classical
  obtain ⟨v, broken⟩ := X.exists_break βf β lay hβ wide
  let bytes := wire.opening.encode (.inr v)
  refine ⟨bytes.length, fun A _ => ?_⟩
  let E : NifsExtractor A := { Coins := Fin 0 → Bool, run := fun _ _ => .inr v }
  refine ⟨E, ⟨0, Equiv.refl _, fun _ _ => bytes, ConstantOutput.admitted bytes, fun _ _ => rfl⟩,
    ?_⟩
  have none : E.failures X.scheme (X.relations βf β lay) = ∅ :=
    Finset.filter_false_of_mem fun _ _ ⟨_, _, _, lost⟩ => lost broken
  simp [none]

/-- Classes at which the class hypotheses of `knowledgeSound` hold together, for a key with more
Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`. For every stage, in particular
the first stage of every adversary, some budgets `n`, `bits` and `width` give: `Assumption1` with
error zero for the fold adversaries that one table machine of that size computes and the
extractors within the constant-output profile `n`; `Closed` for those two classes and the stages
of `stageBounded`; and the stage in that class. The extractor writes one kernel vector. -/
theorem knowledge_classes (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (st : Stage X.types (Slots X.shape.AccWitness)) :
    ∃ n bits width,
      Assumption1 X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) 0 ∧
      Closed X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (stageBounded X.scheme (X.relations βf β lay) base bits width)
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) ∧
      stageBounded X.scheme (X.relations βf β lay) base bits width st := by
  have := X.finite_opening
  obtain ⟨bits, width, member⟩ := exists_stageBounded X.scheme (X.relations βf β lay) base st
  obtain ⟨n, fold⟩ := X.assumption1_of_kernel βf β lay hβ wide (StageIndexedTape.wire base)
    (FiniteStageAdvance.boundedProfile bits width)
  exact ⟨n, bits, width, fold, stageBounded_closed X.scheme (X.relations βf β lay) base bits width
    (by simp [ConstantOutput.profile]), member⟩

/-- Classes at which the class hypotheses of `knowledgeSound_of_tree_coverage` and
`assumption1_of_tree_coverage` hold together, for a key with more Boolean inputs than commitments
and a Module-SIS bound `β ≥ 1`. For every stage, some budgets give
`two_slot_fold_tree_coverage` with error zero, `Closed` and the stage in its class, at the classes
of `knowledge_classes`. The search returns no tree and its extractor writes one kernel vector. -/
theorem tree_coverage_classes (Ch : ChallengeSet (negaNorm q N)) (βf β : ℕ)
    (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (st : Stage X.types (Slots X.shape.AccWitness)) :
    ∃ n bits width,
      X.two_slot_fold_tree_coverage Ch βf β lay
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) 0 ∧
      Closed X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (stageBounded X.scheme (X.relations βf β lay) base bits width)
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) ∧
      stageBounded X.scheme (X.relations βf β lay) base bits width st := by
  have := X.finite_opening
  obtain ⟨bits, width, member⟩ := exists_stageBounded X.scheme (X.relations βf β lay) base st
  obtain ⟨n, covered⟩ := X.tree_coverage_of_kernel Ch βf β lay hβ wide
    (StageIndexedTape.wire base) (FiniteStageAdvance.boundedProfile bits width)
    ⟨st.nifs, member.nifs⟩
  exact ⟨n, bits, width, covered, stageBounded_closed X.scheme (X.relations βf β lay) base bits
    width (by simp [ConstantOutput.profile]), member⟩

/-- Classes at which the class hypotheses of `LocalWalk.reference_from_a1` hold together at the
two-slot scheme, for a key with more Boolean inputs than commitments and a Module-SIS bound
`β ≥ 1`. For every fold adversary, some control and constant-output budget give `Assumption1`
with error zero for the fold adversaries that one machine of that control computes, and the
adversary in that class. -/
theorem fold_classes (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) (A : NifsAdversary X.types) :
    ∃ n control,
      Assumption1 X.scheme (X.relations βf β lay)
        (foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire)
        (extractorEfficient (ConstantOutput.profile n) wire) 0 ∧
      foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire A := by
  obtain ⟨control, member⟩ := exists_foldAdmitted wire A
  obtain ⟨n, fold⟩ := X.assumption1_of_kernel βf β lay hβ wide wire ⟨control, 0, Polynomial.X + 1⟩
  exact ⟨n, control, fold, member⟩

/-- `fold_classes` for the one-fold adversary projected from a uniform finite tape, the adversary
of `LocalWalk.reference_from_a1`. -/
theorem reference_classes (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) {V Tape : Type} [Fintype Tape] [Nonempty Tape]
    (attempt : V → Option (FoldClaim X.types)) (v : Tape → V) :
    ∃ n control,
      Assumption1 X.scheme (X.relations βf β lay)
        (foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire)
        (extractorEfficient (ConstantOutput.profile n) wire) 0 ∧
      foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire (LocalWalk.projected attempt v) :=
  X.fold_classes βf β lay hβ wide wire (LocalWalk.projected attempt v)

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
