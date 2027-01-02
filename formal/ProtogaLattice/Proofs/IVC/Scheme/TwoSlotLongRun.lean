import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotFoldCoverage

/-!
# Long runs of the two-slot IVC from one additive knowledge assumption on a fold

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5 (A1, A4), and
`paper/decisions/DR-020-refresh.md`, section 5. Bitansky, Canetti, Chiesa and Tromer, "Recursive
Composition and Bootstrapping for SNARKs and Proof-Carrying Data" (ePrint 2012/095), Remark 6.3:
recursive extraction reaches polynomial depth only when each extractor costs its prover plus a
fixed overhead.

`LaneTwoSlotIVC.knowledgeSoundAt` takes the fold's knowledge soundness and two closure premises on
a class of stages per remaining depth. With an extractor that only writes its openings, the next
stage runs the stage and the extractor side by side, so no family of profiles that grows by a
fixed amount per stage is closed. `two_slot_additive_fold_knowledge` assumes instead that the
next stage stays in a class of profiles and stages and that one machine within the stage's
profile plus a fixed overhead `c` computes it. It is a knowledge assumption in the sense of BCCT,
not a falsifiable one. `Proofs.IVC.Scheme.TwoSlotAdditiveInstance` proves it at a class that
holds any given stage, through an extractor that writes one kernel vector.

* `MachineProfile.plus`: a profile with `n` copies of an overhead.
* `Chain.Within`, `Chain.Within.last`: one machine within `P.plus c (j + i)` computes the `i`-th
  stage of a chain, and so the last one within `P.plus c (j + k)`.
* `AdditiveStep`, `additiveStep_empty`, `additiveStep_of_profiles`: the one-fold premise for a
  class of profiles and stages, its instance at the empty class, and the form on a class of
  profiles that gives it.
* `additive_chain`: from `AdditiveStep` and `CircuitSound`, `k` stages from a stage of the class
  within `P.plus c j` stay within their profiles and leave at most an `x + k ε` share of
  failures.
* `FoldOfStage`, `Prepends`, `assumption1_of_additive`: the premise gives `Assumption1` for the
  pending folds of the stages in the class, with the extractors that take some such stage one
  overhead up. These two classes forget the stage, so they are not closed: `additive_chain`
  works on stages.
* `hardwired`, `hardwired_admitted`, `opening_of_additive`, `not_additiveStep_of_unopened`: with
  `ε < 1` the premise gives every accepted fold claim that the class holds as a hardwired stage
  an opening of both instances or a break, so it is false where some accepted fold has neither.
* `breakReport`, `additive_of_break_report`: a break of the relations gives the premise with no
  error once the class is kept and writing the break over every pending fold costs at most the
  overhead.
* `LaneTwoSlotIVC.two_slot_additive_fold_knowledge`: the assumption for the two-slot scheme:
  `AdditiveStep` at a class that holds a stage one machine computes, with an error that is not
  negative.
* `LaneTwoSlotIVC.additive_fold_one`, `additive_fold_false_of_empty`,
  `additive_fold_false_of_neg`: it holds at the error 1 at a class that holds such a stage and
  that some extractor keeps, and it is false at the empty class and at a negative error.
* `LaneTwoSlotIVC.assumption1_of_additive_fold`, `opening_of_additive_fold`,
  `additive_fold_of_kernel`: its relation to `Assumption1`, what it forces, and the hardwired
  kernel vector that satisfies it at a large overhead.
* `LaneTwoSlotIVC.knowledgeSound_of_additive_fold`: Lemma 17's conclusion for claims of at most
  `n` steps, with the stage after `k` extractions within `P.plus c k` and at most an `n ε` share
  of failures.
-/

namespace ProtogaLattice.Protocols.IVC

/-- `P` with `n` copies of the overhead `c` in control, random tape and expected time. -/
noncomputable def MachineProfile.plus (P c : MachineProfile) (n : ℕ) : MachineProfile :=
  ⟨P.control + n * c.control, P.tape + n • c.tape, P.time + n • c.time⟩

theorem MachineProfile.plus_zero (P c : MachineProfile) : P.plus c 0 = P := by
  cases P
  simp [MachineProfile.plus]

theorem MachineProfile.plus_succ (P c : MachineProfile) (n : ℕ) :
    (P.plus c n).plus c 1 = P.plus c (n + 1) := by
  simp only [MachineProfile.plus, MachineProfile.mk.injEq]
  exact ⟨by ring, by rw [add_assoc, ← add_nsmul], by rw [add_assoc, ← add_nsmul]⟩

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Finset ProtogaLattice.Protocols.IVC

variable {T : Types} {S : Scheme T} {R : Relations T} (wire : StageWire T)

/-- One machine within `P.plus c (j + i)` computes the `i`-th stage of the chain, for every stage
of it, the first at `i = 0`. -/
def _root_.ProtogaLattice.Protocols.IVC.Chain.Within (P c : MachineProfile) :
    {st : Stage T T.RunningWitness} → {k : ℕ} → Chain S R st k → ℕ → Prop
  | st, _, .nil _ => fun j => stageAdmitted (P.plus c j) wire st
  | st, _, .cons _ _ rest => fun j =>
      stageAdmitted (P.plus c j) wire st ∧ rest.Within P c (j + 1)

/-- One machine within `P.plus c (j + k)` computes the last stage of a chain of `k` stages that
is within its profiles from `j`. -/
theorem _root_.ProtogaLattice.Protocols.IVC.Chain.Within.last {P c : MachineProfile}
    {st : Stage T T.RunningWitness} {k : ℕ} (ch : Chain S R st k) :
    ∀ j, ch.Within wire P c j → stageAdmitted (P.plus c (j + k)) wire ch.last := by
  induction ch with
  | nil st => exact fun _ within => within
  | cons st E rest ih =>
    intro j within
    have up := ih (j + 1) within.2
    rwa [Nat.add_right_comm, Nat.add_assoc] at up

variable (S R) in
/-- The one-fold premise with an additive overhead. `limit` is a class of profiles and stages.
Every stage of the class at a profile `P` that one machine within `P` computes has an extractor
for its pending fold that fails on at most an `ε` share of the tapes and coins, and with which
the next stage is in the class at `P.plus c 1` and one machine within `P.plus c 1` computes it.

The class reads the stage and not the profile alone. A class of profiles cannot bound the tapes
or the records of the stages that a profile admits, and every instance known here needs such a
bound (`StageProduct.framed_next`, `additiveStep_of_break`). The form on a class of profiles
that is closed under `plus c 1` gives this one (`additiveStep_of_profiles`). -/
def AdditiveStep (limit : MachineProfile → Stage T T.RunningWitness → Prop) (c : MachineProfile)
    (ε : ℝ) : Prop :=
  ∀ (P : MachineProfile) (st : Stage T T.RunningWitness), limit P st → stageAdmitted P wire st →
    ∃ E : NifsExtractor st.nifs, limit (P.plus c 1) (st.next S R E) ∧
      stageAdmitted (P.plus c 1) wire (st.next S R E) ∧
        ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins)

/-- The premise holds at the empty class, for every overhead and error. It says nothing there. -/
theorem additiveStep_empty (c : MachineProfile) (ε : ℝ) :
    AdditiveStep S R wire (fun _ _ => False) c ε :=
  fun _ _ none => none.elim

/-- The premise on a class of profiles gives `AdditiveStep`. When every stage that one machine
within a profile `P` of `inClass` computes has an extractor with at most an `ε` share of failures
and a next stage within `P.plus c 1`, and `inClass` is closed under `plus c 1`, the premise holds
at the class that reads the profile alone. -/
theorem additiveStep_of_profiles {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (closed : ∀ P, inClass P → inClass (P.plus c 1))
    (step : ∀ (P : MachineProfile) (st : Stage T T.RunningWitness), inClass P →
      stageAdmitted P wire st → ∃ E : NifsExtractor st.nifs,
        stageAdmitted (P.plus c 1) wire (st.next S R E) ∧
          ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins)) :
    AdditiveStep S R wire (fun P _ => inClass P) c ε := fun P st member at_ =>
  let ⟨E, up, lost⟩ := step P st member at_
  ⟨E, closed P member, up, lost⟩

/-- Lemma 17's reverse extraction with an additive overhead per stage. From a stage of the class
at `P.plus c j` that one machine within that profile computes and whose bad tapes with `k` stages
left are at most an `x` share, `k` extractors of `AdditiveStep` keep every stage within its
profile, end in the class at `P.plus c (j + k)`, and leave at most an `x + k ε` share of
failures. -/
theorem additive_chain {acc : Claim T T.RunningWitness → Prop}
    {limit : MachineProfile → Stage T T.RunningWitness → Prop} {c : MachineProfile} {ε : ℝ}
    (step : AdditiveStep S R wire limit c ε) (sound : S.CircuitSound R) (P : MachineProfile) :
    ∀ (k j : ℕ) (st : Stage T T.RunningWitness) (x : ℝ),
      limit (P.plus c j) st → stageAdmitted (P.plus c j) wire st →
      ((st.bad S R acc k).card : ℝ) ≤ x * Fintype.card st.Tape →
      ∃ ch : Chain S R st k, ch.Within wire P c j ∧ limit (P.plus c (j + k)) ch.last ∧
        ((ch.last.failuresOf S R acc).card : ℝ) ≤ (x + k * ε) * Fintype.card ch.last.Tape
  | 0, _, st, x, member, at_, bad => by
    refine ⟨.nil st, at_, member, ?_⟩
    simp only [Chain.last, Nat.cast_zero, zero_mul, add_zero]
    exact (Nat.cast_le.mpr (card_le_card (Stage.failures_subset_bad S R acc st))).trans bad
  | k + 1, j, st, x, member, at_, bad => by
    obtain ⟨E, kept, up, lost⟩ := step _ st member at_
    rw [MachineProfile.plus_succ] at up kept
    have next : (((st.next S R E).bad S R acc k).card : ℝ) ≤
        (x + ε) * Fintype.card (st.next S R E).Tape := by
      have tapes : Fintype.card (st.next S R E).Tape =
          Fintype.card st.Tape * Fintype.card E.Coins := Fintype.card_prod _ _
      have pairs : Fintype.card (st.nifs.Tape × E.Coins) =
          Fintype.card st.Tape * Fintype.card E.Coins := Fintype.card_prod _ _
      rw [tapes]
      rw [show Fintype.card (st.Tape × E.Coins) = Fintype.card (st.nifs.Tape × E.Coins) from rfl,
        pairs] at lost
      have both : (((st.next S R E).bad S R acc k).card : ℝ) ≤
          ((st.bad S R acc (k + 1)).card : ℝ) * Fintype.card E.Coins +
            ((E.failures S R).card : ℝ) := by
        exact_mod_cast Stage.card_bad_next acc sound st E k
      have scaled := mul_le_mul_of_nonneg_right bad (Nat.cast_nonneg (Fintype.card E.Coins))
      push_cast at lost ⊢
      linarith
    obtain ⟨ch, within, last, bound⟩ :=
      additive_chain step sound P k (j + 1) (st.next S R E) (x + ε) kept up next
    refine ⟨.cons st E ch, ⟨at_, within⟩, ?_, ?_⟩
    · rwa [Nat.add_right_comm, Nat.add_assoc] at last
    · have sum : x + ε + k * ε = x + ((k + 1 : ℕ) : ℝ) * ε := by push_cast; ring
      rw [sum] at bound
      exact bound

/-- The fold adversary is the pending fold of a stage of the class at a profile within which one
machine computes it. -/
def FoldOfStage (limit : MachineProfile → Stage T T.RunningWitness → Prop)
    (A : NifsAdversary T) : Prop :=
  ∃ (P : MachineProfile) (st : Stage T T.RunningWitness),
    limit P st ∧ stageAdmitted P wire st ∧ st.nifs = A

variable (S R) in
/-- With this extractor, some stage of the class that projects to the adversary has its next
stage in the class and within its profile plus one overhead. -/
def Prepends (limit : MachineProfile → Stage T T.RunningWitness → Prop) (c : MachineProfile)
    (A : NifsAdversary T) (E : NifsExtractor A) : Prop :=
  ∃ (P : MachineProfile) (st : Stage T T.RunningWitness) (same : st.nifs = A),
    limit P st ∧ stageAdmitted P wire st ∧ limit (P.plus c 1) (st.next S R (same ▸ E)) ∧
      stageAdmitted (P.plus c 1) wire (st.next S R (same ▸ E))

/-- `AdditiveStep` gives HyperNova's Assumption 1 at the same error, for the pending folds of the
stages in the class and the extractors that take such a stage one overhead up. -/
theorem assumption1_of_additive {limit : MachineProfile → Stage T T.RunningWitness → Prop}
    {c : MachineProfile} {ε : ℝ} (step : AdditiveStep S R wire limit c ε) :
    Assumption1 S R (FoldOfStage wire limit) (Prepends S R wire limit c) ε := by
  rintro _ ⟨P, st, allowed, at_, rfl⟩
  obtain ⟨E, kept, up, lost⟩ := step P st allowed at_
  exact ⟨E, ⟨P, st, rfl, allowed, at_, kept, up⟩, lost⟩

/-- The stage with one tape that holds a claim and the fold claim `f` pending at step `1`. -/
def hardwired (claim : Claim T T.RunningWitness) (f : FoldClaim T) :
    Stage T T.RunningWitness where
  Tape := Unit
  claim _ := claim
  pending _ := .fold 1 claim.z0 claim.zn [] f

/-- The constant machine computes a hardwired stage within every profile whose control holds the
encoded record plus 14 units and whose time is at least `n + 2` at every input length `n`. -/
theorem hardwired_admitted (P : MachineProfile) (claim : Claim T T.RunningWitness)
    (f : FoldClaim T)
    (space : (wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length + 14 ≤ P.control)
    (time : ∀ n, n + 2 ≤ P.time.eval n) : stageAdmitted P wire (hardwired claim f) :=
  ⟨fun _ _ => wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f),
    ConstantOutput.admitted_within _ P space time, fun _ => rfl⟩

/-- With an error below one, `AdditiveStep` gives every accepted fold claim an opening of both
instances or a break, once the class holds the claim as a hardwired stage at a profile within
which one machine computes that stage. So the premise is false for relations with an accepted
fold that nothing opens and no break. -/
theorem opening_of_additive {limit : MachineProfile → Stage T T.RunningWitness → Prop}
    {c : MachineProfile} {ε : ℝ} (step : AdditiveStep S R wire limit c ε) (small : ε < 1)
    (P : MachineProfile) (claim : Claim T T.RunningWitness) (f : FoldClaim T)
    (allowed : limit P (hardwired claim f))
    (computed : stageAdmitted P wire (hardwired claim f)) (accepted : f.Accepted S R) :
    ∃ o, f.Extracted R o := by
  classical
  obtain ⟨E, -, -, lost⟩ := step P (hardwired claim f) allowed computed
  by_contra none
  have all : E.failures S R = univ :=
    filter_true_of_mem fun d _ => ⟨f, rfl, accepted, fun found => none ⟨_, found⟩⟩
  rw [all, card_univ] at lost
  change ((Fintype.card ((hardwired claim f).Tape × E.Coins) : ℕ) : ℝ) ≤ _ at lost
  have positive : (0 : ℝ) < Fintype.card ((hardwired claim f).Tape × E.Coins) := by
    exact_mod_cast Fintype.card_pos
  nlinarith

/-- `AdditiveStep` is false at every error below one for relations with an accepted fold claim
that nothing opens and no break, at a class that holds the claim as a hardwired stage at a
profile within which one machine computes that stage. -/
theorem not_additiveStep_of_unopened
    {limit : MachineProfile → Stage T T.RunningWitness → Prop} {c : MachineProfile} {ε : ℝ}
    (small : ε < 1) (P : MachineProfile) (claim : Claim T T.RunningWitness) (f : FoldClaim T)
    (allowed : limit P (hardwired claim f))
    (computed : stageAdmitted P wire (hardwired claim f)) (accepted : f.Accepted S R)
    (unopened : ∀ o, ¬ f.Extracted R o) :
    ¬ AdditiveStep S R wire limit c ε := fun step =>
  (opening_of_additive wire step small P claim f allowed computed accepted).elim unopened

/-- The extractor that writes one break on every tape, with no coins. -/
def breakReport (st : Stage T T.RunningWitness) (b : T.Break) : NifsExtractor st.nifs where
  Coins := Unit
  run _ _ := .inr b

/-- A break of the relations gives `AdditiveStep` with no error for every class and overhead
that keep the class and pay for writing the break over every pending fold. The condition `report`
is about machines and the class alone. -/
theorem additive_of_break_report {limit : MachineProfile → Stage T T.RunningWitness → Prop}
    {c : MachineProfile} {b : T.Break} (broken : R.breaks b)
    (report : ∀ (P : MachineProfile) (st : Stage T T.RunningWitness), limit P st →
      stageAdmitted P wire st → limit (P.plus c 1) (st.next S R (breakReport st b)) ∧
        stageAdmitted (P.plus c 1) wire (st.next S R (breakReport st b))) :
    AdditiveStep S R wire limit c 0 := by
  classical
  intro P st allowed at_
  obtain ⟨kept, up⟩ := report P st allowed at_
  refine ⟨breakReport st b, kept, up, ?_⟩
  have none : (breakReport st b).failures S R = ∅ :=
    filter_false_of_mem fun _ _ ⟨_, _, _, lost⟩ => lost broken
  simp [none]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Params.TwoSlot (limit digitRange)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- Additive knowledge soundness of one fold of the two-slot scheme, for the relations at the
fresh bound `βf` and the Module-SIS bound `β`. Three statements: `ε` is not negative, the class
holds a stage at a profile within which one machine computes it, and `AdditiveStep` for the
scheme. Take a stage of
Lemma 17's reverse extraction, a claim and a pending fold on each tape, in the class `inClass` at
a profile `P`, that one deterministic machine within `P` computes under the encodings `wire`. Its
pending fold has an extractor with uniform coins that returns an opening of both instances or a
break on all but an `ε` share of the tapes and coins with an accepted fold, and with which the
next stage is in the class at `P.plus c 1` and one machine within `P.plus c 1` computes it: the
same claim, and the extraction advanced on the extractor's output. The overhead `c` and the error
`ε` do not depend on `P`.

The class is over profiles and stages. An earlier form took a class of profiles and asked nothing
of the next stage but its machine. No class of profiles that admits a stage was shown to satisfy
it: a profile bounds neither the tapes nor the records of the stages it admits, and the next
stage's tape is encoded with no relation to the stage's (`StageProduct.projection_obstruction`).
`additive_fold_classes` gives this form at a class that holds any given stage.

This is a knowledge assumption and not a falsifiable one: it asserts an extractor for every
machine, and no experiment decides whether one exists. It is the additive form of HyperNova's
Assumption 1 that BCCT (ePrint 2012/095, Remark 6.3) needs for recursion of polynomial depth. The
instances proved here hold through one hardwired kernel vector (`additive_fold_of_kernel`,
`additive_fold_classes`) and show nothing about an extractor that finds its output. Rewinding
does not give it: a rewinding extractor runs its prover several times.

`AdditiveStep` alone holds at the empty class for every overhead and every error, a negative
one included (`additiveStep_empty`). That lemma is about `AdditiveStep` and stays. The
assumption excludes the class in its statement, since a record beside the statement does not
stop a caller from naming the empty class: `additive_fold_false_of_empty`,
`additive_fold_false_of_neg`. A stage with no tape is in a class and bounds no `ε`, which is
why the sign of `ε` is stated. -/
def two_slot_additive_fold_knowledge (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (wire : StageWire X.types)
    (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
    (c : MachineProfile) (ε : ℝ) : Prop :=
  0 ≤ ε ∧ (∃ P st, inClass P st ∧ stageAdmitted P wire st) ∧
    AdditiveStep X.scheme (X.relations βf β lay) wire inClass c ε

variable {X}

/-- **The assumption holds at the error 1** at a class that holds a stage one machine computes
and that some extractor keeps: every stage of the class that one machine within its profile
computes has an extractor with which the next stage is in the class one overhead up and one
machine within that profile computes it. An extractor fails on at most all tapes and coins. -/
theorem additive_fold_one {βf β : ℕ} {lay : ∀ kind, X.Layout kind} {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} (member : ∃ P st, inClass P st ∧ stageAdmitted P wire st)
    (kept : ∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)),
      inClass P st → stageAdmitted P wire st → ∃ E : NifsExtractor st.nifs,
        inClass (P.plus c 1) (st.next X.scheme (X.relations βf β lay) E) ∧
          stageAdmitted (P.plus c 1) wire (st.next X.scheme (X.relations βf β lay) E)) :
    X.two_slot_additive_fold_knowledge βf β lay wire inClass c 1 :=
  ⟨zero_le_one, member, fun P st allowed computed =>
    let ⟨E, next, up⟩ := kept P st allowed computed
    ⟨E, next, up, by
      rw [one_mul]
      exact_mod_cast Finset.card_le_univ _⟩⟩

variable (X) in
/-- **The assumption is false at the empty class**, for every overhead and every error. -/
theorem additive_fold_false_of_empty (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (wire : StageWire X.types) (c : MachineProfile) (ε : ℝ) :
    ¬ X.two_slot_additive_fold_knowledge βf β lay wire (fun _ _ => False) c ε :=
  fun ⟨_, ⟨_, _, empty, _⟩, _⟩ => empty

variable (X) in
/-- **The assumption is false at a negative error.** -/
theorem additive_fold_false_of_neg (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (wire : StageWire X.types)
    (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
    (c : MachineProfile) {ε : ℝ} (neg : ε < 0) :
    ¬ X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε :=
  fun fold => absurd fold.1 (not_le.mpr neg)

/-- The assumption gives the fold's knowledge soundness (`Assumption1`) at the same error, for
the pending folds of the stages in the class and the extractors that take such a stage one
overhead up. -/
theorem assumption1_of_additive_fold {βf β : ℕ} {lay : ∀ kind, X.Layout kind}
    {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) :
    Assumption1 X.scheme (X.relations βf β lay) (FoldOfStage wire inClass)
      (Prepends X.scheme (X.relations βf β lay) wire inClass c) ε :=
  assumption1_of_additive wire fold.2.2

/-- With an error below one, the assumption gives every accepted fold claim an opening of both
instances or a Module-SIS solution, once the class holds the claim as a hardwired stage at a
profile within which one machine computes that stage (`hardwired_admitted`: the constant machine
does, given the control and the time). The assumption therefore depends on the fold: it is false
at bounds where some accepted fold has neither. -/
theorem opening_of_additive_fold {βf β : ℕ} {lay : ∀ kind, X.Layout kind}
    {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) (small : ε < 1)
    (P : MachineProfile) (claim : Claim X.types (Slots X.shape.AccWitness))
    (f : FoldClaim X.types) (allowed : inClass P (hardwired claim f))
    (computed : stageAdmitted P wire (hardwired claim f))
    (accepted : f.Accepted X.scheme (X.relations βf β lay)) :
    ∃ o, f.Extracted (X.relations βf β lay) o :=
  opening_of_additive wire fold.2.2 small P claim f allowed computed accepted

variable (X) in
/-- The assumption holds with no error once the overhead pays for one hardwired kernel vector.
For a key with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`, some vector
is a break. Every break `v` gives the assumption with error zero for every class that holds a
stage one machine computes and every
overhead that keep the class and within which a machine writes `v` over each pending fold of a
stage of the class. So the assumption, like `Assumption1`, says nothing unless the overhead is
below that vector's size. The premise on the machine that writes `v` is a hypothesis here.
`additive_fold_classes` proves it at a class of table machines. v1's key of `2^19` ring elements
at rank `17` is that wide (`FixedSetupKernel.commitment_card_lt`). -/
theorem additive_fold_of_kernel (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool)) :
    (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
      ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
        ∀ (wire : StageWire X.types)
          (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
          (c : MachineProfile),
          (∃ P st, inClass P st ∧ stageAdmitted P wire st) →
          (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P st →
            stageAdmitted P wire st →
            inClass (P.plus c 1) (st.next X.scheme (X.relations βf β lay) (breakReport st v)) ∧
              stageAdmitted (P.plus c 1) wire
                (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
          X.two_slot_additive_fold_knowledge βf β lay wire inClass c 0 :=
  ⟨X.exists_break βf β lay hβ wide,
    fun _ broken wire _ _ member report =>
      ⟨le_rfl, member, additive_of_break_report wire broken report⟩⟩

/-- Knowledge soundness of the two-slot IVC over the steps on the lane cube for claims of at most
`n` steps at any `n`, from `two_slot_additive_fold_knowledge` in place of `Assumption1` and both
closure premises of `knowledgeSoundAt`. Take sound step circuits, a cap of at most `64`, an
honest bound that fits `K` digits, and an adversary whose first stage is in the class at `P` and
one machine within `P` computes. Some `n` extractors keep the stage after `k` of them within
`P.plus c k`, so the last stage is in the class at `P.plus c n` and one machine within
`P.plus c n` computes it, and at most an `n ε` share of its tapes carry an accepted claim without
a valid extraction: the witnesses of a valid run, two preimages with one hash, or a break. A
break counts as valid, so the conclusion bounds nothing about a run once the control of
`P.plus c n` holds a kernel vector of the key (`exists_break`). -/
theorem knowledgeSound_of_additive_fold (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (βf β : ℕ)
    {wire : StageWire X.types}
    {inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) (P : MachineProfile)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (start : inClass P (A.stage X.scheme fun _ _ W => W))
    (hs : stageAdmitted P wire (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Within wire P c 0 ∧ inClass (P.plus c n) ch.last ∧
        stageAdmitted (P.plus c n) wire ch.last ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  classical
  have first : (((A.stage X.scheme fun _ _ W => W).bad X.scheme (X.relations βf β lay)
      (X.scheme.Accepts X.finalCheck) n).card : ℝ) ≤
      0 * Fintype.card (A.stage X.scheme fun _ _ W => W).Tape := by
    have none : (A.stage X.scheme fun _ _ W => W).bad X.scheme (X.relations βf β lay)
        (X.scheme.Accepts X.finalCheck) n = ∅ :=
      filter_false_of_mem fun t _ ⟨accepted, bad⟩ => bad (Pending.good_start
        (X.scheme.accepts_mono (fun _ _ _ h => X.finalCheck_relaxes βf β lay hcap fits h)
          accepted) (hn t))
    simp [none]
  obtain ⟨ch, kept, member, bound⟩ := additive_chain wire fold.2.2 (X.circuitSound βf β lay sound) P
    n 0 (A.stage X.scheme fun _ _ W => W) 0 (by rwa [MachineProfile.plus_zero])
    (by rwa [MachineProfile.plus_zero]) first
  have last := Chain.Within.last wire ch 0 kept
  rw [Nat.zero_add] at last member
  rw [zero_add] at bound
  exact ⟨ch, kept, member, last, bound⟩

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
