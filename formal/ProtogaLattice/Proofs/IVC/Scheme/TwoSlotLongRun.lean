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
fixed amount per stage is closed. `two_slot_additive_fold_knowledge` assumes instead that one
machine within the stage's profile plus a fixed overhead `c` computes the whole next stage. It is
a knowledge assumption in the sense of BCCT, not a falsifiable one, and nothing here proves it for
an overhead below the size of a kernel vector of the key.

* `MachineProfile.plus`: a profile with `n` copies of an overhead.
* `FoldOfStage`, `Prepends`, `assumption1_of_additive`: the one-fold premise, an extractor for
  each stage of the class with which the next stage is one overhead up, gives `Assumption1` for
  the pending folds of those stages, with the extractors that take some such stage one overhead
  up. These two classes forget the stage, so they are not closed.
* `opening_of_additive`: with `ε < 1` the premise gives every accepted fold claim that a profile
  of the class can hold an opening of both instances or a break.
* `breakReport`, `additive_of_break_report`: a break of the relations gives the premise with no
  error once writing it over every pending fold costs at most the overhead.
* `LaneTwoSlotIVC.two_slot_additive_fold_knowledge`: the assumption for the two-slot scheme.
* `LaneTwoSlotIVC.assumption1_of_additive_fold`, `opening_of_additive_fold`,
  `additive_fold_of_kernel`: its relation to `Assumption1`, what it forces, and the hardwired
  kernel vector that satisfies it at a large overhead.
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

/-- The fold adversary is the pending fold of a stage that one machine within a profile of the
class computes. -/
def FoldOfStage (limit : MachineProfile → Prop) (A : NifsAdversary T) : Prop :=
  ∃ (P : MachineProfile) (st : Stage T T.RunningWitness),
    limit P ∧ stageAdmitted P wire st ∧ st.nifs = A

variable (S R) in
/-- With this extractor, some stage of the class that projects to the adversary has its next
stage within its profile plus one overhead. -/
def Prepends (limit : MachineProfile → Prop) (c : MachineProfile) (A : NifsAdversary T)
    (E : NifsExtractor A) : Prop :=
  ∃ (P : MachineProfile) (st : Stage T T.RunningWitness) (same : st.nifs = A),
    limit P ∧ stageAdmitted P wire st ∧ stageAdmitted (P.plus c 1) wire (st.next S R (same ▸ E))

/-- The one-fold premise gives HyperNova's Assumption 1 at the same error,
for the pending folds of the stages in the class and the extractors that take such a stage one
overhead up. -/
theorem assumption1_of_additive {limit : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (step : ∀ (P' : MachineProfile) (st : Stage T T.RunningWitness), limit P' →
      stageAdmitted P' wire st → ∃ E : NifsExtractor st.nifs,
        stageAdmitted (P'.plus c 1) wire (st.next S R E) ∧
          ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins)) :
    Assumption1 S R (FoldOfStage wire limit) (Prepends S R wire limit c) ε := by
  rintro _ ⟨P, st, allowed, at_, rfl⟩
  obtain ⟨E, up, lost⟩ := step P st allowed at_
  exact ⟨E, ⟨P, st, rfl, allowed, at_, up⟩, lost⟩

/-- With an error below one, the one-fold premise gives every accepted fold claim an opening of
both instances or a break, once a profile of the class holds the claim as a hardwired stage. So
the premise is false for relations with an accepted fold that nothing opens and no break. -/
theorem opening_of_additive {limit : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (step : ∀ (P' : MachineProfile) (st : Stage T T.RunningWitness), limit P' →
      stageAdmitted P' wire st → ∃ E : NifsExtractor st.nifs,
        stageAdmitted (P'.plus c 1) wire (st.next S R E) ∧
          ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins))
    (small : ε < 1) (P : MachineProfile) (allowed : limit P) (claim : Claim T T.RunningWitness)
    (f : FoldClaim T) (accepted : f.Accepted S R)
    (space : (wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length + 14 ≤ P.control)
    (time : ∀ n, n + 2 ≤ P.time.eval n) :
    ∃ o, f.Extracted R o := by
  classical
  let st : Stage T T.RunningWitness :=
    { Tape := Unit, claim := fun _ => claim, pending := fun _ => .fold 1 claim.z0 claim.zn [] f }
  obtain ⟨E, -, lost⟩ := step P st allowed
    ⟨fun _ _ => wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f),
      ConstantOutput.admitted_within _ P space time, fun _ => rfl⟩
  by_contra none
  have all : E.failures S R = univ :=
    filter_true_of_mem fun d _ => ⟨f, rfl, accepted, fun found => none ⟨_, found⟩⟩
  rw [all, card_univ] at lost
  change ((Fintype.card (st.Tape × E.Coins) : ℕ) : ℝ) ≤ _ at lost
  have positive : (0 : ℝ) < Fintype.card (st.Tape × E.Coins) := by
    exact_mod_cast Fintype.card_pos
  nlinarith

/-- The extractor that writes one break on every tape, with no coins. -/
def breakReport (st : Stage T T.RunningWitness) (b : T.Break) : NifsExtractor st.nifs where
  Coins := Unit
  run _ _ := .inr b

/-- A break of the relations gives the one-fold premise with no error for every overhead that
pays for writing it over each pending fold. The condition `report` is about machines alone. -/
theorem additive_of_break_report {limit : MachineProfile → Prop} {c : MachineProfile}
    {b : T.Break} (broken : R.breaks b)
    (report : ∀ (P' : MachineProfile) (st : Stage T T.RunningWitness), limit P' →
      stageAdmitted P' wire st →
      stageAdmitted (P'.plus c 1) wire (st.next S R (breakReport st b)))
    (P' : MachineProfile) (st : Stage T T.RunningWitness) (allowed : limit P')
    (at_ : stageAdmitted P' wire st) :
    ∃ E : NifsExtractor st.nifs, stageAdmitted (P'.plus c 1) wire (st.next S R E) ∧
      ((E.failures S R).card : ℝ) ≤ 0 * Fintype.card (st.Tape × E.Coins) := by
  classical
  refine ⟨breakReport st b, report P' st allowed at_, ?_⟩
  have none : (breakReport st b).failures S R = ∅ :=
    filter_false_of_mem fun _ _ ⟨_, _, _, lost⟩ => lost broken
  simp [none]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- Additive knowledge soundness of one fold of the two-slot scheme, for the relations at the
fresh bound `βf` and the Module-SIS bound `β`. Take a stage of Lemma 17's reverse extraction, a
claim and a pending fold on each tape, that one deterministic machine within a profile `P` of the
class `inClass` computes under the encodings `wire`. Its pending fold has an extractor with
uniform coins that returns an opening of both instances or a break on all but an `ε` share of the
tapes and coins with an accepted fold, and with which one machine within `P.plus c 1` computes
the next stage: the same claim, and the extraction advanced on the extractor's output. The
overhead `c` and the error `ε` do not depend on `P`.

This is a knowledge assumption and not a falsifiable one: it asserts an extractor for every
machine, and no experiment decides whether one exists. It is the additive form of HyperNova's
Assumption 1 that BCCT (ePrint 2012/095, Remark 6.3) needs for recursion of polynomial depth. It
is unproved here for every overhead below the one of `additive_fold_of_kernel`. Rewinding does
not give it: a rewinding extractor runs its prover several times. -/
def two_slot_additive_fold_knowledge (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (wire : StageWire X.types) (inClass : MachineProfile → Prop) (c : MachineProfile) (ε : ℝ) :
    Prop :=
  ∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P →
    stageAdmitted P wire st → ∃ E : NifsExtractor st.nifs,
      stageAdmitted (P.plus c 1) wire (st.next X.scheme (X.relations βf β lay) E) ∧
        ((E.failures X.scheme (X.relations βf β lay)).card : ℝ) ≤
          ε * Fintype.card (st.Tape × E.Coins)

variable {X}

/-- The assumption gives the fold's knowledge soundness (`Assumption1`) at the same error, for
the pending folds of the stages in the class and the extractors that take such a stage one
overhead up. -/
theorem assumption1_of_additive_fold {βf β : ℕ} {lay : ∀ kind, X.Layout kind}
    {wire : StageWire X.types} {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) :
    Assumption1 X.scheme (X.relations βf β lay) (FoldOfStage wire inClass)
      (Prepends X.scheme (X.relations βf β lay) wire inClass c) ε :=
  assumption1_of_additive wire fold

/-- With an error below one, the assumption gives every accepted fold claim an opening of both
instances or a Module-SIS solution, once a profile of the class holds the claim as a hardwired
stage. The assumption therefore depends on the fold: it is false at bounds where some accepted
fold has neither. -/
theorem opening_of_additive_fold {βf β : ℕ} {lay : ∀ kind, X.Layout kind}
    {wire : StageWire X.types} {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) (small : ε < 1)
    (P : MachineProfile) (allowed : inClass P)
    (claim : Claim X.types (Slots X.shape.AccWitness)) (f : FoldClaim X.types)
    (accepted : f.Accepted X.scheme (X.relations βf β lay))
    (space : (wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length + 14 ≤ P.control)
    (time : ∀ n, n + 2 ≤ P.time.eval n) :
    ∃ o, f.Extracted (X.relations βf β lay) o :=
  opening_of_additive wire fold small P allowed claim f accepted space time

variable (X) in
/-- The assumption holds with no error once the overhead pays for one hardwired kernel vector:
for a key with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`, some vector
`v` gives it for every class and every overhead within which a machine writes `v` over each
pending fold of a stage. So the assumption, like `Assumption1`, says nothing unless the overhead
is below that vector's size. v1's key of `2^19` ring elements at rank `17` is that wide
(`FixedSetupKernel.commitment_card_lt`). -/
theorem additive_fold_of_kernel (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) (inClass : MachineProfile → Prop) (c : MachineProfile) :
    ∃ v : X.shape.Break,
      (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P →
        stageAdmitted P wire st → stageAdmitted (P.plus c 1) wire
          (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
      X.two_slot_additive_fold_knowledge βf β lay wire inClass c 0 := by
  obtain ⟨v, broken⟩ := X.exists_break βf β lay hβ wide
  exact ⟨v, fun report => additive_of_break_report wire broken report⟩

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
