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
* `Chain.Within`, `Chain.Within.last`: one machine within `P.plus c (j + i)` computes the `i`-th
  stage of a chain, and so the last one within `P.plus c (j + k)`.
* `additive_chain`: from the one-fold premise and `CircuitSound`, `k` stages from a stage within
  `P.plus c j` stay within their profiles and leave at most an `x + k ε` share of failures.
* `FoldOfStage`, `Prepends`, `assumption1_of_additive`: the one-fold premise gives `Assumption1`
  for the pending folds of the stages in the class, with the extractors that take some such stage
  one overhead up. These two classes forget the stage, so they are not closed: `additive_chain`
  works on stages.
* `opening_of_additive`: with `ε < 1` the premise gives every accepted fold claim that a profile
  of the class can hold an opening of both instances or a break.
* `breakReport`, `additive_of_break_report`: a break of the relations gives the premise with no
  error once writing it over every pending fold costs at most the overhead.
* `LaneTwoSlotIVC.two_slot_additive_fold_knowledge`: the assumption for the two-slot scheme.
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

/-- Lemma 17's reverse extraction with an additive overhead per stage. The premise `step` is
about one fold: every stage that one machine within a profile `P'` of the class `limit` computes
has an extractor for its pending fold that fails on at most an `ε` share and with which one
machine within `P'.plus c 1` computes the next stage. From a stage within `P.plus c j` whose bad
tapes with `k` stages left are at most an `x` share, `k` such extractors keep every stage within
its profile and leave at most an `x + k ε` share of failures. -/
theorem additive_chain {acc : Claim T T.RunningWitness → Prop} {limit : MachineProfile → Prop}
    {c : MachineProfile} {ε : ℝ}
    (step : ∀ (P' : MachineProfile) (st : Stage T T.RunningWitness), limit P' →
      stageAdmitted P' wire st → ∃ E : NifsExtractor st.nifs,
        stageAdmitted (P'.plus c 1) wire (st.next S R E) ∧
          ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins))
    (sound : S.CircuitSound R) (P : MachineProfile) :
    ∀ (k j : ℕ) (st : Stage T T.RunningWitness) (x : ℝ),
      (∀ i < k, limit (P.plus c (j + i))) → stageAdmitted (P.plus c j) wire st →
      ((st.bad S R acc k).card : ℝ) ≤ x * Fintype.card st.Tape →
      ∃ ch : Chain S R st k, ch.Within wire P c j ∧
        ((ch.last.failuresOf S R acc).card : ℝ) ≤ (x + k * ε) * Fintype.card ch.last.Tape
  | 0, _, st, x, _, at_, bad => by
    refine ⟨.nil st, at_, ?_⟩
    simp only [Chain.last, Nat.cast_zero, zero_mul, add_zero]
    exact (Nat.cast_le.mpr (card_le_card (Stage.failures_subset_bad S R acc st))).trans bad
  | k + 1, j, st, x, within, at_, bad => by
    obtain ⟨E, up, lost⟩ := step _ st (by simpa using within 0 (Nat.succ_pos k)) at_
    rw [MachineProfile.plus_succ] at up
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
    obtain ⟨ch, kept, last⟩ := additive_chain step sound P k (j + 1) (st.next S R E) (x + ε)
      (fun i hi => by
        have further := within (i + 1) (by omega)
        rwa [show j + (i + 1) = j + 1 + i by omega] at further) up next
    refine ⟨.cons st E ch, ⟨at_, kept⟩, ?_⟩
    have sum : x + ε + k * ε = x + ((k + 1 : ℕ) : ℝ) * ε := by push_cast; ring
    rw [sum] at last
    exact last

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

/-- The one-fold premise of `additive_chain` gives HyperNova's Assumption 1 at the same error,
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
open ProtogaLattice.Params.TwoSlot (limit digitRange)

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
/-- The assumption holds with no error once the overhead pays for one hardwired kernel vector.
For a key with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`, some vector
is a break. Every break `v` gives the assumption with error zero for every class and every
overhead within which a machine writes `v` over each pending fold of a stage of the class. So
the assumption, like `Assumption1`, says nothing unless the overhead is below that vector's size.
Nothing here builds the machine that writes `v`: the premise on it stays a hypothesis. v1's key of
`2^19` ring elements at rank `17` is that wide (`FixedSetupKernel.commitment_card_lt`). -/
theorem additive_fold_of_kernel (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool)) :
    (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
      ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
        ∀ (wire : StageWire X.types) (inClass : MachineProfile → Prop) (c : MachineProfile),
          (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P →
            stageAdmitted P wire st → stageAdmitted (P.plus c 1) wire
              (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
          X.two_slot_additive_fold_knowledge βf β lay wire inClass c 0 :=
  ⟨X.exists_break βf β lay hβ wide,
    fun _ broken wire _ _ report => additive_of_break_report wire broken report⟩

/-- Knowledge soundness of the two-slot IVC over the steps on the lane cube for claims of at most
`n` steps at any `n`, from `two_slot_additive_fold_knowledge` in place of `Assumption1` and both
closure premises of `knowledgeSoundAt`. Take sound step circuits, a cap of at most `64`, an
honest bound that fits `K` digits, an adversary whose first stage one machine within `P`
computes, and profiles `P.plus c k` in the class for `k < n`. Some `n` extractors keep the stage
after `k` of them within `P.plus c k`, so one machine within `P.plus c n` computes the last
stage, and at most an `n ε` share of its tapes carry an accepted claim without a valid
extraction: the witnesses of a valid run, two preimages with one hash, or a break. A break counts
as valid, so the conclusion bounds nothing about a run once the control of `P.plus c n` holds a
kernel vector of the key (`exists_break`). -/
theorem knowledgeSound_of_additive_fold (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (βf β : ℕ)
    {wire : StageWire X.types} {inClass : MachineProfile → Prop} {c : MachineProfile} {ε : ℝ}
    (fold : X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε) (P : MachineProfile)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (within : ∀ k < n, inClass (P.plus c k))
    (hs : stageAdmitted P wire (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Within wire P c 0 ∧ stageAdmitted (P.plus c n) wire ch.last ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  classical
  have start : (((A.stage X.scheme fun _ _ W => W).bad X.scheme (X.relations βf β lay)
      (X.scheme.Accepts X.finalCheck) n).card : ℝ) ≤
      0 * Fintype.card (A.stage X.scheme fun _ _ W => W).Tape := by
    have none : (A.stage X.scheme fun _ _ W => W).bad X.scheme (X.relations βf β lay)
        (X.scheme.Accepts X.finalCheck) n = ∅ :=
      filter_false_of_mem fun t _ ⟨accepted, bad⟩ => bad (Pending.good_start
        (X.scheme.accepts_mono (fun _ _ _ h => X.finalCheck_relaxes βf β lay hcap fits h)
          accepted) (hn t))
    simp [none]
  obtain ⟨ch, kept, bound⟩ := additive_chain wire fold (X.circuitSound βf β lay sound) P n 0
    (A.stage X.scheme fun _ _ W => W) 0 (fun k hk => by simpa using within k hk)
    (by rwa [MachineProfile.plus_zero]) start
  have last := Chain.Within.last wire ch 0 kept
  rw [Nat.zero_add] at last
  rw [zero_add] at bound
  exact ⟨ch, kept, last, bound⟩

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
