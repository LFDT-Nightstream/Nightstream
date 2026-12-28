import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotClasses
import ProtogaLattice.Proofs.History.Extraction.Stage.CountableWire
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Compose
import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Obstruction
import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Replay

/-!
# The cost of the next stage's machine, and an instance of the additive knowledge assumption

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 6,
and `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5 (A1, A4).
`LaneTwoSlotIVC.two_slot_additive_fold_knowledge` asks, for each stage of a class, one machine
within the stage's profile plus a fixed overhead that computes the next stage. This module says
what such a machine costs when the next tape is coded as the framed pair of the coins and the
stage's tape, and proves the assumption at a class that holds any given stage.

The next stage's machine reads the stage's tape out of the pair, runs the stage's machine, and
rewrites its output on the extractor's opening.

* `StageProduct.parent_run_plus`: reading the stage's tape out of the framed pair costs 16 units
  of control and `X + 1` steps, whatever the stage's profile. With a tape encoding that is free
  per type no machine does it (`StageProduct.projection_obstruction`).
* `MachineProfile.plus_time_lt_then`, `MachineProfile.plus_time_lt_then_succ`: the profile of the
  general composition, `MachineProfile.then`, exceeds `P.plus c 1` in time once `P`'s time is
  half the overhead's, so at every profile that already holds one overhead. The general
  composition pays two passes over the first machine's longest output, `control * time` bits.
* `StageProduct.framedOverhead`, `StageProduct.framed_next`, `StageProduct.framed_report`: when
  the stage's machine prints at most `m` bits on every input and the rewritten records have at
  most `m` bits, one machine within `P.plus (framedOverhead m) 1` computes the next stage and
  again prints at most `m` bits. The overhead is fixed in `P`. Its time is `X + 3 m + 6` and its
  control is a table over the strings of at most `m` bits, so it is exponential in `m`.
* `StageProduct.framed_report_hardwired`: the premises of `framed_report` hold for a hardwired
  stage.
* `tableClass`, `additiveStep_of_break`: `AdditiveStep` with no error and no overhead at the
  class of the table profile and the stages of `stageBounded`, on tapes encoded by their index.
* `LaneTwoSlotIVC.exists_stageWire`: the two-slot scheme has stage encodings.
* `LaneTwoSlotIVC.additive_fold_classes`: for a key with more Boolean inputs than commitments and
  a Module-SIS bound `β ≥ 1`, every stage is in such a class at which
  `two_slot_additive_fold_knowledge` holds.

No lower bound is proved. A hardwired stage has a next stage at an additive overhead
(`framed_report_hardwired`), so no lower bound holds for every stage. For a stage whose machine
prints records of unbounded length, the machines here pay for moving the record, and whether a
machine avoids that is a question about the time of Turing machines that nothing here decides.

The instance holds through the extractor that writes one kernel vector of the key, and its
machine is a table over every record the stage reaches. It shows that the assumption is
satisfiable at a class with stages. It says nothing about an extractor that has to find its
output.
-/

namespace ProtogaLattice.Protocols.IVC

open Polynomial

/-- An overhead of nothing leaves the profile. -/
theorem MachineProfile.plus_none (P : MachineProfile) (n : ℕ) : P.plus ⟨0, 0, 0⟩ n = P := by
  cases P
  simp [MachineProfile.plus]

/-- The general composition is over the additive budget in time once the first profile's time is
at least half the overhead's: `MachineProfile.then` adds two passes over `control * time` bits. -/
theorem MachineProfile.plus_time_lt_then (P Q c : MachineProfile) (n : ℕ) (control : 0 < P.control)
    (half : c.time.eval n ≤ 2 * P.time.eval n) :
    (P.plus c 1).time.eval n < (P.then Q).time.eval n := by
  have whole : P.time.eval n ≤ P.control * P.time.eval n := Nat.le_mul_of_pos_left _ control
  simp only [MachineProfile.plus, MachineProfile.then, MachineProfile.reach, one_smul, eval_add,
    eval_mul, eval_comp, eval_X, eval_one, eval_C, eval_ofNat]
  omega

/-- At every profile that already holds one overhead, the general composition is over the
additive budget in time. So `MachineProfile.Admits.then` gives the next stage within
`P.plus c 1` for at most the first stage of a chain. -/
theorem MachineProfile.plus_time_lt_then_succ (P Q c : MachineProfile) (n : ℕ)
    (control : 0 < P.control) :
    ((P.plus c 1).plus c 1).time.eval n < ((P.plus c 1).then Q).time.eval n :=
  MachineProfile.plus_time_lt_then _ Q c n (Nat.lt_of_lt_of_le control (Nat.le_add_right _ _))
    (by
      simp only [MachineProfile.plus, one_smul, eval_add]
      omega)

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC Polynomial

namespace StageProduct

open FoldProjectionMachine (project frame)
open FiniteStageAdvance (Prefix take)

/-- Reading the stage's tape out of the framed pair costs a fixed overhead: a map that one
machine within `P` computes on the stage's tape is computed on the pair within `P` plus 16 units
of control and `X + 1` steps. -/
theorem parent_run_plus {α β γ : Type} {P : MachineProfile} {parent : Encoding α}
    (coins : Encoding β) {out : Encoding γ} {f : α → γ} (admitted : realizes P parent out f) :
    realizes (P.plus ⟨16, 0, X + 1⟩ 1) (product parent coins) out fun d => f d.1 := by
  obtain ⟨run, within, correct⟩ := parent_run coins admitted
  refine ⟨run, within.widen ?_ ?_, correct⟩
  · simp [parentProfile, MachineProfile.plus]
  · simp [parentProfile, MachineProfile.plus, add_assoc]

/-- The overhead of the next stage's machine for records of at most `m` bits: the scan of the
pair, a table over the strings of at most `m` bits, and the glue of the composition. -/
noncomputable def framedOverhead (m : ℕ) : MachineProfile :=
  ⟨10 + (m + 5) * Fintype.card (Prefix m) + 59, 0, X + 1 + C (3 * m + 5)⟩

private noncomputable def rewritten {β : Type} (out : Encoding β) (g : β → β) (m : ℕ)
    (p : Prefix m) : List Bool :=
  if (FiniteStageAdvance.tableFor out out g p).length ≤ m then
    FiniteStageAdvance.tableFor out out g p
  else []

private theorem rewritten_length_le {β : Type} (out : Encoding β) (g : β → β) (m : ℕ)
    (p : Prefix m) : (rewritten out g m p).length ≤ m := by
  unfold rewritten
  split
  · assumption
  · exact Nat.zero_le _

/-- **The next stage's machine at an additive overhead.** Take a machine within `P` that
computes `f` from the codes of `parent` to the codes of `out` and prints at most `m` bits on
every input, and a map `g` on the records whose results on the range of `f` have at most `m`
bits. On the framed pair of coins and tape, one machine within `P.plus (framedOverhead m) 1`
computes `g` after `f`, and it prints at most `m` bits on every input. The machine scans the
pair, runs the first machine and looks its output up in a table. -/
theorem framed_next {α β γ : Type} {P : MachineProfile} {parent : Encoding α}
    (coins : Encoding γ) {out : Encoding β} {f : α → β} (g : β → β) {m : ℕ}
    {run : Run fun _ => 0} (admits : P.Admits (fun _ => 0) run)
    (agrees : ∀ t, run (parent.encode t) Fin.elim0 = out.encode (f t))
    (short : ∀ x r, (run x r).length ≤ m) (kept : ∀ t, (out.encode (g (f t))).length ≤ m) :
    ∃ next : Run fun _ => 0, (P.plus (framedOverhead m) 1).Admits (fun _ => 0) next ∧
      (∀ x r, (next x r).length ≤ m) ∧
      ∀ d : α × γ, next ((product parent coins).encode d) Fin.elim0 = out.encode (g (f d.1)) := by
  have both := (StageProduct.admits admits).thenShort
    (FiniteStageAdvance.table_admitted (rewritten out g m)) fun x r => short (project x) r
  refine ⟨fun x r => rewritten out g m (take m (run (project x) r)), both.widen ?_ ?_,
    fun x r => rewritten_length_le out g m _, ?_⟩
  · have table := FiniteStageAdvance.control_bound (rewritten out g m) m
      (rewritten_length_le out g m)
    simp only [MachineProfile.thenShort, parentProfile, FiniteStageAdvance.profile,
      MachineProfile.plus, framedOverhead]
    omega
  · have steps : (X + 1 : ℕ[X]).eval m + 2 * m + 4 = 3 * m + 5 := by
      simp only [eval_add, eval_X, eval_one]
      omega
    simp only [MachineProfile.thenShort, parentProfile, FiniteStageAdvance.profile,
      MachineProfile.plus, framedOverhead, steps, one_smul]
    ring
  · rintro ⟨t, c⟩
    change rewritten out g m (take m (run (project (frame (coins.encode c) (parent.encode t)))
      Fin.elim0)) = _
    rw [FoldProjectionMachine.project_frame, agrees]
    have whole : (take m (out.encode (f t))).val = out.encode (f t) :=
      List.take_of_length_le ((agrees t) ▸ short (parent.encode t) Fin.elim0)
    have entry : FiniteStageAdvance.tableFor out out g (take m (out.encode (f t))) =
        out.encode (g (f t)) := by
      simp only [FiniteStageAdvance.tableFor, whole, (out.canonical _ _).mpr rfl,
        Option.map_some, Function.comp_apply, Option.getD_some]
    simp only [rewritten, entry, kept t, ite_true]

variable {T : Types} (S : Scheme T) (R : Relations T)

/-- **The per-stage requirement on framed tapes, for the extractor that writes one break.** Take
a stage whose tape has the code `code`, a machine within `P` that computes the stage and prints
at most `m` bits on every input, and records after the break of at most `m` bits. On the framed
pair of the coins and the tape, one machine within `P.plus (framedOverhead m) 1` computes the
next stage and prints at most `m` bits on every input. -/
theorem framed_report (out : Encoding (Claim T T.RunningWitness × Pending T))
    (st : Stage T T.RunningWitness) (code : Encoding st.Tape) (coins : Encoding Unit)
    (b : T.Break) {P : MachineProfile} {m : ℕ} {run : Run fun _ => 0}
    (admits : P.Admits (fun _ => 0) run)
    (agrees : ∀ t, run (code.encode t) Fin.elim0 = out.encode (st.claim t, st.pending t))
    (short : ∀ x r, (run x r).length ≤ m)
    (kept : ∀ t, (out.encode (st.claim t, (st.pending t).advance S R (.inr b))).length ≤ m) :
    ∃ next : Run fun _ => 0, (P.plus (framedOverhead m) 1).Admits (fun _ => 0) next ∧
      (∀ x r, (next x r).length ≤ m) ∧
      ∀ d : (st.next S R (breakReport st b)).Tape,
        next ((product code coins).encode d) Fin.elim0 =
          out.encode ((st.next S R (breakReport st b)).claim d,
            (st.next S R (breakReport st b)).pending d) :=
  framed_next coins
    (fun record : Claim T T.RunningWitness × Pending T =>
      (record.1, Pending.advance S R record.2 (.inr b)))
    admits agrees short kept

/-- The premises of `framed_report` hold for a hardwired stage, at the constant machine that
prints its record: the next stage, which holds the break on every tape, is computed within the
constant machine's profile plus the overhead for the longer of the two records. -/
theorem framed_report_hardwired (out : Encoding (Claim T T.RunningWitness × Pending T))
    (claim : Claim T T.RunningWitness) (f : FoldClaim T) (coins : Encoding Unit) (b : T.Break) :
    ∃ (m : ℕ) (next : Run fun _ => 0),
      ((ConstantOutput.profile
        (out.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length).plus (framedOverhead m)
          1).Admits (fun _ => 0) next ∧
      ∀ d : ((hardwired claim f).next S R (breakReport (hardwired claim f) b)).Tape,
        next ((product (oneWord []) coins).encode d) Fin.elim0 =
          out.encode (claim, .done (.broken b)) := by
  obtain ⟨next, within, -, agrees⟩ := framed_report S R out (hardwired claim f) (oneWord [])
    coins b (m := max (out.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length
      (out.encode (claim, .done (.broken b))).length)
    (ConstantOutput.admitted _) (fun _ => rfl) (fun _ _ => Nat.le_max_left _ _)
    (fun _ => Nat.le_max_right _ _)
  exact ⟨_, next, within, agrees⟩

end StageProduct

variable {T : Types} (S : Scheme T) (R : Relations T) (base : StageWire T)

/-- The class of the table profile for `bits` and `width` and of the stages of `stageBounded`:
at most `2 ^ bits` tapes, and every record that openings reach within `width` bits. -/
def tableClass (bits width : ℕ) (P : MachineProfile) (st : Stage T T.RunningWitness) : Prop :=
  P = FiniteStageAdvance.boundedProfile bits width ∧ stageBounded S R base bits width st

variable {S R base}

/-- One table machine within the class's profile computes a stage of the class on the indexed
wire. -/
theorem tableClass.stage {bits width : ℕ} {P : MachineProfile} {st : Stage T T.RunningWitness}
    (member : tableClass S R base bits width P st) :
    stageAdmitted P (StageIndexedTape.wire base) st := by
  obtain ⟨rfl, bounded⟩ := member
  exact bounded.stage

/-- The extractor that writes one break keeps a stage in `stageBounded`. -/
theorem stageBounded.report {bits width : ℕ} {st : Stage T T.RunningWitness}
    (bounded : stageBounded S R base bits width st) (b : T.Break) :
    stageBounded S R base bits width (st.next S R (breakReport st b)) := by
  refine ⟨?_, fun t os => bounded.2 t.1 (.inr b :: os)⟩
  change Fintype.card (st.Tape × Unit) ≤ 2 ^ bits
  simpa [Fintype.card_prod] using bounded.1

variable (S base) in
/-- **`AdditiveStep` at a class with stages.** A break of the relations gives the premise with
no error and no overhead at `tableClass`, on tapes encoded by their index: the extractor writes
the break, the next stage has as many tapes and reaches no new record, and the table machine of
the class computes it. -/
theorem additiveStep_of_break {b : T.Break} (broken : R.breaks b) (bits width : ℕ) :
    AdditiveStep S R (StageIndexedTape.wire base) (tableClass S R base bits width) ⟨0, 0, 0⟩ 0 :=
  additive_of_break_report _ broken fun P st member _ => by
    have next : tableClass S R base bits width P (st.next S R (breakReport st b)) :=
      ⟨member.1, member.2.report b⟩
    rw [MachineProfile.plus_none]
    exact ⟨next, next.stage⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **Stage encodings of the two-slot scheme exist**: its types are countable. So the classes
of `additive_fold_classes`, stated for every `base`, are stated over a nonempty type. -/
theorem exists_stageWire : Nonempty (StageWire X.types) := by
  have ring : Finite (RqC q N) :=
    Finite.of_injective (fun x : RqC q N => x.coeff) fun _ _ same => RqC.ext_coeff (congrFun same)
  have extension : Finite (Fq2 q r) :=
    Finite.of_injective (fun x : Fq2 q r => (x.re, x.im)) fun a b same => by
      cases a
      cases b
      simp_all
  have kinds : Countable CircuitKind :=
    Function.Injective.countable (f := fun kind : CircuitKind => kind = .light) fun a b same => by
      cases a <;> cases b <;> simp_all
  have slots (α : Type) [Countable α] : Countable (Slots α) :=
    Function.Injective.countable (f := fun w : Slots α => (w.light, w.refresh)) fun a b same => by
      cases a
      cases b
      simp_all
  have schedule : Countable Schedule :=
    Function.Injective.countable (f := fun x : Schedule => (x.previous, x.depths))
      fun a b same => by
        cases a
        cases b
        simp_all
  have acc : Countable (LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
    Function.Injective.countable
      (f := fun U : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N =>
        (U.cm, U.r, U.lam, U.μ0, U.K, U.Y, U.β, U.e, U.u))
      fun a b same => by
        cases a
        cases b
        simp_all
  have running : Countable (TwoSlot.Running X.shape.Acc) :=
    Function.Injective.countable (f := fun U : TwoSlot.Running X.shape.Acc => (U.schedule, U.slots))
      fun a b same => by
        cases a
        cases b
        simp_all
  have fresh : Countable (TwoSlot.Fresh X.shape.Inst) :=
    Function.Injective.countable (f := fun u : TwoSlot.Fresh X.shape.Inst => (u.kind, u.inst))
      fun a b same => by
        cases a
        cases b
        simp_all
  have bytes : Countable UInt8 :=
    Function.Injective.countable (f := UInt8.toNat) fun _ _ same => UInt8.toNat_inj.mp same
  exact AdaptiveFoldGame.exists_stageWire X.types

/-- **A class with stages at which `two_slot_additive_fold_knowledge` holds.** For a key with
more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`, and for every stage, in
particular the first stage of every adversary, some `bits` and `width` give the assumption with
no error and no overhead at `tableClass` on tapes encoded by their index, the stage in that
class at the table profile, and one machine within that profile that computes the stage. The
extractor writes one kernel vector of the key. -/
theorem additive_fold_classes (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (st : Stage X.types (Slots X.shape.AccWitness)) :
    ∃ bits width,
      X.two_slot_additive_fold_knowledge βf β lay (StageIndexedTape.wire base)
        (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩ 0 ∧
      tableClass X.scheme (X.relations βf β lay) base bits width
        (FiniteStageAdvance.boundedProfile bits width) st ∧
      stageAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base)
        st := by
  have := X.finite_opening
  obtain ⟨v, broken⟩ := X.exists_break βf β lay hβ wide
  obtain ⟨bits, width, member⟩ := exists_stageBounded X.scheme (X.relations βf β lay) base st
  exact ⟨bits, width,
    ⟨le_rfl, ⟨_, st, ⟨rfl, member⟩, member.stage⟩,
      additiveStep_of_break X.scheme base broken bits width⟩,
    ⟨rfl, member⟩, member.stage⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
