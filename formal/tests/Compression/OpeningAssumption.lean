import ProtogaLattice.Proofs.Compression.Commit.Extraction
import ProtogaLattice.Claims.Security.Open.Security

/-!
# Regressions for the assumption on the opening argument

Decision record: `paper/decisions/DR-047-opening-argument-assumption.md`.

A review proved the earlier form of `opening_assumption` outright in four ways and found that
its extractor was chosen after the prover. Each finding is a theorem here about the present
statement.

* **An empty oracle space.** `share_of_isEmpty`: over an empty space every probability is
  `0 / 0 = 0`. The propositions now ask for an inhabited space, and there the strategy that
  returns nothing fails with probability 1 against an accepted prover
  (`failure_silent_revealing`, `silent_not_pair_revealing`, `silent_not_assumption_revealing`).
* **A profile that admits no machine.** `controlSize_pos`, `not_admits_zero`,
  `machineClass_zero_empty`: the class at a profile with no control is empty.
  `machineClass_zero_time_empty`: so is the class at a profile with no time, whatever its
  control and at every codes. The kernel term is now asked at every profile, so the strategy
  that holds a solution is refuted for every protocol (`solver_not_pair_zero`) and the
  assumption is false for the argument that accepts everything
  (`accepting_not_assumption_zero`), at the kernel term 0, at codes whose decoder reads the
  one move of the refuting family.
* **Codes with no element.** The class was stated over `Restorer.Wire`, a pair of injective
  codes, which has no element where a message is a table. It is now over `Restorer.Codes`,
  whose moves are read by a decoder. `accepting_class_nonempty`, `revealing_class_nonempty`:
  at the two protocols of this file codes exist at which every family is in the class at some
  profile, and there the assumption is false for the argument that accepts everything with no
  hypothesis on the codes (`accepting_not_assumption_at_codes`).
  `machineClass_unread_empty`: at codes that read nothing the class is empty at every profile,
  and the strategy that holds a solution then satisfies the pair (`solver_pair_of_unread`).
  `tabled`, `tabled_class_none`: at a protocol whose commitment is a table on `ℕ`, every codes
  leaves a family with at most one restoration outside the class at every profile.
* **A strategy chosen after the prover.** The strategy is now a parameter. For a protocol with
  a binding commitment and a sound argument, the strategy that reads the commitment meets
  every bound at 0 with every hypothesis of the assumption true (`revealing_inShape`,
  `revealing_segmentSound`, `revealing_rowSound`, `revealing_cost`, `reader_pair`,
  `reader_assumption`), and the strategy that returns nothing does not. Soundness holds at
  the error 1 (`opening_sound_one`) and, for that protocol, at 0 (`revealing_sound`).
* **Condition (c).** `accepting_rowSound_empty`, `accepting_not_rowSound_full`: the protocol
  whose ideal check rejects has the condition for the empty row and not for the full one.
  `accepting_assumption_of_full_row`: a row outside the condition is outside the assumption,
  which then says nothing.
* **The export.** `Claims.OpenSecurity` has no alias of `opening_assumption`.
-/

namespace ProtogaLattice.Tests.OpeningAssumption

open scoped BigOperators
open Finset ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Compression.Committed

variable {T F α γ : Type} {Key V A Sol : Type} {Ω : Type} [Fintype Ω]

/-! ## An empty oracle space -/

theorem share_of_isEmpty [IsEmpty Ω] (ans : Ω → T → F) (I : Interaction T F γ)
    (E : Ω → List (T × F) → γ → Prop) : share ans I E = 0 := by
  unfold share
  simp

/-! ## A profile that admits no machine -/

theorem controlSize_pos (tm : Turing.FinTM2) : 0 < controlSize tm := by
  have : Finite tm.Λ := @Finite.of_fintype _ tm.ΛFin
  have : 0 < Nat.card tm.Λ := Nat.card_pos_iff.mpr ⟨⟨tm.main⟩, inferInstance⟩
  unfold controlSize
  omega

theorem not_admits_zero (tape time : Polynomial ℕ) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) :
    ¬ (⟨0, tape, time⟩ : MachineProfile).Admits bits run := by
  rintro ⟨-, cert, le⟩
  exact absurd (controlSize_pos cert.machine.tm) (by simpa using le)

/-- The class at a profile with no control is empty, at every codes and every tape. -/
theorem machineClass_zero_empty (S : Committed Key V A) (key : List UInt8 → Key)
    (tape' time : Polynomial ℕ) (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    (tape : ℕ) (prover : S.Provers T F key α tape) :
    ¬ S.machineClass key ⟨0, tape', time⟩ codes tape prover := by
  rintro ⟨-, play, admits, -⟩
  exact not_admits_zero _ _ _ _ admits

/-- A profile with no time admits no machine, whatever its control: a machine has not
halted before its first transition. -/
theorem not_admits_zero_time (control : ℕ) (tape : Polynomial ℕ) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) :
    ¬ (⟨control, tape, 0⟩ : MachineProfile).Admits bits run := by
  rintro ⟨-, cert, -⟩
  let r : Fin (bits ([] : List Bool).length) → Bool := fun _ => false
  have idle : cert.steps [] r = 0 := by
    have total := cert.expected []
    rw [Polynomial.eval_zero, zero_mul, Nat.le_zero] at total
    exact Finset.sum_eq_zero_iff.mp total r (Finset.mem_univ r)
  obtain ⟨out⟩ := cert.computes [] r
  have steps : out.steps = 0 := Nat.le_zero.mp (idle ▸ out.steps_le_m)
  have same := out.evals_in_steps
  rw [steps] at same
  exact nomatch (show some cert.machine.tm.main = none from
    congrArg Turing.TM2.Cfg.l (Option.some.inj same))

/-- So the class at a profile with no time is empty, at every control, every codes and every
tape. The codes play no part: the profile empties the class. -/
theorem machineClass_zero_time_empty (S : Committed Key V A) (key : List UInt8 → Key)
    (control : ℕ) (tape' : Polynomial ℕ)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) (tape : ℕ)
    (prover : S.Provers T F key α tape) :
    ¬ S.machineClass key ⟨control, tape', 0⟩ codes tape prover := by
  rintro ⟨-, play, admits, -⟩
  exact not_admits_zero_time _ _ _ _ admits

variable [Nonempty Ω]

/-- **The strategy that holds a solution is refuted at the kernel term 0, for every protocol**,
at codes whose decoder reads one move that names a path. The earlier form held of it at the
profile with no control. -/
theorem solver_not_pair_zero [Fintype F] (S : Committed Key V A) (R : S.Relaxed)
    (ans : Ω → T → F) (key : List UInt8 → Key) (Solves : Key → Sol → Prop) (sol : Key → Sol)
    (solves : ∀ seed, Solves (key seed) (sol (key seed))) (Rapp : S.X → S.M → Prop)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α)
    (p : ∀ seed, Pos (S.real (key seed))) (a : α)
    (reads : ∀ z : Fin 32 → UInt8, ∃ bits,
      (codes (List.ofFn z)).move bits = some (.name (p (List.ofFn z)) a))
    (runs err : ℕ → ℝ) :
    ¬ opening_extraction_pair R ans key Solves Rapp runs err codes (fun _ _ => 0)
      (solver R α sol) := by
  obtain ⟨attack, inClass⟩ := machineClass_exists_name S key codes p a reads
  exact solver_not_pair R ans key Solves sol solves Rapp _ inClass (n := 0)
    (fun _ _ => .name _ _ _) zero_lt_one

/-- **The assumption is false for the argument that accepts everything at the kernel term 0**,
with every other number 0, for every strategy, at codes whose decoder reads the move that
names the one path. The earlier form held there at the profile with no control. -/
theorem accepting_not_assumption_zero [Fintype F] (R : (accepting Key).Relaxed)
    (ans : Ω → T → F) (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α) (a : α)
    (reads : ∀ z : Fin 32 → UInt8, ∃ bits, (codes (List.ofFn z)).move bits =
      some (.name (acceptingPath (key (List.ofFn z))) a)) (tree : ℕ)
    (E : Extractor R α Sol) :
    ¬ opening_assumption (accepting Key) R ans key Solves (fun _ _ => False)
      (fun _ _ _ => False) tree 0 0 codes (fun _ _ => 0) E :=
  accepting_not_assumption_of_small R ans key Solves
    ((accepting_rowSound_iff _).mpr fun _ _ no => no) codes a reads E fun _ => by norm_num

/-! ## The class and the codes -/

omit [Fintype Ω] [Nonempty Ω] in
theorem accepting_positions (k : Key) : Countable (Pos ((accepting Key).real k)) :=
  (inferInstance : Countable (Option (Σ _ : Unit × Unit, Unit)))

omit [Fintype Ω] [Nonempty Ω] in
/-- **The class is not empty at the protocol whose argument accepts everything**: codes exist
at which every family of its provers is in the class at some profile. -/
theorem accepting_class_nonempty [Countable T] [Fintype F] [Countable α]
    (key : List UInt8 → Key) :
    ∃ codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α,
      ∀ (tape : ℕ) (prover : (accepting Key).Provers T F key α tape),
        ∃ attack : MachineProfile, (accepting Key).machineClass key attack codes tape prover :=
  machineClass_exists_of_countable (accepting Key) key fun seed =>
    accepting_positions (key seed)

/-- **At those codes the assumption is false for the argument that accepts everything**, at
the kernel term 0 with every other number 0, for every strategy, with no hypothesis on the
codes. -/
theorem accepting_not_assumption_at_codes [Countable T] [Fintype F] [Countable α]
    [Nonempty α] (R : (accepting Key).Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) :
    ∃ codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α,
      ∀ (tree : ℕ) (E : Extractor R α Sol),
        ¬ opening_assumption (accepting Key) R ans key Solves (fun _ _ => False)
          (fun _ _ _ => False) tree 0 0 codes (fun _ _ => 0) E := by
  obtain ⟨codes, every⟩ := accepting_class_nonempty (T := T) (F := F) (α := α) key
  obtain ⟨attack, inClass⟩ := every 0 (acceptingProver T F key (Classical.arbitrary α))
  exact ⟨codes, fun tree E => accepting_not_assumption R ans key Solves _
    ((accepting_rowSound_iff _).mpr fun _ _ no => no) inClass E (by norm_num)⟩

/-- **At codes that read nothing the class is empty at every profile.** -/
theorem machineClass_unread_empty (S : Committed Key V A) (key : List UInt8 → Key)
    (view : ∀ seed, List (Restorer.Event F (S.real (key seed))) → List Bool)
    (attack : MachineProfile) (tape : ℕ) (prover : S.Provers T F key α tape) :
    ¬ S.machineClass key attack (fun seed => ⟨view seed, fun _ => none⟩) tape prover := by
  obtain ⟨m, plays⟩ : ∃ m, Restorer.Plays
      (prover (List.ofFn fun _ : Fin 32 => (0 : UInt8)) fun _ => false) [] m := by
    cases prover (List.ofFn fun _ : Fin 32 => (0 : UInt8)) fun _ => false with
    | query t k => exact ⟨_, .query t k⟩
    | restore p next => exact ⟨_, .restore p next⟩
    | name p a => exact ⟨_, .name p a⟩
  exact machineClass_not_of_unread S key plays (fun _ => (Option.some_ne_none m).symm) attack

/-- A protocol whose commitment is the table itself, a function on `ℕ`. -/
def tabled (Key : Type) : Committed Key Unit Unit where
  M := ℕ → Bool
  X := Unit
  Com := ℕ → Bool
  clear := fun _ => ()
  commit := fun _ m => m
  rest := fun _ => .close () (fun _ => .pure (some ())) fun _ _ => .pure true

omit [Fintype Ω] [Nonempty Ω] in
/-- **At a protocol whose first message holds a table, every codes leaves a family outside the
class at every profile.** What is known there: the class holds the families whose moves the
decoder reads (`Committed.machineClass_exists`), and no decoder reads every move. -/
theorem tabled_class_none (key : List UInt8 → Key)
    (codes : ∀ seed, Restorer.Codes T F ((tabled Key).real (key seed)) α) (a : α) :
    ∃ prover : (tabled Key).Provers T F key α 0, (∀ seed r, (prover seed r).AtMost 1) ∧
      ∀ attack : MachineProfile, ¬ (tabled Key).machineClass key attack codes 0 prover :=
  machineClass_none_of_tables (tabled Key) (B := Bool) (emb := fun W => ((), W))
    (fun _ _ same => congrArg Prod.snd same) key codes a

omit [Fintype Ω] [Nonempty Ω] in
theorem accepting_wire_nonempty [Countable T] [Countable F] [Countable α] (k : Key) :
    Nonempty (Restorer.Wire T F ((accepting Key).real k) α) :=
  haveI := accepting_positions k
  Restorer.wire_nonempty_iff.mpr Restorer.exists_injective_codes

omit [Fintype Ω] [Nonempty Ω] in
theorem wire_isEmpty_of_tables (S : Committed Key V A) {B : Type} [Nontrivial B]
    {emb : (ℕ → B) → S.X × S.Com} (tables : Function.Injective emb) (k : Key) :
    IsEmpty (Restorer.Wire T F (S.real k) α) :=
  ⟨fun wire => S.not_injective_move_of_tables tables k _ wire.move.encode_injective⟩

omit [Fintype Ω] [Nonempty Ω] in
theorem tabled_wire_isEmpty (k : Key) : IsEmpty (Restorer.Wire T F ((tabled Key).real k) α) :=
  wire_isEmpty_of_tables (tabled Key) (B := Bool) (emb := fun W => ((), W))
    (fun _ _ same => congrArg Prod.snd same) k

/-! ## Condition (c) -/

omit [Fintype Ω] [Nonempty Ω] in
theorem accepting_rowSound_empty : (accepting Key).RowSound fun _ _ _ => False :=
  (accepting_rowSound_iff _).mpr fun _ _ no => no

omit [Fintype Ω] [Nonempty Ω] in
/-- A protocol whose ideal check is stricter than its row does not have condition (c). -/
theorem accepting_not_rowSound_full : ¬ (accepting Key).RowSound fun _ _ _ => True :=
  fun sound => (accepting_rowSound_iff _).mp sound () () trivial

/-- So the assumption says nothing of that row: it holds of every strategy and every number.
The argument that accepts everything does prove the full row, and the ideal check that
rejects is not what it proves. -/
theorem accepting_assumption_of_full_row (R : (accepting Key).Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (Rapp : (accepting Key).X → (accepting Key).M → Prop) (tree : ℕ) (εopen δsetup : ℝ)
    (codes : ∀ seed, Restorer.Codes T F ((accepting Key).real (key seed)) α)
    (δ : MachineProfile → ℕ → ℝ) (E : Extractor R α Sol) :
    opening_assumption (accepting Key) R ans key Solves Rapp (fun _ _ _ => True) tree εopen
      δsetup codes δ E :=
  fun _ _ _ _ row => absurd row accepting_not_rowSound_full

/-! ## A protocol for which the assumption holds at 0 of a strategy that reads -/

/-- The protocol whose commitment is the table, a bit, and whose opening argument accepts the
commitment `true`. The ideal check accepts the table `true`. -/
def revealing (Key : Type) : Committed Key Unit Unit where
  M := Bool
  X := Unit
  Com := Bool
  clear := fun _ => ()
  commit := fun _ m => m
  rest := fun _ => .close () (fun ts => .pure (if ts.2 then some () else none))
    fun _ cs => .pure cs.2

/-- The strategy that returns the commitment of the first run's first message. -/
def reader (Key α Sol : Type) : Extractor (Relaxed.exact (revealing Key)) α Sol :=
  fun k r => .out (((revealing Key).first k r.2.1).map fun m => .inl m.2)

/-- The strategy that returns the opening `true`, whatever the run is. -/
def revealingProver (T F : Type) (key : List UInt8 → Key) (a : α) :
    (revealing Key).Provers T F key α 0 :=
  fun _ _ => .name (some ⟨((), true), ()⟩ : Option (Σ _ : Unit × Bool, Unit)) a

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_inShape : (revealing Key).InShape :=
  fun _ _ => ⟨_, rfl⟩

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_segmentSound : (revealing Key).SegmentSound fun _ m => m = true := by
  intro _ m no accepts
  cases m
  · exact Bool.false_ne_true accepts
  · exact no rfl

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_rowSound : (revealing Key).RowSound fun _ _ m => m = true := by
  intro _ m y reaches row
  subst row
  cases (show ((), some ()) = y from reaches)
  rfl

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_cost (x : (revealing Key).X) (m : (revealing Key).M) :
    ((revealing Key).idealAt x m).StageCostLe [] :=
  trivial

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_positions (k : Key) : Countable (Pos ((revealing Key).real k)) :=
  (inferInstance : Countable (Option (Σ _ : Unit × Bool, Unit)))

omit [Fintype Ω] [Nonempty Ω] in
theorem revealing_wire_nonempty [Countable T] [Countable F] [Countable α] (k : Key) :
    Nonempty (Restorer.Wire T F ((revealing Key).real k) α) :=
  haveI := revealing_positions k
  Restorer.wire_nonempty_iff.mpr Restorer.exists_injective_codes

omit [Fintype Ω] [Nonempty Ω] in
/-- **The class is not empty at the protocol whose argument is sound**: codes exist at which
every family of its provers is in the class at some profile, the prover that opens `true`
among them. -/
theorem revealing_class_nonempty [Countable T] [Fintype F] [Countable α]
    (key : List UInt8 → Key) :
    ∃ codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α,
      ∀ (tape : ℕ) (prover : (revealing Key).Provers T F key α tape),
        ∃ attack : MachineProfile, (revealing Key).machineClass key attack codes tape prover :=
  machineClass_exists_of_countable (revealing Key) key fun seed =>
    revealing_positions (key seed)

omit [Fintype Ω] [Nonempty Ω] in
private theorem reader_spec (Solves : Key → Sol → Prop) (k : Key)
    (z : (revealing Key).Run k α × (Relaxed.exact (revealing Key)).Out Sol × ℕ)
    (h : z.2 = (((revealing Key).first k z.1.2.1).map fun m => Sum.inl m.2, 0)) :
    ¬ Fails (Relaxed.exact (revealing Key)) k Solves (fun _ m => m = true) z ∧
      ¬ Solved (Relaxed.exact (revealing Key)) k Solves z := by
  obtain ⟨⟨steps, p, a⟩, out, count⟩ := z
  obtain rfl : out = ((revealing Key).first k p).map fun m => Sum.inl m.2 :=
    congrArg Prod.fst h
  refine ⟨fun ⟨⟨v, accepted⟩, noWitness, _⟩ => ?_, fun ⟨s, eq, _⟩ => ?_⟩
  · match p, accepted, noWitness with
    | none, accepted, _ =>
      exact nomatch (show (none : Option (Unit × Bool)) = some (v, true) from accepted)
    | some ⟨m, q⟩, accepted, noWitness =>
      have bit : m.2 = true := congrArg Prod.snd (Option.some.inj accepted)
      exact noWitness m.2 rfl ⟨m.1, m.2, rfl, rfl, bit⟩
  · match p, eq with
    | none, eq => exact nomatch (show (none : Option (Bool ⊕ Sol)) = some (Sum.inr s) from eq)
    | some ⟨m, q⟩, eq =>
      exact nomatch (show some (Sum.inl m.2 : Bool ⊕ Sol) = some (Sum.inr s) from eq)

/-- **The strategy that reads meets every bound at 0**, against every family of provers, for
every predicate of a solution and every codes. -/
theorem reader_pair (ans : Ω → T → F) (key : List UInt8 → Key) (Solves : Key → Sol → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α) :
    opening_extraction_pair (Relaxed.exact (revealing Key)) ans key Solves
      (fun _ m => m = true) (fun _ => 0) (fun _ => 0) codes (fun _ _ => 0) (reader Key α Sol) := by
  intro tape n prover _
  have spec : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      All (experiment (prover (List.ofFn z) r) (reader Key α Sol (key (List.ofFn z))))
        fun y => ¬ Fails (Relaxed.exact (revealing Key)) (key (List.ofFn z)) Solves
            (fun _ m => m = true) y ∧
          ¬ Solved (Relaxed.exact (revealing Key)) (key (List.ofFn z)) Solves y :=
    fun z r => (all_experiment_read _ _).mono fun y h => reader_spec Solves _ y h
  exact ⟨(seedMean_eq fun _ _ => shareMean_experiment_read ans _ _).le,
    (seedMean_eq fun z r => share_eq_zero ans _ fun ω =>
      prob_zero_of_all (ans ω) _ ((spec z r).mono fun _ h => h.1)).le,
    fun _ _ => (seedMean_eq fun z r => share_eq_zero ans _ fun ω =>
      prob_zero_of_all (ans ω) _ ((spec z r).mono fun _ h => h.2)).le⟩

/-- **The assumption holds with every number 0** of the strategy that reads, for the protocol
whose commitment binds and whose argument is sound. Its four hypotheses hold of that protocol,
so the statement is not vacuous there. -/
theorem reader_assumption (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop)
    (codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α) :
    opening_assumption (revealing Key) (Relaxed.exact (revealing Key)) ans key Solves
      (fun _ m => m = true) (fun _ _ m => m = true) 0 0 0 codes (fun _ _ => 0)
      (reader Key α Sol) :=
  fun _ nonneg _ _ _ _ => (reader_pair ans key Solves codes).mono
    (fun n => by positivity)
    (fun n => by have := List.sum_nonneg nonneg; positivity)
    (fun _ _ => le_rfl)

/-- Soundness holds at the error 1, for every protocol, every relation and every class. -/
theorem opening_sound_one (S : Committed Key V A) (R : S.Relaxed) (ans : Ω → T → F)
    (key : List UInt8 → Key) (Rapp : S.X → S.M → Prop) (attack : MachineProfile)
    (codes : ∀ seed, Restorer.Codes T F (S.real (key seed)) α) :
    opening_sound R ans key Rapp attack codes fun _ => 1 :=
  fun tape _ _ _ _ =>
    (seedMean_mono fun _ _ => share_le_one _ _ _).trans (seedMean_const tape 1).le

/-- **The protocol whose argument is sound is sound at 0**, at every profile: what the pair of
the strategy that reads gives. -/
theorem revealing_sound (ans : Ω → T → F) (key : List UInt8 → Key) (attack : MachineProfile)
    (codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α) :
    opening_sound (Relaxed.exact (revealing Key)) ans key (fun _ m => m = true) attack codes
      fun _ => 0 := by
  simpa using (reader_pair (Sol := Empty) ans key (fun _ _ => False) codes).sound attack

/-- **The strategy that returns nothing fails with probability 1** against the prover that
opens `true`, over an inhabited oracle space. Over an empty one this probability was 0. -/
theorem failure_silent_revealing (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (a : α) :
    failure (Relaxed.exact (revealing Key)) ans key Solves (fun _ m => m = true)
      (revealingProver T F key a) (silent _ α Sol) = 1 :=
  seedMean_eq fun _ _ => share_done ans _ fun _ =>
    ⟨⟨(), rfl⟩, fun _ eq => absurd eq (by simp), fun _ eq => absurd eq (by simp)⟩

/-- So it does not satisfy the pair at an error below 1, at any profile and any codes. -/
theorem silent_not_pair_revealing (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (a : α)
    (codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α)
    {runs err : ℕ → ℝ} {δ : MachineProfile → ℕ → ℝ} (small : err 0 < 1) :
    ¬ opening_extraction_pair (Relaxed.exact (revealing Key)) ans key Solves
      (fun _ m => m = true) runs err codes δ (silent _ α Sol) :=
  fun pair => by
    have le := (pair 0 0 (revealingProver T F key a) fun _ _ => .name _ _ _).2.1
    rw [failure_silent_revealing] at le
    linarith

/-- **The assumption is false of the strategy that returns nothing** when `εopen + δsetup`
is below 1, for the protocol whose argument is sound: the strategy is part of the statement. -/
theorem silent_not_assumption_revealing (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (a : α)
    (codes : ∀ seed, Restorer.Codes T F ((revealing Key).real (key seed)) α) (tree : ℕ)
    {εopen δsetup : ℝ} (δ : MachineProfile → ℕ → ℝ) (small : εopen + δsetup < 1) :
    ¬ opening_assumption (revealing Key) (Relaxed.exact (revealing Key)) ans key Solves
      (fun _ m => m = true) (fun _ _ m => m = true) tree εopen δsetup codes δ (silent _ α Sol) :=
  fun holds => silent_not_pair_revealing ans key Solves a codes
    (by simp only [Nat.cast_zero, zero_add, one_mul, List.sum_nil, add_zero]; exact small)
    (holds [] (fun _ mem => absurd mem List.not_mem_nil) revealing_inShape
      revealing_segmentSound revealing_rowSound revealing_cost)

end ProtogaLattice.Tests.OpeningAssumption

/-! ## The export -/

open Lean Elab Command in
run_cmd do
  if (getAliasState (← getEnv)).contains `ProtogaLattice.Claims.OpenSecurity.opening_assumption then
    throwError "Claims.OpenSecurity exports opening_assumption, which no theorem takes"
