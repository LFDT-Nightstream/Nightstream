import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound
import Mathlib.Data.ZMod.Basic
import tests.Meta.AxiomAudit

/-!
# The compile bound fails without the condition on the draws

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_le_restoreValue` (`Proofs.Transcript.Duplex.GameCompile.Sound`) asks that each draw
reads at least one element (`Codec.Positive`) and charges `D` restorations a permutation call for
runs of at most `D` draws (`RunsLe`). Its conclusion is false for a draw that reads nothing, and
for two draws read from one answer when the experiment is given one restoration a call. Both
games are over `ZMod 5` at rate 2 and capacity 1, against the adversary that makes no query and
sends the empty proof.

* `zeroLength_not_bound`: one draw decoded from zero elements. The verifier makes no call and
  accepts on every permutation, and the experiment with no restoration never counts a path.
  `zeroLength_not_positive`: the codec is not positive.
* `adjacent_not_bound`: two draws of one element each with no message between them. The verifier
  calls once and accepts on every permutation, and the experiment with one restoration never
  counts a path of two draws. `adjacent_not_runs`: the game has a run of two draws.
  `adjacent_positive`, `adjacent_runs`, `adjacent_bound`: with two restorations a call the
  theorem applies to it.
-/

namespace ProtogaLattice.Tests.GameCompileNecessity

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-- The field of the test. -/
abbrev F := ZMod 5

/-- One draw of the one-element type. -/
def zeroLength : Game Unit := .draw Unit ∅ fun _ => .pure ()

theorem regular_unit : Regular (fun _ : Fin 0 → F => ()) := fun _ _ => rfl

/-- The draw is decoded from zero elements. -/
def zeroLengthCodec : Codec F zeroLength :=
  show (l : ℕ) × {dec : (Fin l → F) → Unit // Regular dec} × (∀ _, Codec F (Game.pure ())) from
    ⟨0, ⟨fun _ => (), regular_unit⟩, fun _ => ()⟩

theorem calls_zeroLength : calls zeroLength zeroLengthCodec 2 = 0 := by
  simp [calls, Codec.callsFrom, zeroLength, zeroLengthCodec, Duplex.squeezeCalls]

theorem zeroLength_fails (tag : Fin 1 → F) (σ : Perm (Block F 2 1)) :
    CompiledFails zeroLength tag zeroLengthCodec (fun _ => True) (.pure []) σ :=
  ⟨(), rfl, trivial⟩

theorem zeroLength_value : restoreValue zeroLength (fun _ => True) 0 [] = 0 := by
  have unwalked : ∀ p : Pos zeroLength, walk [] zeroLength p = none := by
    intro p
    match p with
    | none => rfl
    | some ⟨c, p⟩ => simp [zeroLength, walk]
  rw [← prob_greedy_restore (g := zeroLength) (fun _ => trivial)]
  simp [restore, prob, unwalked]

open Classical in
/-- **A draw that reads nothing.** The bound of `Game.compiled_le_restoreValue` is false at a
draw decoded from zero elements. -/
theorem zeroLength_not_bound (tag : Fin 1 → F) :
    ¬ (#{σ : Perm (Block F 2 1) |
          CompiledFails zeroLength tag zeroLengthCodec (fun _ => True) (.pure []) σ} : ℝ) /
        (Fintype.card (Block F 2 1)).factorial ≤
      permSlack (Fintype.card (Block F 2 1)) (0 + calls zeroLength zeroLengthCodec 2) *
          restoreValue zeroLength (fun _ => True) (0 + calls zeroLength zeroLengthCodec 2) [] +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 1)
          (0 + calls zeroLength zeroLengthCodec 2) : ℚ) : ℝ) := by
  intro bound
  rw [calls_zeroLength, Nat.zero_add, zeroLength_value] at bound
  have all : #{σ : Perm (Block F 2 1) |
      CompiledFails zeroLength tag zeroLengthCodec (fun _ => True) (.pure []) σ} =
      (Fintype.card (Block F 2 1)).factorial := by
    rw [filter_true_of_mem fun σ _ => zeroLength_fails tag σ, card_univ, Fintype.card_perm]
  rw [all, div_self (by exact_mod_cast (Nat.factorial_pos _).ne')] at bound
  simp [Duplex.spongeError] at bound
  linarith

theorem zeroLength_not_positive : ¬ Codec.Positive zeroLength zeroLengthCodec :=
  fun positive => Nat.lt_irrefl 0 positive.1

/-- The second of two draws. -/
def second : Game Unit := .draw F ∅ fun _ => .pure ()

/-- Two draws of one element each, with no message between them. -/
def adjacent : Game Unit := .draw F ∅ fun _ => second

theorem regular_eval : Regular fun w : Fin 1 → F => w 0 := by
  intro a b
  refine Nat.card_congr ⟨fun w => ⟨Function.update w.1 0 b, by simp⟩,
    fun w => ⟨Function.update w.1 0 a, by simp⟩, fun w => ?_, fun w => ?_⟩
  · obtain ⟨w, rfl⟩ := w
    simp
  · obtain ⟨w, rfl⟩ := w
    simp

/-- The second draw reads one element. -/
def secondCodec : Codec F second :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} × (∀ _ : F, Codec F (Game.pure ())) from
    ⟨1, ⟨fun w => w 0, regular_eval⟩, fun _ => ()⟩

/-- Each draw reads one element, so at rate 2 one permutation answer holds both. -/
def adjacentCodec : Codec F adjacent :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} × (∀ _ : F, Codec F second) from
    ⟨1, ⟨fun w => w 0, regular_eval⟩, fun _ => secondCodec⟩

theorem calls_adjacent : calls adjacent adjacentCodec 2 = 1 := by
  simp [calls, Codec.callsFrom, adjacent, adjacentCodec, second, secondCodec, ciSup_const,
    Duplex.squeezeCalls, Duplex.succPos]

theorem adjacent_fails (tag : Fin 1 → F) (σ : Perm (Block F 2 1)) :
    CompiledFails adjacent tag adjacentCodec (fun _ => True) (.pure []) σ := by
  refine ⟨(), ?_, trivial⟩
  simp [compiledVerify, adjacent, adjacentCodec, second, secondCodec, compiledRun,
    OracleComp.run_mapQuery, OracleComp.run_bind]

theorem second_ne_pure : second ≠ Game.pure () := by
  intro same
  cases same

/-- A log of at most one draw counts no path of the two draws. -/
theorem adjacent_walk_short (log : Log Unit) (short : log.length ≤ 1) (p : Pos adjacent) :
    walk log adjacent p = none := by
  match p with
  | none => rfl
  | some ⟨c, none⟩ => simp [adjacent, second, walk]
  | some ⟨c, some ⟨c', u⟩⟩ =>
    simp only [adjacent, second, walk]
    split_ifs with first last
    · exfalso
      match log, short with
      | [], _ => simp at first
      | [e], _ =>
        simp only [List.mem_singleton] at first last
        exact second_ne_pure (congrArg Prod.snd (first.trans last.symm))
    · rfl
    · rfl

theorem adjacent_value : restoreValue adjacent (fun _ => True) 1 [] = 0 := by
  have zero : ∀ log : Log Unit, log.length ≤ 1 →
      prob (greedy fun res : Option Unit => ∃ a, res = some a ∧ True) (restore adjacent 0 log)
        (fun res => ∃ a, res = some a ∧ True) = 0 := by
    intro log short
    simp [restore, prob, adjacent_walk_short log short]
  rw [← prob_greedy_restore (g := adjacent) (fun _ _ => trivial)]
  simp only [restore, prob]
  generalize Pos.node adjacent _ = n
  cases n with
  | pure a => exact zero [] (by simp)
  | recv M next => exact zero [] (by simp)
  | draw C bad next =>
    simp only [answer, prob]
    exact Finset.expect_eq_zero fun c _ => zero _ (by simp)

open Classical in
/-- **Two draws in one answer.** With one restoration for each permutation call, the bound of
`Game.compiled_le_restoreValue` is false at two draws that one permutation answer holds. -/
theorem adjacent_not_bound (tag : Fin 1 → F) :
    ¬ (#{σ : Perm (Block F 2 1) |
          CompiledFails adjacent tag adjacentCodec (fun _ => True) (.pure []) σ} : ℝ) /
        (Fintype.card (Block F 2 1)).factorial ≤
      permSlack (Fintype.card (Block F 2 1)) (0 + calls adjacent adjacentCodec 2) *
          restoreValue adjacent (fun _ => True) (0 + calls adjacent adjacentCodec 2) [] +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 1)
          (0 + calls adjacent adjacentCodec 2) : ℚ) : ℝ) := by
  intro bound
  rw [calls_adjacent, Nat.zero_add, adjacent_value] at bound
  have all : #{σ : Perm (Block F 2 1) |
      CompiledFails adjacent tag adjacentCodec (fun _ => True) (.pure []) σ} =
      (Fintype.card (Block F 2 1)).factorial := by
    rw [filter_true_of_mem fun σ _ => adjacent_fails tag σ, card_univ, Fintype.card_perm]
  rw [all, div_self (by exact_mod_cast (Nat.factorial_pos _).ne')] at bound
  simp [Duplex.spongeError, ZMod.card] at bound
  norm_num at bound

theorem adjacent_not_runs : ¬ RunsLe 1 adjacent 0 :=
  fun runs => Nat.lt_irrefl 1 (runs.2 0).1

theorem adjacent_positive : Codec.Positive adjacent adjacentCodec :=
  ⟨Nat.one_pos, fun _ => ⟨Nat.one_pos, fun _ => trivial⟩⟩

theorem adjacent_runs : RunsLe 2 adjacent 0 :=
  ⟨Nat.zero_lt_two, fun _ => ⟨Nat.one_lt_two, fun _ => trivial⟩⟩

open Classical in
/-- **Two restorations a call.** The theorem holds of the two draws with the experiment given two
restorations for the verifier's one call. -/
theorem adjacent_bound (tag : Fin 1 → F) :
    (#{σ : Perm (Block F 2 1) |
          CompiledFails adjacent tag adjacentCodec (fun _ => True) (.pure []) σ} : ℝ) /
        (Fintype.card (Block F 2 1)).factorial ≤
      permSlack (Fintype.card (Block F 2 1)) 1 *
          restoreValue adjacent (fun _ => True) (2 * 1) [] +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 2) (Fintype.card F ^ 1) 1 : ℚ) : ℝ) := by
  have bound := compiled_le_restoreValue adjacent adjacentCodec adjacent_positive adjacent_runs
    (by decide : 0 < 2) (mem_singleton_self tag) (fun _ => True) (.pure [] 0)
    (by rw [calls_adjacent, ZMod.card]; decide) (by rw [ZMod.card]; decide)
  rw [calls_adjacent, Nat.zero_add] at bound
  exact bound

#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.zeroLength_not_positive
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_not_runs
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_positive
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_runs
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_bound
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.regular_unit
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.calls_zeroLength
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.zeroLength_fails
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.zeroLength_value
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.zeroLength_not_bound
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.regular_eval
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.calls_adjacent
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_fails
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.second_ne_pure
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_walk_short
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_value
#audit_axioms ProtogaLattice.Tests.GameCompileNecessity.adjacent_not_bound

end ProtogaLattice.Tests.GameCompileNecessity
