import ProtogaLattice.Proofs.Compiler.Source
import ProtogaLattice.Proofs.Compiler.Lane.Block
import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded
import ProtogaLattice.Implementation.Nebula.Circuit.BlockCells
import ProtogaLattice.Implementation.Circuits.Lane.Package
import tests.Meta.AxiomAudit

/-! # Four-word source programs, compiled witnesses and v1 lane assembly -/

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option warningAsError true

namespace ProtogaLattice.Tests.ExecCompiler

open Exec Exec.Circuit Exec.IVC Exec.IVC.CompilerModel
open Exec.IVC.CompilerModel.LaneBlockCompiler
open Exec.Memory.MemoryApp (blockCells blockCells_block blockCells_wellFormed cellTriple zAt_env)

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

/-- Canonical four-word programs and their compiled blocks have identical transitions, with exact CCS readback
and ordered cells that assemble into v1's F' when the rows, columns and spans fit. -/
def CompilerCompatibilityBridge : Prop :=
  (∀ ws (p : Source), CompilerModel.Program.readSource ws = some p ↔ ws = p.val.words) ∧
  Function.Injective (fun p : Source => p.val.words) ∧
  (∀ t : Trace, t.program.val.eval t.x t.w = some (List.ofFn t.y) →
    (block t.program.val).valid t.x (write t) ∧ (block t.program.val).step t.x (write t) = t.y) ∧
  ∀ p : Source,
    let B := block p.val
    let C := blockCells B
    (∀ x w, B.valid x w → p.val.eval x (extract p.val w) = some (List.ofFn (B.step x w))) ∧
    (∀ (n M : ℕ) (z : Fin M → F), Poseidon2.zAt z 0 = 1 → B.rows.length ≤ n →
      ((compile n M 4 B.rows).satC z = true ↔ RowsHold (Poseidon2.zAt z) B.rows)) ∧
    (∀ x y : State,
      (∃ w, (compile B.rows.length B.width 4 B.rows).satC
        (fun i => B.env x w i.val) = true ∧ B.step x w = y) ↔
      ∃ a, p.val.eval x a = some (List.ofFn y)) ∧
    (∀ n M,
      let cs := compile n M 4 B.rows
      decodeCCS (ccsWords cs) = some cs) ∧
    (∀ l, C.mats l = ((compile B.rows.length B.width 4 B.rows).mats l).map cellTriple) ∧
    C.WellFormed 4 ∧
    (∀ z ω, ((Block.ofCells C : Block Q 4).valid z ω ↔ B.valid z ω) ∧
      (Block.ofCells C : Block Q 4).step z ω = B.step z ω) ∧
    ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span),
      v1LaneFirstRow + C.used ≤ 2 ^ (6 + 19) →
      ∀ hK : v1LaneFirstColumn + C.k ≤ 2 ^ ℓz,
      spans.length = C.k → spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19 →
      V1LaneFits h8 (Block.ofCells C) spans ∧
        assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
            ((v1LaneAlone (ℓz := 17) (by norm_num)).padCols (v1_lane17_le hK)) C =
          laneFprimeCCS (v1LaneBase h8 seed (Block.ofCells C) spans) h8 6 v1_hk

theorem compilerCompatibilityBridge : CompilerCompatibilityBridge := by
  refine ⟨CompilerModel.Program.readSource_canonical, ?_, write_complete, ?_⟩
  · intro p p' h
    exact Option.some.inj ((CompilerModel.Program.readSource_words p).symm.trans
      ((CompilerModel.Program.readSource_canonical _ p').mpr h))
  intro p B C
  have ordered : C.WellFormed 4 := blockCells_wellFormed B
  refine ⟨extract_sound p, fun _ _ z => satC_compile_iff z 4 B.rows, ?_,
    fun n M => decodeCCS_ccsWords (compile n M 4 B.rows), ?_, ordered, (blockCells_block B).2.2,
    fun _ h8 seed spans => v1_laneAssembleCells h8 seed C spans ordered⟩
  · intro x y
    have sat (w : Witness p.val) :
        (compile B.rows.length B.width 4 B.rows).satC (fun i => B.env x w i.val) = true ↔
          B.valid x w := by
      have one : Poseidon2.zAt (fun i : Fin B.width => B.env x w i.val) 0 = 1 := by
        rw [zAt_env, Block.env_zero]
      exact (satC_compile_iff _ 4 B.rows one (le_refl _)).trans
        (iff_of_eq (congrArg (RowsHold · B.rows) (zAt_env B x w)))
    constructor
    · rintro ⟨w, hw, rfl⟩
      exact ⟨extract p.val w, extract_sound p x w ((sat w).mp hw)⟩
    · rintro ⟨a, ha⟩
      let t : Trace := ⟨p, x, y, a⟩
      obtain ⟨valid, step⟩ := write_complete t ha
      exact ⟨write t, (sat _).mpr valid, step⟩
  · intro l
    exact congrArg (fun cs : FqCCS Q B.rows.length B.width 4 => (cs.mats l).map cellTriple)
      (compile_eq B.rows.length B.width 4 B.rows).symm

#audit_axioms ProtogaLattice.Tests.ExecCompiler.compilerCompatibilityBridge

private def sample : CompilerModel.Program := ⟨1, [.mul 0 4], ![5, 1, 2, 3]⟩
private def sampleCCS : FqCCS Q 5 11 4 := compile 5 11 4 (block sample).rows
private def assignment : Fin 11 → F := ![1, 3, 2, 1, 0, 21, 2, 1, 0, 7, 21]

#guard (CompilerModel.Program.readSource sample.words).map (fun p => p.val.words) == some sample.words
#guard (CompilerModel.Program.readSource (sample.words ++ [0])).isNone
#guard (CompilerModel.Program.readSource [0, 1, 1, 0, 4, 4, 1, 2, 3]).isNone
#guard sampleCCS.satC assignment
#guard !(sampleCCS.satC (Function.update assignment 10 22))
#guard (decodeCCS (ccsWords sampleCCS) : Option (FqCCS Q 5 11 4)).map ccsWords ==
  some (ccsWords sampleCCS)

end ProtogaLattice.Tests.ExecCompiler
