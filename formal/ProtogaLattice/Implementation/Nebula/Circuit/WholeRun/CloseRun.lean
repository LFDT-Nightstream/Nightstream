import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Close
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Joined
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Close
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge

/-!
# The whole run on v1's IVC and its close

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The run of the
whole-run block of `n ≥ 1` steps joined to an application's cells on v1's IVC on the lane cube,
from the start carry, ends at a state that the close block reads. When the close block's witness is
valid there and its output state is the claim digest of the claimed final application words,
timestamp and memory root and the plan's `D_init`, and the public checks give `runs ≥ 1` with
`runs · n ≤ S_max · N`, the run is an execution of the program, or one of the whole-run check's
failures, or a state or claim digest collides.

* `CloseBlock.CloseCollision`: the close's two digest collisions on the words it reads.
* `CloseBlock.closes_or_collision`: a valid close witness on the run state digest of words `x` with
  the claimed output closes `x`'s carry with the claimed timestamp and root, and `x`'s application
  words are the claimed final ones; or a digest collides.
* `CloseBlock.v1Lane_sound`: the end-to-end soundness of a run of joined blocks and its close.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

attribute [local instance] fact_nonSquare_v1

local notation "Q" => fieldModulus

namespace CloseBlock

variable (plan : Plan) (app : PortApp plan.toGeometry)

/-- The close's binding fails on the words `x` it reads: the run state digest of `x` collides with
the witness's input words, or the claim digest of the witness's application words, timestamp word,
FS proposal and IS chain root collides with the claim of `final`, `ts`, `root` and the plan's
`D_init`. -/
def CloseCollision (ω : Fin (4 + (block plan.toGeometry app).k) → F) (final : Fin app.width → F)
    (ts : F) (root : Digest) (x : (Fin app.width → F) × (Fin 28 → F)) : Prop :=
  RunStateCollision (List.ofFn x.1) (List.ofFn x.2)
      (List.ofFn (appOf plan.toGeometry app (view plan.toGeometry app ω)))
      (List.ofFn fun i : Fin 28 => view plan.toGeometry app ω i.val) ∨
    ClaimCollision (List.ofFn (appOf plan.toGeometry app (view plan.toGeometry app ω)))
      (view plan.toGeometry app ω 1) (carryOf (view plan.toGeometry app ω)).proposed.2
      (initRootOf plan.toGeometry (view plan.toGeometry app ω)) (List.ofFn final) ts root
      (context plan).initRoot

theorem ofFn_getD : ∀ {L : List F}, L.length = 4 → List.ofFn (fun j : Fin 4 => L.getD j.val 0) = L
  | [_, _, _, _], _ => rfl

/-- A valid close witness whose input state is the run state digest of the words `x` and whose
output state is the claim digest of `final`, `ts`, `root` and the plan's `D_init` closes `x`'s
carry with the decoded scan to `ts`'s value and `root`, and `x`'s application words are `final`; or
a digest collides. -/
theorem closes_or_collision (valid : plan.toGeometry.FieldValid) {z : Fin 4 → F}
    {ω : Fin (4 + (block plan.toGeometry app).k) → F} (hv : (block plan.toGeometry app).valid z ω)
    {final : Fin app.width → F} {ts : F} {root : Digest}
    (claim : List.ofFn ((block plan.toGeometry app).step z ω) =
      claimWords (List.ofFn final) ts root (context plan).initRoot)
    (x : (Fin app.width → F) × (Fin 28 → F))
    (input : z = (RunBlock.blockBinding plan.toGeometry app).digest x.1 x.2) :
    (Protocols.Memory.WholeRun.close (context plan)
          ((RunBlock.blockBinding plan.toGeometry app).decode x.2)
          (scanOf plan.toGeometry (view plan.toGeometry app ω)) =
        some (ts.val, root) ∧ x.1 = final) ∨
      CloseCollision plan app ω final ts root x := by
  have words : List.ofFn z =
      runStateWords (List.ofFn x.1) (List.ofFn (runVector (decodeRunCarry x.2))) := by
    rw [runVector_decodeRunCarry, input]
    exact ofFn_getD (runStateWords_length _ _)
  have tsBelow : (decodeRunCarry x.2).ts < fieldModulus := (x.2 1).isLt
  rcases block_refines plan app valid z ω hv (x.2 0).isLt tsBelow (x.2 23).isLt words claim with
    closed | collision | collision
  · exact Or.inl closed
  · rw [runVector_decodeRunCarry] at collision
    exact Or.inr (Or.inl collision)
  · exact Or.inr (Or.inr collision)

/-- DR-037's run of the whole-run block of `n ≥ 1` steps joined to an application's cells on v1's
IVC on the lane cube and its close: on a valid plan whose geometry fits the field, with cells that
read the view, a valid run from the run state digest of `initial` and the start carry's words of
`runs ≥ 1` IVC steps with `runs · n ≤ S_max · N`, whose last state a valid close witness reads with
the claim digest of `final`, `ts`, `root` and the plan's `D_init` as its output, is an execution of
the program from `initial` to `final`, `ts`'s value and `root` in `runs · n` steps; or two of the
run's chain inputs collide; or its challenge passes the product test with unbalanced multisets; or
a state digest collides along the run; or the close's state or claim digest collides. -/
theorem v1Lane_sound {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (n : ℕ) (C : CellBlock Q)
    (spans : List Span) (planValid : plan.Valid) (valid : plan.toGeometry.FieldValid) (hn : 0 < n)
    (reads : C.ReadsView plan.toGeometry app)
    {ws : List (Exec.IVC.v1LaneIVC h8 seed
      (Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).types.Witness}
    {z0 : Fin 4 → F} {initial final : Fin app.width → F} {ts : F} {root : Digest}
    {ω : Fin (4 + (block plan.toGeometry app).k) → F}
    (run : (Exec.IVC.v1LaneIVC h8 seed
      (Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.ValidRun z0 ws)
    (start : z0 = (RunBlock.blockBinding plan.toGeometry app).digest initial
      (runVector (Protocols.Memory.WholeRun.startCarry (context plan))))
    (runs : 1 ≤ ws.length ∧ ws.length * n ≤ plan.sMax * plan.n)
    (hv : (block plan.toGeometry app).valid (ws.foldl (Exec.IVC.v1LaneIVC h8 seed
      (Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step z0) ω)
    (claim : List.ofFn ((block plan.toGeometry app).step (ws.foldl (Exec.IVC.v1LaneIVC h8 seed
      (Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step z0) ω) =
        claimWords (List.ofFn final) ts root (context plan).initRoot) :
    (∃ proposal, Protocols.Memory.WholeRun.proposalOf
        (RunBlock.joinedRead plan.toGeometry app n C) ws = some proposal ∧
      (Protocols.Memory.WholeRun.Attests (context plan) (MemoryApp.joinedModel plan.toGeometry app C)
          ⟨ws.length * n, initial, final, ts.val, root⟩
          (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws) ∨
        Protocols.Memory.WholeRun.RunCollision (context plan)
          (Protocols.Memory.WholeRun.view proposal
            (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws)
            (scanOf plan.toGeometry (view plan.toGeometry app ω))) ∨
        Protocols.Memory.WholeRun.BadChallenge (context plan)
          (Protocols.Memory.WholeRun.view proposal
            (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws)
            (scanOf plan.toGeometry (view plan.toGeometry app ω))))) ∨
    Protocols.Memory.WholeRun.LinkCollision (RunBlock.joinedRead plan.toGeometry app n C)
      (RunBlock.blockBinding plan.toGeometry app)
      (initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws ∨
    CloseCollision plan app ω final ts root
      (Protocols.Memory.WholeRun.wordsAfter (RunBlock.joinedRead plan.toGeometry app n C)
        (initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws) := by
  have bound := runIndices_lt valid.toValid
  have atLeast : 1 ≤ ws.length * n := Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero
    (Nat.one_le_iff_ne_zero.mp runs.1) (Nat.pos_iff_ne_zero.mp hn))
  exact Protocols.Memory.WholeRun.sound_or_collision _ planValid
    (RunBlock.joinCells_refines n plan app C valid reads hn)
    (RunBlock.start_decode plan app) hn run start (by omega) ⟨atLeast, runs.2⟩
    fun x fold => closes_or_collision plan app valid hv claim x fold

end CloseBlock

end ProtogaLattice.Exec.Memory.WholeRun
