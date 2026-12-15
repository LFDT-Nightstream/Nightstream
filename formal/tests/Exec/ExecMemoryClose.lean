import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-037's close: its targets and the axiom audit of every theorem of the close block

DR-037 (`paper/decisions/DR-037-whole-run-memory.md`, plan item 1): the close circuit as one block
of rows that runs once after the last step and chains no IVC step, from the run state digest of the
last step's output words to the claim digest of the final application words, timestamp and memory
root. A valid run of joined whole-run blocks on v1's IVC whose last state an accepted close reads
is an execution of the program, or a collision or a bad challenge, and the honest close witness is
accepted. The close's size is counted check by check, and the forms of its next state give the
claim digest. Each target states theorems of the library as they are.

* `CloseBlockRefines`: the close block refines `WholeRun.close`.
* `V1LaneRunClosed`: a run of joined whole-run blocks on v1's IVC and its close are an execution of
  the program, or a collision, or a bad challenge.
* `CloseBlockComplete`: the honest close witness is accepted.
* `CloseBlockSmall`: the close's size on Starstream's Small geometry.

The whole-run vectors' emitter (`Export.MemoryRun`) computes the first plan's run with its carries
and proposal read once and its step witness's carry words read from lists, each equal to what it
replaces.
-/

namespace ProtogaLattice.Tests.ExecMemoryClose

open ProtogaLattice.Protocols.Memory ProtogaLattice.Exec Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's close block refines `WholeRun.close`: on a plan whose geometry fits the field, a valid
close witness whose input state is the run state digest of application words `a` and a carry `c`
whose counters are below `q`, and whose output state is the claim digest of `final`, `t`, `root`
and the plan's `D_init`, closes `c` with the scan its words decode to, to `t`'s value and `root`,
and `a` is `final`; or the input state digest or the claim digest collides with the witness's
words. -/
def CloseBlockRefines : Prop :=
  ∀ (plan : Plan) (app : PortApp plan.toGeometry) (z : Fin 4 → F)
    (ω : Fin (4 + (CloseBlock.block plan.toGeometry app).k) → F) (a final : Fin app.width → F)
    (c : RunCarry) (t : F) (root : Digest),
    plan.toGeometry.FieldValid → (CloseBlock.block plan.toGeometry app).valid z ω →
    c.idx < fieldModulus → c.ts < fieldModulus →
    List.ofFn z = runStateWords (List.ofFn a) (List.ofFn (runVector c)) →
    List.ofFn ((CloseBlock.block plan.toGeometry app).step z ω) =
      claimWords (List.ofFn final) t root (context plan).initRoot →
      (Protocols.Memory.WholeRun.close (context plan) c
            (CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω)) =
          some (t.val, root) ∧ a = final) ∨
      RunStateCollision (List.ofFn a) (List.ofFn (runVector c))
        (List.ofFn (CloseBlock.appOf plan.toGeometry app (CloseBlock.view plan.toGeometry app ω)))
        (List.ofFn fun i : Fin 23 => CloseBlock.view plan.toGeometry app ω i.val) ∨
      ClaimCollision
        (List.ofFn (CloseBlock.appOf plan.toGeometry app (CloseBlock.view plan.toGeometry app ω)))
        (CloseBlock.view plan.toGeometry app ω 1)
        (CloseBlock.carryOf (CloseBlock.view plan.toGeometry app ω)).proposed.2
        (CloseBlock.initRootOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω))
        (List.ofFn final) t root (context plan).initRoot

theorem closeBlockRefines : CloseBlockRefines :=
  fun plan app z ω _ _ _ _ _ valid hv idx ts input claim =>
    Exec.Memory.WholeRun.CloseBlock.block_refines plan app valid z ω hv idx ts input claim

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole run on v1's IVC on the lane cube and its close: for every `ℓz`, seed, valid
plan whose geometry fits the field, application, `n ≥ 1`, cells that read the view and spans, a
valid run of the whole-run block of `n` steps joined to the cells from the run state digest of
`initial` and the start carry's words, with `runs ≥ 1` IVC steps and `runs · n ≤ S_max · N` as the
public checks give, whose last state a valid close witness reads with the claim digest of `final`,
`ts`, `root` and the plan's `D_init` as its output, is an execution of the program from `initial`
to `final`, `ts`'s value and `root` in `runs · n` steps; or two of the run's chain inputs collide;
or its challenge passes the product test with unbalanced multisets; or a state digest collides
along the run; or the close's state or claim digest collides. -/
def V1LaneRunClosed : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan) (app : PortApp plan.toGeometry)
    (n : ℕ) (C : Circuit.CellBlock Params.v1Modulus) (spans : List Span)
    (ws : List (IVC.v1LaneIVC h8 seed
      (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).types.Witness)
    (z0 : Fin 4 → F) (initial final : Fin app.width → F) (ts : F) (root : Digest)
    (ω : Fin (4 + (CloseBlock.block plan.toGeometry app).k) → F),
    plan.Valid → plan.toGeometry.FieldValid → 0 < n → C.ReadsView plan.toGeometry app →
    (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
      spans).scheme.ValidRun z0 ws →
    z0 = (RunBlock.blockBinding plan.toGeometry app).digest initial
      (runVector (Protocols.Memory.WholeRun.startCarry (context plan))) →
    1 ≤ ws.length ∧ ws.length * n ≤ plan.sMax * plan.n →
    (CloseBlock.block plan.toGeometry app).valid (ws.foldl (IVC.v1LaneIVC h8 seed
      (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step z0)
      ω →
    List.ofFn ((CloseBlock.block plan.toGeometry app).step (ws.foldl (IVC.v1LaneIVC h8 seed
      (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step z0)
      ω) = claimWords (List.ofFn final) ts root (context plan).initRoot →
      (∃ proposal, Protocols.Memory.WholeRun.proposalOf
          (RunBlock.joinedRead plan.toGeometry app n C) ws = some proposal ∧
        (Protocols.Memory.WholeRun.Attests (context plan) (MemoryApp.joinedModel plan.toGeometry app C)
            ⟨ws.length * n, initial, final, ts.val, root⟩
            (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws) ∨
          Protocols.Memory.WholeRun.RunCollision (context plan)
            (Protocols.Memory.WholeRun.view proposal
              (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws)
              (CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω))) ∨
          Protocols.Memory.WholeRun.BadChallenge (context plan)
            (Protocols.Memory.WholeRun.view proposal
              (Protocols.Memory.WholeRun.runOf (RunBlock.joinedRead plan.toGeometry app n C) ws)
              (CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app ω))))) ∨
      Protocols.Memory.WholeRun.LinkCollision (RunBlock.joinedRead plan.toGeometry app n C)
        (RunBlock.blockBinding plan.toGeometry app)
        (initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws ∨
      CloseBlock.CloseCollision plan app ω final ts root
        (Protocols.Memory.WholeRun.wordsAfter (RunBlock.joinedRead plan.toGeometry app n C)
          (initial, runVector (Protocols.Memory.WholeRun.startCarry (context plan))) ws)

theorem v1LaneRunClosed : V1LaneRunClosed :=
  fun h8 seed plan app n C spans _ _ _ _ _ _ _ planValid valid hn reads run start runs hv claim =>
    Exec.Memory.WholeRun.CloseBlock.v1Lane_sound plan app h8 seed n C spans planValid valid hn reads
      run start runs hv claim

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's close block is complete: on a plan whose geometry fits the field, a carry whose
counters are below `q` and a scan that `WholeRun.close` accepts, the honest witness, a computable
function of the carry, the scan and application words `a`, is valid on the run state digest of
`a` and the carry; its output state is the claim digest of `a`, the carry's timestamp, its FS
proposal and the plan's `D_init`, and its words decode to the scan. -/
def CloseBlockComplete : Prop :=
  ∀ (plan : Plan) (app : PortApp plan.toGeometry) (c : RunCarry)
    (scan : Protocols.Memory.WholeRun.Scan) (out : ℕ × Digest) (a : Fin app.width → F),
    plan.toGeometry.FieldValid → Protocols.Memory.WholeRun.close (context plan) c scan = some out →
    c.idx < fieldModulus → c.ts < fieldModulus →
      (CloseBlock.block plan.toGeometry app).valid
          ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
          (CloseBlock.honestWitness plan.toGeometry app c scan a) ∧
        List.ofFn ((CloseBlock.block plan.toGeometry app).step
            ((RunBlock.blockBinding plan.toGeometry app).digest a (runVector c))
            (CloseBlock.honestWitness plan.toGeometry app c scan a)) =
          claimWords (List.ofFn a) (natWord c.ts) c.proposed.2 (context plan).initRoot ∧
        CloseBlock.scanOf plan.toGeometry (CloseBlock.view plan.toGeometry app
          (CloseBlock.honestWitness plan.toGeometry app c scan a)) = scan

theorem closeBlockComplete : CloseBlockComplete := fun plan app _ _ _ a valid closes idx ts =>
  Exec.Memory.WholeRun.CloseBlock.block_complete plan app valid closes idx ts a

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's close block on Starstream's Small geometry, with the free application of 47 state
words, has 1,141,998 own columns and 1,141,947 rows. -/
def CloseBlockSmall : Prop :=
  (CloseBlock.block Params.WasmSize.small.geometry RunBlock.smallApp).k = 1141998 ∧
    (CloseBlock.block Params.WasmSize.small.geometry RunBlock.smallApp).rows.length = 1141947

theorem closeBlockSmall : CloseBlockSmall := Exec.Memory.WholeRun.CloseBlock.small_sized

/-! ### Axiom audit: the close's targets -/

#audit_axioms ProtogaLattice.Tests.ExecMemoryClose.closeBlockRefines
#audit_axioms ProtogaLattice.Tests.ExecMemoryClose.v1LaneRunClosed
#audit_axioms ProtogaLattice.Tests.ExecMemoryClose.closeBlockComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryClose.closeBlockSmall

/-! ### The run link closed -/

#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.accepts_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.sound_or_collision

/-! ### The close block and its run -/

#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.claimWords_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.claimWords_eq_or_collision
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.runVector_decodeRunCarry
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.wiresBelow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryOf_eta
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryOf_read
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryOf_write
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryOf_final
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.eval_scanLane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.eval_slotStamp
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.eval_slotValue
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.lanes_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.linkBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.stateBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.claimBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.chunk_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bits_of_rows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.products_of_rows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.chain_of_links
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.flatten_chunks
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanFactor_appendList
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.product_chunkTuples
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.chunks_shaped
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.close_of_rows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.checks_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.program_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.wireValues_env
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.nextForms_eval
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.ofFn_getD
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.closes_or_collision
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.v1Lane_sound

/-! ### The honest close witness -/

#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.div_mod_of_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.getD_mem_or
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_carry
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_slot
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_product
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_seen
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestView_app
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.appOf_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryWords_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.carryOf_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.ofWords_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.slotOf_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_slotBits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanChunks_zero
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanChunks_one
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanChunks_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanChunks_shaped
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honestSlot_fits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.decode_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.ofFn_honestSlot
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.chunks_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.scanOf_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.flatten_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_bitRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_productAfter
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_productRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_seenAfter
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.initRootOf_honest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_links
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_rows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_checks_pre
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.honest_valid
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_complete

/-! ### The close's size -/

#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.products_scanLane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.linear_scanLane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.lanes_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.linear_seenAfter
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.linear_productAfter
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.linkSize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.stateSize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.claimSize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bilinear_bitRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bilinear_productRow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bilinear_productRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.zeroCols_balance
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.polySize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.polyRows_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.tail_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.program_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.block_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.small_sized

/-! ### The whole-run vectors' emitter -/

#audit_axioms ProtogaLattice.Export.MemoryRun.getD_ofFn
#audit_axioms ProtogaLattice.Export.MemoryRun.memoRunCarry_eq
#audit_axioms ProtogaLattice.Export.MemoryRun.memoProposal_eq
#audit_axioms ProtogaLattice.Export.MemoryRun.fastCarries_eq
#audit_axioms ProtogaLattice.Export.MemoryRun.runList_eq
#audit_axioms ProtogaLattice.Export.MemoryRun.stepCarryList_getD
#audit_axioms ProtogaLattice.Export.MemoryRun.listWitness_eq
#audit_axioms ProtogaLattice.Export.MemoryRun.fastStepWords_eq

end ProtogaLattice.Tests.ExecMemoryClose
