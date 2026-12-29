import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedTable
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedImage
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFreeRelabel
import tests.V1R.TwoSlotRFinalAlignedCodes
import tests.V1R.TwoSlotRFinalFreeWitness
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the canonical codes of the game on any first table of the aligned
blocks are within bounds and faithful

Decision records: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`,
section 1, and `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`tests/V1R/TwoSlotRFinalAlignedCodes.lean` proves that the canonical codes of the game of the
register on an aligned map are within bounds and read every prover within the bounds of the
final verifier. Here are the same theorems for `v1FreeCodes`, the canonical codes of the game
on any first table of the aligned blocks. The first message holds a table on `ℕ`, so the
relabelling cuts the first table as well as the main table, and the widest node is the first
message.

* `v1FreeSolved_reads`, `v1FreeReduced_reads`: **the game does not read a main table from
  cell `2^29` on.**
* `v1FreeNorm`, `v1FreeNorm_decode`, `v1FreeNorm_table`, `v1FreeNorm_first`: **the game does
  not read a first table from cell `2^29` on**: the message with its table cut there is read
  as the message, with the same committed table, the same game after it and the same codes.
* `v1FreeCut`: the relabelling that cuts both tables at `2^29`.
* `v1FreeMessageCodes_total`: every coin, round message and sent message is sized.
* `v1FreeBitCodes_within`: **every node is at most `2^35 + 2^34 + 1091` bits wide and the
  game is at most 138 nodes deep.**
* `V1FreeCanonicalCodes`, `v1FreeCanonicalCodes`: **what makes the codes canonical.**
* `v1FreeCodes_prints_of_sized`: every family of sized provers is printed within some
  profile.
* `v1FreeCodes_faithful`: **the codes read every prover within the bounds of the final
  verifier.**
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalFreeCodes

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolvedHonest
  ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Tests.TwoSlotRFinalFreeSolved
  ProtogaLattice.Tests.TwoSlotRFinalFreeMilestone
  ProtogaLattice.Tests.TwoSlotRFinalWitness ProtogaLattice.Tests.TwoSlotRFinalFreeWitness
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Tests.TwoSlotRFinalAlignedCodes ProtogaLattice.Tests.TwoSlotRFinalAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister ProtogaLattice.Tests.TwoSlotRFinalFreeWitness
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus


/-- **The game on any first table does not read a main table from cell `2^29` on**: the map
that cuts the main table there keeps the body, the depths, the first `2^29` cells of the
table committed with the main message and the four sums (`v1AlignedSolved_reads`,
`Solved.Reads.freed`). -/
theorem v1FreeSolved_reads (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeSolved base circuits B lays words μ s host seed).Reads fun _ m => (m.1, cutTable 29 m.2) :=
  DirectCloseCoin.Solved.Reads.freed
    (v1AlignedSolved_reads base circuits B lays words s (alignedMap_bases μ s host) seed) _ _

/-- The same for the game around the argument with the clear part without the points. -/
theorem v1FreeReduced_reads (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeReduced base circuits B lays words μ s host seed).Reads fun _ m => (m.1, cutTable 29 m.2) :=
  ⟨(v1FreeSolved_reads base circuits B lays words μ s host seed).body, (v1FreeSolved_reads base circuits B lays words μ s host seed).argument⟩

/-- The first message with its table cut at `2^29` cells. -/
def v1FreeNorm (f : TableFirst (Fin 4 → ZMod Q) 2 25) : TableFirst (Fin 4 → ZMod Q) 2 25 :=
  { f with table := fun x => if x < 2 ^ 29 then f.table x else 0 }

/-- **The register reads a first message with its table cut at `2^29` as the message**: the
accumulators are read from cells below `2^29`. -/
theorem v1FreeNorm_decode (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    (v1FreeFirst base circuits B lays words μ s host seed).decode (v1FreeNorm f) = (v1FreeFirst base circuits B lays words μ s host seed).decode f := by
  have hosted := s.le
  have first := aligned_fbase_le μ
  have width : closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc 4
      64 16 134 = 57768 := closeInputWidth_r 2 _ rfl rfl rfl
  exact congrArg (fun e : CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21) =>
      ((f.steps, f.z0, f.zn, e, f.word) : V1First))
    (cellEntries_below (D := 4) (m := 6 + 20) (ν := 25) (a := s.hosted) (fbase := μ.fbase)
      (qbase := closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc
        4 64 16 134) f.present (N := 2 ^ 29) (by norm_num) (by omega) (by
        have blocks : 2 * s.hosted * (4 * 2 ^ 21) ≤ 2 * 2 * (4 * 2 ^ 21) :=
          Nat.mul_le_mul_right _ (by omega)
        omega) (by rw [width]; norm_num [pointWidth])
      fun x below => ite_eq_left below)

/-- **A first message with its table cut at `2^29` has the committed table of the message**:
the committed table is the message's table on the aligned blocks, which are below `2^29`. -/
theorem v1FreeNorm_table (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    (v1FreeFirst base circuits B lays words μ s host seed).table (v1FreeNorm f) = (v1FreeFirst base circuits B lays words μ s host seed).table f := by
  funext x
  have table : ∀ g : TableFirst (Fin 4 → ZMod Q) 2 25,
      (v1FreeFirst base circuits B lays words μ s host seed).table g x =
        onCells (fun y => decide (μ.fbase ≤ y ∧ y < μ.tbase))
          (fun y => algebraMap (ZMod Q) (Fq2 Q 2) (g.table (swapPerm
            (closeInputWidth 2 17 6 20 3 1 (rVerifierStep (rCertTags (rWords base seed))).acc 4
              64 16 134)
            (μ.fbase + firstWidth 21 s.hosted) (2 * pointWidth (6 + 20) 25)
            (rAligned_apart (rCertTags (rWords base seed)) s (alignedMap_bases μ s host)) y)))
          x :=
    fun _ => rfl
  rw [table, table]
  unfold onCells
  split
  · rename_i region
    have trees := (alignedMap_bases μ s host).trees
    have below : x < 2 ^ 29 := by
      have inside := (of_decide_eq_true region).2
      omega
    have inside : swapPerm _ _ _ (rAligned_apart (rCertTags (rWords base seed)) s
        (alignedMap_bases μ s host)) x < 2 ^ 29 :=
      (swapPerm_within (rAligned_apart (rCertTags (rWords base seed)) s
        (alignedMap_bases μ s host)) (rAligned_inside s (alignedMap_bases μ s host)) x).mpr below
    exact congrArg (algebraMap (ZMod Q) (Fq2 Q 2)) (ite_eq_left inside)
  · rfl

/-- **The game after a first message with its table cut at `2^29` is the game after the
message, with the same codes** (`DirectCloseCoin.Solved.freed_first_congr`). -/
theorem v1FreeNorm_first (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    (⟨(v1FreeSetup base circuits B lays words μ s host seed).afterFirstWith (v1FreeSolved base circuits B lays words μ s host seed).argument (v1FreeNorm f),
        (v1FreeSetup base circuits B lays words μ s host seed).firstCodesWith _ (v1FreeBitCodes base circuits B lays words μ s host seed) (v1FreeNorm f)⟩ :
      Σ g : Game _, BitCodes g) =
      ⟨(v1FreeSetup base circuits B lays words μ s host seed).afterFirstWith (v1FreeSolved base circuits B lays words μ s host seed).argument f,
        (v1FreeSetup base circuits B lays words μ s host seed).firstCodesWith _ (v1FreeBitCodes base circuits B lays words μ s host seed) f⟩ :=
  DirectCloseCoin.Solved.freed_first_congr _ _ _ (v1FreeMessageCodes base circuits B lays words μ s host seed)
    (v1FreeNorm_decode base circuits B lays words μ s host seed f) rfl (v1FreeNorm_table base circuits B lays words μ s host seed f)

theorem v1FreeNorm_game (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    (v1FreeSetup base circuits B lays words μ s host seed).afterFirstWith (v1FreeReduced base circuits B lays words μ s host seed).argument (v1FreeNorm f) =
      (v1FreeSetup base circuits B lays words μ s host seed).afterFirstWith (v1FreeReduced base circuits B lays words μ s host seed).argument f :=
  congrArg Sigma.fst (v1FreeNorm_first base circuits B lays words μ s host seed f)

theorem v1FreeNorm_codes (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8)
    (f : TableFirst (Fin 4 → ZMod Q) 2 25) :
    HEq ((v1FreeSetup base circuits B lays words μ s host seed).firstCodesWith (v1FreeReduced base circuits B lays words μ s host seed).argument
        (v1FreeBitCodes base circuits B lays words μ s host seed) f)
      ((v1FreeSetup base circuits B lays words μ s host seed).firstCodesWith (v1FreeReduced base circuits B lays words μ s host seed).argument
        (v1FreeBitCodes base circuits B lays words μ s host seed) (v1FreeNorm f)) :=
  (Sigma.mk.inj (v1FreeNorm_first base circuits B lays words μ s host seed f)).2.symm

/-- **The relabelling of the game on any first table that cuts each first table and each
main table at `2^29`.** -/
noncomputable def v1FreeCut (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
    (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    Relabel (v1FreeReduced base circuits B lays words μ s host seed).game :=
  (v1FreeReduced base circuits B lays words μ s host seed).relabelBoth v1FreeNorm _
    (v1FreeNorm_game base circuits B lays words μ s host seed) (v1FreeReduced_reads base circuits B lays words μ s host seed)

/-- **Every coin, round message and sent message of the register's game is sized.** -/
theorem v1FreeMessageCodes_total (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeMessageCodes base circuits B lays words μ s host seed).Total where
  spot _ := ⟨fun _ => trivial, fun _ => trivial⟩
  field := fieldCode_total
  head _ _ _ _ := fieldCode_total _
  tail _ _ _ _ _ := fieldCode_total _
  sent _ := ⟨⟨fun _ _ => fieldCode_total _, fun _ => fieldCode_total _,
      fun _ _ _ => fieldCode_total _⟩,
    ⟨fun _ => fieldCode_total _, fun _ _ => fieldCode_total _⟩,
    fun _ _ => fieldCode_total _, fun _ _ => fieldCode_total _, fun _ _ => fieldCode_total _⟩

/-- **Every node of the register's game is at most `2^35 + 2^34 + 1091` bits wide, and the game
is at most 138 nodes deep**: the first message with its bit is the widest node, and the depth is
five nodes, the mixing challenge, four challenges, the sum-check of 33 rounds in two phases
with the element between them, the sent values, and the main sum-check of 29 rounds with its
two challenges. -/
theorem v1FreeBitCodes_within (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    BitCodes.Within _ (v1FreeBitCodes base circuits B lays words μ s host seed) (2 ^ 35 + 2 ^ 34 + 1091) 138 := by
  have hosted := s.le
  have first : 1 + freeFirstCode.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by
    rw [freeFirstCode_width]; norm_num
  have main : 1 + mainCode.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by rw [mainCode_width]; norm_num
  have spot : ((BitCode.vec baseCode 134).prod (BitCode.vec baseCode 134)).width ≤
      2 ^ 35 + 2 ^ 34 + 1091 := by simp [baseCode]
  have point : 21 * fieldCode.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by rw [fieldCode_width]; norm_num
  have alpha : 33 * fieldCode.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by rw [fieldCode_width]; norm_num
  have wide : 2 * fieldCode.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by rw [fieldCode_width]; norm_num
  have head : (BitCode.vec fieldCode 4).width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by
    rw [BitCode.vec_width, fieldCode_width]; norm_num
  have tail : (BitCode.vec fieldCode 3).width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by
    rw [BitCode.vec_width, fieldCode_width]; norm_num
  have sent : (v1FreeMessageCodes base circuits B lays words μ s host seed).sent.width ≤ 2 ^ 35 + 2 ^ 34 + 1091 := by
    show (((BitCode.vec (BitCode.vec fieldCode 4) 3).prod ((BitCode.vec fieldCode 2).prod
      (BitCode.vec (BitCode.vec (BitCode.vec fieldCode 4) 2) s.hosted))).prod
      (((BitCode.vec fieldCode 3).prod (BitCode.vec (BitCode.vec fieldCode 2) s.hosted)).prod
        ((BitCode.vec (BitCode.vec fieldCode 4) 2).prod
          ((BitCode.vec (BitCode.vec fieldCode 2) s.hosted).prod
            (BitCode.vec (BitCode.vec fieldCode 4) s.hosted))))).width ≤ _
    simp only [BitCode.prod_width, BitCode.vec_width, fieldCode_width]
    omega
  exact DirectCloseCoin.Solved.bitCodes_within (v1FreeMessageCodes base circuits B lays words μ s host seed) (n := 33)
    (fun _ => le_of_eq rfl) first main spot point alpha wide (fun _ _ => head)
    (fun _ _ _ => tail) sent

/-- **What makes the codes of the register's game canonical.** At every base list, block,
shape, aligned map and seed, with `K` the codes of the nodes:

* a sized move is read back from its code;
* two lists of sized events with one view are equal;
* a position's code has at most `138 (2^35 + 2^34 + 1092) + 1` bits, an event's and a move's are that
  and a constant more, and a view of `n` events has at most `n` events' bits;
* the view of no event is the empty string, and the view of a list is its events' codes in
  order, so the view holds the events and nothing of a later move;
* every sized move is read by the decoder. -/
def V1FreeCanonicalCodes : Prop :=
  ∀ (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8),
    (∀ m, BitCodes.SizedMove (v1FreeBitCodes base circuits B lays words μ s host seed) queryCode BitCode.unit m →
      (v1FreeCodes base circuits B lays words μ s host seed).move
        (BitCodes.moveBits (v1FreeBitCodes base circuits B lays words μ s host seed) queryCode BitCode.unit m) = some m) ∧
    (∀ es es',
      (∀ e ∈ es, BitCodes.SizedEvent (v1FreeBitCodes base circuits B lays words μ s host seed) blockCode e) →
      (∀ e ∈ es', BitCodes.SizedEvent (v1FreeBitCodes base circuits B lays words μ s host seed) blockCode e) →
      (v1FreeCodes base circuits B lays words μ s host seed).view es = (v1FreeCodes base circuits B lays words μ s host seed).view es' → es = es') ∧
    (∀ p, (BitCodes.pos _ (v1FreeBitCodes base circuits B lays words μ s host seed) p).length ≤
      138 * (2 ^ 35 + 2 ^ 34 + 1092) + 1) ∧
    (∀ es, ((v1FreeCodes base circuits B lays words μ s host seed).view es).length ≤
      es.length * (2 ^ 35 + 2 ^ 34 + 2117 + 138 * (2 ^ 35 + 2 ^ 34 + 1092))) ∧
    (∀ m, (BitCodes.moveBits (v1FreeBitCodes base circuits B lays words μ s host seed) queryCode BitCode.unit m).length ≤
      1028 + 138 * (2 ^ 35 + 2 ^ 34 + 1092)) ∧
    (v1FreeCodes base circuits B lays words μ s host seed).view [] = [] ∧
    (∀ es es', (v1FreeCodes base circuits B lays words μ s host seed).view (es ++ es') =
      (v1FreeCodes base circuits B lays words μ s host seed).view es ++ (v1FreeCodes base circuits B lays words μ s host seed).view es') ∧
    ∀ m, BitCodes.SizedMove (v1FreeBitCodes base circuits B lays words μ s host seed) queryCode BitCode.unit m →
      ∃ bits, (v1FreeCodes base circuits B lays words μ s host seed).move bits = some m

theorem v1FreeCanonicalCodes : V1FreeCanonicalCodes := by
  intro base circuits B lays words μ s host seed
  have within := v1FreeBitCodes_within base circuits B lays words μ s host seed
  refine ⟨fun m sized => BitCodes.readMove_moveBits _ _ _ sized,
    BitCodes.view_injective _ _, BitCodes.pos_length_le _ _ within, fun es => ?_, fun m => ?_,
    rfl, BitCodes.view_append _ _, fun m sized => BitCodes.codes_reads _ _ _ _ sized⟩
  · refine (BitCodes.view_length_le _ blockCode within es).trans (le_of_eq ?_)
    unfold BitCodes.eventBound
    rw [blockCode_width]
    norm_num
  · refine (BitCodes.moveBits_length_le _ queryCode BitCode.unit within m).trans (le_of_eq ?_)
    rw [queryCode_width, BitCode.unit_width]
    norm_num

/-- **Every family of sized provers of the register's game is printed within some profile at
the canonical codes.** The profile's machine is a table of the family's moves. -/
theorem v1FreeCodes_prints_of_sized (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1FreeSolved base circuits B lays words μ s host seed).game Unit)
    (sized : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) r) es m →
        (∀ e ∈ es, BitCodes.SizedEvent (v1FreeBitCodes base circuits B lays words μ s host (List.ofFn z)) blockCode e) ∧
        BitCodes.SizedMove (v1FreeBitCodes base circuits B lays words μ s host (List.ofFn z)) queryCode BitCode.unit m) :
    ∃ profile : MachineProfile,
      Restorer.Prints profile tape (v1FreeCodes base circuits B lays words μ s host) prover :=
  BitCodes.exists_prints_of_sized (fun seed => v1FreeBitCodes base circuits B lays words μ s host seed) queryCode blockCode
    BitCode.unit tape prover sized

/-- **The canonical codes of the register's game are faithful within the bounds of the final
verifier**, at every seed: a step count below `q` and depths within `v1Sized`. The
relabelling cuts each first table and each main table at `2^29` cells, which the game does
not read (`v1FreeNorm_first`, `v1FreeSolved_reads`). Every move at a position within the bounds is read once its table
is cut, and two lists of events at such positions with one view are equal. -/
theorem v1FreeCodes_faithful (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s) (seed : List UInt8) :
    (v1FreeCodes base circuits B lays words μ s host seed).Faithful
      (Argued.FinalWithin (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized seed) := by
  have total := v1FreeMessageCodes_total base circuits B lays words μ s host seed
  have argument := fun pl f point m batch =>
    DirectCloseCoin.Solved.argumentCodes_total total pl f point m batch
  have sizedPos : ∀ p, Argued.FinalWithin (σ := fieldPermutation) (v1FreeReduced base circuits B lays words μ s host) v1Sized
      seed p →
      BitCodes.SizedPos _ (v1FreeBitCodes base circuits B lays words μ s host seed)
        (Relabel.pos _ (v1FreeCut base circuits B lays words μ s host seed) p) := fun p within =>
    DirectCloseCoin.Argued.sizedPos_relabelBoth
      (A := v1FreeReduced base circuits B lays words μ s host seed) total.spot total.field
      argument v1FreeNorm _ (v1FreeNorm_game base circuits B lays words μ s host seed)
      (v1FreeNorm_codes base circuits B lays words μ s host seed)
      (v1FreeReduced_reads base circuits B lays words μ s host seed) p
      (DirectCloseCoin.Argued.PosOn.mono
        (fun (f : TableFirst (Fin 4 → ZMod Q) 2 25) (small : f.steps < Q) =>
          (freeFirstCode_sized (v1FreeNorm f)).mpr
            ⟨small.trans_le modulus_le, fun i far => ite_eq_right (Nat.not_lt.mpr far)⟩)
        (fun _ (m : Slots ℕ × (ℕ → ZMod Q)) _ (depths : v1Sized m.1) =>
          (mainCode_sized_cut m).mpr
            ⟨(depths .light).trans_lt (by norm_num [Params.TwoSlot.cap]),
              (depths .refresh).trans_lt (by norm_num [Params.TwoSlot.cap])⟩) p within)
  refine ⟨v1FreeCut base circuits B lays words μ s host seed, fun m on => ?_, fun es es' sized sized' =>
    BitCodes.view_injective _ blockCode es es' (fun e member => ?_) fun e member => ?_⟩
  · refine BitCodes.codes_reads _ _ _ _ ?_
    cases m with
    | query t => exact queryCode_total t
    | restore p => exact sizedPos p on
    | name p a => exact ⟨sizedPos p on, trivial⟩
  all_goals
    have at' := (by assumption : ∀ e ∈ _, Restorer.Event.On _ e) e member
    cases e with
    | answer u => exact blockCode_total u
    | coins p c =>
      obtain ⟨p₀, within, rfl⟩ := at'
      exact ⟨sizedPos p₀ within,
        (DirectCloseCoin.Argued.gameCodes_drawsTotal
          (A := v1FreeReduced base circuits B lays words μ s host seed) total.spot total.field
          argument).drawn
          _ _ _ c⟩

end ProtogaLattice.Tests.TwoSlotRFinalFreeCodes

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeSolved_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeReduced_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeNorm_decode
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeNorm_table
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeNorm_first
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeNorm_game
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeNorm_codes
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeMessageCodes_total
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeBitCodes_within
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeCanonicalCodes
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeCodes_prints_of_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalFreeCodes.v1FreeCodes_faithful
