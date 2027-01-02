import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCodes
import tests.V1R.TwoSlotRDirectCloseAccOpen
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the canonical codes of the table game of the deployed register

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

The class of provers of the table game takes `Restorer.Codes`. This file fixes the codes at the
deployed v1 instance: `v1Codes`, the canonical codes (`BitCodes.codes`) of the game of
`v1Setup` at the declared sizes. An element of `ℤ_q` is 64 bits, a step count and a depth are
64 bits, the main table is its first `2^29` cells, the declared word and the hosted
accumulators are written cell by cell, and a missing message is a zero bit. The output is
`Unit`: the event of the open proposition reads the game's result and no output
(`Restorer.prob_erase_mapOut`), so a decoder of outputs would be a free parameter that no
target uses.

* `v1Setup`: the setup of a seed at the deployed instance.
* `fieldCode`, `baseCode`, `towerCode`, `kindsCode`, `slotsCode`, `cubeCode`, `claimCode`,
  `accInstanceCode`, `entryCode`, `firstCode`, `mainCode`, `blockCode`, `queryCode`: the codes
  of the message types, with their widths.
* `v1MessageCodes`, `v1BitCodes`, `v1Codes`: **the canonical codes of the deployed game.**
* `v1BitCodes_within`: every node is at most `2^35 + 129` bits wide and the game is at most
  137 nodes deep.
* `V1CanonicalCodes`, `v1CanonicalCodes`: **what makes the codes canonical**: a sized move is
  read back from its code, two lists of sized events with one view are equal, the lengths are
  bounded, the view of no event is empty and the view of a list is its events' codes in
  order, every sized move is read, and every family of sized provers is printed within some
  profile.
* `tableMove`, `tableMove_sized`, `tableMove_same_code`: the bound is not empty and it is
  tight. The move with a main table that is zero from cell `2^29` on is sized, and two tables
  that agree below `2^29` give one code.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen
  ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The setup of a seed at the deployed instance**: `rAccSetup` at a shape on `v1Scheme`,
with the deciders `v1Deciders`. -/
noncomputable abbrev v1Setup (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))
    (s : AccShape) (seed : List UInt8) :
    (v1Scheme base circuits B lays words seed).DirectCloseCoin (v1Deciders base seed) (Slots ℕ)
      (Duplex.poseidonZ Q) (Fq2 Q 2) :=
  rAccSetup 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words
    (rWords base seed) s

end ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen
  ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus


theorem modulus_le : Q ≤ 2 ^ 64 := by decide

/-- An element of `ℤ_q` in 64 bits. -/
def baseCode : BitCode (ZMod Q) := BitCode.zmod Q 64 modulus_le

/-- An element of the quadratic extension: its two coordinates, 128 bits. -/
def fieldCode : BitCode (Fq2 Q 2) :=
  ((BitCode.fin Q 64 modulus_le).prod (BitCode.fin Q 64 modulus_le)).retractOn
    (fun x => (x.re, x.im)) (fun p => ⟨p.1, p.2⟩) (fun _ => True) fun _ _ => rfl

/-- An element of the quartic tower: its two halves, 256 bits. -/
def towerCode : BitCode (Fq4 Q 2) :=
  (fieldCode.prod fieldCode).retractOn (fun x => (x.lo, x.hi)) (fun p => ⟨p.1, p.2⟩)
    (fun _ => True) fun _ _ => rfl

/-- A value for each kind: the light kind's, then the refresh kind's. -/
def kindsCode {A : Type} (c : BitCode A) : BitCode (CircuitKind → A) :=
  (c.prod c).retractOn (fun f => (f .light, f .refresh))
    (fun p kind => match kind with
      | .light => p.1
      | .refresh => p.2)
    (fun _ => True) fun f _ => by
      funext kind
      cases kind <;> rfl

def slotsCode {A : Type} (c : BitCode A) : BitCode (Slots A) :=
  (c.prod c).retractOn (fun x => (x.light, x.refresh)) (fun p => ⟨p.1, p.2⟩) (fun _ => True)
    fun _ _ => rfl

/-- The number of a vertex of the cube, lowest coordinate first. -/
def cubeIndex (ν : ℕ) : (Fin ν → Bool) ≃ Fin (2 ^ ν) :=
  (Equiv.piCongrRight fun _ => finTwoEquiv.symm).trans finFunctionFinEquiv

/-- A function on the cube: its `2^ν` values by the vertex's number. -/
def cubeCode {A : Type} (c : BitCode A) (ν : ℕ) : BitCode ((Fin ν → Bool) → A) :=
  (BitCode.vec c (2 ^ ν)).retractOn (fun f i => f ((cubeIndex ν).symm i))
    (fun g x => g (cubeIndex ν x)) (fun _ => True) fun f _ => by
      funext x
      exact congrArg f ((cubeIndex ν).symm_apply_apply x)

def claimCode {F : Type} (c : BitCode F) (m κ ν : ℕ) : BitCode (Claim F m κ ν) :=
  ((BitCode.vec c ν).prod (c.prod ((BitCode.vec c m).prod ((BitCode.vec c κ).prod c)))).retractOn
    (fun x => (x.α, x.μ, x.τ, x.x, x.η)) (fun p => ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩)
    (fun _ => True) fun _ _ => rfl

def accInstanceCode {Root F : Type} (root : BitCode Root) (c : BitCode F) (m κ ν : ℕ) :
    BitCode (AccInstance Root F m κ ν) :=
  (root.prod (claimCode c m κ ν)).retractOn (fun x => (x.root, x.claim)) (fun p => ⟨p.1, p.2⟩)
    (fun _ => True) fun _ _ => rfl

/-- A hosted accumulator: its instance, its message and its coefficients. -/
def entryCode : BitCode (AccEntry 2 4 (6 + 20) 25 21) :=
  (accInstanceCode (BitCode.vec baseCode 4) towerCode (6 + 20) (4 + 4) 25).prod
    ((BitCode.vec towerCode (2 ^ 21)).prod (BitCode.vec towerCode (2 ^ 21)))

/-- **The first message**: the step count in 64 bits, two states of four elements, each kind's
accumulator or a zero bit, and the declared word of each kind on `2^25` vertices. -/
def firstCode : BitCode (ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
    (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
    (CircuitKind → (Fin 25 → Bool) → RField)) :=
  (BitCode.nat 64).prod ((BitCode.vec baseCode 4).prod ((BitCode.vec baseCode 4).prod
    ((kindsCode (BitCode.option entryCode)).prod (kindsCode (cubeCode towerCode 25)))))

/-- **The main message**: two depths of 64 bits and the first `2^29` cells of the table. -/
def mainCode : BitCode (Slots ℕ × (ℕ → ZMod Q)) :=
  (slotsCode (BitCode.nat 64)).prod (BitCode.table baseCode 0 (2 ^ 29))

/-- A state of the permutation: twelve and four elements. -/
def blockCode : BitCode (RoK.Block (ZMod Q) 12 4) :=
  (BitCode.vec baseCode 12).prod (BitCode.vec baseCode 4)

/-- A query of the permutation: a bit for its direction, then the state. -/
def queryCode : BitCode (PermQuery (RoK.Block (ZMod Q) 12 4)) :=
  (BitCode.bool.prod blockCode).retractOn
    (fun t => match t with
      | .inl x => (false, x)
      | .inr y => (true, y))
    (fun p => if p.1 then .inr p.2 else .inl p.2) (fun _ => True) fun t _ => by
      cases t <;> rfl

theorem firstCode_width : firstCode.width = 2 ^ 34 + 2 ^ 31 + 32322 := by
  simp [firstCode, entryCode, accInstanceCode, claimCode, kindsCode, cubeCode, towerCode,
    fieldCode, baseCode]

theorem mainCode_width : mainCode.width = 2 ^ 35 + 128 := by
  simp [mainCode, slotsCode, baseCode]

theorem blockCode_width : blockCode.width = 1024 := by simp [blockCode, baseCode]

theorem queryCode_width : queryCode.width = 1025 := by simp [queryCode, blockCode, baseCode]

theorem fieldCode_width : fieldCode.width = 128 := by simp [fieldCode]

/-- **The sized first messages** are those with a step count below `2^64`. -/
theorem firstCode_sized (f : ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
    (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
    (CircuitKind → (Fin 25 → Bool) → RField)) : firstCode.Sized f ↔ f.1 < 2 ^ 64 := by
  simp [firstCode, entryCode, accInstanceCode, claimCode, kindsCode, cubeCode, towerCode,
    fieldCode, baseCode]

/-- **The sized main messages** are those with depths below `2^64` and a table that is zero
from cell `2^29` on. -/
theorem mainCode_sized (m : Slots ℕ × (ℕ → ZMod Q)) :
    mainCode.Sized m ↔ (m.1.light < 2 ^ 64 ∧ m.1.refresh < 2 ^ 64) ∧
      ∀ i, 2 ^ 29 ≤ i → m.2 i = 0 := by
  simp [mainCode, slotsCode, baseCode]

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
  (seed : List UInt8)

/-- **The codes of the message types of the deployed setup.** -/
noncomputable def v1MessageCodes : (v1Setup base circuits B lays words s seed).MessageCodes where
  first := firstCode
  main := mainCode
  spot := (BitCode.vec baseCode 134).prod (BitCode.vec baseCode 134)
  field := fieldCode
  round _ _ := (BitCode.vec fieldCode 8 : BitCode (Fin 8 → Fq2 Q 2))
  named := (((BitCode.vec (BitCode.vec fieldCode 4) 3).prod ((BitCode.vec fieldCode 2).prod
    (BitCode.vec (BitCode.vec (BitCode.vec fieldCode 4) 2) s.hosted))) :
      BitCode ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
        (Fin s.hosted → Fin 2 → Fin 4 → Fq2 Q 2)))

/-- **The codes of the nodes of the deployed game.** -/
noncomputable def v1BitCodes : BitCodes (v1Setup base circuits B lays words s seed).game :=
  DirectCloseCoin.bitCodes (v1MessageCodes base circuits B lays words s seed)

/-- **The canonical codes of the deployed table game**, with the output `Unit`. -/
noncomputable def v1Codes : Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
    (RoK.Block (ZMod Q) 12 4) (v1Setup base circuits B lays words s seed).game Unit :=
  BitCodes.codes (v1BitCodes base circuits B lays words s seed) queryCode blockCode BitCode.unit

/-- **Every node of the deployed game is at most `2^35 + 129` bits wide, and the game is at
most 137 nodes deep**: the main message with its bit is the widest node, and the depth is five
nodes, the mixing challenge, the sum-check of 33 rounds with its four challenges and the named
values, and the main sum-check of 29 rounds with its two challenges. -/
theorem v1BitCodes_within :
    BitCodes.Within _ (v1BitCodes base circuits B lays words s seed) (2 ^ 35 + 129) 137 := by
  have hosted := s.le
  have rounds : ∀ V, ((v1Setup base circuits B lays words s seed).batch V).n ≤ 33 :=
    fun _ => le_of_eq rfl
  have first : 1 + firstCode.width ≤ 2 ^ 35 + 129 := by rw [firstCode_width]; norm_num
  have main : 1 + mainCode.width ≤ 2 ^ 35 + 129 := by rw [mainCode_width]; norm_num
  have spot : ((BitCode.vec baseCode 134).prod (BitCode.vec baseCode 134)).width ≤
      2 ^ 35 + 129 := by simp [baseCode]
  have point : 21 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have alpha : 33 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have wide : 2 * fieldCode.width ≤ 2 ^ 35 + 129 := by rw [fieldCode_width]; norm_num
  have round : (BitCode.vec fieldCode 8).width ≤ 2 ^ 35 + 129 := by
    rw [BitCode.vec_width, fieldCode_width]; norm_num
  have named : ((BitCode.vec (BitCode.vec fieldCode 4) 3).prod ((BitCode.vec fieldCode 2).prod
      (BitCode.vec (BitCode.vec (BitCode.vec fieldCode 4) 2) s.hosted))).width ≤
      2 ^ 35 + 129 := by
    simp only [BitCode.prod_width, BitCode.vec_width, fieldCode_width]
    omega
  exact DirectCloseCoin.bitCodes_within (v1MessageCodes base circuits B lays words s seed)
    rounds first main spot point alpha wide (fun _ _ => round) named

/-- **What makes the codes of the deployed game canonical.** At every base list, block, shape
and seed, with `K` the codes of the nodes:

* a sized move is read back from its code;
* two lists of sized events with one view are equal;
* a position's code has at most `137 (2^35 + 130) + 1` bits, an event's and a move's are that
  and a constant more, and a view of `n` events has at most `n` events' bits;
* the view of no event is the empty string, and the view of a list is its events' codes in
  order, so the view holds the events and nothing of a later move;
* every sized move is read by the decoder. -/
def V1CanonicalCodes : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
    (seed : List UInt8),
    (∀ m, BitCodes.SizedMove (v1BitCodes base circuits B lays words s seed) queryCode
        BitCode.unit m →
      (v1Codes base circuits B lays words s seed).move
        (BitCodes.moveBits (v1BitCodes base circuits B lays words s seed) queryCode BitCode.unit
          m) = some m) ∧
    (∀ es es',
      (∀ e ∈ es, BitCodes.SizedEvent (v1BitCodes base circuits B lays words s seed) blockCode
        e) →
      (∀ e ∈ es', BitCodes.SizedEvent (v1BitCodes base circuits B lays words s seed) blockCode
        e) →
      (v1Codes base circuits B lays words s seed).view es =
        (v1Codes base circuits B lays words s seed).view es' → es = es') ∧
    (∀ p, (BitCodes.pos _ (v1BitCodes base circuits B lays words s seed) p).length ≤
      137 * (2 ^ 35 + 130) + 1) ∧
    (∀ es, ((v1Codes base circuits B lays words s seed).view es).length ≤
      es.length * (2 ^ 35 + 1155 + 137 * (2 ^ 35 + 130))) ∧
    (∀ m, (BitCodes.moveBits (v1BitCodes base circuits B lays words s seed) queryCode
      BitCode.unit m).length ≤ 1028 + 137 * (2 ^ 35 + 130)) ∧
    (v1Codes base circuits B lays words s seed).view [] = [] ∧
    (∀ es es', (v1Codes base circuits B lays words s seed).view (es ++ es') =
      (v1Codes base circuits B lays words s seed).view es ++
        (v1Codes base circuits B lays words s seed).view es') ∧
    ∀ m, BitCodes.SizedMove (v1BitCodes base circuits B lays words s seed) queryCode
        BitCode.unit m →
      ∃ bits, (v1Codes base circuits B lays words s seed).move bits = some m

theorem v1CanonicalCodes : V1CanonicalCodes := by
  intro base circuits B lays words s seed
  have within := v1BitCodes_within base circuits B lays words s seed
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

/-- **Every family of sized provers of the deployed game is printed within some profile at the
canonical codes**, so the class leaves no sized family out and
`Restorer.not_prints_of_unread` applies to none. -/
theorem v1Codes_prints_of_sized (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1Setup base circuits B lays words s seed).game Unit)
    (sized : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) r) es m →
        (∀ e ∈ es, BitCodes.SizedEvent (v1BitCodes base circuits B lays words s (List.ofFn z))
          blockCode e) ∧
        BitCodes.SizedMove (v1BitCodes base circuits B lays words s (List.ofFn z)) queryCode
          BitCode.unit m) :
    ∃ profile : MachineProfile,
      Restorer.Prints profile tape (v1Codes base circuits B lays words s) prover :=
  BitCodes.exists_prints_of_sized (fun seed => v1BitCodes base circuits B lays words s seed)
    queryCode blockCode BitCode.unit tape prover sized

/-- The position after a first message of zeros, drawn positions and a point of zeros, and a
main message with the table `W`. -/
noncomputable def tablePos (W : ℕ → ZMod Q) :
    Pos (v1Setup base circuits B lays words s seed).game :=
  let S := v1Setup base circuits B lays words s seed
  let f : S.First := (0, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0)
  let x : VariantR.SpotCoins (v1Deciders base seed) := (fun _ => 0, fun _ => 0)
  some ⟨some f, some ⟨x, some ⟨fun _ => 0, some ⟨some (⟨0, 0⟩, W), none⟩⟩⟩⟩

/-- **The size bound holds some move**: the restoration at a position whose main table is zero
from cell `2^29` on is sized, so it is read back from its code. -/
theorem tableMove_sized {W : ℕ → ZMod Q} (past : ∀ i, 2 ^ 29 ≤ i → W i = 0) :
    BitCodes.SizedMove (v1BitCodes base circuits B lays words s seed) queryCode BitCode.unit
      (.restore (tablePos base circuits B lays words s seed W)) := by
  refine ⟨?_, ⟨fun _ => trivial, fun _ => trivial⟩, fun _ => ⟨trivial, trivial, trivial⟩, ?_,
    trivial⟩
  · exact (firstCode_sized _).mpr (by norm_num)
  · exact (mainCode_sized _).mpr ⟨⟨by norm_num, by norm_num⟩, past⟩

/-- **The size bound is tight**: two main tables that agree below cell `2^29` give one code,
so past the declared size the decoder cannot tell the moves apart. -/
theorem tableMove_same_code {W W' : ℕ → ZMod Q} (agree : ∀ i < 2 ^ 29, W i = W' i) :
    BitCodes.moveBits (v1BitCodes base circuits B lays words s seed) queryCode BitCode.unit
        (.restore (tablePos base circuits B lays words s seed W)) =
      BitCodes.moveBits (v1BitCodes base circuits B lays words s seed) queryCode BitCode.unit
        (.restore (tablePos base circuits B lays words s seed W')) := by
  have tables := BitCode.table_encode_congr baseCode 0 (2 ^ 29) agree
  show false :: true :: true :: (_ ++ (true :: (_ ++ (true :: (_ ++ (true ::
      ((true :: ((slotsCode (BitCode.nat 64)).encode ⟨0, 0⟩ ++
        (BitCode.table baseCode 0 (2 ^ 29)).encode W)) ++ [false]))))))) = _
  rw [tables]
  rfl

end ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.modulus_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.firstCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.mainCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.blockCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.queryCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.fieldCode_width
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.firstCode_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.mainCode_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.v1BitCodes_within
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.v1CanonicalCodes
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.v1Codes_prints_of_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.tableMove_sized
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes.tableMove_same_code
