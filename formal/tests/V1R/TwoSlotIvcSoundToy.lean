import tests.V1R.TwoSlotIvcSound
import tests.Meta.AxiomAudit

/-!
# The two-slot IVC on bytes: a toy row at which the verifier accepts, and is broken

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, section 7.

`two_slot_ivc_sound` is about every row (`V1Row`) whose verifier accepts a string at every
seed. Here is one row with that property, with the two facts of its steps proved.

**The toy row is not a sound verifier and not the pinned one.** Its opening argument has no
step and its check accepts every transcript, so the opening proof is the empty string and
nothing reads the commitments. Its commit maps are constant. Its outer codec is chosen, not
computed. Its outer transcript reads one bit of the proof, the byte of hosted kinds, which
selects one of two statements; `elements` is an honest string for that statement and reads
no other byte. `v1ToyRow_broken` states the consequence: the verifier accepts a string for
a statement with no valid run, at every seed. So the conclusion of `two_slot_ivc_sound`
fails at the toy row for a machine that prints that string, and the four assumed statements
`table`, `opening`, `fs` and `lift` cannot hold together at it within the budget where the
profile admits such a machine. The theorem is not stated at the toy row. The row shows that
the type `V1Row` is inhabited, that `Row.Accepting`, `grinds` and `runs` can be proved, and
that the verifier on bytes accepts bytes. It shows nothing about a row with a real opening
argument, and no row is known at which every hypothesis holds.

* `toyChannel`, `toyCommit`, `toyShape`, `toyProfile`, `toyStatement`, `toyCodec`,
  `toyElements`, `v1ToyRow`, `toyProof`, `toyBytes`: the row, its two statements and its
  two final proofs.
* `toyStatement_noValidRun`, `toyStatement_validRun`: one statement has no valid run and
  the other has one.
* `toyVerdict_true`, `toy_codable`, `toy_outer_string`: the opening verifier of no step
  accepts the empty string, the outer game is codable, and an honest outer string exists.
* `toy_openingBytes`, `toyBytes_length`, `toyBytes_short`: the toy proof's opening bytes
  are empty and its length is within 80,000 bytes.
* `v1ToyRow_accepts`, `v1ToyRow_accepting`: **the verifier accepts a byte string at every
  seed**, for every block.
* `v1ToyRow_broken`: **the toy verifier accepts a string for a statement with no valid
  run.**
* `v1ToyRow_grinds`, `v1ToyRow_ground`, `v1ToyRow_runs`: it has no proof of work, its
  grinding term is 0, and at the reference block its committed game has runs of at most 72
  draws.
-/

namespace ProtogaLattice.Tests.TwoSlotIvcSoundToy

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
  ProtogaLattice.Tests.TwoSlotRFinalFreeCodes ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut ProtogaLattice.Tests.TwoSlotRFinalFreeHonest
  ProtogaLattice.Tests.TwoSlotRFinalFreeDegenerate
  ProtogaLattice.Tests.TwoSlotRFinalFreeSeparated ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.RoK.PermQuery

open ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus
open ProtogaLattice.Tests.TwoSlotIvcSound
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof
  ProtogaLattice.Exec.IVC.Lane.OpeningStream

/-- A transcript with no state: it squeezes an arbitrary challenge and the word 0. -/
noncomputable def toyChannel : Channel Unit :=
  ⟨fun _ _ _ => (), fun _ C _ _ => (Classical.arbitrary C, ()), fun _ => (0, ())⟩

/-- The commit map that sends every table to the zero commitment. -/
def toyCommit : Unit → Unit → Com := fun _ _ _ => ⟨0, by decide⟩

def toyShape : SplitShape := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def toyProfile : CompressedProfile.Profile :=
  ⟨25, 1, ⟨16384, 128, 128, 8⟩, 16, 4, ⟨2048, 1, 512, 16642998148⟩, ⟨128, 1, 5632, 7⟩⟩

/-- **The opening verifier of no step, with the check that accepts, accepts the empty
string.** -/
theorem toyVerdict_true :
    OpeningVerifier.verify toyChannel [] (fun _ => true) () [] = true :=
  (verify_iff toyChannel [] (fun _ => true) () []).mpr ⟨(), (), rfl, rfl, rfl⟩

section Block

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (μ : AlignedMap)
  (s : AccShape) (host : Hosts μ s)

local notation "A₀" => v1FreeReduced base circuits B lays words μ s host
local notation "toyFirst" => commitFirst (σ := fieldPermutation) A₀ (fun _ _ => ()) toyCommit
local notation "toyMain" => commitMain (σ := fieldPermutation) A₀ (fun _ _ => ()) toyCommit
set_option quotPrecheck false in
local notation "toyVerdict" =>
  (fun seed (_ : Unit) (_ : Com) (_ : Com) (_ : (A₀ seed).FineView)
      (_ : Fin 4 → CompressedPrefix.Field) =>
    OpeningVerifier.verify toyChannel [] (fun _ => true) () [])

/-- **The outer game of the toy row is codable.** -/
theorem toy_codable (seed : List UInt8) :
    ((sessionProtocol (σ := fieldPermutation) A₀ v1Sized toyFirst toyMain
      (fun _ _ _ _ _ _ => true) seed).real ()).Codable (ZMod Q) := by
  have : ∀ V α, Finite (((v1FreeSolved base circuits B lays words μ s host
      seed).split.base.codec V α).Msg) := fun _ _ => inferInstanceAs (Finite (Fin 4 → Fq2 Q 2))
  have : ∀ V α hint, Finite (((v1FreeSolved base circuits B lays words μ s host
      seed).split.tail V α hint).Msg) := fun _ _ _ => inferInstanceAs (Finite (Fin 3 → Fq2 Q 2))
  have : Finite (v1FreeSolved base circuits B lays words μ s host seed).Sent :=
    inferInstanceAs (Finite (SolvedNamed 2 s.hosted))
  have : Finite (v1Scheme base circuits B lays words seed).types.State :=
    inferInstanceAs (Finite (Fin 4 → ZMod Q))
  have : Finite RField := inferInstanceAs (Finite (Fq4 Q 2))
  have : Finite {c : (A₀ seed).Clear // (A₀ seed).ClearSized c} :=
    Blind.finite_sized (R := v1Scheme base circuits B lays words seed)
  refine (A₀ seed).fine_real_codable v1Sized (toyFirst seed) (toyMain seed) _
    ⟨2, Fq2.card _ _⟩
    (fun V => DirectCloseCoin.Solved.argued_codable
      (v1FreeSolved base circuits B lays words μ s host seed) ⟨2, Fq2.card _ _⟩ V)
    (fun _ _ _ _ => ?_) ()
  exact ⟨⟨4, by
    show Fintype.card (Fin 4 → Fin Q) = _
    rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, ZMod.card]⟩, fun _ => trivial⟩

/-- The codec of the toy row's outer shape: one that exists, chosen. -/
noncomputable def toyCodec (seed : List UInt8) :
    Codec (ZMod Q) (sessionShape (σ := fieldPermutation) A₀ v1Sized toyFirst toyMain () seed) :=
  Codec.erase _ ((toy_codable base circuits B lays words μ s host seed).exists_codec (by
    rw [ZMod.card]; decide)).choose

/-- A statement of no step from the zero state: to the zero state, or, at `false = true`
claimed, to the state of ones, which no run of no step reaches. -/
def toyStatement (seed : List UInt8) (moved : Bool) :
    Claim (v1Scheme base circuits B lays words seed).types Unit :=
  ⟨0, (fun _ => 0 : Fin 4 → ZMod Q), (fun _ => if moved then 1 else 0 : Fin 4 → ZMod Q), none⟩

/-- **The statement of no step to the state of ones has no valid run.** -/
theorem toyStatement_noValidRun (seed : List UInt8) :
    (v1Scheme base circuits B lays words seed).NoValidRun
      (toyStatement base circuits B lays words seed true) := by
  rintro ωs ⟨length, -, state⟩
  obtain rfl : ωs = [] := List.length_eq_zero_iff.mp (length.trans (Nat.zero_sub _))
  have ones : (fun _ : Fin 4 => (0 : ZMod Q)) = fun _ => 1 := state
  exact absurd (congrFun ones 0) (by decide)

/-- **The statement of no step to the zero state has a valid run**: the empty one. -/
theorem toyStatement_validRun (seed : List UInt8) :
    ¬ (v1Scheme base circuits B lays words seed).NoValidRun
      (toyStatement base circuits B lays words seed false) :=
  fun none => none [] ⟨(Nat.zero_sub _).symm, trivial, rfl⟩

/-- **An honest string of the toy row's outer game exists at every statement within the
bound**: the compiled outer verifier accepts it with a view that holds the statement. -/
theorem toy_outer_string (seed : List UInt8)
    (stmt : Claim (v1Scheme base circuits B lays words seed).types Unit)
    (small : stmt.steps < Q) (plain : stmt.proof = none) :
    ∃ (proof : List (ZMod Q)) (v : (A₀ seed).FineView),
      (sessionProtocol (σ := fieldPermutation) A₀ v1Sized toyFirst toyMain toyVerdict
        seed).finalResult () (fun _ : Fin 4 => (0 : ZMod Q))
        (sessionCodec (σ := fieldPermutation) A₀ v1Sized toyFirst toyMain toyVerdict () seed
          (toyCodec base circuits B lays words μ s host seed))
        (answer fieldPermutation) proof = some (v, true) ∧
      DirectCloseCoin.Argued.FineView.statement (A₀ seed) v = some stmt := by
  have won := (A₀ seed).fine_winning v1Sized (toyFirst seed) (toyMain seed) ()
    (fun _ c₁ c₂ v => sessionGame (toyVerdict seed () c₁ c₂ v))
    (fun _ _ _ _ => toyVerdict_true)
    ⟨(A₀ seed).clear ⟨stmt.steps, stmt.z0, stmt.zn, fun _ => none⟩,
      ((A₀ seed).clearSized_iff _).mpr small⟩
    ⟨⟨0, 0⟩, fun kind => by cases kind <;> exact Nat.zero_le _⟩
  obtain ⟨y, result, accepted, statement⟩ :=
    compiledVerify_honest won (fun _ : Fin 4 => (0 : ZMod Q))
      (sessionCodec (σ := fieldPermutation) A₀ v1Sized toyFirst toyMain toyVerdict () seed
        (toyCodec base circuits B lays words μ s host seed)) (answer fieldPermutation)
  refine ⟨_, y.1, result.trans (congrArg some (Prod.ext rfl accepted)), ?_⟩
  · rw [statement]
    refine (congrArg some ((A₀ seed).fill_statement _)).trans ?_
    obtain ⟨steps, z0, zn, final⟩ := stmt
    obtain rfl : final = none := plain
    rfl

/-- The outer string of the toy row at a seed for one of the two statements: an honest one,
chosen. -/
noncomputable def toyElements (seed : List UInt8) (moved : Bool) : List (ZMod Q) :=
  (toy_outer_string base circuits B lays words μ s host seed
    (toyStatement base circuits B lays words seed moved) (Nat.pos_of_ne_zero (by decide))
    rfl).choose

/-- **The toy row.** Its opening argument has no step and accepts; its commit maps are
constant; its outer codec and its outer string are chosen. The byte of hosted kinds selects
one of two statements, and the outer string is an honest one for it. It is not a sound
verifier (`v1ToyRow_broken`). -/
noncomputable def v1ToyRow : V1Row base circuits B lays words μ s host where
  Key := Unit
  key := ()
  Table₁ := Unit
  Table₂ := Unit
  table₁ := fun _ _ => ()
  table₂ := fun _ _ => ()
  commit₁ := toyCommit
  commit₂ := toyCommit
  steps := []
  bad := fun _ _ _ _ _ => ()
  check := fun _ _ _ _ _ _ => true
  State := Unit
  channel := toyChannel
  descriptor := fun _ => []
  start := fun _ _ _ _ _ _ => ()
  sites := []
  bits := rfl
  covered := fun _ inside => absurd inside List.not_mem_nil
  header := [0, 0, 0, 0, 0]
  headerSize := rfl
  kinds := 1
  kindsFit := by decide
  shape := toyShape
  tables := 0
  first := toyProfile
  main := toyProfile
  slotsFit := by decide
  nonResidue := 7
  tag := fun _ _ => 0
  codec := toyCodec base circuits B lays words μ s host
  elements := fun seed p => toyElements base circuits B lays words μ s host seed (p.1.val == 1)

local notation "P₀" => v1ToyRow base circuits B lays words μ s host

/-- A final proof of the toy row's format: the bit in the byte of hosted kinds, every other
field zero, and the empty opening proof. -/
def toyProof (moved : Bool) : FinalProof (P₀).format :=
  (⟨moved.toNat, Bool.toNat_lt moved⟩,
    (⟨0, by decide⟩, Fin.elim0, Fin.elim0, Fin.elim0, Fin.elim0, Fin.elim0,
      ⟨⟨0, by decide⟩, ⟨0, by decide⟩⟩, Fin.elim0, Fin.elim0),
    fun _ => ⟨0, by decide⟩, fun _ => ⟨0, by decide⟩, Fin.elim0, Fin.elim0, ())

/-- The bytes of the toy proof. -/
noncomputable def toyBytes (moved : Bool) : List UInt8 :=
  encode (P₀).format (toyProof base circuits B lays words μ s host moved)

theorem toy_openingBytes (moved : Bool) :
    openingBytes (P₀).format (toyProof base circuits B lays words μ s host moved) = [] :=
  rfl

/-- **The toy proof has 959 bytes and the bytes of the aligned wire of the zero shape.** -/
theorem toyBytes_length (moved : Bool) :
    (toyBytes base circuits B lays words μ s host moved).length =
      alignedWireBytes toyShape 0 + 1 + 958 := by
  have length : (encode (P₀).format (toyProof base circuits B lays words μ s host moved)).length =
      alignedWireBytes toyShape 0 + 1 + 958 +
        (openingBytes (P₀).format (toyProof base circuits B lays words μ s host moved)).length :=
    length_encode (P₀).format (toyProof base circuits B lays words μ s host moved)
  have opening :
      (openingBytes (P₀).format (toyProof base circuits B lays words μ s host moved)).length = 0 :=
    congrArg List.length (toy_openingBytes base circuits B lays words μ s host moved)
  exact length.trans (by rw [opening])

theorem toyBytes_short (moved : Bool) :
    (toyBytes base circuits B lays words μ s host moved).length ≤ v1ProofLimit := by
  rw [toyBytes_length]
  decide

/-- **The toy verifier accepts the toy proof for its statement**, at every seed and each of
the two statements, at every limit that the proof's length is within. -/
theorem v1ToyRow_accepts (limit : ℕ) (seed : List UInt8) (moved : Bool)
    (short : (toyBytes base circuits B lays words μ s host moved).length ≤ limit) :
    (P₀).verify limit seed (toyStatement base circuits B lays words seed moved)
      (toyBytes base circuits B lays words μ s host moved) = true := by
  obtain ⟨v, result, statement⟩ := (toy_outer_string base circuits B lays words μ s host seed
    (toyStatement base circuits B lays words seed moved) (Nat.pos_of_ne_zero (by decide))
    rfl).choose_spec
  refine ((P₀).verify_eq_true_iff limit seed _ _).mpr ⟨v, ⟨short,
    toyProof base circuits B lays words μ s host moved, decode_encode _ _, ?_⟩, statement⟩
  cases moved <;> exact result

/-- **The toy verifier accepts some string at every 32-byte seed**: the condition
`_accepting` of `two_slot_ivc_sound` at the toy row. The statement accepted has a valid
run (`toyStatement_validRun`). -/
theorem v1ToyRow_accepting : (P₀).Accepting v1ProofLimit :=
  fun z => ⟨_, _, v1ToyRow_accepts base circuits B lays words μ s host v1ProofLimit
    (List.ofFn z) false (toyBytes_short base circuits B lays words μ s host false)⟩

/-- **The toy verifier is broken at every seed**: the bits of one string of the toy row's
format are a break. So the conclusion of `two_slot_ivc_sound` at the toy row fails for a
machine that prints this string, and its hypotheses cannot all hold at the toy row where the
profile admits such a machine. -/
theorem v1ToyRow_broken (seed : List UInt8) :
    (P₀).Break v1ProofLimit seed (seedBits (toyBytes base circuits B lays words μ s host true)) :=
  ⟨_, _, rfl, v1ToyRow_accepts base circuits B lays words μ s host v1ProofLimit seed true
    (toyBytes_short base circuits B lays words μ s host true),
    toyStatement_noValidRun base circuits B lays words seed⟩

/-- **The toy row has no proof of work**: the hypothesis `grinds` of `two_slot_ivc_sound`. -/
theorem v1ToyRow_grinds : (grindBits (P₀).steps).length ≤ 2 ^ 26 :=
  Nat.zero_le _

/-- **The grinding term of the toy row is 0.** -/
theorem v1ToyRow_ground (hashCalls : ℕ) : (P₀).ground hashCalls = 0 := by
  show groundCost hashCalls [] = 0
  simp [groundCost]

end Block

section Reference

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ)) (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)

/-- **The committed game of the toy row has runs of at most 72 draws**, at the reference
block, for every shape that hosts an accumulator, at every seed: the hypothesis `runs` of
`two_slot_ivc_sound`. The pair of tables that the count asks for is the one behind the
accepted proof of the truncated tables (`v1_free_truncated_accepts`). -/
theorem v1ToyRow_runs (hosted : 1 ≤ s.hosted) (z : Fin 32 → UInt8) :
    RunsLe v1Runs
      (((v1ToyRow base circuits chainApp.block (rLays chainApp.block.fields) words μ s
        host).protocol (List.ofFn z)).real (fixedKey () (List.ofFn z))) 0 := by
  have cod := fun seed => (v1_free_truncated_codec_exists base circuits chainApp.block
    (rLays chainApp.block.fields) words μ s host (fun _ : List UInt8 => ()) seed).choose
  obtain ⟨proof, stmt, verified, -⟩ := v1_free_truncated_accepts base circuits words μ s host
    (fun _ : List UInt8 => ()) (fun _ _ => 0) cod hosted (List.ofFn z)
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  obtain ⟨tables⟩ := Argued.truncated_tables_of_accepted (σ := fieldPermutation)
    (v1FreeTruncation base circuits chainApp.block (rLays chainApp.block.fields) words μ s host)
    (fun _ : List UInt8 => ()) (fun _ _ => 0) cod _ proof v result
  exact (v1ToyRow base circuits chainApp.block (rLays chainApp.block.fields) words μ s
    host).runsLe (List.ofFn z) (v1FreeReduced_fits base circuits chainApp.block
      (rLays chainApp.block.fields) words μ s host (List.ofFn z)) tables

end Reference

end ProtogaLattice.Tests.TwoSlotIvcSoundToy

#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toyVerdict_true
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toy_codable
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toyStatement_noValidRun
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toyStatement_validRun
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toy_outer_string
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toy_openingBytes
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toyBytes_length
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.toyBytes_short
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_accepting
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_broken
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_grinds
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_ground
#audit_axioms ProtogaLattice.Tests.TwoSlotIvcSoundToy.v1ToyRow_runs
#audit_axioms ProtogaLattice.Compression.Game.erase_bind_pure
#audit_axioms ProtogaLattice.Compression.TGame.protocol_real_erase
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_real_erase
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.game_drawsLe
#audit_axioms ProtogaLattice.Compression.TGame.protocol_real_winning
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_winning
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.sessionShape_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.calls_sessionCodec
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.verify_eq_true_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.verify_length
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.break_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.calls_outer
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.restorations_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.ground_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.ground_nonneg
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.OpeningInstance.Row.byte_final_composition
