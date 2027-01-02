import ProtogaLattice.Proofs.Compression.Opening.FinalProof
import tests.Meta.AxiomAudit

/-!
# The bytes of the final proof on the aligned maps

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 4.

The format of `OpeningFinalProof` at the shape and the tables of an aligned map, with the
profiles of the two commitments of the rows that the size measurement planned.

* `first25`, `first26`, `final29`: the profiles of the root groups of the rows `f29_p25` and
  `f29_p26`. Read from the planner's artifacts of the measurement; no Rust source pins a row
  for the direct close.
* `onMap`, `onMap_length`: the format on a map, and **the length of a final proof is the
  map's bytes outside the opening argument, 1, 958 and the opening proof.**
* `onMap_limit`: **a final proof is at most 80,000 bytes exactly when its opening proof is at
  most 74,980, 74,964 and 75,268 bytes** on the three maps.
* `format_bound`: **the format bound at the measured sums of the two rows**: 82,724 and
  82,211 bytes. The sums are hypotheses: no list of slots of a row is derived.
* `honest_fact`: **the fact about honest proofs that gives 80,000 bytes**: the payloads and
  the nonces take at most 22,992 and 23,472 bytes of the 25,716 and 25,683 that the format
  admits.
* `toy`, `toy_round_trip`, `toy_length`: a format with one item of each kind.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningFinalProof

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof ProtogaLattice.Exec.IVC.Lane.CompressedProfile
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument

def first25 : Profile := ⟨25, ⟨16384, 128, 128, 8⟩, 16, 4, ⟨2048, 1, 512, 16642998148⟩, ⟨128, 1, 5632, 7⟩⟩
def first26 : Profile := ⟨26, ⟨32768, 128, 256, 8⟩, 16, 4, ⟨2048, 1, 512, 16642998148⟩, ⟨128, 1, 11264, 7⟩⟩
def final29 : Profile := ⟨29, ⟨262144, 512, 512, 8⟩, 16, 4, ⟨2048, 1, 2048, 27380416308⟩, ⟨128, 1, 22528, 7⟩⟩

/-- **The format on an aligned map**, with a header of `PGL`, a kind and a version. -/
def onMap (μ : AlignedMap) (kind version : UInt8) (first main : Profile) (slots : List Slot)
    (fit : maxBytes slots < Params.v1Modulus) (r : ℕ) : Format :=
  ⟨[80, 71, 76, kind, version], rfl, μ.most, by cases μ <;> decide, solvedPointsShape μ.most,
    μ.committed, first, main, slots, fit, r⟩

variable (μ : AlignedMap) (kind version : UInt8) (first main : Profile) (slots : List Slot)
  (fit : maxBytes slots < Params.v1Modulus) (r : ℕ)

theorem onMap_length (p : FinalProof (onMap μ kind version first main slots fit r)) :
    (encode _ p).length = μ.bytes μ.most + 1 + 958 + (openingBytes _ p).length :=
  length_encode _ p

theorem onMap_limit (p : FinalProof (onMap μ kind version first main slots fit r)) :
    (μ = .oneBlock → ((encode _ p).length ≤ 80000 ↔ (openingBytes _ p).length ≤ 74980)) ∧
      (μ = .twoTables → ((encode _ p).length ≤ 80000 ↔ (openingBytes _ p).length ≤ 74964)) ∧
      (μ = .oneAccumulator →
        ((encode _ p).length ≤ 80000 ↔ (openingBytes _ p).length ≤ 75268)) := by
  have bytes := (AlignedMap.bytes_eq μ 0).2
  rw [onMap_length]
  refine ⟨?_, ?_, ?_⟩ <;> rintro rfl <;> omega

theorem format_bound (p : FinalProof (onMap μ kind version first main slots fit r)) :
    (μ = .oneBlock → fixedBytes slots = 51988 → payloadCap slots = 24576 →
        nonceCap slots = 1140 → (encode _ p).length ≤ 82724) ∧
      (μ = .oneAccumulator → fixedBytes slots = 51796 → payloadCap slots = 24576 →
        nonceCap slots = 1107 → (encode _ p).length ≤ 82211) := by
  have bytes := (AlignedMap.bytes_eq μ 0).2
  have bound := length_encode_le _ p
  have split := maxBytes_split slots
  change _ ≤ μ.bytes μ.most + 959 + maxBytes slots at bound
  refine ⟨?_, ?_⟩ <;> rintro rfl <;> omega

theorem honest_fact (p : FinalProof (onMap μ kind version first main slots fit r)) :
    (μ = .oneBlock → fixedBytes slots = 51988 →
        ((encode _ p).length ≤ 80000 ↔ (openingBytes _ p).length - 51988 ≤ 22992)) ∧
      (μ = .oneAccumulator → fixedBytes slots = 51796 →
        ((encode _ p).length ≤ 80000 ↔ (openingBytes _ p).length - 51796 ≤ 23472)) := by
  have bytes := (AlignedMap.bytes_eq μ 0).2
  have holds := fixedBytes_le_length slots p.2.2.2.2.2.2
  change _ ≤ (openingBytes _ p).length at holds
  rw [onMap_length]
  refine ⟨?_, ?_⟩ <;> rintro rfl <;> omega

def toyShape : SplitShape := ⟨1, 0, 0, 0, 0, 0, 0, 0, 1, 1⟩

def toy : Format :=
  ⟨[80, 71, 76, 18, 1], rfl, 1, by decide, toyShape, 1, first25, final29,
    [.nonce 2 16384 (by decide) (by decide) (by decide), .bounded 3 (by decide)], by decide, 7⟩

def toyProof : FinalProof toy :=
  (⟨1, by decide⟩,
    (⟨5, by decide⟩, fun _ => ⟨6, by decide⟩, fun _ => ⟨7, by decide⟩, Fin.elim0, Fin.elim0,
      Fin.elim0, ⟨⟨1, by decide⟩, ⟨2, by decide⟩⟩, Fin.elim0, fun _ => ⟨⟨3, by decide⟩, ⟨4, by decide⟩⟩),
    fun _ => ⟨9, by decide⟩, fun _ => ⟨10, by decide⟩,
    fun _ _ => ⟨⟨11, by decide⟩, ⟨12, by decide⟩⟩, fun _ => ⟨⟨13, by decide⟩, ⟨14, by decide⟩⟩,
    (⟨300, by decide⟩, ⟨[1, 2], by decide⟩, ()))

theorem toy_round_trip : decode toy (encode toy toyProof) = some toyProof :=
  decode_encode toy toyProof

theorem toy_length : (encode toy toyProof).length = 1092 ∧
    alignedWireBytes toy.shape toy.tables = 125 ∧ (openingBytes toy toyProof).length = 8 := by
  refine ⟨?_, by decide, by decide⟩
  rw [length_encode]
  decide

theorem toy_trailing : decode toy (encode toy toyProof ++ [0]) = none :=
  (codec toy).trailing toyProof [0] (by decide)

end ProtogaLattice.Tests.TwoSlotROpeningFinalProof

#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.GroupProfile.header_size
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.GroupProfile.header_one
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.GroupProfile.read_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.GroupProfile.encoded_size
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.slots_small
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.decode_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.decode_encode
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.encode_injective
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.front_rounds_width
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.length_encode
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.length_encode_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.length_encode_ge
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.within_limit
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningFinalProof.within_of_limit
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.onMap_length
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.onMap_limit
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.format_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.honest_fact
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.toy_round_trip
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.toy_length
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningFinalProof.toy_trailing
