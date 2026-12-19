import Fresh24
import NightstreamFPrime.Spec.Compression.Akita.Extract.Groups
import NightstreamFPrime.Spec.Compression.Akita.Replay.LevelIn
import NightstreamFPrime.Spec.Compression.Akita.Replay.LevelStatement
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement
import NightstreamFPrime.Spec.Compression.Akita.Replay.Transcript
import tests.Meta.AxiomAudit

/-! The W24 setup-prefix registry wire layout at Akita `d50f700`
(`akita-types/src/proof/setup_prefix.rs`, `akita-params/src/layout/setup_prefix_slots.rs`). -/

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec (fieldModulus)

theorem prefixHonest : prefixShape.Honest :=
  ⟨⟨by decide, by decide, by decide, by decide⟩,
    ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
    pathFits_of (by decide) (by decide)⟩

def prefixVars : ℕ := 20

def slotBytes : ℕ := 235

def prefixRows : ℕ := payloadCoefficients prefixShape

def registryHeaderBytes : ℕ := 41

def registryRecordBytes : ℕ := slotBytes + 16 + 8 * prefixRows

def slotHeader (slot : ByteArray) : Bool :=
  slot.size == slotBytes &&
    (slot.extract 0 4).data == "SPF4".toUTF8.data &&
    (Wire.word slot 4).toNat == 2 ^ prefixVars &&
    (Wire.word slot 13).toNat == prefixVars

def recordRows (registry : ByteArray) (index : ℕ) : Option (Array Fq) := do
  let base := registryHeaderBytes + index * registryRecordBytes + slotBytes
  if (Wire.word registry base).toNat != 1 ||
     (Wire.word registry (base + 8)).toNat != prefixRows then none
  else
    (Array.range prefixRows).mapM fun j => Fq.ofWord? (Wire.word registry (base + 16 + 8 * j))

/-- Project the entry matching the resolved W24 slot, from the pinned six-entry registry. -/
def selectedRows (registry slot : ByteArray) : Option (Array Fq) := do
  if !slotHeader slot ||
      registry.size != registryHeaderBytes + 6 * registryRecordBytes ||
      (registry.extract 0 33).data !=
        (ByteArray.mk #[1] ++ Setup.sampleSeed).data ||
      (Wire.word registry 33).toNat != 6 then none
  else
    let found := (List.range 6).filter fun index =>
      let offset := registryHeaderBytes + index * registryRecordBytes
      (registry.extract offset (offset + slotBytes)).data == slot.data
    match found with
    | [index] => recordRows registry index
    | _ => none

theorem prefixTableSize :
    prefixShape.blocks * prefixShape.blockLength * prefixShape.innerDegree = 2 ^ prefixVars := by
  decide

def seededPrefix : Option (Array Fq) := Setup.expand Setup.sampleSeed (2 ^ prefixVars)

theorem sealedSetup (pub : Public) (seed : pub.seed = Setup.sampleSeed) (count : ℕ)
    (positive : 0 < count) :
    pub.sealed.setupFor count = Setup.expand Setup.sampleSeed count := by
  simp [Public.setupFor, Public.sealed, seed, Nat.ne_of_gt positive]

def prefixTable (coefficients : Array Fq) : Table :=
  fun i => (coefficients.getD i Fq.zero).toZq

noncomputable def selectedPayload (rows : Array Fq) : prefixShape.Payload :=
  payloadOf prefixShape.chain _ _ rows

def withPinnedPrefix (pub : Public) (registry slot : ByteArray) : Option Public := do
  let rows ← selectedRows registry slot
  return { pub with seed := Setup.sampleSeed, slot, setupRows := rows }

theorem withPinnedPrefix_fields {pub pinned : Public} {registry slot : ByteArray}
    (selected : withPinnedPrefix pub registry slot = some pinned) :
    pinned.seed = Setup.sampleSeed ∧ pinned.slot = slot ∧
      selectedRows registry slot = some pinned.setupRows := by
  cases found : selectedRows registry slot with
  | none => simp [withPinnedPrefix, found] at selected
  | some rows =>
    simp [withPinnedPrefix, found] at selected
    subst pinned
    exact ⟨rfl, rfl, rfl⟩

theorem offloadPrefixPayload {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (s : Replayer) (setup : Array Fq) (points : ℕ → List Ext)
    (rows claims : Array Ext) :
    let st : offload.Statement E := batchStatementFor offload setup points (Replayer.dataIn pub s 1)
      (fun k => if groupOrder 2 k = 0 then .setup else .witness) rows claims
    st.payload 0 = selectedPayload pub.setupRows := by
  rfl

/-- The commitment of the sealed setup prefix supplies the registration witness once its payload
equals the rows selected from the pinned registry (Akita Lemma 9.1). -/
theorem registeredOfPayload {pub pinned : Public} {registry slot : ByteArray} {setup : Array Fq}
    {key : Key prefixShape}
    (selected : withPinnedPrefix pub registry slot = some pinned)
    (expanded : pinned.sealed.setupFor (2 ^ prefixVars) = some setup)
    (payload : ∀ coefficients, seededPrefix = some coefficients →
      selectedPayload pinned.setupRows = (commit key (prefixTable coefficients)).1) :
    Batch.Registered key (selectedPayload pinned.setupRows)
      (prefixShape.pad (prefixTable setup)) (commit key (prefixTable setup)).2 := by
  rw [sealedSetup pinned (withPinnedPrefix_fields selected).1 _ (by decide)] at expanded
  rw [payload setup expanded]
  exact Batch.registered_commit prefixHonest key (prefixTable setup)

#audit_axioms ProtogaLattice.Akita.Fresh24.prefixHonest
#audit_axioms ProtogaLattice.Akita.Fresh24.prefixTableSize
#audit_axioms ProtogaLattice.Akita.Fresh24.sealedSetup
#audit_axioms ProtogaLattice.Akita.Fresh24.withPinnedPrefix_fields
#audit_axioms ProtogaLattice.Akita.Fresh24.offloadPrefixPayload
#audit_axioms ProtogaLattice.Akita.Fresh24.registeredOfPayload

end ProtogaLattice.Akita.Fresh24
