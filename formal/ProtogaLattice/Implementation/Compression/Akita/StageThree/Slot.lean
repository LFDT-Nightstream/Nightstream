import ProtogaLattice.Implementation.Compression.Akita.Setup.Page
import ProtogaLattice.Spec.Compression.Profile
import ProtogaLattice.Implementation.Compression.Transcript.Replay

/-!
# Registered Stage 3 setup-prefix slots in the key30 verification key

Akita d50f700 `akita-params/src/layout/setup_prefix_slots.rs::serialize_with_mode` and
`akita-types/src/proof/setup_prefix.rs::SetupPrefixVerifierRegistry`. The four distinct
profiles come from the first successor in the six trusted key30 schedule rows.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageThree

open CompressedArgument CompressedPrefix CompressedProfile LaneAccCodec

inductive Slot where
  | v27 | v28 | v29 | v30
  deriving DecidableEq, Repr

def Slot.rounds : Slot → Nat
  | .v30 => 24
  | _ => 23

def Slot.naturalLength : Slot → Nat
  | .v30 => 15728640
  | _ => 8388608

def Slot.profile : Slot → Profile
  | .v27 => ⟨23,1,⟨32768,256,128,1⟩,8,8,⟨256,4,2048,8126340⟩,⟨256,1,8192,15⟩⟩
  | .v28 => ⟨23,1,⟨16384,128,128,1⟩,8,8,⟨512,2,1024,8126340⟩,⟨256,1,8192,15⟩⟩
  | .v29 => ⟨23,1,⟨8192,128,64,1⟩,11,6,⟨1024,1,768,24117156⟩,⟨256,1,5632,7⟩⟩
  | .v30 => ⟨24,1,⟨32768,256,128,1⟩,8,8,⟨512,2,2048,8126340⟩,⟨256,1,8192,15⟩⟩

def slotMatrix (role : UInt8) (m : CompressedProfile.Matrix) : Bytes :=
  let digest := (wordBytes 32 0xe5a6bf870b9209a9c510a2510ccb756ee5479d811e3aa9eb355acd42e9074779).reverse
  [1,2,role] ++ digest ++ wordBytes 8 m.dimension ++ wordBytes 8 m.rank ++
    wordBytes 8 m.width ++ wordBytes 16 m.bound

def Slot.bytes (s : Slot) : Bytes :=
  let p := s.profile
  let outer := if s = .v29 then (3,22) else (4,16)
  [0x53,0x50,0x46,0x34] ++ wordBytes 8 s.naturalLength ++ [4] ++
    ([p.numVars,1,p.geometry.ringElements,p.geometry.positions,p.geometry.blocks,p.geometry.slices].flatMap (wordBytes 8)) ++
    wordBytes 4 p.innerBasisLog ++ wordBytes 8 p.innerDigits ++ slotMatrix 1 p.inner ++
    wordBytes 4 outer.1 ++ wordBytes 8 outer.2 ++ slotMatrix 2 p.outer

theorem Slot.width (s : Slot) : s.bytes.length = 235 := by
  simp [Slot.bytes,slotMatrix,length_wordBytes]

def schedule : List ((Nat × Nat) × (Slot × Nat)) :=
  [((26,27),.v27,128),((27,28),.v28,128),((28,29),.v29,128),((29,29),.v29,128),
   ((29,30),.v30,128),((30,30),.v30,256)]

theorem schedule_rows : schedule.map Prod.fst = CompressedSchedule.rows := rfl

theorem slot_geometry (row : Nat × Nat) (s : Slot) (ringDimension : Nat)
    (h : schedule.lookup row = some (s,ringDimension)) :
    s.rounds = s.profile.numVars ∧ 2^(s.rounds-1) < s.naturalLength ∧
    s.naturalLength ≤ 2^s.rounds ∧ 0 < ringDimension ∧ ringDimension ∣ 2^s.rounds := by
  obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp h
  have mem : (row,s,ringDimension) ∈ schedule := by rw [eq]; simp
  simp [schedule] at mem
  rcases mem with h|h|h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> decide

abbrev Payload := Fin 32 → CompressedPrefix.Field

def prefixed {α : Type} (head : Bytes) (body : Fixed α) : Fixed α where
  width := head.length + body.width
  encode x := head ++ body.encode x
  decode bs := if bs.take head.length = head then body.decode (bs.drop head.length) else none
  size x := by simp [body.size]
  canonical bs x := by
    constructor
    · split
      · intro h
        rename_i hh
        exact ((congrArg₂ List.append hh.symm ((body.canonical ..).mp h))).trans (List.take_append_drop _ _)
      · simp
    · rintro rfl
      simp [(body.canonical ..).mpr rfl]

def entryCodec (s : Slot) : Fixed Payload :=
  prefixed (s.bytes ++ wordBytes 8 1 ++ wordBytes 8 32) CompressedProfile.coefficients

abbrev Registry := (Payload × Payload) × (Payload × Payload)

def registryCodec : Fixed Registry :=
  prefixed ([1] ++ AkitaSetupPage.fixedSeed.toList ++ wordBytes 8 4)
    (((entryCodec .v29).pair (entryCodec .v28)).pair ((entryCodec .v27).pair (entryCodec .v30)))

def Slot.commitment (s : Slot) (r : Registry) : Payload :=
  match s with
  | .v29 => r.1.1
  | .v28 => r.1.2
  | .v27 => r.2.1
  | .v30 => r.2.2

structure Selected where
  slot : Slot
  ringDimension : Nat
  commitment : Payload

def select (key : CompressedTranscript.Key) (row : Nat × Nat) : Option Selected := do
  let (s,dimension) ← schedule.lookup row
  let registry ← registryCodec.decode key.setupPrefixes.2.val
  return ⟨s,dimension,s.commitment registry⟩

theorem select_iff (key : CompressedTranscript.Key) (row : Nat × Nat) (s : Selected) :
    select key row = some s ↔ schedule.lookup row = some (s.slot,s.ringDimension) ∧
      ∃ registry, registryCodec.encode registry = key.setupPrefixes.2.val ∧
        s.slot.commitment registry = s.commitment := by
  cases s with | mk slot ring cm =>
    constructor
    · intro ok
      obtain ⟨⟨_,_⟩,reg,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨rs,encoded,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      exact ⟨reg,rs,(registryCodec.canonical ..).mp encoded,rfl⟩
    · rintro ⟨rowOk,rs,bytes,cmOk⟩
      dsimp only at rowOk cmOk
      simp [select,rowOk,(registryCodec.canonical ..).mpr bytes,cmOk]

end ProtogaLattice.Exec.IVC.Lane.AkitaStageThree
