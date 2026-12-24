import ProtogaLattice.Implementation.Compression.Files.DirectReplay

/-!
# Compression verification key bytes and fresh-only transcript starts

`compress/key.rs::VerificationKey::to_bytes` and `compress/transcript.rs::fresh_only`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressionKey

open CompressedArgument CompressedTranscript

inductive SetupMode where
  | recursive
  | direct
  deriving DecidableEq

def SetupMode.byte : SetupMode → UInt8
  | .recursive => 0
  | .direct => 1

def SetupMode.read : Bytes → Option (SetupMode × Bytes)
  | 0 :: rest => some (.recursive, rest)
  | 1 :: rest => some (.direct, rest)
  | _ => none

structure KeyRecord where
  blocks : ℕ
  kappa : ℕ
  mode : SetupMode
  commitment : Bytes
  setupPrefixes : Bytes
  deriving DecidableEq

def KeyRecord.Fits (k : KeyRecord) : Prop :=
  k.blocks < 2^64 ∧ k.kappa < 2^64 ∧ k.commitment.length < 2^64 ∧ k.setupPrefixes.length < 2^64

def magic1 : Bytes := "PGL-COMPRESS-VK1".toUTF8.data.toList
def magic2 : Bytes := "PGL-COMPRESS-VK2".toUTF8.data.toList

def sized (bs : Bytes) : Bytes := wordBytes 8 bs.length ++ bs

def encodeVK1 (k : KeyRecord) : Bytes :=
  magic1 ++ wordBytes 8 k.blocks ++ sized k.commitment ++ sized k.setupPrefixes

def encodeVK2 (k : KeyRecord) : Bytes :=
  magic2 ++ wordBytes 8 k.blocks ++ wordBytes 8 k.kappa ++ [k.mode.byte] ++
    sized k.commitment ++ sized k.setupPrefixes

def readPart (n : ℕ) (bs : Bytes) : Option (Bytes × Bytes) :=
  if n ≤ bs.length then some (bs.take n, bs.drop n) else none

def readCount (bs : Bytes) : Option (ℕ × Bytes) :=
  (readPart 8 bs).map fun (xs, rest) => (wordValue xs, rest)

def readSized (bs : Bytes) : Option (Bytes × Bytes) := do
  let (n, rest) ← readCount bs
  readPart n rest

/-- Decode the complete VK2 envelope. The caller validates the profile and both opaque payloads. -/
def decodeVK2 (bs : Bytes) : Option KeyRecord := do
  let (magic, bs) ← readPart magic2.length bs
  guard (magic = magic2)
  let (blocks, bs) ← readCount bs
  let (kappa, bs) ← readCount bs
  let (mode, bs) ← SetupMode.read bs
  let (commitment, bs) ← readSized bs
  let (setupPrefixes, []) ← readSized bs | none
  return ⟨blocks, kappa, mode, commitment, setupPrefixes⟩

def checkKappa (keyKappa : ℕ) (runKappas : List ℕ) : Bool :=
  runKappas.all (· == keyKappa)

end ProtogaLattice.Exec.IVC.Lane.CompressionKey

namespace ProtogaLattice.Exec.IVC.Lane.DirectFile

open Circuit CompressedArgument CompressedTranscript CompressionKey

inductive KeyVersion where
  | vk1
  | vk2

def KeyVersion.encode : KeyVersion → KeyRecord → Bytes
  | .vk1 => encodeVK1
  | .vk2 => encodeVK2

def keyState (root : Word × Word) (v : KeyVersion) (k : KeyRecord) : Sponge :=
  absorbS (Duplex.init root) (byteWords (v.encode k))

def startOps (v : KeyVersion) (key : KeyRecord) (runs : List (List Word)) (kind : Word)
    (commitment : Bytes) : List Operation :=
  [.absorb "compress/key" (byteWords (v.encode key))] ++
    runs.map (Operation.absorb "compress/run") ++
    (match v with
     | .vk1 => []
     | .vk2 => [.absorb "compress/wire_kind" [kind]]) ++
    [.absorb "compress/W" (byteWords commitment)]

def freshOnlyKeyTag (p : Profile) (n : ℕ) (ops : List Operation) : Word × Word :=
  Duplex.tag "ProtogaLattice/v1/compress/fresh/poseidon2" (p.counts n)
    ((ops ++ pattern p n).map Operation.pattern)

def startVersion (v : KeyVersion) (p : Profile) (key : KeyRecord) (runs : List (List Word))
    (kind : Word) (commitment : Bytes) : Sponge :=
  let ops := startOps v key runs kind commitment
  (runFrom (Duplex.init (freshOnlyKeyTag p runs.length ops)) ops).2

abbrev freshOnlyOps := startOps .vk2
abbrev freshOnlyStart := startVersion .vk2

end ProtogaLattice.Exec.IVC.Lane.DirectFile
