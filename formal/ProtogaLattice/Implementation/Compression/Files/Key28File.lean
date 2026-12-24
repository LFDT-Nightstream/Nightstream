import ProtogaLattice.Implementation.Compression.Key.Binding

/-! # Rank-16 kind-15 framing above the joint opening -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open CompressedArgument CompressionKey LaneAccCodec
abbrev State := CompressedPrefix.State
abbrev Statement := CompressedPrefix.Statement
abbrev Running := Acc (q := Params.v1Modulus) (r := 2) (N := 64) (κ := 16)
  (ℓ₀ := 6) (ℓ₁ := 18) (s := 4) (ℓ₂ := 3) (t := 1)
abbrev Commitment := Fin 16 → RqC Params.v1Modulus 64

structure Key where
  commitment : Bytes
  setupPrefixes : Bytes
  commitmentBytes : ℕ
  mainRounds : ℕ

def Key.record (key : Key) : KeyRecord :=
  ⟨2^18, 16, .recursive, key.commitment, key.setupPrefixes⟩

def header : Bytes := [80, 71, 76, 15, 1]

def Prior (n : ℕ) := if n = 1 then Unit else Running

def priorCodec (n : ℕ) : Fixed (Prior n) := by
  unfold Prior
  split
  · exact ⟨0, fun _ => [], fun bs => if bs.isEmpty then some () else none,
      fun _ => rfl, by intro bs x; cases x; cases bs <;> simp⟩
  · exact ClearProofCodec.accumulator (by decide)

structure Part (n : ℕ) where
  prior : Prior n
  commitment : Commitment
  input : State

def Part.running {n : ℕ} (p : Part n) : Running :=
  if h : n = 1 then laneInitAcc else cast (ite_eq_right h : Prior n = Running) p.prior

def partCodec (n : ℕ) : Codec (Part n) :=
  let cm : Fixed Commitment := (ringWord (by decide)).vector 16
  let fields := (priorCodec n).pair <| cm.pair (word.vector 4)
  (fixed fields).transport {
    toFun := fun ⟨a,c,x⟩ => ⟨a,c,x⟩
    invFun := fun p => (p.prior,p.commitment,p.input)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

def sequence : {k : ℕ} → {α : Fin k → Type} → ((i : Fin k) → Codec (α i)) →
    Codec ((i : Fin k) → α i)
  | 0, α, _ => ⟨fun _ => [], fun bs => some ((fun i => i.elim0),bs), by
      intro bs a tail
      have h : (fun i : Fin 0 => (i.elim0 : α i)) = a := funext fun i => i.elim0
      simp [h]⟩
  | _+1, α, c => ((c 0).pair (sequence (fun i => c i.succ))).transport (Fin.consEquiv α)

variable {k : ℕ} (st : Fin k → Statement) (key : Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → State)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)

structure File where
  parts : (i : Fin k) → Part (st i).steps
  fresh : Fin k → Fin 24 → Chunk 9
  named : Fin (claimCount ns) → Fin 5 → Chunk 64
  witness : Blob
  inverse : Blob
  main : Rounds 4
  witnessValue : E
  inverseValues : Chunk 4
  keyPart : E
  keyRounds : Rounds 3
  keyValue : E
  opening : Blob

def codec : Codec (File st) :=
  let parts := sequence (fun i => partCodec (st i).steps)
  let fresh := fixed (((element.vector 9).vector 24).vector k)
  let named := fixed (((element.vector 64).vector 5).vector (claimCount ns))
  let fields := parts.pair <| fresh.pair <| named.pair <| blob.pair <| blob.pair <|
    (roundList 4).pair <| (fixed element).pair <| (fixed (element.vector 4)).pair <| (fixed element).pair <|
    (roundList 3).pair <| (fixed element).pair blob
  fields.transport {
    toFun := fun ⟨p,f,n,w,i,r,y,z,a,s,b,o⟩ => ⟨p,f,n,w,i,r,y,z,a,s,b,o⟩
    invFun := fun f => (f.parts,f.fresh,f.named,f.witness,f.inverse,f.main,
      f.witnessValue,f.inverseValues,f.keyPart,f.keyRounds,f.keyValue,f.opening)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }

def File.WellFormed {st : Fin k → Statement} (f : File st) (key : Key)
    (vkBytes : Bytes) (ranks : Fin k → ℕ) (_pp : Fin k → State) : Prop :=
  1 ≤ k ∧ k ≤ 64 ∧ (∀ i, 1 ≤ (st i).steps ∧ (st i).steps ≤ 64) ∧
  key.record.Fits ∧ vkBytes = encodeVK2 key.record ∧ checkKappa 16 (List.ofFn ranks) = true ∧
  f.witness.2.val.length = key.commitmentBytes ∧ f.inverse.2.val.length = key.commitmentBytes ∧
  f.main.1.val = key.mainRounds ∧ f.keyRounds.1.val = 24

instance {st : Fin k → Statement} (f : File st) : Decidable (f.WellFormed key vkBytes ranks pp) := by
  unfold File.WellFormed KeyRecord.Fits
  infer_instance

def encode {st : Fin k → Statement} (f : File st) : Bytes := header ++ (codec st).encode f

/-- Kind 15, version 1 in `lifecycle/compressed/codec.rs`. The caller registers the run context.
The game gate authenticates the parameter digests. Akita checks commitment contents and the opening. -/
def read (bs : Bytes) : Option (File st) := do
  let tail ← bs.dropPrefix? header
  ((codec st).exact tail).filter fun f => decide (f.WellFormed key vkBytes ranks pp)

end ProtogaLattice.Exec.IVC.Lane.Key28File
