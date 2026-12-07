import Mathlib.Data.Nat.Digits.Defs
import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Tape
import ProtogaLattice.Proofs.History.Extraction.Stage.Product.Replay

/-!
# Canonical records for the fixed-setup v1 extraction stage
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CanonicalStageWire

open Protocols.IVC Circuit LaneAccCodec
open FoldProjectionMachine (frame)

private def checked {α : Type} (encode : α → List Bool) (parse : List Bool → Option α)
    (roundtrip : ∀ x, parse (encode x) = some x) : Encoding α where
  encode := encode
  decode bs := do
    let x ← parse bs
    if encode x = bs then some x else none
  canonical bs x := by
    constructor
    · intro h
      obtain ⟨y, _, ok⟩ := Option.bind_eq_some_iff.mp h
      split at ok
      · cases Option.some.inj ok
        assumption
      · contradiction
    · rintro rfl
      simp [roundtrip]

def transport {α β : Type} (base : Encoding α) (pack : β → α) (unpack : α → β)
    (recover : ∀ x, unpack (pack x) = x) : Encoding β :=
  checked (fun x => base.encode (pack x)) (fun bs => (base.decode bs).map unpack) (fun x => by
    rw [(base.canonical _ _).mpr rfl]
    simp [recover])

private def pair {α β : Type} (a : Encoding α) (b : Encoding β) : Encoding (α × β) :=
  StageProduct.product a b

def sum {α β : Type} (a : Encoding α) (b : Encoding β) : Encoding (α ⊕ β) :=
  checked (Sum.elim (fun x => false :: a.encode x) (fun x => true :: b.encode x))
    (fun bs => match bs with
      | false :: tail => (a.decode tail).map Sum.inl
      | true :: tail => (b.decode tail).map Sum.inr
      | [] => none)
    (fun x => by
      cases x with
      | inl x => exact congrArg (Option.map Sum.inl) ((a.canonical _ x).mpr rfl)
      | inr x => exact congrArg (Option.map Sum.inr) ((b.canonical _ x).mpr rfl))

private def unit : Encoding Unit :=
  checked (fun _ => []) (fun _ => some ()) fun x => by cases x; rfl

def optional {α : Type} (a : Encoding α) : Encoding (Option α) :=
  transport (sum unit a)
    (fun x => x.elim (.inl ()) .inr) (Sum.elim (fun _ => none) some)
    (fun x => by cases x <;> rfl)

def nat : Encoding ℕ :=
  checked (fun n => (Nat.digits 2 n).map (· == 1))
    (fun bs => some (Nat.ofDigits 2 (bs.map Bool.toNat))) (fun n => by
      rw [List.map_map]
      have digits : (Nat.digits 2 n).map (Bool.toNat ∘ (· == 1)) = Nat.digits 2 n := by
        conv_rhs => rw [← List.map_id (Nat.digits 2 n)]
        apply List.map_congr_left
        intro d hd
        have small := Nat.digits_lt_base (by decide : 1 < 2) hd
        interval_cases d <;> rfl
      rw [digits, Nat.ofDigits_digits])

private def count : Encoding ℕ :=
  checked (fun n => List.replicate n true) (fun bs => some bs.length) (by simp)

def listBody {α : Type} (a : Encoding α) : List α → List Bool
  | [] => []
  | x :: xs => frame (a.encode x) (listBody a xs)

private def readList {α : Type} (a : Encoding α) : ℕ → List Bool → Option (List α)
  | 0, _ => some []
  | n + 1, bs => do
    let (head, tail) ← StageProjection.unframe bs
    return (← a.decode head) :: (← readList a n tail)

theorem listBody_roundtrip {α : Type} (a : Encoding α) (xs : List α) :
    readList a xs.length (listBody a xs) = some xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [readList, listBody, StageProjection.unframe_frame, (a.canonical _ x).mpr rfl, ih]

def list {α : Type} (a : Encoding α) : Encoding (List α) :=
  checked (fun xs => frame (count.encode xs.length) (listBody a xs))
    (fun bs => do
      let (lengthBits, payload) ← StageProjection.unframe bs
      readList a (← count.decode lengthBits) payload)
    (fun xs => by
      simp [StageProjection.unframe_frame, (count.canonical _ xs.length).mpr rfl]
      exact listBody_roundtrip a xs)

def octets {α : Type} (encode : α → List UInt8) (decode : List UInt8 → Option α)
    (canonical : ∀ bs x, decode bs = some x ↔ encode x = bs) : Encoding α where
  encode x := seedBits (encode x)
  decode bs := (readOctets bs).bind decode
  canonical bs x := by
    rw [Option.bind_eq_some_iff]
    constructor
    · rintro ⟨bytes, read, ok⟩
      rw [(canonical _ _).mp ok, seedBits_readOctets read]
    · rintro rfl
      exact ⟨_, readOctets_seedBits _, (canonical _ _).mpr rfl⟩

private def fixed {α : Type} (c : Fixed α) : Encoding α :=
  octets c.encode c.decode c.canonical

attribute [local instance] fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types

private def coefficient := ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)

def state : Encoding (T a seed).State := fixed (coefficient.vector _)
def witness : Encoding (T a seed).Witness := fixed (coefficient.vector _)
private def key : Encoding (T a seed).Key := fixed (coefficient.vector _)

def running : Encoding (T a seed).Running :=
  fixed (ClearProofCodec.accumulator (by decide))

def solution : Encoding (T a seed).Break :=
  fixed ((ringWord (q := Params.v1Modulus) (N := 64) (by decide)).vector _)

def claim : Encoding (Claim (T a seed) (T a seed).RunningWitness) :=
  let proof := octets (CompilerModel.optionalBytes (a.lane seed).clearProofBytes)
    (ClearProofCodec.tagged (a.lane seed) (by decide))
    (ClearProofCodec.tagged_canonical (a.lane seed) (by decide))
  transport (pair nat (pair (state a seed) (pair (state a seed) proof)))
    (fun c => (c.steps, c.z0, c.zn, c.proof)) (fun (n, z0, zn, p) => ⟨n,z0,zn,p⟩)
    (fun c => by cases c; rfl)

def foldClaim : Encoding (FoldClaim (T a seed)) :=
  let proof := octets (a.lane seed).clearProofBytes (ClearProofCodec.read (a.lane seed) (by decide))
    (ClearProofCodec.canonical (a.lane seed) (by decide))
  transport (pair nat (pair proof (running a seed)))
    (fun f => (f.folds, ⟨f.running, f.fresh, f.proof, f.witness⟩, f.folded))
    (fun (n, p, folded) => ⟨n, p.running, p.fresh, p.proof, folded, p.decider⟩)
    (fun f => by cases f; rfl)

def fold : Encoding (Option (FoldClaim (T a seed))) := optional (foldClaim a seed)

def hashInput : Encoding (HashInput (T a seed)) :=
  transport (pair (key a seed) (pair nat (pair (state a seed) (pair (state a seed) (running a seed)))))
    (fun h => (h.key, h.iteration, h.z0, h.current, h.running))
    (fun (vk, i, z0, z, U) => ⟨vk, i, z0, z, U⟩) (fun h => by cases h; rfl)

def hashState (h : HashInput (T a seed)) : List Bool :=
  frame (frame ((running a seed).encode h.running) ((state a seed).encode h.current))
    ((state a seed).encode h.z0)

def hashKey (h : HashInput (T a seed)) : List Bool :=
  (key a seed).encode h.key

theorem hashInput_encode (h : HashInput (T a seed)) :
    (hashInput a seed).encode h =
      frame (frame (hashState a seed h) (nat.encode h.iteration)) (hashKey a seed h) := by
  simp only [hashInput, hashState, hashKey, transport, checked, pair, StageProduct.product]

def history : Encoding (List (T a seed).Witness) := list (witness a seed)

theorem history_encode (ws : List (T a seed).Witness) :
    (history a seed).encode ws =
      frame (List.replicate ws.length true) (listBody (witness a seed) ws) := rfl

private def extraction : Encoding (Extraction (T a seed)) :=
  transport (sum (history a seed) (sum (pair (hashInput a seed) (hashInput a seed)) (solution a seed)))
    (fun
      | .history ws => .inl ws
      | .collision l r => .inr (.inl (l,r))
      | .broken b => .inr (.inr b))
    (fun
      | .inl ws => .history ws
      | .inr (.inl (l,r)) => .collision l r
      | .inr (.inr b) => .broken b)
    (fun x => by cases x <;> rfl)

def metadata : Encoding (StageProjection.Header (T a seed)) :=
  pair (claim a seed) (sum (pair nat (pair (state a seed) (pair (state a seed) (history a seed))))
    (extraction a seed))

theorem metadata_encode_done (c : Claim (T a seed) (T a seed).RunningWitness)
    (e : Extraction (T a seed)) :
    (metadata a seed).encode (c, .inr e) =
      frame (true :: (match e with
        | .history ws => false :: (history a seed).encode ws
        | .collision l r => true :: false ::
          frame ((hashInput a seed).encode r) ((hashInput a seed).encode l)
        | .broken b => true :: true :: (solution a seed).encode b)) ((claim a seed).encode c) := by
  cases e <;> simp only [metadata, pair, StageProduct.product, sum, checked, extraction, transport,
    Sum.elim_inl, Sum.elim_inr]

theorem foldClaim_payload (f : FoldClaim (T a seed)) :
    (foldClaim a seed).encode f =
      frame (frame ((running a seed).encode f.folded)
        (seedBits ((a.lane seed).clearProofBytes ⟨f.running, f.fresh, f.proof, f.witness⟩)))
        (nat.encode f.folds) := by
  simp only [foldClaim, pair, StageProduct.product, octets, transport, checked]

def stage : Encoding (StageProjection.Result (T a seed)) :=
  ⟨StageProjection.encode (metadata a seed) (fold a seed),
    StageProjection.decode (metadata a seed) (fold a seed),
    StageProjection.canonical (metadata a seed) (fold a seed)⟩

noncomputable def wire : StageWire (T a seed) :=
  { tape := StageIndexedTape.codec
    fold := fold a seed
    stage := stage a seed
    opening := openingEncoding }

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CanonicalStageWire
