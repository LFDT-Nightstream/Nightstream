import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes

/-! # Canonical kind-14 clear proof files -/

namespace ProtogaLattice.Exec.IVC.Kind14File

open LaneAccCodec Protocols.IVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
variable (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

abbrev Proof := FinalProof X.types X.types.RunningWitness

abbrev Fields (live : Fin (2^ℓ₁ + 1)) :=
  X.types.Running × (Fin X.dk.cs.w → Fin q) × (Fin X.dk.cs.w → Fin q) ×
    (Fin κ → RqC q N) × X.types.Proof × (Fin live.val → RqC q N)

/-- The v1 header of Rust's `wire::Kind::LaneFinalProof`. -/
def header : List UInt8 := [80, 71, 76, 14, 1]

/-- The order used by `LaneLastFold::write`, `Body::write`, and `LaneFinalProof::to_bytes`. -/
def body (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) : Fixed (Fields X live) :=
  let state := (ClearProofCodec.coefficient hq).vector X.dk.cs.w
  let ring := ringWord (N := N) hq
  let cut := mergedKh X.b X.dk.cs.degree
  let msg : Fixed X.types.Proof :=
    ⟨_, encodeStackProof, decodeStackProof N ℓ₀ ℓ₁ cut cut (s+2) t,
      length_encodeStackProof, decodeStackProof_eq_some_iff hq⟩
  (ClearProofCodec.accumulator hq).pair <| state.pair <| state.pair <|
    (ring.vector κ).pair <| msg.pair (ring.vector live.val)

def fields (live : Fin (2^ℓ₁ + 1)) (p : Proof X) : Fields X live :=
  (p.running, p.fresh.2 ∘ Fin.castAdd X.dk.cs.w, p.fresh.2 ∘ Fin.natAdd X.dk.cs.w,
    p.fresh.1, p.proof, fun i => p.decider (Fin.castLE (Nat.le_of_lt_succ live.isLt) i))

def reconstruct (live : Fin (2^ℓ₁ + 1)) : Fields X live → Proof X
  | (running, input, output, cm, msg, witness) =>
    ⟨running, (cm, Fin.append input output), msg,
      fun i => if h : i.val < live.val then witness ⟨i.val, h⟩ else 0⟩

def Supported (live : Fin (2^ℓ₁ + 1)) (p : Proof X) : Prop :=
  ∀ i : Fin (2^ℓ₁), live.val ≤ i.val → p.decider i = 0

theorem fields_reconstruct (live : Fin (2^ℓ₁ + 1)) (f : Fields X live) :
    fields X live (reconstruct X live f) = f := by
  rcases f with ⟨run, inp, out, cm, msg, w⟩
  simp only [fields, reconstruct, Function.comp_def, Fin.append_left, Fin.append_right,
    Fin.val_castLE, Fin.is_lt, ↓reduceDIte]

theorem reconstruct_supported (live : Fin (2^ℓ₁ + 1)) (f : Fields X live) :
    Supported X live (reconstruct X live f) := by
  rcases f with ⟨run, inp, out, cm, msg, w⟩
  intro i hi
  simp [reconstruct, Nat.not_lt.mpr hi]

theorem reconstruct_fields (live : Fin (2^ℓ₁ + 1)) (p : Proof X) (h : Supported X live p) :
    reconstruct X live (fields X live p) = p := by
  rcases p with ⟨run, ⟨cm, words⟩, msg, witness⟩
  simp only [reconstruct, fields, Function.comp_def, Fin.append_castAdd_natAdd, FinalProof.mk.injEq, true_and]
  funext i
  split
  · rfl
  · exact (h i (Nat.le_of_not_lt (by assumption))).symm

def encode (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (p : Proof X) : List UInt8 :=
  header ++ (body X hq live).encode (fields X live p)

/-- Reads the complete file, including the canonical stack words checked by Rust's step verifier. -/
def read (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (bs : List UInt8) : Option (Proof X) :=
  if bs.take 5 = header then ((body X hq live).decode (bs.drop 5)).map (reconstruct X live)
  else none

theorem canonical (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (bs : List UInt8) (p : Proof X) :
    read X hq live bs = some p ↔ encode X hq live p = bs ∧ Supported X live p := by
  constructor
  · intro ok
    unfold read at ok
    split at ok
    · rename_i tag
      obtain ⟨f, decoded, rfl⟩ := Option.map_eq_some_iff.mp ok
      refine ⟨?_, reconstruct_supported X live f⟩
      rw [encode, fields_reconstruct, ((body X hq live).canonical _ _).mp decoded, ← tag,
        List.take_append_drop]
    · contradiction
  · rintro ⟨rfl, supported⟩
    have decoded := ((body X hq live).canonical _ (fields X live p)).mpr rfl
    simp [read, encode, header, decoded, reconstruct_fields X live p supported]

theorem read_reconstruct (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (f : Fields X live) :
    read X hq live (header ++ (body X hq live).encode f) = some (reconstruct X live f) := by
  apply (canonical X hq live _ _).mpr
  exact ⟨by rw [encode, fields_reconstruct], reconstruct_supported X live f⟩

theorem reject_wrong_length (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)) (bs : List UInt8)
    (length : bs.length ≠ 5 + (body X hq live).width) : read X hq live bs = none := by
  cases result : read X hq live bs with
  | none => rfl
  | some p =>
    obtain ⟨rfl, _⟩ := (canonical X hq live bs p).mp result
    exact False.elim (length (by rw [encode, List.length_append, (body X hq live).size]; rfl))

end ProtogaLattice.Exec.IVC.Kind14File
