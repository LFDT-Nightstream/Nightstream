import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.File
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.SpanPrefix
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Acceptance of a kind-14 submission under its supplied application key -/

namespace ProtogaLattice.Exec.IVC.Kind14Verifier

open Protocols.IVC

def state {α : Type} (w : ℕ) (xs : List α) : Option (Fin w → α) :=
  if h : xs.length = w then some (fun i => xs.get (i.cast h.symm)) else none

theorem state_iff {α : Type} (w : ℕ) (xs : List α) (z : Fin w → α) :
    state w xs = some z ↔ List.ofFn z = xs := by
  constructor
  · intro h
    unfold state at h
    split at h
    · rename_i width
      subst w
      cases h
      exact List.ofFn_get xs
    · contradiction
  · rintro rfl
    simp [state]

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))

def Represents : Option (List UInt8) → Option (Kind14File.Proof X) → Prop
  | none, none => True
  | some bs, some p => Kind14File.encode X hq live p = bs ∧ Kind14File.Supported X live p
  | _, _ => False

def proofFile : Option (List UInt8) → Option (Option (Kind14File.Proof X))
  | none => some none
  | some bs => (Kind14File.read X hq live bs).map some

theorem file_iff (bs : Option (List UInt8)) (p : Option (Kind14File.Proof X)) :
    proofFile X hq live bs = some p ↔ Represents X hq live bs p := by
  cases bs <;> cases p <;> simp [proofFile, Represents, Option.map_eq_some_iff, Kind14File.canonical]

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

def verify (n : UInt32) (start finish : List (Fin q)) (file : Option (List UInt8)) : Option Unit := do
  let z0 ← state X.zw start
  let zn ← state X.zw finish
  if n = 0 && file.isSome then none else
    let p ← proofFile X hq live file
    (X.verify n.toNat z0 zn p).toOption

theorem accepts (n : UInt32) (start finish : List (Fin q)) (file : Option (List UInt8)) :
    verify X hq live n start finish file = some () ↔
      ∃ z0 zn p, List.ofFn z0 = start ∧ List.ofFn zn = finish ∧ Represents X hq live file p ∧
        X.scheme.Accepts X.finalCheck ⟨n.toNat, z0, zn, p⟩ := by
  by_cases bad : n = 0 ∧ file.isSome = true
  · obtain ⟨rfl, hf⟩ := bad
    obtain ⟨bs, rfl⟩ := Option.isSome_iff_exists.mp hf
    simp [verify, Option.bind_eq_bind]
    intro z0 _ zn _ p wire ok
    cases p with
    | none => exact wire
    | some p => exact (by simpa [LaneIVC.verify] using (X.verifyAccepts _ _ _ _).mpr ok : False)
  · have guardOff : (decide (n = 0) && file.isSome) = false := by simpa using bad
    simp only [verify, Option.bind_eq_bind, guardOff, Bool.false_eq_true, ↓reduceIte, Option.bind_eq_some_iff,
      state_iff, file_iff]
    constructor
    · rintro ⟨z0, h0, zn, hn, p, hp, ok⟩
      exact ⟨z0, zn, p, h0, hn, hp, (X.verifyAccepts _ _ _ _).mp (by cases eq : X.verify n.toNat z0 zn p <;> simp_all [Except.toOption])⟩
    · rintro ⟨z0, zn, p, h0, hn, hp, ok⟩
      exact ⟨z0, h0, zn, hn, p, hp, by rw [(X.verifyAccepts _ _ _ _).mpr ok]; rfl⟩

open AdaptiveFoldGame LaneCost
attribute [local instance] Circuit.fact_nonSquare_v1

def liveWidth (key : KeyInput) : Fin (2^19 + 1) :=
  ⟨FreshSpanPrefix.count key.app, Nat.lt_succ_of_le (FreshSpanPrefix.fits key.app)⟩

/-- Kind-14 acceptance for a fixed v1 assembly and seed, using its DR-033 witness extent. -/
def verifyV1 (key : KeyInput) (n : UInt32) (start finish : List (Fin Params.v1Modulus))
    (file : Option (List UInt8)) : Option Unit :=
  verify key.lane (by decide) (liveWidth key) n start finish file

def noFile {q : ℕ} (w : ℕ) (n : UInt32) (start finish : List (Fin q)) : Option Unit := do
  let z0 ← state w start
  let zn ← state w finish
  if n.toNat = 0 ∧ zn = z0 then some () else none

theorem verify_absent (n : UInt32) (start finish : List (Fin q)) :
    verify X hq live n start finish none = noFile X.zw n start finish := by
  unfold verify noFile
  cases state X.zw start <;> simp only [Option.bind_eq_bind,Option.bind_none,Option.bind_some]
  cases state X.zw finish <;> simp only [Option.bind_none,Option.bind_some]
  simp only [Option.isSome_none,Bool.and_false,Bool.false_eq_true,↓reduceIte,proofFile,Option.bind_some,LaneIVC.verify]
  split <;> rfl

theorem verify_zero_present (start finish : List (Fin q)) (bs : List UInt8) :
    verify X hq live 0 start finish (some bs) = none := by
  unfold verify
  cases state X.zw start <;> simp only [Option.bind_eq_bind,Option.bind_some,Option.bind_none]
  cases state X.zw finish <;> rfl

def verifyV1Direct (key : KeyInput) (n : UInt32) (start finish : List (Fin Params.v1Modulus))
    (file : Option (List UInt8)) : Option Unit :=
  match file with
  | none => noFile 4 n start finish
  | some bs => if n = 0 then none else verify key.lane (by decide) (liveWidth key) n start finish (some bs)

@[csimp] theorem verifyV1_direct : verifyV1 = verifyV1Direct := by
  funext key n start finish file
  cases file with
  | none => exact verify_absent key.lane (by decide) (liveWidth key) n start finish
  | some bs =>
    by_cases zero : n = 0
    · subst n
      exact verify_zero_present key.lane (by decide) (liveWidth key) start finish bs
    · simp only [verifyV1Direct,zero,↓reduceIte,verifyV1]

/-- For a fixed v1 key, the kind-14 verifier accepts exactly the canonically represented
scheme claims for the caller's step count and both endpoint slices. -/
theorem acceptsV1 (key : LaneCost.KeyInput) (n : UInt32)
    (start finish : List (Fin Params.v1Modulus)) (file : Option (List UInt8)) :
    verifyV1 key n start finish file = some () ↔
      ∃ z0 zn p, List.ofFn z0 = start ∧ List.ofFn zn = finish ∧
        Represents key.lane (by decide) (liveWidth key) file p ∧
        key.lane.scheme.Accepts key.lane.finalCheck ⟨n.toNat, z0, zn, p⟩ :=
  accepts key.lane (by decide) (liveWidth key) n start finish file

end ProtogaLattice.Exec.IVC.Kind14Verifier
