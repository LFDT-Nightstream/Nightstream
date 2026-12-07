import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts

/-!
# Canonical machine encodings for lane openings and Module-SIS evidence

DR-018 A1 and A3. A tag selects a pair of running and fresh witnesses or a single break.
Each vector uses the lane's little-endian canonical ring encoding.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- Every typed value has exactly one accepted encoding. Relating this encoding and machine
costs to a production serializer is a separate instantiation obligation. -/
structure Encoding (α : Type) where
  encode : α → List Bool
  decode : List Bool → Option α
  canonical : ∀ bs x, decode bs = some x ↔ encode x = bs

def seedBits (s : List UInt8) : List Bool :=
  s.flatMap fun w => List.ofFn fun i : Fin 8 => w.toBitVec.getLsbD i

def readOctets : List Bool → Option (List UInt8)
  | [] => some []
  | a :: b :: c :: d :: e :: f :: g :: h :: tail =>
    (readOctets tail).map (UInt8.ofBitVec (BitVec.ofBoolListLE [a,b,c,d,e,f,g,h]) :: ·)
  | _ => none

theorem readOctets_seedBits (xs : List UInt8) : readOctets (seedBits xs) = some xs := by
  have byte : ∀ x : UInt8, UInt8.ofBitVec (BitVec.ofBoolListLE
      (List.ofFn fun i : Fin 8 => x.toBitVec.getLsbD i)) = x := by decide
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (readOctets (seedBits xs)).map (UInt8.ofBitVec (BitVec.ofBoolListLE
      (List.ofFn fun i : Fin 8 => x.toBitVec.getLsbD i)) :: ·) = _
    rw [byte, ih]
    rfl

abbrev WitnessVector (n : ℕ) := Fin n → RqC Params.v1Modulus 64
abbrev Opening (n : ℕ) := (WitnessVector n × WitnessVector n) ⊕ WitnessVector n

def openingBytes {n : ℕ} : Opening n → List UInt8
  | .inl (W, w) => 0 :: RqC.encodeVec W ++ RqC.encodeVec w
  | .inr b => 1 :: RqC.encodeVec b

def readOpening {n : ℕ} : List UInt8 → Option (Opening n)
  | tag :: bs =>
    if tag = 0 then (decodePair (n * 512) (RqC.decodeVec _) (RqC.decodeVec _) bs).map Sum.inl
    else if tag = 1 then (RqC.decodeVec _ bs).map Sum.inr
    else none
  | [] => none

theorem seedBits_readOctets {bits : List Bool} {xs : List UInt8} (h : readOctets bits = some xs) :
    seedBits xs = bits := by
  fun_induction readOctets bits generalizing xs with
  | case1 => simp_all [seedBits]
  | case2 a b c d e f g j tail ih =>
    change (readOctets tail).map (_ :: ·) = some xs at h
    obtain ⟨ys, good, rfl⟩ := Option.map_eq_some_iff.mp h
    have octet : ∀ a b c d e f g j : Bool,
        seedBits [UInt8.ofBitVec (BitVec.ofBoolListLE [a,b,c,d,e,f,g,j])] = [a,b,c,d,e,f,g,j] := by decide
    change seedBits [UInt8.ofBitVec _] ++ seedBits ys = _
    rw [octet, ih good]
    rfl
  | case3 => simp_all

theorem readOpening_canonical {n : ℕ} (bs : List UInt8) (o : Opening n) :
    readOpening bs = some o ↔ openingBytes o = bs := by
  have hq : Params.v1Modulus ≤ 2 ^ 64 := by decide
  have pair (raw : List UInt8) (p : WitnessVector n × WitnessVector n) :
      decodePair (n * 512) (RqC.decodeVec _) (RqC.decodeVec _) raw = some p ↔
        RqC.encodeVec p.1 ++ RqC.encodeVec p.2 = raw :=
    decodePair_eq_some_iff (RqC.decodeVec_eq_some_iff hq) RqC.length_encodeVec
      (RqC.decodeVec_eq_some_iff hq) raw p
  cases bs with
  | nil => cases o <;> simp [readOpening, openingBytes]
  | cons tag bs =>
    by_cases zero : tag = 0
    · subst tag
      cases o <;> simp [readOpening, openingBytes, Option.map_eq_some_iff, pair]
    · by_cases one : tag = 1
      · subst tag
        cases o <;> simp [readOpening, openingBytes, Option.map_eq_some_iff, RqC.decodeVec_eq_some_iff hq]
      · cases o <;> simp [readOpening, openingBytes, zero, one, Ne.symm zero, Ne.symm one]

def openingEncoding {n : ℕ} : Encoding (Opening n) where
  encode o := seedBits (openingBytes o)
  decode bits := (readOctets bits).bind readOpening
  canonical bits o := by
    rw [Option.bind_eq_some_iff]
    constructor
    · rintro ⟨bs, hb, ho⟩
      rw [(readOpening_canonical _ _).mp ho, seedBits_readOctets hb]
    · rintro rfl
      exact ⟨_, readOctets_seedBits _, (readOpening_canonical _ _).mpr rfl⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
