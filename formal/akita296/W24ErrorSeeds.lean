import W24ErrorOrbit

namespace ProtogaLattice.Akita.Fresh24.Filter

open NightstreamFPrime.Spec.Compression.Akita

def eight : Array (Array ℤ) := #[
  #[0,1,0,0,0,1,0,0,-1,0,0,0,0,0,-1,0,0,0,0,0,-1,0,0,-1,0,0,0,1,0,0,-1,0]]

def seven : Array (Array ℤ) := #[
  #[1,0,0,0,0,0,1,0,0,0,0,0,-1,-1,0,0,0,0,0,-1,0,0,0,0,0,-1,1,0,0,0,0,0]]

def fourTwos : Array (Array ℤ) := #[
  #[1,-1,1,1,-1,-1,2,2,1,0,0,-1,1,-2,1,-2],
  #[0,-1,2,1,-1,1,1,-2,0,-1,1,-2,-2,-1,1,1],
  #[1,1,2,2,-2,1,-1,1,0,0,-1,-1,1,2,-1,-1],
  #[-1,1,1,1,2,0,2,-1,-1,-1,2,-1,-2,0,-1,1]]

def threeTwos : Array (Array ℤ) := #[
  #[0,2,1,1,-1,1,-2,-1,1,-2,0,0,-1,-1,1,1],
  #[-1,-1,1,0,-1,-2,-2,1,0,1,0,2,-1,1,1,-1],
  #[-1,2,-1,-1,-1,-1,-1,0,1,-2,2,1,1,0,0,1],
  #[-2,-1,1,-1,0,-1,-1,-1,-1,1,0,2,0,2,-1,-1]]

def one : Array (Array ℤ) := #[#[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]

set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

private theorem separatedEight : separated 32 32 eight := by decide +kernel
private theorem separatedSeven : separated 32 8 seven := by decide +kernel
private theorem separatedFour : separated 16 16 fourTwos := by decide +kernel
private theorem separatedThree : separated 16 16 threeTwos := by decide +kernel
private theorem separatedOne : separated 16 1 one := by decide +kernel

private theorem checked32 :
    certify 32 8 0 3292 eight (TrigTable.code 32 48).cos (TrigTable.code 32 48).sin ∧
    certify 32 7 0 3096 seven (TrigTable.code 32 48).cos (TrigTable.code 32 48).sin := by
  decide +kernel

private theorem checked16 :
    certify 16 10 4 5715 fourTwos (TrigTable.code 16 48).cos (TrigTable.code 16 48).sin ∧
    certify 16 10 3 5387 threeTwos (TrigTable.code 16 48).cos (TrigTable.code 16 48).sin ∧
    certify 16 1 0 1001 one (TrigTable.code 16 48).cos (TrigTable.code 16 48).sin := by
  decide +kernel


private theorem eps16 : (TrigTable.code 16 48).error = 1 := by decide +kernel
private theorem eps32 : (TrigTable.code 32 48).error = 1 := by decide +kernel

private theorem odd16 (p : ℕ) (h : Odd p) : p.Coprime (2*16) :=
  (Nat.coprime_two_right.mpr h).pow_right 5

private theorem odd32 (p : ℕ) (h : Odd p) : p.Coprime (2*32) :=
  (Nat.coprime_two_right.mpr h).pow_right 6

private theorem codeError {n : ℕ} (h : TrigBuild.epsRoot n 48 = 1) :
    (TrigTable.code n 48).error = 1 := by
  simp only [TrigTable.code, h]
  rfl

/-- Four interleaved degree-16 polynomials give 38 bits of distinct accepted degree-64 words. -/
theorem filtered64 : 2 ^ 38 ≤ Nat.card (Replay.Kept Replay.filtered64) := by
  let x := family (by decide) (by decide) (by decide) odd16 (by decide) eps16
    (by decide) separatedFour checked16.1
  let y := family (by decide) (by decide) (by decide) odd16 (by decide) eps16
    (by decide) separatedThree checked16.2.1
  let z := family (by decide) (by decide) (by decide) odd16 (by decide) eps16
    (by decide) separatedOne checked16.2.2
  have bound := ((x.interleave x).interleave (y.interleave z)).card (by decide)
    (by decide) (codeError TrigBuild.epsRoot_eq.1) (threshold := 18) (by decide)
  unfold Replay.Kept
  rw [Replay.card_accepted rfl]
  refine le_trans ?_ bound
  simp only [Tag, Nat.card_prod, Nat.card_fin]
  decide

/-- Three eight-term orbits and a seven-term orbit give 42 bits of distinct accepted
degree-128 words. Restricting the last multiplier to eight choices avoids its stabilizer. -/
theorem filtered128 : 2 ^ 42 ≤ Nat.card (Replay.Kept Replay.filtered128) := by
  let x := family (by decide) (by decide) (by decide) odd32 (by decide) eps32
    (by decide) separatedEight checked32.1
  let y := family (by decide) (by decide) (by decide) odd32 (by decide) eps32
    (by decide) separatedSeven checked32.2
  have bound := ((x.interleave x).interleave (x.interleave y)).card (by decide)
    (by decide) (codeError TrigBuild.epsRoot_eq.2) (threshold := 13) (by decide)
  unfold Replay.Kept
  rw [Replay.card_accepted rfl]
  refine le_trans ?_ bound
  simp only [Tag, Nat.card_prod, Nat.card_fin]
  decide

#audit_axioms ProtogaLattice.Akita.Fresh24.Filter.filtered64
#audit_axioms ProtogaLattice.Akita.Fresh24.Filter.filtered128

end ProtogaLattice.Akita.Fresh24.Filter
