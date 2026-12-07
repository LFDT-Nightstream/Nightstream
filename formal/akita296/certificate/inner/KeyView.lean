import PackedView
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit

namespace PackedView

def whole (words : Nat) (d : Nat) (sources : Nat → Nat) : Array Fq :=
  Poly.ofFn words fun i => ⟨(Kron.digit (sources (i/d)) (i%d)).toUInt64⟩

theorem extract_get {as : Array Fq} (n i : Nat) (idx : i < n) (size : n ≤ as.size) :
    Poly.get (as.extract 0 n) i = Poly.get as i := by
  have y : i < as.size := lt_of_lt_of_le idx size
  simp [Poly.get, Array.getD, idx, y, Array.getElem_extract]

theorem key_get (n words d w r c j : Nat) (sources : Nat → Nat) (inside : j < d)
    (idx : (r*w+c)*d+j < n) (size : n ≤ words) :
    Poly.get (viewEntry ((whole words d sources).extract 0 n) d w r c) j
      = Poly.get (coeffs d (sources (r*w+c))) j := by
  have pos : 0 < d := Nat.zero_lt_of_lt inside
  rw [viewEntry, Poly.ring, Poly.get_ofFn _ inside, extract_get _ _ idx (by simpa [whole, Poly.size_ofFn] using size),
      whole, Poly.get_ofFn _ (lt_of_lt_of_le idx size), coeffs, Poly.get_ofFn _ inside]
  rw [Nat.add_comm ((r*w+c)*d), Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt inside, Nat.zero_add, Nat.add_mod]
  simp [Nat.mod_eq_of_lt inside]

end PackedView
