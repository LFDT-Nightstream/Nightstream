import Columns
open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1 ProtogaLattice.Compression.Akita.Replay VerifiedSeed
namespace MatrixLink
set_option maxRecDepth 12000
set_option maxHeartbeats 1900000

theorem rate_eq (p : Fin 256) (s : WState) (i : Nat) (hi : i<17) :
    (Keccak.ofState (unstate p s))[i]! = (gather ((rate s).getD i 0) p.val).toUInt64 := by
  by_cases eq0 : i = 0
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a00
  by_cases eq1 : i = 1
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a10
  by_cases eq2 : i = 2
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a20
  by_cases eq3 : i = 3
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a30
  by_cases eq4 : i = 4
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a40
  by_cases eq5 : i = 5
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a01
  by_cases eq6 : i = 6
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a11
  by_cases eq7 : i = 7
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a21
  by_cases eq8 : i = 8
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a31
  by_cases eq9 : i = 9
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a41
  by_cases eq10 : i = 10
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a02
  by_cases eq11 : i = 11
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a12
  by_cases eq12 : i = 12
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a22
  by_cases eq13 : i = 13
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a32
  by_cases eq14 : i = 14
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a42
  by_cases eq15 : i = 15
  · subst i
    simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a03
  have eq : i = 16 := by omega
  subst i
  simpa [Keccak.ofState, unstate, ← Array.getElem!_toList, rate, Array.getD] using unlane_gather p s.a13

theorem selectedSize (j : Nat) : (selected j).size = 4096 := by
  simp [selected,actualPage,packedWords]

theorem selectedGet (p i : Nat) (small : p < 256) (hi : i < 4096) :
    Poly.get (selected p) i = ⟨fieldAt p i⟩ := by
  change Poly.get (Poly.ofFn 4096 (fun j =>
    ⟨(Keccak.ofState (unstate (Fin.ofNat 256 p) (blockMap (j/17))))[j%17]!⟩)) i = _
  rw [Poly.get_ofFn _ hi]
  unfold fieldAt
  rw [rate_eq _ _ _ (Nat.mod_lt _ (by decide))]
  simp [Nat.mod_eq_of_lt small]

attribute [local irreducible] selected fieldAt blockMap rate MatrixWords.source

theorem concat_step (n : Nat) (pages : Nat → Array Fq) :
    concatenate (n+1) pages = concatenate n pages ++ pages n := by
  unfold concatenate
  rw [List.range_succ, List.foldl_append]
  rfl
theorem concat_succ (n : Nat) : concatenate (n+1) selected = concatenate n selected ++ selected n :=
  concat_step n selected

theorem concat_size (n : Nat) : (concatenate n selected).size = n*4096 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [concat_succ,Array.size_append,selectedSize,ih,Nat.succ_mul]

theorem poly_at (a : Array Fq) (i : Nat) (h : i < a.size) : Poly.get a i = a[i] := by
  simp [Poly.get, Array.getD, h]

theorem poly_left (a b : Array Fq) (i : Nat) (h : i < a.size) :
    Poly.get (a++b) i = Poly.get a i := by
  have hh : i < (a++b).size := by rw [Array.size_append]; omega
  rw [poly_at _ _ hh,poly_at _ _ h, Array.getElem_append_left h]

theorem poly_right (a b : Array Fq) (i : Nat) (lo : a.size ≤ i) (hi : i < (a++b).size) :
    Poly.get (a++b) i = Poly.get b (i-a.size) := by
  have hh : i-a.size < b.size := by rw [Array.size_append] at hi; omega
  rw [poly_at _ _ hi,poly_at _ _ hh, Array.getElem_append_right lo]

theorem concat_get (n i : Nat) (bound : n ≤ 256) (hi : i < n*4096) :
    Poly.get (concatenate n selected) i = ⟨fieldAt (i/4096) (i%4096)⟩ := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    rw [concat_succ]
    by_cases small : i < n*4096
    · have left : i < (concatenate n selected).size := by rwa [concat_size]
      rw [poly_left _ _ _ left]; exact ih i (by omega) small
    · have before : (concatenate n selected).size ≤ i := by rw [concat_size];omega
      have somewhere : i < ((concatenate n selected) ++ selected n).size := by rw [Array.size_append,concat_size,selectedSize];omega
      rw [poly_right _ _ _ before somewhere, concat_size,selectedGet n _ (by omega) (by omega)]
      congr 2 <;> omega

attribute [local irreducible] VerifiedSeed.whole MatrixWords.whole concatenate

theorem matrixGet (i : Nat) (bound : i<1048576) :
    Poly.get MatrixWords.whole i = ⟨fieldSource (i/512) (i%512)⟩ := by
  unfold MatrixWords.whole PackedView.whole
  exact (Poly.get_ofFn _ bound).trans (congrArg Fq.mk (sourceWord _ _))

theorem seedGet (i : Nat) (bound : i<1048576) :
    Poly.get VerifiedSeed.whole i = ⟨fieldAt (i/4096) (i%4096)⟩ := by
  unfold VerifiedSeed.whole
  exact concat_get 256 i (by decide) bound

theorem sourceArray (equal : ∀ c < 2048, run c 0 512 = true) :
    VerifiedSeed.whole = MatrixWords.whole := by
  apply Array.ext
  · simp [VerifiedSeed.whole,concat_size,MatrixWords.whole,PackedView.whole,Poly.size_ofFn]
  · intro i hi hj
    have bound : i < 1048576 := by simpa [VerifiedSeed.whole,concat_size] using hi
    have src := lookup (i/512) 0 512 (i%512) (equal _ (by omega)) (by omega) (by omega)
    have hn : (i/512)/8 = i/4096 := by omega
    have hm : 512*((i/512)%8)+i%512=i%4096 := by omega
    rw [hn,hm] at src
    exact (poly_at _ _ hi).symm.trans ((seedGet i bound).trans
      ((congrArg Fq.mk src).trans ((matrixGet i bound).symm.trans (poly_at _ _ hj))))
end MatrixLink
