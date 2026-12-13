import ProtogaLattice.Proofs.Compression.Batch.Honest

/-! # Exact recovery of the original honest tables -/

namespace ProtogaLattice.RoK.Batch

open Math Gates Matrix Finset
open scoped Classical
set_option maxRecDepth 4096

theorem scan_mem {α : Type} {test : α → Prop} {xs : List α} (fallback : α)
    (hit : ∃ x ∈ xs, test x) : scan test fallback xs ∈ xs := by
  induction xs with
  | nil => simp at hit
  | cons x xs ih =>
    by_cases hx : test x
    · simp [scan,hx]
    · have h : ∃ y ∈ xs, test y := by simpa [hx] using hit
      exact List.mem_cons_of_mem _ (show scan test fallback (x :: xs) ∈ xs by
        simpa [scan,hx] using ih h)

theorem scan_origin {α : Type} (test : α → Prop) (xs : List α) (start : α) :
    scan test start xs = start ∨ scan test start xs ∈ xs := by
  induction xs with
  | nil => exact Or.inl rfl
  | cons x xs ih =>
    by_cases hx : test x
    · simp [scan,hx]
    · simpa only [scan,List.foldr_cons,ite_eq_right hx,List.mem_cons] using
        ih.imp_right (fun h => Or.inr h)

theorem pick_mem {m : ℕ} (T : Fin m → Trial) (test : Trial → Prop) (hm : 0 < m) :
    ∃ i, T i = pick T test := by
  rcases scan_origin test (List.ofFn T) (fallback T) with eq|mem
  · exact ⟨⟨0,hm⟩,eq.trans (dite_eq_left hm) |>.symm⟩
  · exact List.mem_ofFn.mp mem

theorem Secant.take_exact (M : Key) (U D : Image17) {m : ℕ} (T : Fin m → Trial)
    (hm : 0 < m) (ok : Secant.Valid M D (Secant.take M U D T))
    (u v : Column) (line : ∀ l, (T l).2 = u + point Base (T l).1 • v) :
    (Secant.take M U D T).value = v := by
  let p := Secant.take M U D T
  obtain ⟨i,hi⟩ : ∃ i, T i = p.1 :=
    pick_mem T (Opens norm64 M U D Base (2^14)) hm
  obtain ⟨j,hj⟩ : ∃ j, T j = p.2 :=
    pick_mem T (fun x => Opens norm64 M U D Base (2^14) x ∧ x.1 ≠ p.1.1) hm
  have ha := line i
  have hb := line j
  rw [hi] at ha
  rw [hj] at hb
  have e : p.dy = p.dx • v := by
    rw [Secant.dy,hb,ha,add_sub_add_left_eq_sub,← sub_smul]
    rfl
  exact (congrArg (p.dx⁻¹ • ·) e).trans (inv_smul_smul₀ ok.nonzero v)

namespace Assignment

variable {X I J : Type} {allowed : X → Prop} {P : X → (J → Column) → I → Base}
  (a : Assignment allowed P) (b : Blinders J) (deg : ∀ x, Along (P x))
  (enc : Encoding X I) (ω : SampleSpace J) {m : ℕ} (T : Fin m → Coins)

theorem recovered (enough : Enough (kept enc allowed P (a.prove b deg enc) ω) T) :
    readTables (a.prove b deg enc) ω T = a.W := by
  let A := a.prove b deg enc
  obtain ⟨i,hi⟩ := enough
  have hm : 0 < m := by
    by_contra! h
    obtain rfl := Nat.eq_zero_of_le_zero h
    simp [values] at hi
  funext j
  let S := openings A ω T j
  let test := Secant.Valid ω.1 (witnessTag (A ω).1 j)
  have ok := useful enc allowed P A ω T i hi j
  have mem : picked A ω T j ∈ (List.finRange 9).map S :=
    scan_mem (test := test) 0 ⟨_,List.mem_map.mpr ⟨i,List.mem_finRange _,rfl⟩,ok⟩
  obtain ⟨l,_,eq⟩ := List.mem_map.mp mem
  have valid := Secant.choose_valid ω.1 _ S i ok
  change test (picked A ω T j) at valid
  change (picked A ω T j).value = _
  rw [← eq] at valid ⊢
  refine Secant.take_exact ω.1 _ _ (series T (responses A ω T) l j) hm valid (b.mask l j) (a.W j) ?_
  intro r
  simp only [series,responses,A,rerun,patch,prove,Function.update_self,read_write_responses,answer,
    Pi.add_apply,Pi.smul_apply]

end Assignment
end ProtogaLattice.RoK.Batch
