import ProtogaLattice.Proofs.Folding.DigitReset.Rebase

/-! # Adaptive cancellation bound for independent folding challenges -/

namespace ProtogaLattice.Research.SingleWarp.Adaptive

open Function Finset Classical
variable {F : Type} [Field F] {d r : ℕ}
abbrev V (F : Type) (d : ℕ) := Fin d → F
def blend (x : F) (u w : V F d) := (1-x) • u + x • w
def Cancel (x : F) (u w : V F d) := blend x u w = 0 ∧ (u ≠ 0 ∨ w ≠ 0)

theorem unique {x y : F} {a b : V F d} (hx : Cancel x a b) (hy : Cancel y a b) : x = y := by
  by_contra ne
  have h : (x-y) • (b-a) = 0 := by
    rw [smul_sub,sub_smul,sub_smul]
    have ex := hx.1
    have ey := hy.1
    simp only [blend,sub_smul,one_smul] at ex ey
    linear_combination (norm := abel) ex - ey
  have eq : b = a := sub_eq_zero.mp ((smul_eq_zero.mp h).resolve_left (sub_ne_zero.mpr ne))
  have ha := hx.1
  rw [blend,eq,← add_smul,sub_add_cancel,one_smul] at ha
  exact hx.2.elim (fun e => e ha) (fun e => e (eq.trans ha))

def total : List (F × V F d) → V F d
  | [] => 0
  | (x,u)::rs => blend x u (total rs)

theorem locate (rs : List (F × V F d)) (ok : total rs = 0)
    (wrong : ∃ z ∈ rs, z.2 ≠ 0) :
    ∃ i : Fin rs.length, Cancel rs[i].1 rs[i].2 (total (rs.drop (i.val+1))) := by
  induction rs with
  | nil => simp at wrong
  | cons head rs ih =>
    obtain ⟨x,u⟩ := head
    by_cases g : u ≠ 0 ∨ total rs ≠ 0
    · exact ⟨⟨0,by simp⟩,ok,g⟩
    push Not at g
    obtain ⟨z,hz,bad⟩ := wrong
    have m : z ∈ rs := (List.mem_cons.mp hz).resolve_left (fun e => bad (e ▸ g.1))
    obtain ⟨i,h⟩ := ih g.2 ⟨z,m,bad⟩
    exact ⟨i.succ,by simpa using h⟩

variable [Fintype F]
abbrev Tape (r : ℕ) (F : Type) := Fin r → F

omit [Field F] in
theorem slice (event : Tape r F → Prop) (i : Fin r)
    (sparse : ∀ t x y, event (update t i x) → event (update t i y) → x=y) :
    #{t | event t} * Fintype.card F ≤ Fintype.card (Tape r F) := by
  let src := {t ∈ (univ : Finset (Tape r F)) | event t} ×ˢ (univ : Finset F)
  let swap (p : Tape r F × F) := update p.1 i p.2
  have inj : Set.InjOn swap ↑src := by
    rintro ⟨u,x⟩ hu ⟨v,y⟩ hv he
    have h : update u i x = update v i y := he
    have a := (mem_filter.mp (mem_product.mp hu).1).2
    have b := (mem_filter.mp (mem_product.mp hv).1).2
    have k := sparse (update u i x) (u i) (v i) (by simpa using a) (by rw [h]; simpa using b)
    have h₁ : u=v := by
      have same := congrArg (fun t => update t i (u i)) h
      simpa using (show update (update u i x) i (u i) = update (update v i y) i (v i) from
        same.trans (by rw [k]))
    have h₂ : x=y := by simpa using congrFun h i
    exact Prod.ext h₁ h₂
  have bound := card_le_card_of_injOn swap (fun _ _ => mem_univ _) inj
  simpa [src] using bound

def steps (fresh : Tape r F → Fin r → V F d) (t : Tape r F) :=
  List.ofFn fun i => (t i, fresh t i)
def prior (fresh : Tape r F → Fin r → V F d) (t : Tape r F) (i : Fin r) :=
  total ((steps fresh t).drop (i.val+1))

theorem adaptive (fresh : Tape r F → Fin r → V F d)
    (fixed : ∀ t i x, fresh (update t i x) i = fresh t i ∧ prior fresh (update t i x) i = prior fresh t i) :
    #{t | total (steps fresh t) = 0 ∧ ∃ z ∈ steps fresh t, z.2 ≠ 0} * Fintype.card F ≤
    r * Fintype.card (Tape r F) := by
  let loss (i : Fin r) (t : Tape r F) := Cancel (t i) (fresh t i) (prior fresh t i)
  let events (i : Fin r) : Finset (Tape r F) := {t ∈ (univ : Finset (Tape r F)) | loss i t}
  have bound (i : Fin r) : #(events i) * Fintype.card F ≤ Fintype.card (Tape r F) := by
    apply slice (loss i) i
    intro t x y hx hy
    simp only [loss,update_self,(fixed t i x).1,(fixed t i y).1,(fixed t i x).2,(fixed t i y).2] at hx hy
    exact unique hx hy
  have incl : {t ∈ (univ : Finset (Tape r F)) | total (steps fresh t) = 0 ∧ ∃ z ∈ steps fresh t, z.2 ≠ 0} ⊆ univ.biUnion events := by
    intro t ht
    obtain ⟨_,ok,bad⟩ := mem_filter.mp ht
    obtain ⟨i,hi⟩ := locate _ ok bad
    let j : Fin r := ⟨i.val,by simpa [steps] using i.isLt⟩
    refine mem_biUnion.mpr ⟨j,mem_univ _,mem_filter.mpr ⟨mem_univ _,?_⟩⟩
    have hz : (steps fresh t)[i] = (t j, fresh t j) := by
      change (steps fresh t)[i.val] = _
      simp only [steps,List.getElem_ofFn,j]
    rw [hz] at hi
    exact hi
  refine (Nat.mul_le_mul_right _ ((card_le_card incl).trans card_biUnion_le)).trans ?_
  rw [sum_mul]
  simpa using sum_le_sum (s:=univ) (fun i _ => bound i)

variable {k : ℕ} (A : (Fin k → F) →ₗ[F] (Fin d → F))
    (decoded : Tape r F → Fin r → V F k) (claimed : Tape r F → Fin r → V F d)

def defect (t : Tape r F) (i : Fin r) := A (decoded t i) - claimed t i

omit [Fintype F] in
theorem residuals (t : Tape r F) :
    total (steps (defect A decoded claimed) t) =
      A (total (steps decoded t)) - total (steps claimed t) := by
  have result (indices : List (Fin r)) :
      total (indices.map fun i => (t i,defect A decoded claimed t i)) =
        A (total (indices.map fun i => (t i,decoded t i))) -
          total (indices.map fun i => (t i,claimed t i)) := by
    induction indices with
    | nil => simp [total]
    | cons i is ih =>
      simp only [List.map_cons,total,ih]
      simp only [blend,map_add,map_smul,defect,smul_sub]
      abel
  simpa only [steps,List.ofFn_eq_map] using result (List.finRange r)

theorem accepted_openings (terminal : Tape r F → V F k)
    (fixed : ∀ t i x, defect A decoded claimed (update t i x) i = defect A decoded claimed t i ∧
      prior (defect A decoded claimed) (update t i x) i = prior (defect A decoded claimed) t i) :
    #{t | terminal t = total (steps decoded t) ∧
      A (terminal t) = total (steps claimed t) ∧ ∃ i, A (decoded t i) ≠ claimed t i} *
      Fintype.card F ≤ r * Fintype.card (Tape r F) := by
  refine le_trans (Nat.mul_le_mul_right _ (card_le_card ?_)) (adaptive _ fixed)
  intro t ht
  obtain ⟨inT,bind,valid,i,wrong⟩ := mem_filter.mp ht
  refine mem_filter.mpr ⟨inT, ?_, (t i,defect A decoded claimed t i), ?_, ?_⟩
  · rw [residuals,← bind,valid,sub_self]
  · exact List.mem_ofFn.mpr ⟨i,rfl⟩
  · exact sub_ne_zero.mpr wrong

end ProtogaLattice.Research.SingleWarp.Adaptive
