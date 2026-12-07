import ProtogaLattice.Implementation.Circuits.Gadgets.KaratsubaBasis

/-!
# Witness construction in Karatsuba coordinates
-/

namespace ProtogaLattice.Exec.Circuit.KaratsubaBasis
open Fin.CommRing
variable {q : ℕ} [NeZero q]

def coherent (g : Groups) : Op q → Prop
  | .row _ => True
  | .witness start n recipe => ∀ i b k, g.atCol i = some (b,k) → start ≤ i ∧ i < start+n →
      (∀ j : Fin 3, start ≤ b+j.val ∧ b+j.val < start+n) ∧ ∃ f, recipe = .exprs f

theorem backEnc (g : Groups) (r : Fin q) (z : Env q) :
    change g (backward r) (change g (forward r) z) = z :=
  change_inverts g _ _ (fun x => (roundtrip r x).1) z

theorem evalMap (g : Groups) (r : Fin q) (e : Expr q) (z : Env q) :
    (subExpr (decodeForms g r) e).eval (change g (forward r) z) = e.eval z := by
  rw [subExpr_eval]
  apply congrArg (Expr.eval e)
  funext i
  rw [decodeForms_eval, backEnc]

theorem recipeMap (g : Groups) (r : Fin q) (p : Recipe q) (z : Env q) (i : ℕ) :
    (subRecipe (decodeForms g r) p).values (change g (forward r) z) i = p.values z i := by
  rw [subRecipe_eval,backEnc]

theorem fill_op (g : Groups) (r : Fin q) (o : Op q) (z : Env q) (hc : coherent g o) :
    (rewriteOp g r o).fill (change g (forward r) z) = change g (forward r) (o.fill z) := by
  cases o with
  | row R => rfl
  | witness st n rec =>
    funext i
    cases hcol : g.atCol i with
    | none =>
      by_cases hi : st ≤ i ∧ i < st+n
      · have hs : st+(i-st) = i := by omega
        cases rec with
        | exprs f =>
          simp only [rewriteOp,subRecipe,Op.fill,ite_eq_left hi,change,hcol,hs,Recipe.values_exprs]
          exact evalMap g r _ z
        | perm P xs =>
          simp only [rewriteOp,subRecipe,Op.fill,ite_eq_left hi,change,hcol]
          exact recipeMap g r (.perm P xs) z _
      · cases rec <;> simp only [rewriteOp,subRecipe,Op.fill,ite_eq_right hi,change,hcol]
    | some site =>
      rcases site with ⟨b,k⟩
      have align := g.aligned hcol
      by_cases hi : st ≤ i ∧ i < st+n
      · obtain ⟨each,⟨f,rfl⟩⟩ := hc i b k hcol hi
        have hs : st+(i-st)=i := by omega
        simp only [rewriteOp,subRecipe,Op.fill,ite_eq_left hi,Recipe.values_exprs,hs,hcol,forwardExpr_eval]
        conv_rhs => unfold change; rw [hcol]
        simp only [each,and_self,ite_true,evalMap]
      · have nohit (j : Fin 3) : ¬ (st ≤ b+j.val ∧ b+j.val < st+n) := by
          intro hj
          obtain ⟨each,_⟩ := hc _ b j (g.block hcol j) hj
          exact hi (align ▸ each k)
        cases rec <;> simp only [rewriteOp,subRecipe,Op.fill,ite_eq_right hi,change,hcol,nohit,ite_false]

theorem fill_ops (g : Groups) (r : Fin q) (ops : List (Op q)) (z : Env q) (hc : ∀ o ∈ ops, coherent g o) :
    fill (ops.map (rewriteOp g r)) (change g (forward r) z) = change g (forward r) (fill ops z) := by
  induction ops generalizing z with
  | nil => rfl
  | cons o os ih =>
    change fill (os.map _) ((rewriteOp g r o).fill (change g (forward r) z)) =
      change g (forward r) (fill os (o.fill z))
    rw [fill_op g r o z (hc o (by simp)), ih _ (fun o ho => hc o (List.mem_cons_of_mem _ ho))]
def isExpr : Recipe q → Bool
  | .exprs _ => true
  | .perm _ _ => false

def checkOp (g : Groups) : Op q → Bool
  | .row _ => true
  | .witness st n p =>
    (List.range n).all fun j =>
      match g.atCol (st+j) with
      | none => true
      | some (b,_) => decide (st ≤ b ∧ b+3 ≤ st+n) && isExpr p

theorem checkOp_sound (g : Groups) (o : Op q) (ok : checkOp g o = true) : coherent g o := by
  cases o with
  | row R => trivial
  | witness st n p =>
    intro i b k hcol hi
    have hj : i-st ∈ List.range n := List.mem_range.mpr (by omega)
    obtain hc := List.all_eq_true.mp ok _ hj
    rw [show st+(i-st)=i by omega,hcol] at hc
    change decide (st ≤ b ∧ b+3 ≤ st+n) && isExpr p = true at hc
    obtain ⟨bounds,he⟩ := Bool.and_eq_true_iff.mp hc
    have hb := of_decide_eq_true bounds
    refine ⟨fun j => ⟨by omega, by have := j.isLt; omega⟩,?_⟩
    cases p with
    | exprs f => exact ⟨f,rfl⟩
    | perm P xs => contradiction

def checked (input : ℕ) (ops : List (Op q)) : Groups :=
  let g := ofOps input (input+width ops) ops
  if ops.all (checkOp g) then g else fromLookup fun _ => none

theorem checked_coherent (input : ℕ) (ops : List (Op q)) (o : Op q) (ho : o ∈ ops) :
    coherent (checked input ops) o := by
  unfold checked
  dsimp only
  split
  · rename_i h
    exact checkOp_sound _ _ (List.all_eq_true.mp h _ ho)
  · cases o with
    | row R => trivial
    | witness st n p =>
      intro i b k hcol _
      simp [fromLookup,validated] at hcol

def encodedOps (input : ℕ) (r : Fin q) (ops : List (Op q)) : List (Op q) :=
  ops.map (rewriteOp (checked input ops) r)

theorem encodedFill (input : ℕ) (r : Fin q) (ops : List (Op q)) (z : Env q) :
    let g := checked input ops
    fill (encodedOps input r ops) (change g (forward r) z) = change g (forward r) (fill ops z) :=
  fill_ops _ _ _ _ (checked_coherent input ops)

theorem encodedRows (input : ℕ) (r : Fin q) (ops : List (Op q)) (z : Env q) :
    let g := checked input ops
    RowsHold (change g (forward r) z) (rows (encodedOps input r ops)) ↔ RowsHold z (rows ops) :=
  circuit_iff _ _ _ _

theorem checked_outside (input : ℕ) (ops : List (Op q)) {i : ℕ}
    (hi : i < input ∨ input + width ops ≤ i) : (checked input ops).atCol i = none := by
  unfold checked
  dsimp only
  split
  · exact ofOps_outside _ _ _ _ hi
  · rfl

theorem change_outside (input : ℕ) (ops : List (Op q)) {i : ℕ}
    (hi : i < input ∨ input + width ops ≤ i) (T : (Fin 3 → Fin q) → Fin 3 → Fin q) (z : Env q) :
    change (checked input ops) T z i = z i := by
  simp only [change, checked_outside input ops hi]

theorem change_congr (input n : ℕ) (ops : List (Op q)) (hn : input + width ops ≤ n)
    (T : (Fin 3 → Fin q) → Fin 3 → Fin q) {z w : Env q} (h : ∀ i < n, z i = w i) :
    ∀ i < n, change (checked input ops) T z i = change (checked input ops) T w i := by
  intro i hi
  unfold change
  split
  · exact h i hi
  · rename_i s k hc
    congr 1
    funext j
    apply h
    by_contra! hj
    have hb := (checked input ops).block hc j
    rw [checked_outside input ops (Or.inr (hn.trans hj))] at hb
    contradiction

theorem encoded_depends {input : ℕ} (r : Fin q) (ops : List (Op q))
    (hd : ∀ row ∈ rows ops, row.DependsBelow (input + width ops)) :
    ∀ row ∈ rows (encodedOps input r ops), row.DependsBelow (input + width ops) := by
  unfold encodedOps
  rw [rewriteRows]
  intro row hr
  obtain ⟨old, ho, rfl⟩ := List.mem_map.mp hr
  have term (f : Lin q) (hf : f.DependsBelow (input + width ops)) :
      (sub (decodeForms (checked input ops) r) f).DependsBelow (input + width ops) := by
    intro a b hab
    simp only [sub_eval, decodeForms_eval]
    exact hf _ _ (change_congr _ _ _ le_rfl _ hab)
  have hold := hd old ho
  unfold Row.DependsBelow at hold
  unfold Row.DependsBelow substituteRow
  exact ⟨term _ hold.1, term _ hold.2.1, term _ hold.2.2.1, term _ hold.2.2.2⟩

end ProtogaLattice.Exec.Circuit.KaratsubaBasis
