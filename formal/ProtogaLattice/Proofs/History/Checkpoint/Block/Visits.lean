import ProtogaLattice.Proofs.History.Checkpoint.Block.Visit
import ProtogaLattice.Proofs.Transcript.Duplex.PermutationVisits

/-! # Accumulated retry loss and attempts along the original permutation run -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockVisits
open CheckpointBlockVisit CheckpointPermutation RoK RoK.PermQuery RoK.PermutationVisits Finset Fintype
open scoped BigOperators
local notation "q" => Params.v1Modulus
abbrev History := RoK.PermutationCheckpoint.History Block
abbrev Run (α : Type) := Program Block α
abbrev Accept (α : Type) := Block → (Block → Run α) → History → Equiv.Perm Block → Bool
abbrev Measure (α : Type) := (x : Block) → (Block → Run α) → (h : History) →
  x ∉ h.map Prod.fst → h.length < q^5 → Completion h → ℝ

def descend (h : History) (t : PermQuery Block) (p : Completion h) :
    Completion (reveal t (answer p.val t)::h) := ⟨p.val,agrees_reveal_cons.mpr ⟨p.property,rfl⟩⟩

def afterEquiv (t : PermQuery Block) (h : History) (b : Block) :
    {p : Completion h // answer p.val t = b} ≃ Completion (reveal t b::h) where
  toFun p := ⟨p.val.val,agrees_reveal_cons.mpr ⟨p.val.property,p.property⟩⟩
  invFun p := ⟨⟨p.val,(agrees_reveal_cons.mp p.property).1⟩,(agrees_reveal_cons.mp p.property).2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable def atQuery {α : Type} (measure : Measure α) (t : PermQuery Block)
    (next : Block → Run α) (h : History) (p : Completion h) : ℝ :=
  match t with
  | .inl x => if fresh : x ∉ h.map Prod.fst then
                if room : h.length < q^5 then measure x next h fresh room p else 0
              else 0
  | .inr _ => 0

noncomputable def charges {α : Type} (measure : Measure α) : Run α → (h : History) → Completion h → ℝ
  | .pure _,_,_ => 0
  | .query t k,h,p => atQuery measure t k h p +
    charges measure (k (answer p.val t)) _ (descend h t p)

theorem extend_value {α : Type} (measure : Measure α) (k : Block → Run α) (t : PermQuery Block)
    (h : History) (b : Block) (u : {p : Completion h // answer p.val t = b}) :
    charges measure (k (answer u.val.val t)) _ (descend h t u.val) =
    charges measure (k b) _ (afterEquiv t h b u) := by
  obtain ⟨p,rfl⟩ := u
  rfl

theorem charges_bound {α : Type} (measure : Measure α) (rate : ℝ) (nonneg : 0 ≤ rate)
    (cap : ℕ) (room : cap < q^5)
    (localBound : ∀ x next h (fresh : x ∉ h.map Prod.fst) (fits : h.length < q^5),
      Nonempty (Completion h) → h.length ≤ cap → (𝔼 p, measure x next h fresh fits p) ≤ rate)
    (a : Run α) (h : History) (p₀ : Completion h) (N : ℕ) (bounded : a.QueryBound N)
    (fits : h.length+N ≤ cap) : (𝔼 p, charges measure a h p) ≤ N*rate := by
  let : Nonempty (Completion h) := ⟨p₀⟩
  induction bounded generalizing h with
  | pure a N =>
    simp only [charges,expect_const_zero]
    exact mul_nonneg (Nat.cast_nonneg _) nonneg
  | @query t k N bound ih =>
    have here : (𝔼 p : Completion h, atQuery measure t k h p) ≤ rate := by
      cases t with
      | inr _ => simpa only [atQuery,expect_const_zero] using nonneg
      | inl x =>
        by_cases fresh : x ∉ h.map Prod.fst
        · have small : h.length < q^5 := by omega
          simpa only [atQuery,dite_eq_left fresh,dite_eq_left small] using
            localBound x k h fresh small ⟨p₀⟩ (by omega)
        · simpa only [atQuery,dite_eq_right fresh,expect_const_zero] using nonneg
    have rest : (𝔼 p : Completion h, charges measure (k (answer p.val t)) _ (descend h t p)) ≤ N*rate := by
      apply expect_partition (fun p : Completion h => answer p.val t) _ _
      intro b live
      let e := afterEquiv t h b
      have law := Fintype.expect_equiv e _ _ (extend_value measure k t h b)
      apply law.le.trans
      let v := e (Classical.choice live)
      exact ih b _ v (by simp; omega)
    change (𝔼 p : Completion h, (atQuery measure t k h p + charges measure (k (answer p.val t)) _ (descend h t p))) ≤ _
    rw [expect_add_distrib]
    exact (add_le_add here rest).trans_eq (by push_cast; ring)

noncomputable def miss {α : Type} (accept : Accept α) (n : ℕ) : Measure α :=
  fun x next h fresh fits => fixedMiss fresh fits (accept x next h) n

noncomputable def reruns {α : Type} (accept : Accept α) (n : ℕ) : Measure α :=
  fun x next h fresh fits => fixedRuns fresh fits (accept x next h) n

theorem loss_mono {m d : ℕ} (le : m ≤ d) (room : d < q^5) (n : ℕ) : loss m n ≤ loss d n := by
  unfold loss
  apply add_le_add le_rfl
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast Nat.sub_pos_of_lt room)
  exact_mod_cast Nat.sub_le_sub_left le (q^5)

theorem visit_retry {α : Type} (accept : Accept α) (a : Run α) (N n : ℕ) (bounded : a.QueryBound N)
    (room : N < q^5) :
    (𝔼 p : Completion [], charges (miss accept n) a [] p) ≤ N * loss N n ∧
    (𝔼 p : Completion [], charges (reruns accept n) a [] p) ≤ N := by
  let p₀ : Completion [] := ⟨Equiv.refl _, by simp [Agrees]⟩
  have err : 0 ≤ loss N n := by unfold loss; positivity
  constructor
  · apply charges_bound (miss accept n) (loss N n) err N room _ a [] p₀ N bounded (by simp)
    intro x next h fresh fits live le
    exact (fixedRetry (Classical.choice live) fresh fits (accept x next h) n).1.trans (loss_mono le room n)
  · simpa only [mul_one] using charges_bound (reruns accept n) 1 zero_le_one N room
      (fun x next h fresh fits live _ => (fixedRetry (Classical.choice live) fresh fits (accept x next h) n).2)
      a [] p₀ N bounded (by simp)

end ProtogaLattice.Exec.IVC.CheckpointBlockVisits
