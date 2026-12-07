import ProtogaLattice.Foundations.Sumcheck.Tree
import ProtogaLattice.Foundations.Sumcheck.Count
import ProtogaLattice.Proofs.Security.Oracle.Tree

/-!
# A regular subtree of accepted uniform challenge paths

ACK21 Lemma 5 and AFK22 equation (1), using the rejection-count argument of `Proofs.Security.Oracle.Tree`
at every level of a finite challenge tree.
-/

namespace ProtogaLattice.RoK

open Finset Fintype

namespace ChallengeTree

def join {α : Type*} {n : ℕ} (roots : Finset α) (sub : α → ChallengeTree α n) : ChallengeTree α (n+1) :=
  Fin.cases (fun _ => roots) (fun i pre => sub (pre ⟨0,Nat.zero_lt_succ _⟩) i (Fin.tail pre))

theorem join_path {α : Type*} {n : ℕ} (roots : Finset α) (sub : α → ChallengeTree α n)
    (r : Fin (n+1) → α) (h : (join roots sub).IsPath r) : r 0 ∈ roots ∧ (sub (r 0)).IsPath (Fin.tail r) :=
  ⟨h 0,fun i => h i.succ⟩

theorem uniform_subtree {α : Type*} (S : Finset α) (k : ℕ) (fits : k ≤ S.card)
    {n : ℕ} (good : (Fin n → α) → Prop) [DecidablePred good]
    (few : ((piFinset fun _ : Fin n => S).filter fun r => ¬ good r).card < (S.card+1-k)^n) :
    ∃ T : ChallengeTree α n, (∀ i pre, T i pre ⊆ S ∧ (T i pre).card = k) ∧
      ∀ r, T.IsPath r → good r := by
  classical
  induction n with
  | zero =>
    refine ⟨grid S 0,fun i => i.elim0,?_⟩
    intro r _
    by_contra bad
    have mem : r ∈ (piFinset fun _ : Fin 0 => S).filter fun r => ¬ good r :=
      mem_filter.mpr ⟨mem_piFinset.mpr (fun i => i.elim0),bad⟩
    have pos := card_pos.mpr ⟨_,mem⟩
    simp only [pow_zero] at few
    omega
  | succ n ih =>
    let rejects (a : α) := ((piFinset fun _ : Fin n => S).filter fun r => ¬ good (Fin.cons a r)).card
    have bound : ∑ a ∈ S, rejects a < (S.card+1-k) * (S.card+1-k)^n := by
      rw [card_filter_piFinset_succ,pow_succ,mul_comm] at few
      exact few
    have eligible := le_card_filter_lt_of_sum_lt S rejects k _ bound
    obtain ⟨roots,allowed,size⟩ := exists_subset_card_eq eligible
    obtain ⟨defaultSet,subD,cardD⟩ := exists_subset_card_eq fits
    have chooseSub (a : α) : ∃ T : ChallengeTree α n,
        (∀ i pre, T i pre ⊆ S ∧ (T i pre).card = k) ∧
        (a ∈ roots → ∀ r, T.IsPath r → good (Fin.cons a r)) := by
      by_cases ha : a ∈ roots
      · obtain ⟨T,ok,pass⟩ := ih (fun r => good (Fin.cons a r)) (mem_filter.mp (allowed ha)).2
        exact ⟨T,ok,fun _ => pass⟩
      · exact ⟨grid defaultSet n,fun _ _ => ⟨subD,cardD⟩,fun h => False.elim (ha h)⟩
    choose sub valid pass using chooseSub
    refine ⟨join roots sub,?_,?_⟩
    · intro i
      refine Fin.cases (fun _ => ⟨fun a ha => (mem_filter.mp (allowed ha)).1,size⟩) ?_ i
      exact fun j pre => valid _ j (Fin.tail pre)
    · intro r h
      obtain ⟨hr,hs⟩ := join_path roots sub r h
      exact Fin.cons_self_tail r ▸ pass _ hr _ hs

end ChallengeTree
end ProtogaLattice.RoK

namespace ProtogaLattice.RoK.ChallengeTree

open Finset
variable {α : Type*}

def consEmbedding {n : ℕ} : (Σ _ : α, Fin n → α) ↪ (Fin (n+1) → α) where
  toFun p := Fin.cons p.1 p.2
  inj' := by
    rintro ⟨a,r⟩ ⟨b,s⟩ eqn
    have h := congrFun eqn 0
    simp only [Fin.cons_zero] at h
    cases h
    exact congrArg (Sigma.mk a) (by simpa only [Fin.tail_cons] using congrArg Fin.tail eqn)

noncomputable def allPaths : {n : ℕ} → ChallengeTree α n → Finset (Fin n → α)
  | 0,_ => {Fin.elim0}
  | _+1,T => (T.root.sigma fun a => allPaths (T.tail a)).map consEmbedding

theorem mem_allPaths {n} (T : ChallengeTree α n) (r : Fin n → α) : r ∈ allPaths T ↔ T.IsPath r := by
  induction n with
  | zero =>
    have eqn : r = Fin.elim0 := Subsingleton.elim _ _
    simp [allPaths,eqn,IsPath]
  | succ n ih =>
    rw [allPaths,mem_map]
    constructor
    · rintro ⟨⟨a,s⟩,hs,m⟩
      change Fin.cons a s = r at m
      subst r
      rw [isPath_cons]
      obtain ⟨ha,hs⟩ := mem_sigma.mp hs
      exact ⟨ha,(ih ..).mp hs⟩
    · intro h
      have join := (isPath_cons (T := T) (a := r 0) (r := Fin.tail r)).mp (Fin.cons_self_tail r ▸ h)
      exact ⟨⟨r 0,Fin.tail r⟩,mem_sigma.mpr ⟨join.1,(ih ..).mpr join.2⟩,Fin.cons_self_tail r⟩

theorem allPaths_card {n} (T : ChallengeTree α n) (m : ℕ) (sizes : ∀ i pre, (T i pre).card = m) :
    (allPaths T).card = m^n := by
  induction n with
  | zero => simp [allPaths]
  | succ n ih =>
    simp only [allPaths,card_map,card_sigma]
    have h (a : α) : (allPaths (T.tail a)).card = m^n := ih _ fun i _ => sizes i.succ _
    simp only [h,sum_const,smul_eq_mul]
    rw [show T.root.card = m from sizes 0 _,pow_succ,Nat.mul_comm]

end ProtogaLattice.RoK.ChallengeTree
