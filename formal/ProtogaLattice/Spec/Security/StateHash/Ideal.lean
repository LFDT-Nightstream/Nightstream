import ProtogaLattice.Spec.Security.StateHash.Domains
import ProtogaLattice.Spec.Security.Oracle.Oracle
import ProtogaLattice.Spec.Compression.Game.Game

/-!
# The ideal-function comparison for DR-018 A2

State messages and accumulator messages occupy disjoint domains. A fresh key receives four
uniform field words; a repeated key reuses its stored digest. An output-selected pair is
checked by two more calls to that same oracle.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashIdeal

open RoK Compression Compression.Game
open scoped BigOperators

section Oracle

variable {I D α β : Type} [DecidableEq I] [DecidableEq D] [Fintype D] [Nonempty D]

abbrev Cache (I D : Type) := List (I × D)

def Clean (cache : Cache I D) : Prop :=
  ∀ (a b : I) (y : D), (a,y) ∈ cache → (b,y) ∈ cache → a = b

def seen (cache : Cache I D) : Finset D := (cache.map Prod.snd).toFinset

noncomputable def play (result : α → Cache I D → β) : OracleComp I D α → Cache I D → Game β
  | .pure a, cache => .pure (result a cache)
  | .query key k, cache =>
    match cache.lookup key with
    | some y => play result (k y) cache
    | none => .draw D (seen cache) fun y => play result (k y) ((key,y)::cache)

omit [DecidableEq I] [Fintype D] [Nonempty D] in
theorem clean_cons {cache : Cache I D} (clean : Clean cache) (key : I) {y : D} (fresh : y ∉ seen cache) :
    Clean ((key,y)::cache) := by
  intro a b z h₁ h₂
  rcases List.mem_cons.mp h₁ with left | old₁ <;> rcases List.mem_cons.mp h₂ with right | old₂
  · exact congrArg Prod.fst (left.trans right.symm)
  · cases left
    exact False.elim (fresh (List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,old₂,rfl⟩)))
  · cases right
    exact False.elim (fresh (List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,old₁,rfl⟩)))
  · exact clean _ _ _ old₁ old₂

theorem avoids (A : OracleComp I D α) (result : α → Cache I D → β) (P : β → Prop)
    (safe : ∀ a c, Clean c → P (result a c)) (c : Cache I D) (clean : Clean c) :
    (play result A c).Avoids P := by
  induction A generalizing c with
  | pure a => exact safe a c clean
  | query key k ih =>
    simp only [play]
    split
    · exact ih _ _ clean
    · exact fun y fresh => ih y _ (clean_cons clean key fresh)

noncomputable def charge (size : ℕ) (used remaining : ℕ) : ℝ :=
  remaining * (2*(used : ℝ) + remaining - 1) / (2*(size : ℝ))

theorem charge_succ (size used n : ℕ) :
    charge size used (n+1) = used / (size : ℝ) + charge size (used+1) n := by
  unfold charge
  push_cast
  ring

theorem charge_nonneg (size used n : ℕ) : 0 ≤ charge size used n := by
  cases n with
  | zero => simp [charge]
  | succ n =>
    unfold charge
    push_cast
    exact div_nonneg (mul_nonneg (by positivity) (by linarith [show 0 ≤ (used : ℝ) by positivity])) (by positivity)

theorem cost (A : OracleComp I D α) (q : ℕ) (bounded : A.QueryBound q) (result : α → Cache I D → β)
    (c : Cache I D) (used : ℕ) (len : c.length ≤ used) :
    (play result A c).CostLe (charge (Fintype.card D) used q) := by
  induction bounded generalizing c used with
  | pure a q => exact charge_nonneg _ _ _
  | @query key k q h ih =>
    rw [charge_succ]
    simp only [play]
    split
    · exact (ih _ c (used+1) (by omega)).mono (le_add_of_nonneg_left (by positivity))
    · refine ⟨_,?_,fun y => ih y ((key,y)::c) (used+1) (by simpa using len)⟩
      have count : (seen c).card ≤ used := ((c.map Prod.snd).toFinset_card_le).trans (by simpa using len)
      exact add_le_add_left (div_le_div_of_nonneg_right (by exact_mod_cast count) (by positivity)) _

theorem collision_bound (A : OracleComp I D α) (q : ℕ) (bounded : A.QueryBound q) (s : Strategy (Cache I D)) :
    prob s (play (fun _ c => c) A []) (fun c => ¬ Clean c) ≤ q * ((q : ℝ)-1) / (2 * (Fintype.card D : ℝ)) := by
  have bound := prob_not_le s _ _ _
    (avoids A (fun _ c => c) Clean (fun _ _ h => h) [] (by simp [Clean]))
    (cost A q bounded (fun _ c => c) [] 0 (by simp))
  simpa only [charge,Nat.cast_zero,mul_zero,zero_add] using bound

end Oracle

abbrev Word := Fin Params.v1Modulus
abbrev Message := (Fin 17 → Word) ⊕ (Fin 1978 → Word)
abbrev Digest := Fin 4 → Word
abbrev Pair := {p : SpongePair // p.AtDomainWidth}

def atWidth (n : ℕ) (xs : List Word) (len : xs.length = n) (i : Fin n) : Word :=
  xs.get (Fin.cast len.symm i)

theorem atWidth_list (n : ℕ) (xs : List Word) (len : xs.length = n) :
    List.ofFn (atWidth n xs len) = xs := by
  subst n
  exact List.ofFn_get xs

def key (dom : HashDomain) (xs : List Word) (len : xs.length = dom.words) : Message :=
  match dom with
  | .state => .inl (atWidth 17 xs len)
  | .accumulator => .inr (atWidth 1978 xs len)

def words : Message → List Word := Sum.elim List.ofFn List.ofFn

attribute [local irreducible] List.ofFn atWidth

theorem words_key (dom : HashDomain) (xs : List Word) (h : xs.length = dom.words) :
    words (key dom xs h) = xs := by
  cases dom
  · exact atWidth_list 17 xs h
  · exact atWidth_list 1978 xs h

def left (p : Pair) := key p.val.domain p.val.left p.property.1
def right (p : Pair) := key p.val.domain p.val.right p.property.2

theorem distinct (p : Pair) : left p ≠ right p ↔ p.val.left ≠ p.val.right := by
  apply not_congr
  constructor
  · intro eq
    simpa only [left,right,words_key] using congrArg words eq
  · intro eq
    unfold left right
    congr 1

def checkQueries : Option Pair → OracleComp Message Digest (Option Pair)
  | none => .pure none
  | some p => .query (left p) fun _ => .query (right p) fun _ => .pure (some p)

def Matches (p : Option Pair) (c : Cache Message Digest) : Prop :=
  ∃ pair y, p = some pair ∧ left pair ≠ right pair ∧ (left pair,y) ∈ c ∧ (right pair,y) ∈ c

open Classical in
noncomputable def checked (A : OracleComp Message Digest (Option Pair)) : Game Bool :=
  play (fun p c => decide (Matches p c)) (A.bind checkQueries) []

theorem digest_card : Fintype.card Digest = Params.v1Modulus^4 := by
  unfold Digest Word
  simp only [Fintype.card_fun,Fintype.card_fin]

theorem queried_bound {α : Type} (A : OracleComp Message Digest α) (Q : ℕ) (bounded : A.QueryBound Q)
    (s : Strategy (Cache Message Digest)) :
    prob s (play (fun _ c => c) A []) (fun c => ¬ Clean c) ≤ (Q : ℝ)*(Q-1)/(2*(Params.v1Modulus : ℝ)^4) := by
  simpa only [digest_card,Nat.cast_pow] using collision_bound A Q bounded s

theorem checked_bound (A : OracleComp Message Digest (Option Pair)) (Q : ℕ) (bounded : A.QueryBound Q)
    (s : Strategy Bool) : prob s (checked A) (· = true) ≤
      ((Q : ℝ)+2)*(Q+1)/(2*(Params.v1Modulus : ℝ)^4) := by
  classical
  have room : (A.bind checkQueries).QueryBound (Q+2) := by
    apply bounded.bind (OracleComp.Ensures.of_forall (P := fun _ => True) (fun _ => trivial) A)
    intro p _
    cases p with
    | none => exact .pure _ _
    | some p => exact .query (fun _ => .query fun _ => .pure _ 0)
  have good : (checked A).Avoids (fun b => b = false) := by
    apply avoids
    · intro p c clean
      apply decide_eq_false
      rintro ⟨pair,y,_,ne,a,b⟩
      exact ne (clean _ _ _ a b)
    · simp [Clean]
  have spent : (checked A).CostLe (charge (Fintype.card Digest) 0 (Q+2)) :=
    cost _ _ room _ [] 0 (by simp)
  have bound := prob_not_le s _ _ _ good spent
  simpa [charge,digest_card,show (Q : ℝ)+2-1 = Q+1 by ring] using bound

theorem private_checked_bound {ρ : Type} [Fintype ρ] [Nonempty ρ]
    (A : ρ → OracleComp Message Digest (Option Pair)) (Q : ℕ) (bounded : ∀ r, (A r).QueryBound Q)
    (s : ρ → Strategy Bool) :
    (𝔼 r, prob (s r) (checked (A r)) (· = true)) ≤ ((Q : ℝ)+2)*(Q+1)/(2*(Params.v1Modulus : ℝ)^4) :=
  Finset.expect_le Finset.univ_nonempty (fun r _ => checked_bound (A r) Q (bounded r) (s r))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashIdeal
