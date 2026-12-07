import ProtogaLattice.Proofs.Compression.Akita.Terminal.Openings.Uniform
import ProtogaLattice.Proofs.Security.Oracle.ChallengeSubtree

/-!
# Terminal tensor extraction above the uniform density threshold

Akita Lemma 10.28 (ePrint 2026/1983) and ACK21 Lemma 5. Eligibility uses actual checked
coordinate forks with a fixed incoming statement, strategy and commitment. It counts possible
challenge tuples without estimating the cost of finding their replies.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalDensity

open CompressedArgument AkitaTerminalCheck AkitaTerminalColumns AkitaTerminalInterpolation
open AkitaRecursiveExtension AkitaScalarTree AkitaTerminalSources AkitaTerminalPacking
open AkitaTerminalUniform AkitaTensorSources RoK Finset Fintype

attribute [local instance] Circuit.fact_nonSquare_v1

theorem forest (S : Finset E) (fits : 3 ≤ S.card) (good : E → (Fin 16 → E) → Prop)
    (few : letI := Classical.decPred (fun p : E × (Fin 16 → E) => ¬good p.1 p.2)
       ((S ×ˢ paths S).filter fun p => ¬good p.1 p.2).card < (S.card-1)*(S.card-2)^16) :
    ∃ (eta : Bool → E) (T : Bool → ChallengeTree E 16), eta false ≠ eta true ∧
      (∀ k, eta k ∈ S) ∧ (∀ k i pre, T k i pre ⊆ S ∧ (T k i pre).card = 3) ∧
      (∀ k r, (T k).IsPath r → good (eta k) r) := by
  classical
  let reject := fun e => ((paths S).filter fun r => ¬good e r).card
  have small : ∑ e ∈ S, reject e < (S.card+1-2)*(S.card-2)^16 := by
    rw [card_filter_product] at few
    rw [show S.card+1-2 = S.card-1 by omega]
    convert few using 1
    apply Finset.sum_congr rfl
    intro e _
    apply congrArg Finset.card
    ext r
    simp
  have two := le_card_filter_lt_of_sum_lt S reject 2 _ small
  obtain ⟨lo,hi,low,high,ne⟩ := Finset.one_lt_card_iff.mp (show 1 < (S.filter (fun a => reject a < (S.card-2)^16)).card from two)
  let eta : Bool → E := fun k => if k then hi else lo
  have ok (k : Bool) : eta k ∈ S ∧ reject (eta k) < (S.card-2)^16 := by
    cases k
    · exact mem_filter.mp low
    · exact mem_filter.mp high
  have chooseT (k : Bool) := ChallengeTree.uniform_subtree S 3 fits (good (eta k))
    (by
      rw [show S.card+1-3=S.card-2 by omega]
      convert (ok k).2 using 1
      apply congrArg Finset.card
      ext r
      simp [paths])
  choose T subsets pass using chooseT
  exact ⟨eta,T,ne,fun k => (ok k).1,subsets,pass⟩

structure Fixed where
  tail : Fin 16 → E
  head : E
  a : E
  b : E
  value : E
  tPrefix : Fin 4 → Rows
  tDigest : Bytes
  strategy : E → Strategy 16
  reply : E → (Fin 16 → E) → (Fin 5 → Ring) → Option AkitaTerminalComparison.Child

structure Leaf (f : Fixed) (budget : ℕ) (C : Finset Ring) (eta : E) (r : Fin 16 → E) (leaf : Family) : Prop where
  checked : ∀ k, (leaf k).Checked budget k
  leftReply : ∀ k, let u := (leaf k).left
    f.reply eta r u.reply.challenges = some u
  rightReply : ∀ k, let u := (leaf k).right
    f.reply eta r u.reply.challenges = some u
  allowed : ∀ k i, (leaf k).left.reply.challenges i ∈ C ∧ (leaf k).right.reply.challenges i ∈ C
  shared : Shared leaf
  prefixT : (anchor leaf).pre.tPrefix = f.tPrefix
  tagT : (anchor leaf).pre.tDigest = f.tDigest
  point : (anchor leaf).pre.openingPoint = f.head :: List.ofFn f.tail
  opening : (anchor leaf).entry.opening = f.value
  replay : ∃ v : ScalarReplay, v.ReadFrom (anchor leaf).entry ∧ v.parts 0 = f.a ∧ v.parts 1 = f.b ∧
    v.eta = eta ∧ v.point = List.ofFn r ∧ v.trace.rounds.map (fun t => (t.body,t.challenge)) = steps (f.strategy eta) r

def Eligible (f : Fixed) (budget : ℕ) (C : Finset Ring) (eta : E) (r : Fin 16 → E) : Prop :=
  ∃ leaf, Leaf f budget C eta r leaf

def Extracted (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) : Prop :=
  ∃ (eta : Bool → E) (T : Bool → ChallengeTree E 16) (leaves : Forest T → Family) (base : Forest T) (A : Matrix),
    loadMatrix budget = some A ∧ eta false ≠ eta true ∧ (∀ k, eta k ∈ S) ∧
    (∀ k i pre, T k i pre ⊆ S ∧ (T k i pre).card = 3) ∧
    (∀ l : Forest T, Leaf f budget C (eta l.1) l.2.val (leaves l)) ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      Authenticates (fun k => (leaves base k).block k) f.tail f.head f.a f.b f.value)

theorem checked_fork (f : Fixed) (budget : Nat) (C : Finset Ring) (eta : Bool → E)
    (T : Bool → ChallengeTree E 16) (leaves : Forest T → Family) (ne : eta false ≠ eta true)
    (arity : ∀ k i pre, (T k i pre).card = 3)
    (ok : ∀ l : Forest T, Leaf f budget C (eta l.1) l.2.val (leaves l)) :
    Fork T (fun k => f.strategy (eta k)) leaves f.tail eta f.head f.a f.b f.value := by
  refine ⟨ne,fun l => (ok l).point,fun l => (ok l).opening,?_,?_⟩
  · intro l v read
    obtain ⟨v',read',a,b,_⟩ := (ok l).replay
    cases same_replay read read'
    exact ⟨a,b⟩
  · intro k
    refine ⟨fun i pre => by rw [arity k i pre]; decide,fun p => ?_,fun p => ?_⟩
    · rw [(ok ⟨k,p⟩).point,List.tail_cons]
    · obtain ⟨v,read,a,b,row,point,body⟩ := (ok ⟨k,p⟩).replay
      exact ⟨v,read,row,by rw [ScalarReplay.input,a,b,row],point,body⟩

theorem extraction (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) (fits : 3 ≤ S.card)
    (few : letI := Classical.decPred (fun p : E × (Fin 16 → E) => ¬ Eligible f budget C p.1 p.2)
      ((S ×ˢ paths S).filter fun p => ¬ Eligible f budget C p.1 p.2).card < (S.card-1)*(S.card-2)^16) :
    Extracted f budget S C := by
  classical
  obtain ⟨eta,T,ne,es,sets,pass⟩ := forest S fits (Eligible f budget C) few
  have cert (l : Forest T) := pass l.1 l.2.val l.2.property
  choose leaves ok using cert
  have fork := checked_fork f budget C eta T leaves ne (fun k i pre => (sets k i pre).2) ok
  obtain ⟨r,hr⟩ := ChallengeTree.exists_isPath (T false) (fun i pre => card_pos.mp (by rw [(sets false i pre).2]; decide))
  let base : Forest T := ⟨false,⟨r,hr⟩⟩
  obtain ⟨A,key,h⟩ := AkitaTerminalColumns.verified T _ leaves base _ _ _ _ _ _ budget fork
    (fun l => (ok l).checked) (fun l => (ok l).shared)
    (fun l => (ok l).prefixT.trans (ok base).prefixT.symm)
    (fun l => (ok l).tagT.trans (ok base).tagT.symm)
  exact ⟨eta,T,leaves,base,A,key,ne,es,sets,ok,h⟩

theorem power_gap (d m n : ℕ) :
    (d+m)^(n+1) ≤ d^(n+1) + (n+1)*m*(d+m)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have lower : d^(n+1) ≤ (d+m)^(n+1) := Nat.pow_le_pow_left (by omega) _
    calc
      (d+m)^(n+1+1) = (d+m)^(n+1)*(d+m) := pow_succ _ _
      _ ≤ (d^(n+1)+(n+1)*m*(d+m)^n)*(d+m) := Nat.mul_le_mul_right _ ih
      _ = d^(n+1+1) + d^(n+1)*m + (n+1)*m*(d+m)^(n+1) := by ring
      _ ≤ d^(n+1+1) + (d+m)^(n+1)*m + (n+1)*m*(d+m)^(n+1) := by gcongr
      _ = _ := by ring

theorem threshold (n : ℕ) (fits : 3 ≤ n) :
    n^17 ≤ (n-1)*(n-2)^16 + 33*n^16 := by
  have base : n-2+2 = n := by omega
  have gap := power_gap (n-2) 2 15
  rw [base] at gap
  have small := Nat.pow_le_pow_left (Nat.sub_le n 2) 16
  calc
    n^17 = n*n^16 := by ring
    _ ≤ n*((n-2)^16+32*n^15) := Nat.mul_le_mul_left _ gap
    _ = (n-1)*(n-2)^16 + (n-2)^16 + 32*n^16 := by
      have hn : n-1+1 = n := by omega
      rw [← Nat.add_one_mul,hn]
      ring
    _ ≤ (n-1)*(n-2)^16 + n^16 + 32*n^16 := by gcongr
    _ = _ := by ring

theorem rejection_bound (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) (fits : 3 ≤ S.card)
    (many : letI := Classical.decPred (fun p : E × (Fin 16 → E) => Eligible f budget C p.1 p.2)
      33*S.card^16 < ((S ×ˢ paths S).filter fun p => Eligible f budget C p.1 p.2).card) :
    letI := Classical.decPred (fun p : E × (Fin 16 → E) => ¬ Eligible f budget C p.1 p.2)
    ((S ×ˢ paths S).filter fun p => ¬ Eligible f budget C p.1 p.2).card < (S.card-1)*(S.card-2)^16 := by
  classical
  let yes := (S ×ˢ paths S).filter fun p => Eligible f budget C p.1 p.2
  let no := (S ×ˢ paths S).filter fun p => ¬ Eligible f budget C p.1 p.2
  have all : yes.card + no.card = (S ×ˢ paths S).card := by
    convert card_filter_add_card_filter_not (s := S ×ˢ paths S) (fun p => Eligible f budget C p.1 p.2) using 1
  have yesBound : 33*S.card^16 < yes.card := by
    convert many using 1
  suffices result : no.card < (S.card-1)*(S.card-2)^16 by
    convert result using 1
    apply congrArg Finset.card
    ext p
    simp [no]
  have size : (S ×ˢ paths S).card = S.card^17 := by simp [paths,pow_succ,mul_comm]
  rw [size] at all
  have bound := threshold S.card fits
  omega

theorem dense_extraction (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) (fits : 3 ≤ S.card)
    (many : letI := Classical.decPred (fun p : E × (Fin 16 → E) => Eligible f budget C p.1 p.2)
      33*S.card^16 < ((S ×ˢ paths S).filter fun p => Eligible f budget C p.1 p.2).card) :
    Extracted f budget S C :=
  extraction f budget S C fits (rejection_bound f budget S C fits many)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalDensity
