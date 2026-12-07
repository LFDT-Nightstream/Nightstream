import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.AlphaBlock
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.Work

/-! # Four checked reports from finite-bit retries at one final permutation block -/

namespace ProtogaLattice.Exec.IVC.CheckpointNestedBlock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockSampling CheckpointBlockChosen CheckpointBlockVisit
  CheckpointUnusedSampler CheckpointBlockFamily CheckpointSampledWork CheckpointFinalBlock CheckpointPermutation
  CheckpointAlphaBlock Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

abbrev Coin (slack : ℕ) := Fin (320+slack) → Bool

def padding (b : Block) (h : History) (slack : ℕ) := 320 - drawWidth b h 0 + slack

theorem width_eq (b : Block) (h : History) (room : h.length < Q^5) (slack : ℕ) :
    drawWidth b h (padding b h slack) = 320 + slack := by
  have le := width_bound b h room 0
  unfold padding drawWidth InteractiveGame.sampleWidth at *
  omega

def coinsEquiv (b : Block) (h : History) (room : h.length < Q^5) (slack n : ℕ) :
    Retry.Tape (Coin slack) n ≃ Retry.Tape (BitTrial b h (padding b h slack)) n :=
  Equiv.cast (by rw [BitTrial,width_eq b h room slack])

theorem padBias (b : Block) (h : History) (slack : ℕ) :
    (1:ℝ)/2^padding b h slack ≤ 1/2^slack := by
  apply one_div_le_one_div_of_le (by positivity)
  exact pow_le_pow_right₀ (by norm_num) (by unfold padding; omega)

noncomputable def trial {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (coins : Retry.Tape (Coin slack) n) :=
  let b := key x h p
  let extra := padding b h slack
  attemptRun p f r read n (mapTape (draw b h r extra) n (coinsEquiv b h r slack n coins))

def win {α : Type} (o : Option α) : ℝ := if o.isSome then 1 else 0

noncomputable def branch {α : Type} {x : Block} {h : History}
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (coins : Retry.Tape (Coin slack) n) (w : World) : Option (α × World × α) := by
  classical
  exact if ok : RoK.Agrees w h then do
    let original ← read w
    let child ← (trial ⟨w,ok⟩ f r read slack n coins).1
    pure (original,child)
  else none

theorem win_bind {α β : Type} (original : Option α) (child : Option β) :
    win (do let a ← original; let b ← child; pure (a,b)) = if original.isSome then win child else 0 := by
  cases original <;> cases child <;> rfl

theorem branch_win {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (coins : Retry.Tape (Coin slack) n) :
    win (branch f r read slack n coins p.val) =
      if (read p.val).isSome then win (trial p f r read slack n coins).1 else 0 := by
  simp only [branch,dite_eq_left p.property]
  exact win_bind ..

attribute [local irreducible] available in
theorem finite_loss {α : Type} {x : Block} {h : History} (p₀ : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ) :
    (𝔼 p : Completion h, win (read p.val)) - (loss h.length n + n*(1/2^slack)) ≤
      𝔼 p : Completion h, 𝔼 coins, win (branch f r read slack n coins p.val) := by
  let : Nonempty (Completion h) := ⟨p₀⟩
  let test := fun w => (read w).isSome
  have per (p : Completion h) : win (read p.val) - (𝔼 coins, win (branch f r read slack n coins p.val)) ≤
      fixedMiss f r test n p + n*(1/2^slack) := by
    simp_rw [branch_win]
    cases ok : (read p.val).isSome with
    | false =>
      change _ ≤ (if (read p.val).isSome then _ else 0) + _
      simp only [win,ok,Bool.false_eq_true,ite_false,Finset.expect_const_zero,sub_zero,zero_add]
      positivity
    | true =>
      simp only [ite_true]
      let b := key x h p
      let e := coinsEquiv b h r slack n
      let probe := sampledAttempt p f r read (padding b h slack) n
      have law : (𝔼 coins, win (trial p f r read slack n coins).1) = 𝔼 bits, win (probe bits) :=
        Fintype.expect_equiv e _ _ (fun _ => rfl)
      rw [law]
      have gap := (abs_le.mp (attempt_gap p f r read (padding b h slack) n)).1
      have missing := attempt_miss p f r read ok n
      let : Nonempty (UnusedWords b h) := ⟨⟨finalWords b,original_available (hub_free (p.val x) h r)⟩⟩
      have complement (ys) : (if (attempt p f r read n ys).isNone then (1:ℝ) else 0) = 1 - win (attempt p f r read n ys) := by
        cases attempt p f r read n ys <;> norm_num [win]
      simp_rw [complement] at missing
      rw [expect_sub_distrib,Fintype.expect_const] at missing
      have point := mul_le_mul_of_nonneg_left (padBias b h slack) (Nat.cast_nonneg (α := ℝ) n)
      change -(n*(1/2^(padding b h slack))) ≤ (𝔼 bits,win (probe bits)) - (𝔼 ys,win (attempt p f r read n ys)) at gap
      rw [win,ok,ite_eq_left rfl]
      change _ ≤ fixedMiss f r (fun w => (read w).isSome) n p + _
      linarith
  have avg := expect_le_expect (s := univ) fun p _ => per p
  rw [expect_sub_distrib,expect_add_distrib,Fintype.expect_const] at avg
  have bound := (fixedRetry p₀ f r test n).1
  linarith

theorem swapRoom {h : History} (r : h.length < Q^5) : (swapLog h).length < Q^5 := by simpa [swapLog] using r

noncomputable def tree {α : Type} {x : Block} {h : History} (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (read : World → Option α) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m) (w : World) :=
  let leaves := branch f r read slack n inner
  let flipped := fun u : World => leaves (u.trans exchange.symm)
  branch (fresh_swap h f) (swapRoom r) flipped slack m outer (w.trans exchange)

theorem nested_yield {α : Type} {x : Block} {h : History} (p₀ : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n m : ℕ) :
    (𝔼 p : Completion h, win (read p.val)) -
      ((loss h.length n + n*(1/2^slack)) + (loss h.length m + m*(1/2^slack))) ≤
      𝔼 p : Completion h, 𝔼 inner, 𝔼 outer, win (tree f r read slack n m inner outer p.val) := by
  have lower := finite_loss p₀ f r read slack n
  let e := worldEquiv h
  have higher (inner : Retry.Tape (Coin slack) n) :
      (𝔼 p : Completion h, win (branch f r read slack n inner p.val)) -
          (loss h.length m + m*(1/2^slack)) ≤
        𝔼 p : Completion h, 𝔼 outer, win (tree f r read slack n m inner outer p.val) := by
    let flipped := fun u : World => branch f r read slack n inner (u.trans exchange.symm)
    have out := finite_loss (e p₀) (fresh_swap h f) (swapRoom r) flipped slack m
    have orig (p : Completion h) : flipped (e p).val = branch f r read slack n inner p.val := by
      simp [flipped,e,worldEquiv,Equiv.trans_assoc]
    rw [Fintype.expect_equiv e _ (fun p => win (flipped p.val)) (fun p => congrArg win (orig p).symm),
      Fintype.expect_equiv e (fun p => 𝔼 outer, win (tree f r read slack n m inner outer p.val)) (fun p => 𝔼 outer, win (branch (fresh_swap h f) (swapRoom r) flipped slack m outer p.val))
        (fun _ => rfl)]
    simpa only [swapLog,List.length_map] using out
  have avg := expect_le_expect (s := univ) fun inner _ => higher inner
  rw [expect_sub_distrib,Fintype.expect_const,expect_comm,
    expect_comm (f := fun (inner : Retry.Tape (Coin slack) n) (p : Completion h) => 𝔼 outer, win (tree f r read slack n m inner outer p.val))] at avg
  linarith

theorem finite_work {α : Type} {x : Block} {h : History} (p₀ : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ) :
    (𝔼 p : Completion h, 𝔼 coins, if (read p.val).isSome then ((trial p f r read slack n coins).2 : ℝ) else 0) ≤
      1 + workBias n slack := by
  let : Nonempty (Completion h) := ⟨p₀⟩
  let test := fun w => (read w).isSome
  have per (p : Completion h) :
      (𝔼 coins, if (read p.val).isSome then ((trial p f r read slack n coins).2 : ℝ) else 0) ≤
        fixedRuns f r test n p + workBias n slack := by
    cases ok : (read p.val).isSome with
    | false =>
      change _ ≤ (if (read p.val).isSome then _ else _) + _
      simp only [ok,Bool.false_eq_true,ite_false,Finset.expect_const_zero,zero_add]
      exact workBias_nonneg n slack
    | true =>
      simp only [ite_true]
      let b := key x h p
      let extra := padding b h slack
      have law := Fintype.expect_equiv (coinsEquiv b h r slack n)
        (fun coins => ((trial p f r read slack n coins).2 : ℝ))
        (fun bits => ((attemptRun p f r read n (mapTape (draw b h r extra) n bits)).2 : ℝ))
        (fun _ => rfl)
      rw [law]
      have gap := proposal_cost p f r read extra n
      dsimp only at gap
      rw [attempt_cost p f r read ok] at gap
      have monotone : workBias n extra ≤ workBias n slack := by
        unfold workBias
        exact mul_le_mul_of_nonneg_left (padBias b h slack) (by cases n with
          | zero => simp
          | succ n => simp only [Nat.cast_succ,add_sub_cancel_right]; positivity)
      exact gap.trans (add_le_add (le_refl _) monotone)
  have avg := expect_le_expect (s := univ) fun p _ => per p
  rw [expect_add_distrib,Fintype.expect_const] at avg
  exact avg.trans (add_le_add (fixedRetry p₀ f r test n).2 (le_refl _))


def searchCost {S : Type} (pass : S → Bool) (charge : S → ℕ) : (n : ℕ) → Retry.Tape S n → ℕ
  | 0,_ => 0
  | n+1,(y,ys) => charge y + if pass y then 0 else searchCost pass charge n ys

theorem searchCost_le {S : Type} (pass : S → Bool) (charge : S → ℕ) (M : ℕ) (bound : ∀ y, charge y ≤ M)
    (n : ℕ) (ys : Retry.Tape S n) : searchCost pass charge n ys ≤ M*(Retry.search pass n ys).2 := by
  induction n with
  | zero => simp [searchCost,Retry.search]
  | succ n ih =>
    obtain ⟨y,ys⟩ := ys
    cases k : pass y <;> simp only [searchCost,Retry.search,k,Bool.false_eq_true,ite_false,ite_true,
      Nat.mul_add,Nat.mul_one,Nat.add_zero]
    · simpa only [Nat.add_comm (M*_)] using Nat.add_le_add (bound y) (ih ys)
    · exact bound y

theorem search_calls_le {S : Type} (pass : S → Bool) (n : ℕ) (ys : Retry.Tape S n) :
    (Retry.search pass n ys).2 ≤ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨y,ys⟩ := ys
    cases k : pass y <;> simp only [Retry.search,k,Bool.false_eq_true,ite_false,ite_true]
    · exact Nat.succ_le_succ (ih ys)
    · omega

noncomputable def next {x : Block} {h : History} (p : Completion h) (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (y : UnusedWords (key x h p) h) : World :=
  let e := bins x (key x h p) h f (hub_free (p.val x) h r)
  (e ((e.symm (own x h p r)).1,y)).val

noncomputable def trialTape {x : Block} {h : History} (p : Completion h) (r : h.length < Q^5)
    (slack n : ℕ) (coins : Retry.Tape (Coin slack) n) :=
  let b := key x h p
  mapTape (draw b h r (padding b h slack)) n (coinsEquiv b h r slack n coins)

theorem trial_count {α : Type} {x : Block} {h : History} (p : Completion h) (f : x ∉ h.map Prod.fst)
    (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ) (coins : Retry.Tape (Coin slack) n) :
    (trial p f r read slack n coins).2 =
      (Retry.search (fun y => (read (next p f r y)).isSome) n (trialTape p r slack n coins)).2 :=
  congrArg Prod.snd (cached_search (next p f r) read _ n _)

open scoped Classical in
noncomputable def leafCalls {α : Type} {x : Block} {h : History}
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (inner : Retry.Tape (Coin slack) n) (w : World) : ℕ :=
  if ok : RoK.Agrees w h then
    1 + if (read w).isSome then (trial ⟨w,ok⟩ f r read slack n inner).2 else 0
  else 0

theorem leaf_le {α : Type} {x : Block} {h : History}
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (inner : Retry.Tape (Coin slack) n) (w : World) : leafCalls f r read slack n inner w ≤ n+1 := by
  unfold leafCalls
  split
  · split
    · rw [trial_count,Nat.add_comm]
      exact Nat.succ_le_succ (search_calls_le ..)
    · omega
  · omega

noncomputable def treeCalls {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m) : ℕ :=
  let leaf := branch f r read slack n inner
  let count := leafCalls f r read slack n inner
  let q := worldEquiv h p
  let original := count p.val
  if (leaf p.val).isSome then
    let proposal := fun y => (next q (fresh_swap h f) (swapRoom r) y).trans exchange.symm
    original + searchCost (fun y => (leaf (proposal y)).isSome) (fun y => count (proposal y)) m (trialTape q (swapRoom r) slack m outer)
  else original

theorem nested_calls {α : Type} {x : Block} {h : History} (p₀ : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n m : ℕ) :
    (𝔼 p : Completion h, 𝔼 inner, 𝔼 outer, ((treeCalls p f r read slack n m inner outer) : ℝ)) ≤
      1 + (1 + workBias n slack) + (n+1)*(1+workBias m slack) := by
  let : Nonempty (Completion h) := ⟨p₀⟩
  let innerCost (p : Completion h) (i : Retry.Tape (Coin slack) n) :=
    if (read p.val).isSome then ((trial p f r read slack n i).2 : ℝ) else 0
  let leaf (i : Retry.Tape (Coin slack) n) := branch f r read slack n i
  let flipped i (w : World) := leaf i (w.trans exchange.symm)
  let e := worldEquiv h
  let outerCost (p : Completion h) (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) :=
    if (leaf i p.val).isSome then ((trial (e p) (fresh_swap h f) (swapRoom r) (flipped i) slack m o).2 : ℝ) else 0
  have per (p : Completion h) i o : (treeCalls p f r read slack n m i o : ℝ) ≤
      1 + innerCost p i + (n+1)*outerCost p i o := by
    have original : (leafCalls f r read slack n i p.val : ℝ) = 1 + innerCost p i := by
      simp only [leafCalls,dite_eq_left p.property,Nat.cast_add,Nat.cast_one,innerCost]
      split <;> rfl
    unfold treeCalls outerCost
    dsimp only
    split
    next ok =>
      rw [Nat.cast_add,original,trial_count]
      apply add_le_add (le_refl _)
      have charged := searchCost_le
        (fun y => (flipped i (next (e p) (fresh_swap h f) (swapRoom r) y)).isSome)
        (fun y => leafCalls f r read slack n i ((next (e p) (fresh_swap h f) (swapRoom r) y).trans exchange.symm))
        (n+1) (fun _ => leaf_le ..) m (trialTape (e p) (swapRoom r) slack m o)
      exact_mod_cast charged
    next no =>
      rw [mul_zero,add_zero,original]
  have outer (i : Retry.Tape (Coin slack) n) :
      (𝔼 p : Completion h, 𝔼 o, outerCost p i o) ≤ 1+workBias m slack := by
    let test := flipped i
    let stat (q : Completion (swapLog h)) := 𝔼 o, if (test q.val).isSome then
      ((trial q (fresh_swap h f) (swapRoom r) test slack m o).2 : ℝ) else 0
    have back (p : Completion h) : test (e p).val = leaf i p.val := by
      simp [test,flipped,e,worldEquiv,Equiv.trans_assoc]
    rw [Fintype.expect_equiv e (fun p => 𝔼 o, outerCost p i o) stat (fun p => by simp only [outerCost,stat,back]; rfl)]
    exact finite_work (e p₀) (fresh_swap h f) (swapRoom r) test slack m
  have avg := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun i _ =>
    expect_le_expect (s := univ) (fun o _ => per p i o)))
  simp_rw [expect_add_distrib,Fintype.expect_const,←mul_expect] at avg
  have outerAvg := expect_le (univ_nonempty (α := Retry.Tape (Coin slack) n)) (fun i _ => outer i)
  rw [expect_comm] at outerAvg
  have innerAvg := finite_work p₀ f r read slack n
  exact avg.trans (add_le_add (add_le_add (le_refl 1) innerAvg) (mul_le_mul_of_nonneg_left outerAvg (by positivity)))


structure PairEvidence {α : Type} (h : History) (x : Block) (read : World → Option α)
    (p q : World) (a b : α) : Prop where
  original : read p = some a
  alternate : read q = some b
  original_agrees : RoK.Agrees p h
  alternate_agrees : RoK.Agrees q h
  same_alpha : alphaWords (q x) = alphaWords (p x)
  distinct_c : CheckpointFinalEntry.decode (finalWords (q x)) ≠ CheckpointFinalEntry.decode (finalWords (p x))

theorem branch_parts {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (coins : Retry.Tape (Coin slack) n) (a : α) (q : World) (b : α)
    (hit : branch f r read slack n coins p.val = some (a,q,b)) :
    read p.val = some a ∧ attempt p f r read n (trialTape p r slack n coins) = some (q,b) := by
  simp only [branch,dite_eq_left p.property] at hit
  cases original : read p.val with
  | none => simp [original] at hit
  | some v =>
    cases other : (trial p f r read slack n coins).1 with
    | none => simp [original,other] at hit
    | some out =>
      have both : (v,out) = (a,(q,b)) := Option.some.inj (by simpa [original,other] using hit)
      exact ⟨congrArg some (congrArg Prod.fst both), other.trans (congrArg some (congrArg Prod.snd both))⟩

theorem branch_result {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n : ℕ)
    (coins : Retry.Tape (Coin slack) n) (a : α) (q : World) (b : α)
    (hit : branch f r read slack n coins p.val = some (a,q,b)) :
    PairEvidence h x read p.val q a b := by
  obtain ⟨original,child⟩ := branch_parts p f r read slack n coins a q b hit
  obtain ⟨other,agree,same,diff⟩ := attempt_result p f r read n _ q b child
  exact ⟨original,other,p.property,agree,same,diff⟩

theorem tree_result {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Q^5) (read : World → Option α) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m)
    (a : α) (u : World) (b : α) (w : World) (c : α) (v : World) (d : α)
    (hit : tree f r read slack n m inner outer p.val = some ((a,u,b),w,(c,v,d))) :
    let q := w.trans exchange.symm
    PairEvidence h x read p.val u a b ∧ PairEvidence h x read q v c d ∧
      finalWords (q x) = finalWords (p.val x) ∧
      CheckpointFinalEntry.decode (alphaWords (q x)) ≠ CheckpointFinalEntry.decode (alphaWords (p.val x)) := by
  intro q
  let leaf := branch f r read slack n inner
  let test := fun z : World => leaf (z.trans exchange.symm)
  obtain ⟨first,second⟩ := branch_parts (worldEquiv h p) (fresh_swap h f) (swapRoom r) test slack m
    outer (a,u,b) w (c,v,d) hit
  change leaf ((p.val.trans exchange).trans exchange.symm) = some (a,u,b) at first
  simp only [Equiv.trans_assoc,Equiv.self_trans_symm,Equiv.trans_refl] at first
  obtain ⟨other,agree,same,diff⟩ := slot_result p f r leaf m _ w (c,v,d) second
  exact ⟨branch_result p f r read slack n inner a u b first,
    branch_result ⟨q,agree⟩ f r read slack n inner c v d other,same,diff⟩

end ProtogaLattice.Exec.IVC.CheckpointNestedBlock
