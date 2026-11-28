import NightstreamFPrime.Export.BoundedDepth.PublicMemoryWork

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.MemoryReadLimit

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.Nebula NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open PublicMemoryWork
open scoped BigOperators NightstreamFPrime.Spec.FieldExtensionRing
open Classical

variable {P A X : Type}

def limit : Nat → OracleComp P A X → OracleComp P A (Option (X × Nat))
  | n, .done x => .done (some (x,n))
  | 0, .query _ _ => .done none
  | n+1, .query p k => .query p fun a => limit n (k a)

theorem limit_bound (n : Nat) (c : OracleComp P A X) : (limit n c).QueryBound n := by
  induction n generalizing c with
  | zero => cases c <;> exact .done _ _
  | succ n ih =>
    cases c with
    | done => exact .done _ _
    | query p k => exact .query _ _ _ fun a => ih (k a)

theorem limit_run (n : Nat) (c : OracleComp P A X) (o : P → A) :
    (limit n c).run o =
      if (c.queries o).length ≤ n then some (c.run o, n - (c.queries o).length) else none := by
  induction n generalizing c with
  | zero => cases c <;> simp [limit, OracleComp.run, OracleComp.queries]
  | succ n ih =>
    cases c with
    | done => simp [limit, OracleComp.run, OracleComp.queries]
    | query p k => simpa [limit, OracleComp.run, OracleComp.queries] using ih (k (o p))

private theorem checked_output (c : OracleComp P A X) (chosen : X → P) (o : P → A) :
    (c.thenQuery chosen).run o = c.run o := by
  induction c with
  | done => rfl
  | query p k ih => exact ih (o p)

variable {p : Plan} (app : PortApp p.toGeometry) {Sample : Type}
  (x : EndToEnd.Experiment app.width Sample) (c : Joint.Program P A Point (K × K) Sample) (fold : P → A)

noncomputable def limitedPair (n : Nat) (o : Oracle) (v : K × K) : Option (Sample × Sample) := do
  let budget + 1 := n | none
  let checked := c.thenQuery fun s => .inr (EtaRound.chosen app x s)
  let (first, left) ← (limit budget checked).run (Joint.answers fold o)
  let next := Function.update o (EtaRound.chosen app x first) v
  let (second, _) ← (limit left checked).run (Joint.answers fold next)
  return (first,second)

theorem limitedPair_run (n : Nat) (o : Oracle) (v : K × K) :
    limitedPair app x c fold n o v =
      if pairReads app x c fold o v ≤ n then
        some (c.run (Joint.answers fold o), c.run (Joint.answers fold (retry app x c fold o v)))
      else none := by
  cases n with
  | zero => simp [limitedPair, pairReads]
  | succ n =>
    simp only [limitedPair, limit_run, checked_output]
    unfold pairReads draws retry selected
    rw [Joint.right_run]
    split <;> rename_i h
    · dsimp only [bind, Option.bind]
      by_cases room : (draws app x c fold (retry app x c fold o v)).length ≤ n - (draws app x c fold o).length
      · unfold draws retry selected at room
        rw [Joint.right_run] at room
        rw [ite_eq_left room, ite_eq_left (by omega)]
        rfl
      · unfold draws retry selected at room
        rw [Joint.right_run] at room
        rw [ite_eq_right room, ite_eq_right (by omega)]
    · rw [ite_eq_right (by omega)]
      rfl

theorem timeout_le (n : Nat) :
    (𝔼 o : Oracle, 𝔼 v : K × K, if limitedPair app x c fold n o v = none then (1 : ℝ) else 0) ≤
      (1 + 𝔼 o, ((draws app x c fold o).length : ℝ) * (1+density app x c fold o)) / (n+1) := by
  rw [le_div_iff₀ (by positivity), ← expected_pair_reads, Finset.expect_mul]
  refine Finset.expect_le_expect fun o _ => ?_
  rw [Finset.expect_mul]
  refine Finset.expect_le_expect fun v _ => ?_
  rw [limitedPair_run]
  split <;> rename_i h
  · simp
  · simp only [ite_true, one_mul]
    exact_mod_cast Nat.succ_le_of_lt (Nat.lt_of_not_ge h)

noncomputable def revealsCollision : Option (Sample × Sample) → Prop
  | none => False
  | some (first,second) =>
    let pt := EtaRound.chosen app x first
    let inputs := fun s => ((inputOf pt).view 0 (EtaRound.view app x s (EtaRound.first app x s)).records).chainInputs (context p)
    ∃ a ∈ inputs first, ∃ b ∈ inputs second, TranscriptCollision (blocks a) (blocks b)

attribute [local irreducible] EtaRound.TwoRunDisagreement EtaRound.chosen EtaRound.first EtaRound.view

theorem collision_or_timeout (valid : p.Valid) (n : Nat) (o : Oracle) (v : K × K)
    (hit : EtaRound.TwoRunDisagreement (x := x) (Joint.rightProgram fold c) o v) :
    revealsCollision app x (limitedPair app x c fold n o v) ∨ limitedPair app x c fold n o v = none := by
  rw [limitedPair_run]
  split
  · left
    have coll := EtaRound.twoRun_disagreement_collision (app := app) (x := x) valid (Joint.rightProgram fold c) o v hit
    simpa only [revealsCollision, EtaRound.records, Joint.right_run, retry, selected] using coll
  · exact Or.inr rfl

theorem disagreement_le (valid : p.Valid) (n : Nat) :
    (𝔼 o : Oracle, 𝔼 v : K × K, if EtaRound.TwoRunDisagreement (x := x) (Joint.rightProgram fold c) o v
      then (1 : ℝ) else 0) ≤
    (𝔼 o : Oracle, 𝔼 v : K × K, if revealsCollision app x (limitedPair app x c fold n o v) then (1 : ℝ) else 0) +
      (1 + 𝔼 o, ((draws app x c fold o).length : ℝ) * (1+density app x c fold o)) / (n+1) := by
  apply le_trans _ (add_le_add_right (timeout_le app x c fold n) _)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun o _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun v _ => ?_
  by_cases h : EtaRound.TwoRunDisagreement (x := x) (Joint.rightProgram fold c) o v
  · rcases collision_or_timeout app x c fold valid n o v h with col | stop
    · simp only [ite_eq_left h, ite_eq_left col]; split <;> norm_num
    · simp only [ite_eq_left h, ite_eq_left stop]; split <;> norm_num
  · simp only [ite_eq_right h]; split <;> split <;> norm_num

private theorem expect_call (f : K × K → ℝ) :
    (𝔼 b : (K × K) × Unit, f b.1) = 𝔼 b, f b := by
  exact Fintype.expect_equiv (Equiv.prodPUnit _) _ _ fun _ => rfl

theorem unbalanced_le (valid : p.Valid) {q : Nat} (bound : (Joint.rightProgram fold c).QueryBound q)
    (n : Nat) (t : ℝ) (positive : 0 < t) :
    let raw := Joint.rightProgram fold c
    let collisions := 𝔼 o : Oracle, 𝔼 v : K × K,
      if revealsCollision app x (limitedPair app x c fold n o v) then (1 : ℝ) else 0
    let work := 1 + 𝔼 o, ((draws app x c fold o).length : ℝ) * (1+density app x c fold o)
    (𝔼 o : Oracle, if x.UnbalancedIn app (etaOf o) (raw.run o) then (1 : ℝ) else 0) ≤
      ((q+1 : Nat) : ℝ) * (2 * (p.maxTuples : ℝ) / (fieldModulus^2 : Nat)) +
      (𝔼 o : Oracle, ((raw.queries o).toFinset.card : ℝ)) * t + (collisions + work / (n+1)) / (4*t) := by
  intro raw collisions work
  let s : EtaRound.EtaSampler Sample q := { Coins := Unit, run := fun _ => raw, bounded := fun _ => bound }
  have root := s.unbalancedChance_le (app := app) (x := x) valid
  have retryBound := EtaRound.retryCollision_le_distinct (x := x) s t positive
  have diff := disagreement_le app x c fold valid n
  have charge : EtaRound.twoRunChance (x := x) s ≤ collisions + work / (n+1) := by
    unfold EtaRound.twoRunChance
    change (𝔼 _ : Unit, 𝔼 o : Oracle, 𝔼 b : (K × K) × Unit,
      if EtaRound.TwoRunDisagreement (x := x) raw o b.1 then (1 : ℝ) else 0) ≤ _
    rw [Finset.expect_const Finset.univ_nonempty]
    have drop (o : Oracle) := expect_call (fun v => if EtaRound.TwoRunDisagreement (x := x) raw o v then (1 : ℝ) else 0)
    simp_rw [drop]
    exact diff
  have single (f : OracleComp Point (K × K) Sample → ℝ) :
      (𝔼 k : s.Coins, f (s.run k)) = f raw := by
    change (𝔼 _ : Unit, f raw) = f raw
    exact Finset.expect_const Finset.univ_nonempty _
  have visits := single (fun r => 𝔼 o : Oracle, ((r.queries o).toFinset.card : ℝ))
  have sample : s.unbalancedChance app x =
      𝔼 o : Oracle, if x.UnbalancedIn app (etaOf o) (raw.run o) then (1 : ℝ) else 0 :=
    single (fun r => 𝔼 o : Oracle, if x.UnbalancedIn app (etaOf o) (r.run o) then (1 : ℝ) else 0)
  rw [visits] at retryBound
  rw [sample] at root
  rw [add_assoc]
  exact root.trans (add_le_add_right (retryBound.trans (add_le_add_right
    (div_le_div_of_nonneg_right charge (by positivity)) _)) _)

end NightstreamFPrime.Export.BoundedDepth.MemoryReadLimit
