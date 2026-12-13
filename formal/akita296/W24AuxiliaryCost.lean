import W24DriverReplays

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (compile)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Adaptive (Table Run)
open Pieces.V2.Linked
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Point Addr D Y O U T Z : Type} {Cell : Addr → Type}

def pairedReads (xs : List (Slot Point Addr)) :=
  xs.length + (xs.filterMap Slot.address).length

theorem report_queries (f : O → U) (p : Program Point D Y Cell O)
    (seed : Table (Value (Point := Point) D Y Cell)) :
    (report f p).queries seed = p.queries seed := by
  induction p with
  | done => rfl
  | query k _ ih =>
    simp only [report, Adaptive.Run.queries, Adaptive.Run.queries_bind, List.append_nil, ih]

theorem pairedReads_bound {n : ℕ} (call : T → Program Point D Y Cell O)
    (seed : Table (Value (Point := Point) D Y Cell))
    (cost : ∀ t, pairedReads ((call t).queries seed) ≤ n)
    (driver : OracleComp T O Z) :
    pairedReads ((execute call driver).queries seed) ≤
      (driver.queries (fun t => (call t).run seed)).length * n := by
  induction driver with
  | done => exact Nat.zero_le _
  | query t _ ih =>
    rw [execute, Adaptive.Run.queries_bind, OracleComp.queries, List.length_cons, Nat.succ_mul]
    have add (xs ys : List (Slot Point Addr)) :
        pairedReads (xs ++ ys) = pairedReads ys + pairedReads xs := by
      simp only [pairedReads, List.filterMap_append, List.length_append]
      omega
    rw [add]
    exact Nat.add_le_add (ih _) (cost t)

variable {Id Seed K : Type} {V : K → Type} {s : W24.SetupVector}

theorem average [Finite Id] (x : Experiment Id s) (p : Starstream.Producer Id)
    (bounded : p.QueryBound 66103) (b n : ℕ) (count : Starstream.Coins Id b → ℕ)
    (limit : ∀ coins, count coins ≤ x.runs p coins * n) :
    (𝔼 coins, (count coins : ℝ)) ≤ 29944620804767176 * (n : ℝ) := by
  have runs : (𝔼 coins : Starstream.Coins Id b, (x.runs p coins : ℝ)) ≤ 29944620804767176 :=
    (x.runs_le _ bounded _).trans (by norm_num)
  refine le_trans ?_ (mul_le_mul_of_nonneg_right runs (Nat.cast_nonneg n))
  rw [Finset.expect_mul]
  exact Finset.expect_le_expect fun coins _ => by exact_mod_cast limit coins

theorem expected_lookups [Finite Id] [DecidableEq K] (x : Experiment Id s)
    (p : Starstream.Producer Id) (bounded : p.QueryBound 66103) (b : ℕ)
    (call : Starstream.Oracle Id → Run K V (Response Id)) (seed : Table V)
    (h : ∀ coins : Starstream.Coins Id b, Extraction x p coins call seed) :
    (𝔼 coins : Starstream.Coins Id b,
      (((execute call (checkpoint x coins)).queries seed).length : ℝ)) ≤
      1979489158299134169480 := by
  refine (average x p bounded b (submittedQueries + 570) _ (fun coins => (h coins).lookups)).trans ?_
  norm_num [submittedQueries]

variable [Nonempty Id] [Fintype Seed]

namespace Small

variable (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector) (c : Coins a)

theorem per_call (t : Starstream.Oracle Id) :
    pairedReads ((invocation cfg a s c.1.1.1 t).queries (shared a c)) ≤ 132208 := by
  rw [invocation, report_queries, pairedReads]
  have h := congrArg Prod.snd (exact_call cfg a s c t)
  change ((call cfg a s c.1.1.1 t).queries (shared a c)).filterMap Slot.address =
    (Short.reduction cfg (compile encoding a) s c).queries t at h
  rw [h]
  have lim := (Short.meter cfg (compile encoding a)).limited s c
  exact Nat.add_le_add (length_le (shared a c) (cost cfg a s _ t)) (lim.queries_length_le t)

theorem total {b : ℕ} (coins : Starstream.Coins Id b) :
    let x := Starstream.experiment cfg.registry s
    let p := Short.reduction cfg (compile encoding a) s c
    pairedReads ((execute (invocation cfg a s c.1.1.1) (checkpoint x coins)).queries (shared a c)) ≤
      x.runs p coins * 132208 := by
  intro x p
  have h := pairedReads_bound _ _ (per_call cfg a s c) (checkpoint x coins)
  have eq : (fun t => (invocation cfg a s c.1.1.1 t).run (shared a c)) = response p := by
    funext t
    rw [invocation, report_run]
    exact exact_call cfg a s c t
  rw [eq] at h
  exact h.trans (Nat.mul_le_mul_right _ (extraction cfg a s c coins).executions)

theorem expected_slots [Finite Id] (b : ℕ) :
    let x := Starstream.experiment cfg.registry s
    (𝔼 coins : Starstream.Coins Id b,
      (((execute (invocation cfg a s c.1.1.1) (checkpoint x coins)).queries (shared a c)).length : ℝ)) ≤
      1979489158299134169480 :=
  expected_lookups _ _ ((Short.meter cfg (compile encoding a)).limited s c) b _ _ (extraction cfg a s c)

theorem expected_reads [Finite Id] (b : ℕ) :
    let x := Starstream.experiment cfg.registry s
    (𝔼 coins : Starstream.Coins Id b, (pairedReads
      ((execute (invocation cfg a s c.1.1.1) (checkpoint x coins)).queries (shared a c)) : ℝ)) ≤
      29944620804767176 * 132208 := by
  intro x
  exact_mod_cast average x _ ((Short.meter cfg (compile encoding a)).limited s c)
    b 132208 _ (total cfg a s c)

end Small

namespace Medium

theorem expected_reads [Finite Id] (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed)
    (s : W24.SetupVector) (c : Coins a) (b : ℕ) :
    let x := Starstream.experiment cfg.registry s
    (𝔼 coins : Starstream.Coins Id b,
      (((execute (invocation cfg a s c.1.1.1) (checkpoint x coins)).queries (shared a c)).length : ℝ)) ≤
      1979489158299134169480 :=
  expected_lookups _ _ (Verifier.limited cfg (compile encoding a) s c) b _ _ (extraction cfg a s c)

end Medium
end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.average
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.expected_lookups
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.per_call
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.total
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.expected_slots
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.expected_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.expected_reads
