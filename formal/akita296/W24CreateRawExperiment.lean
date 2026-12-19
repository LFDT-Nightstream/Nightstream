import W24CreateExperiment

set_option autoImplicit false

open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)
open NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle
open NightstreamFPrime.Spec.RandomOracle (expect_update)
open scoped BigOperators

noncomputable section

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

variable {K R D A : Type} [Fintype D] (fs : K → R)

def addresses : Run K R ByteArray D A → Finset ByteArray
  | .done _ => ∅
  | .challenge k next => addresses (next (fs k))
  | .digest x next => insert x (Finset.univ.biUnion fun d => addresses (next d))

theorem mem_addresses (p : Run K R ByteArray D A) (hash : ByteArray → D) {x : ByteArray}
    (h : Sum.inr x ∈ p.trace fs hash) : x ∈ addresses fs p := by
  induction p with
  | done => simp [Run.trace] at h
  | challenge k next ih =>
    simp only [Run.trace, List.mem_cons, reduceCtorEq, false_or] at h
    exact ih (fs k) h
  | digest y next ih =>
    simp only [Run.trace, List.mem_cons, Sum.inr.injEq] at h
    rw [addresses, Finset.mem_insert, Finset.mem_biUnion]
    exact h.imp_right fun hy => ⟨hash y, Finset.mem_univ _, ih _ hy⟩

variable [Nonempty D] {xs : Finset ByteArray}

def lookup (table : ↥xs → D) (x : ByteArray) : D :=
  if hx : x ∈ xs then table ⟨x, hx⟩ else Classical.arbitrary D

def cached (c : Cache D) (table : ↥xs → D) (x : ByteArray) : D :=
  (c x).getD (lookup table x)

omit [Fintype D] in
private theorem cached_update (c : Cache D) (table : ↥xs → D) (x : ↥xs) (d : D) :
    cached c (Function.update table x d) = cached (store c x ((c x).getD d)) table := by
  funext y
  by_cases h : y = x.val
  · subst y
    simp [cached, store, lookup, x.property]
  · simp only [cached, store, ite_eq_right h, lookup]
    split
    · rw [Function.update_of_ne (fun eq => h (congrArg Subtype.val eq))]
    · rfl

theorem mean_table (score : A → ℝ) (p : Run K R ByteArray D A) (c : Cache D)
    (h : addresses fs p ⊆ xs) :
    mean fs score p c = 𝔼 table : ↥xs → D, score (p.eval fs (cached c table)) := by
  induction p generalizing c with
  | done => simp [mean, Run.eval, Finset.expect_const]
  | challenge k next ih => exact ih (fs k) c h
  | digest x next ih =>
    rw [addresses, Finset.insert_subset_iff] at h
    let i : ↥xs := ⟨x, h.1⟩
    have branch (d : D) : addresses fs (next d) ⊆ xs :=
      fun _ hy => h.2 (Finset.mem_biUnion.mpr ⟨d, Finset.mem_univ _, hy⟩)
    have step : mean fs score (.digest x next) c =
        𝔼 d : D, mean fs score (next ((c x).getD d)) (store c x ((c x).getD d)) := by
      cases hd : c x <;> simp [mean, hd, Finset.expect_const]
    rw [step, expect_update i, Finset.expect_comm (s := Finset.univ (α := ↥xs → D))]
    refine Finset.expect_congr rfl fun d _ => ?_
    rw [ih _ _ (branch _)]
    refine Finset.expect_congr rfl fun table _ => ?_
    have hit : cached c (Function.update table i d) x = (c x).getD d := by
      simp [cached, lookup, h.1, i]
    rw [Run.eval, hit, cached_update]

end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Factored.Small.Ideal
open Short (DigestValue Oracle encoding)
open Starstream.Work.Bytes (play probability)
open W24 (SetupVector)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {l : Ledger} {Seed : Type} [Fintype Seed] (r : Registration l)
  (a : Producer l Seed) (s : SetupVector)

def forgeryProbability : ℝ :=
  𝔼 seed : Seed, 𝔼 fs : Oracle (Entry l),
    𝔼 table : ↥(addresses fs (play encoding a (verify r) s seed)) → DigestValue,
      let hash := lookup table
      if Forgery r ((a.run s seed).eval fs hash) fs hash then 1 else 0

theorem forgeryProbability_eq : forgeryProbability r a s = falseAcceptance r a s := by
  unfold forgeryProbability falseAcceptance probability
  refine Finset.expect_congr rfl fun seed _ => Finset.expect_congr rfl fun fs _ => ?_
  rw [mean_table fs _ _ _ (Finset.Subset.refl _)]
  refine Finset.expect_congr rfl fun table _ => ?_
  rw [event_iff]
  rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

end

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.mem_addresses
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.mean_table
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.forgeryProbability_eq
