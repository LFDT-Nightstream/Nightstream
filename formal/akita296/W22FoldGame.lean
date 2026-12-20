import W22FoldKnowledge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger.Fold

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

variable (R : Registry) (c : Fin 3) (a : Seed)

def noAnswer : K30.Walk.Answer (LaneTypes R c a) := .inr (fun _ => 0)

theorem noAnswer_invalid (f : FoldClaim (LaneTypes R c a)) :
    ¬f.Extracted ((R.run c).app.relation (List.ofFn a)) (noAnswer R c a) :=
  fun h => h.1 (funext fun _ => RqC.toRq_zero)

def answer (claim : Option (FoldClaim (LaneTypes R c a)))
    (solve : K30.Walk.Solver (LaneTypes R c a)) : K30.Walk.Answer (LaneTypes R c a) :=
  (claim.bind solve).getD (noAnswer R c a)

theorem failed_iff (claim : Option (FoldClaim (LaneTypes R c a)))
    (solve : K30.Walk.Solver (LaneTypes R c a)) :
    Failed R c a claim solve ↔ ∃ f, claim = some f ∧
      f.Accepted ((R.run c).app.scheme (List.ofFn a)) ((R.run c).app.relation (List.ofFn a)) ∧
      ¬f.Extracted ((R.run c).app.relation (List.ofFn a)) (answer R c a claim solve) := by
  refine exists_congr fun f => and_congr_right fun eq => and_congr_right fun _ => ?_
  subst claim
  cases h : solve f with
  | none => simp [answer, h, noAnswer_invalid]
  | some w => simp [answer, h]

variable (v : Folded) {bytes : ℕ} {Tape Coin : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Extractors R bytes Tape Coin)
  [Fintype Tape] [Nonempty Tape] [Fintype Coin] [Nonempty Coin]
  (y : Plan v P) (k : Fin (v.val c).val) (u : P.Code c)

abbrev Input (R : Registry) (v : Folded) (bytes : ℕ) (Tape Coin : Type) (a : Seed) :=
  Draw v Coin × Supply × Tape × Bank R a bytes

def adversary : NifsAdversary (LaneTypes R c a) where
  Tape := Input R v bytes Tape Coin a
  claim t := request R v parse p pad P y t.1 a t.2.1 t.2.2.1 t.2.2.2 c k

def extractor : NifsExtractor (adversary R c a v parse p pad P y k) where
  Coins := Coin
  run t coin := answer R c a ((adversary R c a v parse p pad P y k).claim t)
    (call R p P a t.2.1 t.2.2.1 t.2.2.2 c u coin)

def fraction : ℝ :=
  let E := extractor R c a v parse p pad P y k u
  let A := (R.run c).app
  ((E.failures (A.scheme (List.ofFn a)) (A.relation (List.ofFn a))).card : ℝ) /
    Fintype.card (Input R v bytes Tape Coin a × Coin)

attribute [local instance low] Classical.propDecidable

theorem fraction_eq :
    fraction R c a v parse p pad P y k u =
      𝔼 d, 𝔼 coin, 𝔼 s, 𝔼 z, 𝔼 b,
        if trial R v parse p pad P y c k u d coin a s z b then (1 : ℝ) else 0 := by
  let E := extractor R c a v parse p pad P y k u
  let A := (R.run c).app
  let failures : Finset (Input R v bytes Tape Coin a × Coin) :=
    E.failures (A.scheme (List.ofFn a)) (A.relation (List.ofFn a))
  refine Eq.trans (Compression.Game.expect_mem _ failures).symm ?_
  rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_comm]
  rw [Finset.expect_comm (s := Finset.univ (α := Draw v Coin))]
  refine Finset.expect_congr rfl fun coin _ => ?_
  unfold Input
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun d _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun z _ => Finset.expect_congr rfl fun b _ => ?_
  refine ite_congr (propext ?_) (fun _ => rfl) (fun _ => rfl)
  exact Finset.mem_filter.trans ((and_iff_right (Finset.mem_univ _)).trans
    (failed_iff R c a (request R v parse p pad P y d a s z b c k)
      (call R p P a s z b c u coin)).symm)

theorem risk_eq : risk R v parse p pad P y c k u = 𝔼 t, fraction R c t v parse p pad P y k u := by
  simp only [fraction_eq, risk, chance]
  rw [Finset.expect_comm (s := Finset.univ (α := Seed))]
  refine Finset.expect_congr rfl fun d _ => ?_
  rw [Finset.expect_comm]

theorem knowledge_iff (ε : ℝ) :
    Knowledge R v parse p pad P ε ↔ ∀ x : Plan v P, ∀ j l, ∃ code,
      (𝔼 t, fraction R j t v parse p pad P x l code) ≤ ε := by
  simp only [Knowledge, risk_eq]

end
end ProtogaLattice.Akita.Automatic.Ledger.Fold

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.noAnswer_invalid
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.failed_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.adversary
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.extractor
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.fraction_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.risk_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.Fold.knowledge_iff
