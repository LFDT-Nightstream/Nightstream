import ProtogaLattice.Proofs.Compression.Lib.Cubic
import ProtogaLattice.Proofs.Compression.Argument.HonestRounds
import ProtogaLattice.Proofs.Folding.Lane.Sumcheck
import ProtogaLattice.Implementation.Folding.Lane.Computation.Gate

/-!
# DR-030 specialization for the compiled four-matrix gate

The range check and accumulator terms retain their ordinary line evaluators.
Four samples determine the cubic part of the weighted gate. The seventh-power term
is handled separately, so the algorithm need not inspect secret matrix values to
decide whether a block is sparse.
-/

namespace ProtogaLattice.Exec.LaneRounds

open Finset Polynomial

section Cubic

variable {F : Type} [Field F]

/-- Coefficients of the cubic through the values at 0, 1, 2 and 3. -/
def recover (v : F → F) : UPoly F :=
  ⟨(Compression.Verifier.MainRounds.cubicData v).toList⟩

theorem recover_eq (v : F → F) (p : F[X])
    (inj : Set.InjOn (fun n : ℕ => (n : F)) (range 4)) (hp : p.natDegree ≤ 3)
    (hv : ∀ x, v x = p.eval x) : (recover v).toPoly = p := by
  have h2 : (2 : F) ≠ 0 := fun h => absurd (inj (show 2 ∈ range 4 by decide)
    (show 0 ∈ range 4 by decide) (by simpa using h)) (by decide)
  have h3 : (3 : F) ≠ 0 := fun h => absurd (inj (show 3 ∈ range 4 by decide)
    (show 0 ∈ range 4 by decide) (by simpa using h)) (by decide)
  have h6 : (6 : F) ≠ 0 := by rw [show (6 : F) = 2 * 3 by norm_num]; exact mul_ne_zero h2 h3
  have hm := Compression.Verifier.MainRounds.cubic_eq p hp h6
  rw [← IVC.Lane.CompressedArgument.toPoly_ofFn] at hm
  rw [← show p.eval = v from (funext hv).symm]
  have list {n : ℕ} (z : Vector F n) : List.ofFn z.get = z.toList := by
    apply List.ext_getElem (by simp)
    intro i hi hj
    rw [List.getElem_ofFn, Vector.getElem_toList]
    rfl
  simpa only [recover, Compression.Verifier.MainRounds.cubic, list] using hm

end Cubic

variable {q r n : ℕ} [Fact q.Prime] [Fact (NonSquare q r)]

local notation "E" => Fq2 q r

def cubicGate (γ a da b db c dc e de : E) : UPoly E :=
  recover fun x => γ * ((a + x * da) * (b + x * db) - (c + x * dc)) * (e + x * de)

theorem cubicGate_eq (hq : 4 ≤ q) (γ a da b db c dc e de : E) :
    (cubicGate γ a da b db c dc e de).toPoly =
      gateRound ({()} : Finset Unit) (fun _ => γ) (fun _ => a) (fun _ => da)
        (fun _ => b) (fun _ => db) (fun _ => c) (fun _ => dc) (fun _ => e) (fun _ => de) := by
  apply recover_eq _ _ (natCast_injOn_fq2 hq) (natDegree_gateRound ..)
  intro x
  simp [gateRound_eq_generic, fAtE_gate]

theorem cubicGate_extend (hq : 4 ≤ q) (γ a da b db c dc e de : E) (x : ℕ) :
    let p := cubicGate γ a da b db c dc e de
    p.eval (x : E) = extendAt 4 (fun j => p.eval (j : E)) x := by
  simp only [← UPoly.eval_toPoly, cubicGate_eq hq]
  exact gateRound_fq2_extend _ hq _ _ _ _ _ _ _ _ _ x

local notation "Width" => (1 + 1 + 4 + 2 + 2 + 1 + 2 + 4 * 2)

private def slot (T : Vector (Vector E (2 ^ (n + 1))) Width) (j : Fin (2 ^ n))
    (i : Fin Width) : E × E :=
  let a := T[i][2 * j.val]'(two_mul_lt j)
  (a, T[i][2 * j.val + 1]'(two_mul_add_one_lt j) - a)

private def pairLine (z : E × E) : UPoly E := ⟨[z.1, z.2]⟩

private theorem pairLine_eq (z : E × E) :
    (pairLine z).toPoly = gateLine z.1 z.2 := by
  simp [pairLine, gateLine]

private def gate (γ : E) (T : Vector (Vector E (2 ^ (n + 1))) Width) (j : Fin (2 ^ n)) :
    UPoly E :=
  let a := slot T j (jCcs (s := 4) 0)
  let b := slot T j (jCcs (s := 4) 1)
  let c := slot T j (jCcs (s := 4) 2)
  let e := slot T j (jEq (s := 4))
  let s := pairLine (slot T j (jCcs (s := 4) 3))
  let s2 := s * s
  let s4 := s2 * s2
  cubicGate γ a.1 a.2 b.1 b.2 c.1 c.2 e.1 e.2 + γ • (pairLine e * (s4 * s2 * s))

def gateTerms (q : ℕ) [NeZero q] : List (Fin q × List (Fin 4)) :=
  [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]

private def gateExpr (γ : E) (terms : List (Fin q × List (Fin 4))) : TExpr E Width :=
  .mul (.const γ) (.mul (.tab (jEq (s := 4))) (TExpr.sumList (terms.map fun T =>
    .mul (.const (Fq2.ofBase T.1)) (TExpr.prodList (T.2.map fun l => .tab (jCcs l))))))

private theorem tab_eq (T : Vector (Vector E (2 ^ (n + 1))) Width) (j : Fin (2 ^ n))
    (i : Fin Width) :
    (TExpr.line T j (.tab i)).toPoly = gateLine (slot T j i).1 (slot T j i).2 :=
  pairLine_eq (slot T j i)

private theorem gate_eq (hq : 4 ≤ q) (γ : E)
    (T : Vector (Vector E (2 ^ (n + 1))) Width) (j : Fin (2 ^ n)) :
    (gate γ T j).toPoly = (TExpr.line T j (gateExpr γ (gateTerms q))).toPoly := by
  have hn : Fq2.ofBase (-1 : Fin q) = (-1 : E) := by
    rw [ofBase_eq_algebraMap, toZ_neg, toZ_one, map_neg, map_one]
  have ho : Fq2.ofBase (1 : Fin q) = (1 : E) := rfl
  have ht (i : Fin Width) : (⟨[T[i][2 * j.val]'(two_mul_lt j),
      T[i][2 * j.val + 1]'(two_mul_add_one_lt j) - T[i][2 * j.val]'(two_mul_lt j)]⟩ : UPoly E).toPoly =
      gateLine (slot T j i).1 (slot T j i).2 := tab_eq T j i
  simp only [gate, UPoly.toPoly_add, UPoly.toPoly_smul, UPoly.toPoly_mul, pairLine_eq,
    cubicGate_eq hq, gateRound, sum_singleton]
  simp only [gateExpr, gateTerms, TExpr.sumList, TExpr.prodList, List.map_cons, List.map_nil,
    List.foldr_cons, List.foldr_nil, TExpr.line, UPoly.toPoly_C, UPoly.toPoly_add,
    UPoly.toPoly_mul, ht, hn, ho, map_zero, map_one, map_neg]
  ring

private def withGate (hq : 4 ≤ q) (γ : E) (terms : List (Fin q × List (Fin 4)))
    (ht : terms = gateTerms q) (nc acc : TExpr E Width) :
    TExpr.Line (.add (.add nc (gateExpr γ terms)) acc) where
  eval T j := TExpr.line T j nc + gate γ T j + TExpr.line T j acc
  agree T j := by
    subst terms
    rw [TExpr.line, TExpr.line, UPoly.toPoly_add, UPoly.toPoly_add, gate_eq hq,
      UPoly.toPoly_add, UPoly.toPoly_add]

variable {ℓ₀ ℓ₁ ℓz : ℕ}

/-- Use four evaluations for the cubic part of a compiled gate, and four multiplications
for the seventh power. -/
def fourPoint (hq : 4 ≤ q) (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4)
    (ht : cs.terms = gateTerms q) (γ : E) : TExpr.Line (laneTExpr b cs γ) :=
  withGate hq γ cs.terms ht _ _

/-- All other four-matrix circuits keep the standard evaluator. -/
def select (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4) (γ : E) :
    TExpr.Line (laneTExpr b cs γ) :=
  if h : 4 ≤ q ∧ cs.terms = gateTerms q then fourPoint h.1 b cs h.2 γ
  else TExpr.Line.standard _

theorem select_standard (b : ℕ) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4) (γ : E)
    (other : ¬(4 ≤ q ∧ cs.terms = gateTerms q)) :
    select b cs γ = TExpr.Line.standard (laneTExpr b cs γ) := by
  rw [select, dite_eq_right other]

end ProtogaLattice.Exec.LaneRounds
