import ProtogaLattice.Spec.Security.ModuleSIS.Experiment
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Random-bit budget for one uniform-matrix oracle call in Paper 2, Theorem 10.2
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISCoins

open ModuleSISOracle ModuleSISExperiment KeyOracleTape KeyOracleSolution Protocols.IVC IdealDR011
open OracleSpec OracleComp AnswerTape
open scoped BigOperators ENNReal
open Classical

theorem tape_average {T : Type} [Fintype T] [SampleableType T] (q : ℕ) (P : (Fin q → T) → Prop) :
    (Pr{let v ← answerTape T q}[P v]).toReal = 𝔼 v, (if P v then (1 : ℝ) else 0) := by
  induction q with
  | zero =>
    rw [answerTape_zero, prEvent_pure]
    simp only [Finset.univ_unique, Finset.expect_singleton]
    have eqn : (Fin.elim0 : Fin 0 → T) = default := Subsingleton.elim _ _
    rw [eqn]
    split <;> simp
  | succ q ih =>
    rw [answerTape_succ, uniform_bind]
    have each (x : T) := ih (fun v => P (Fin.cons x v))
    calc
      _ = 𝔼 x, 𝔼 v, (if P (Fin.cons x v) then (1 : ℝ) else 0) := by
        apply Finset.expect_congr rfl
        intro x _
        have mapTape : (do let r ← answerTape T q; pure (Fin.cons x r) : ProbComp _) =
            (fun r : Fin q → T => (Fin.cons x r : Fin (q+1) → T)) <$> answerTape T q := by
          rw [map_eq_bind_pure_comp]; rfl
        rw [mapTape,prEvent_map]
        exact each x
      _ = _ := by
        rw [←Finset.expect_product', Finset.univ_product_univ]
        exact Fintype.expect_equiv (Fin.consEquiv (fun _ => T)) _ _ (fun _ => rfl)

abbrev Coins (b : ℕ → ℕ) (q : ℕ) := SetupSeed × (Fin (b 256) → Bool) × (Fin q → Stream)

def proverTape (b : ℕ → ℕ) (s : SetupSeed) : (Fin (b 256) → Bool) ≃ Tapes b s :=
  Equiv.cast (by simp only [Tapes,seedBits_length,List.length_ofFn])

noncomputable def answer (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ)
    (a : MatrixInput) (c : Coins b q) : Witness :=
  witness wire c.1 (tapeRun c.1 (entries a) (limit q (B c.1 (proverTape b c.1 c.2.1))) c.2.2)

abbrev Bits (n : ℕ) := Fin n → Bool

def split (m n : ℕ) : Bits (m+n) ≃ Bits m × Bits n :=
  (finSumFinEquiv.symm.arrowCongr (Equiv.refl Bool)).trans (Equiv.sumArrowEquivProdArrow _ _ _)

def blocks (m n : ℕ) : Bits (m*n) ≃ (Fin m → Bits n) :=
  (finProdFinEquiv.symm.arrowCongr (Equiv.refl Bool)).trans (Equiv.curry _ _ _)

def word (n : ℕ) : Bits n ≃ Fin (2^n) :=
  ((Equiv.refl (Fin n)).arrowCongr finTwoEquiv.symm).trans finFunctionFinEquiv

def seed : Bits 256 ≃ SetupSeed :=
  (blocks 32 8).trans ((Equiv.refl (Fin 32)).arrowCongr ((word 8).trans
    ⟨UInt8.ofFin,UInt8.toFin,fun _ => rfl, fun _ => rfl⟩))

def streams (q : ℕ) : Bits (q*5376) ≃ (Fin q → Stream) :=
  (blocks q 5376).trans ((Equiv.refl (Fin q)).arrowCongr
    ((blocks 84 64).trans ((Equiv.refl (Fin 84)).arrowCongr (word 64))))

def decode (b : ℕ → ℕ) (q : ℕ) : Bits (256 + (b 256 + q*5376)) ≃ Coins b q :=
  (split 256 _).trans (seed.prodCongr ((split _ _).trans ((Equiv.refl _).prodCongr (streams q))))

theorem probability (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ)
    (a : MatrixInput) (P : Witness → Prop) :
    (Pr{let z ← oracle wire B q a}[P z]).toReal =
      𝔼 c : Coins b q, (if P (answer wire B q a c) then (1 : ℝ) else 0) := by
  let _ := SampleableType.ofFintype SetupSeed
  let _ (s : SetupSeed) := SampleableType.ofFintype (Tapes b s)
  let _ := SampleableType.ofFintype Stream
  simp only [oracle, uniform_bind, respond, prEvent_map]
  let ev (s : SetupSeed) (r : Tapes b s) (v : Fin q → Stream) :=
    P (witness wire s (tapeRun s (entries a) (limit q (B s r)) v))
  change (𝔼 s, 𝔼 r, (Pr{let v ← answerTape Stream q}[ev s r v]).toReal) = _
  simp only [tape_average]
  unfold Coins
  rw [←Finset.univ_product_univ,Finset.expect_product]
  apply Finset.expect_congr rfl
  intro s _
  rw [←Finset.univ_product_univ,Finset.expect_product]
  symm
  exact Fintype.expect_equiv (proverTape b s) _ _ (fun _ => rfl)

theorem bit_probability (wire : Wire) {b : ℕ → ℕ} (B : KeyOracleWordSolver.Family b) (q : ℕ)
    (a : MatrixInput) (P : Witness → Prop) :
    (Pr{let z ← oracle wire B q a}[P z]).toReal =
      𝔼 r : Bits (256 + (b 256 + q*5376)), (if P (answer wire B q a (decode b q r)) then (1 : ℝ) else 0) := by
  rw [probability]
  exact Fintype.expect_equiv (decode b q).symm _ _ (by intro c; simp)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ModuleSISCoins
