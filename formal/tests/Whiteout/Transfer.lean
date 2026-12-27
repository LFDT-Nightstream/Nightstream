import tests.Whiteout.Application
import tests.Whiteout.Paths

/-! # Soundness of the application round transitions -/

namespace Whiteout
open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section

variable {K : Type} [Field K] [Fintype K] [DecidableEq K]

def Outside (truth : List K → K[X]) : List (Round K) → List K → K → Prop
  | [], _, _ => True
  | m :: ms, pt, c =>
    m.challenge ∉ zeros (m.message c - truth pt) ∧
      Outside truth ms (pt ++ [m.challenge]) ((m.message c).eval m.challenge)

theorem follow {d : ℕ} (truth : List K → K[X]) {ms : List (Round K)}
    {c y : K} (pt : List K) (checked : replay d ms c y) (good : Outside truth ms pt c) :
    Reach (sumcheck d truth ms.length pt c) (some (pt ++ ms.map Round.challenge, y)) := by
  induction ms generalizing pt c with
  | nil =>
    change c = y at checked
    subst c
    simp only [List.length_nil, sumcheck, List.map_nil, List.append_nil]
    exact fun _ h => h
  | cons m ms ih =>
    obtain ⟨coeff, eq, sum, rest⟩ := checked
    rw [Outside, ← eq] at good
    intro P accept
    rw [List.length_cons, sumcheck] at accept
    have step := accept coeff
    dsimp only at step
    rw [ite_eq_left sum] at step
    have next := step m.challenge good.1
    have done := ih (pt ++ [m.challenge]) rest good.2 P next
    simpa only [List.map_cons, List.append_assoc, List.singleton_append] using done

def Draw.output {n : ℕ} (d : Draw K n) (v : K) : BatchedFreshOut K n :=
  (d.alpha, d.gamma, d.beta, List.ofFn d.point, v)

structure FreshGood {n m : ℕ} (H F : Fin m → ℕ → K)
    (round : (Fin n → K) → K → K → List K → K[X]) (d : Draw K n) (t : Fin n → Tail K) : Prop where
  alpha : d.alpha ∉ batchAlphaBad n m H F
  gamma : d.gamma ∉ batchGammaBad H F d.alpha
  beta : d.beta ∉ batchBetaBad H F d.alpha d.gamma
  rounds : Outside (round d.alpha d.gamma d.beta) (d.rounds t) [] 0

theorem followFresh {n m : ℕ} {H F : Fin m → ℕ → K}
    {round : (Fin n → K) → K → K → List K → K[X]} {d : Draw K n}
    {t : Fin n → Tail K} {out : K} (checked : replay 8 (d.rounds t) 0 out)
    (good : FreshGood H F round d t) :
    Reach (batchedFreshGame n 8 m H F round) (some (d.output out)) := by
  intro P avoid
  have h := avoid d.alpha good.alpha d.gamma good.gamma d.beta good.beta
  rw [avoids_bind] at h
  have path := follow _ [] checked good.rounds
  have length : (d.rounds t).length = n := List.length_ofFn
  have point : (d.rounds t).map Round.challenge = List.ofFn d.point := by
    rw [Draw.rounds, List.map_ofFn]
    rfl
  rw [length, point, List.nil_append] at path
  exact path _ h

def productRound (p : Inputs K) (W : ℕ → K) :=
  combRound 22 (Fin.cases W (fun _ : Fin 1 => combinedG p.weights p.omega p.mu)) productComb

structure MainGood (p : Inputs K) (W : ℕ → K) (v : Values K) : Prop where
  omega : p.omega ∉ omegaBad 22 3 5 W p.weights v.named
  mu : p.mu ∉ muBad 22 3 5 W p.weights v.named p.omega
  rounds : Outside (productRound p W) (p.rounds v) [] (combinedClaim v.named p.omega p.mu)

theorem followMain {p : Inputs K} {W : ℕ → K} {v : Values K}
    (source : Source p W v) (good : MainGood p W v) :
    Reach (scalarMainGame 22 3 5 W p.weights v.named)
      (some (p.omega, p.mu, List.ofFn p.rho, v.evaluation * p.G)) := by
  intro P avoid
  have h := avoid p.omega good.omega p.mu good.mu
  dsimp only at h
  rw [avoids_bind] at h
  have path := follow _ [] source.2.2.1 good.rounds
  have length : (p.rounds v).length = 22 := List.length_ofFn
  have point : (p.rounds v).map Round.challenge = List.ofFn p.rho := by
    rw [Inputs.rounds, List.map_ofFn]
    rfl
  rw [length, point, List.nil_append] at path
  have done := path _ h
  dsimp only at done
  simp only [Inputs.G, source.2.2.2, ite_true] at done ⊢
  exact done

theorem named_sound {p : Inputs K} {W : ℕ → K} {pads wire : Slots K}
    (sat : Satisfied p W pads wire)
    (good : MainGood p W (decode (wire - pads))) :
    ∀ i j, cubeSum 22 (fun x => W x * p.weights i j x) = (decode (wire - pads)).named i j :=
  followMain (sound _ _ _ _ sat).1 good _ scalarMainGame_avoids _ rfl

end
end Whiteout
