import W22SelectedMeans
import W22SelectedTools

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open K30.Joint

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape)

def residual (x : Schedule R P) (c : Fin 3) (k : Fin 63) (u : P.Code c)
    (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes) : Tag → Prop
  | none => False
  | some v =>
    if h : k.val < (v.val c).val then
      Stage.queryGap (deploy R r v) parse (arm R p pad r b (some v)) (plan R p P r b v x)
        c ⟨k.val, h⟩ (tool R p P r b v c u) s z (b (some v))
    else False

def trial (x : Schedule R P) (c : Fin 3) (k : Fin 63) (u : P.Code c) : Event R bytes Tape :=
  fun r s z b => residual R parse p pad P x c k u r s z b (chosen R p r s z b)

theorem same_trial (x y : Schedule R P) (c : Fin 3) (k : Fin 63) (u : P.Code c)
    (h : ∀ j, k < j → x c j = y c j) :
    trial R parse p pad P x c k u = trial R parse p pad P y c k u := by
  funext r s z b
  unfold trial
  cases chosen R p r s z b with
  | none => rfl
  | some v =>
    simp only [residual]
    split
    · next length =>
      have agree := deeper R p P r b v x y c ⟨k.val, length⟩ h
      unfold Stage.queryGap
      erw [Stage.generate_congr (deploy R r v) parse (arm R p pad r b (some v)) _ _ c _ agree]
      rfl
    · rfl

abbrev Position := Fin 3 × Fin 63

def gap (x : Schedule R P) (i : Position) :=
  trial R parse p pad P x i.1 i.2 (x i.1 i.2)

def gaps (x : Schedule R P) : Event R bytes Tape :=
  fun r s z b => ∃ i, gap R parse p pad P x i r s z b

variable [Fintype Tape]

def Projectable (ε : ℝ) : Prop :=
  ∀ x c k, ∃ u, chance R (trial R parse p pad P x c k u) ≤ ε

theorem select {ε : ℝ} (raw : Projectable R parse p pad P ε) :
    ∃ x, ∀ i, chance R (gap R parse p pad P x i) ≤ ε := by
  obtain ⟨x, each⟩ := K30.Stage.assembleFor (ι := Fin 3) (fun _ => 63) (fun _ => le_rfl) P.Code P.idle
    (fun a c k u => chance R (trial R parse p pad P a c k u) ≤ ε)
    (fun a b c k u deep => by rw [same_trial R parse p pad P a b c k u deep]) raw
  exact ⟨x, fun i => each i.1 i.2⟩

theorem gaps_le {ε : ℝ} (x : Schedule R P)
    (each : ∀ i, chance R (gap R parse p pad P x i) ≤ ε) :
    chance R (gaps R parse p pad P x) ≤ 189 * ε := by
  have size : Fintype.card Position = 189 := by
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
  refine (any_le R (gap R parse p pad P x) each).trans ?_
  rw [size, Nat.cast_ofNat]

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.same_trial
#audit_axioms ProtogaLattice.Akita.Automatic.select
#audit_axioms ProtogaLattice.Akita.Automatic.gaps_le
