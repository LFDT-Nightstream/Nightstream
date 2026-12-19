import PrefixCheckpoint
import ProtogaLattice.Proofs.Compression.Verifier.Bound

/-! Public part of ProtogaLattice.Compression.Verifier.Accepts, separating the three
Akita evaluations as in SuperNeo #296, Extract.Compose (Apache-2.0, see NOTICE). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.K30

open ProtogaLattice.Compression ProtogaLattice.Compression.Verifier
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Game
open Fresh24
attribute [local instance low] Classical.propDecidable
noncomputable section

abbrev Requests (K : Type) := Fin 3 → List K × K

namespace Split

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K]
  [DecidableEq K] [Algebra F K] {P : Verifier.Params F K}

local notation "ι" => algebraMap F K

def registered (P : Verifier.Params F K) := keyTable P.lanes P.keyBlockVars P.rows P.key

def Opens (tables : Fin 3 → ℕ → F) (req : Requests K) : Prop :=
  ∀ g, (req g).2 = mle (req g).1 fun i => ι (tables g i)

variable (vf : VerifierData P) (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
  (ch : Challenges P) (ρ : List K) (value : K) (vals : Values K) (col : Fin vf.columnVars → K)

def request (kp : List K) (kv : K) : Requests K :=
  ![(kp ++ rowPoint P.rowVars ch.omega, kv), (ρ, vals.1),
    (ρ.take P.spanVars ++ List.ofFn col ++ List.replicate vf.zeros 0, mle (List.ofFn col) vals.2.1)]

def Public (kp : List K) (kfinal kv : K) : Prop :=
  Shaped P st ∧
  (∀ c, (P.shape c).lookup = true → ∀ k, ∀ v < 2 * (P.shape c).bound + 1,
    τ k ≠ tableValue (P.shape c).bound v) ∧
  (∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0) ∧
  kfinal = rowScale P.rowVars ch.omega * kv *
    weightAt P.lanes P.laneVars (laneForm P ch ρ) (uses P ch ρ) kp ∧
  value = vals.1 * (vals.2.2 + vf.matrixPart st ch ρ + closedPart P st τ ch ρ -
      checkAt P ch ρ * (lowAt P ρ * ∑ k, ch.psi k * vals.2.1 k)) +
    checkAt P ch ρ * (lowAt P ρ * ∑ k, ch.psi k * ι (τ k) * vals.2.1 k) +
    sumAt P ch ρ * (lowAt P ρ * ∑ k, ch.psi k * vals.2.1 k)

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem accepts_iff (kp : List K) (kfinal kv : K) :
    Accepts vf st W V τ ch ρ value vals col kp kfinal kv ↔
    Public vf st τ ch ρ value vals kp kfinal kv ∧
    Opens ![registered P, W, V] (request vf ch ρ vals col kp kv) := by
  have key : (fun x => ι (registered P x)) =
      keyTable P.lanes P.keyBlockVars P.rows (fun i j h => ι (P.key i j h)) := by
    funext i
    simp only [registered, keyTable]
    split <;> simp
  have three (p : Fin 3 → Prop) : (∀ i, p i) ↔ p 0 ∧ p 1 ∧ p 2 := by
    exact ⟨fun u => ⟨u _, u _, u _⟩, fun u i => by fin_cases i; exact u.1; exact u.2.1; exact u.2.2⟩
  rw [Opens, three]
  change _ ↔ _ ∧ kv = mle (kp ++ rowPoint P.rowVars ch.omega) (fun x => ι (registered P x)) ∧ vals.1 = mle ρ (fun x => ι (W x)) ∧
    mle (List.ofFn col) vals.2.1 = mle (ρ.take P.spanVars ++ List.ofFn col ++
      List.replicate vf.zeros 0) (fun x => ι (V x))
  rw [key]
  simp only [Accepts, Public, and_assoc]

def keyEnd : Option (List K × K) → Game (Option (Requests K))
  | none => .pure none
  | some (kp, last) => .recv K fun kv =>
    .pure (if Public vf st τ ch ρ value vals kp last kv then
      some (request vf ch ρ vals col kp kv) else none)

def mainEnd : Option (List K × K) → Game (Option (Requests K))
  | none => .pure none
  | some (pt, last) => .recv (Values K) fun v =>
      .draw (Fin vf.columnVars → K) (columnBad vf.columnVars v.2.1 (columnAt P V pt))
        fun c => bind (sumcheck 2 (combRound (P.laneVars + P.keyBlockVars) (keyTables ch pt)
          productComb) (P.laneVars + P.keyBlockVars) [] v.2.2)
          (keyEnd vf st τ ch pt last v c)

def post : Game (Option (Requests K)) :=
  .draw (Challenges P) (challengeBad P st W V τ) fun u =>
    bind (sumcheck 3 (combRound P.witnessVars (mainTables P st W V τ u) mainComb)
      P.witnessVars [] (claimedSum P st u)) (mainEnd vf st V τ u)

def verdict : Option (Requests K) → Game (Option (Statement P × (ℕ → F)))
  | none => .pure none
  | some r => .pure (if Opens ![registered P, W, V] r then some (st, W) else none)

private theorem assoc {α β γ : Type} (g : Game α) (f : α → Game β) (k : β → Game γ) :
    (g.bind f).bind k = g.bind (fun a => (f a).bind k) := by
  induction g with
  | pure => rfl
  | recv M _ ih => exact congrArg (Game.recv M) (funext ih)
  | draw C b _ ih => exact congrArg (Game.draw C b) (funext ih)

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem after_key (r : Option (List K × K)) :
    (keyEnd vf st τ ch ρ value vals col r).bind (verdict st W V) =
      afterKey vf st W V τ ch ρ value vals col r := by
  rcases r with _ | ⟨kp, last⟩
  · rfl
  simp only [keyEnd, Game.bind, afterKey]
  apply congrArg (Game.recv K)
  funext kv
  by_cases ok : Public vf st τ ch ρ value vals kp last kv <;>
    simp only [accepts_iff, ok, ite_true, ite_false, true_and, false_and, verdict]

omit [Fintype F] [DecidableEq F] in
theorem after_main (r : Option (List K × K)) :
    (mainEnd vf st V τ ch r).bind (verdict st W V) = afterMain vf st W V τ ch r := by
  rcases r with _ | ⟨pt, last⟩
  · rfl
  simp only [mainEnd, afterMain, Game.bind, assoc, after_key]

theorem rejoin :
    afterTables vf st W = .draw (Fin P.lookups → F) (tauBad P W) fun t =>
      .recv (ℕ → F) fun U => (post vf st W U t).bind (verdict st W U) := by
  simp only [afterTables, post, Game.bind, assoc, after_main]

theorem avoids (h : (afterTables vf st W).Avoids
      (fun r => ∀ o, r = some o → Relation P o.1 o.2)) (ok : τ ∉ tauBad P W) :
    (post vf st W V τ).Avoids fun r => ∀ u, r = some u →
      Opens ![registered P, W, V] u → Relation P st W := by
  rw [rejoin] at h
  have hs := (avoids_bind _ _ _).mp (h τ ok V)
  apply hs.mono
  rintro _ hr u rfl hOpen
  rw [verdict, ite_eq_left hOpen] at hr
  exact hr _ rfl

theorem density_left {α β : Type} {g : Game α} {f : α → Game β} {ε : ℝ}
    (h : (g.bind f).DensityLe ε) : g.DensityLe ε := by
  induction g with
  | pure => trivial
  | recv _ _ ih => exact fun m => ih m (h m)
  | draw _ _ _ ih => exact ⟨h.1, fun c => ih c (h.2 c)⟩

theorem density {ε : ℝ} (h : (afterTables vf st W).DensityLe ε) :
    (post vf st W V τ).DensityLe ε := by
  rw [rejoin] at h
  exact density_left (h.2 τ V)

omit [Fintype F] [DecidableEq F] in
theorem align (W' V' : ℕ → F) :
    Early.Align Eq (Early.game (post vf st W V τ)) (Early.game (post vf st W' V' τ)) := by
  apply Early.Align.draw
  intro u
  apply Early.Align.bind (Early.sumcheck_align ..)
  rintro (_ | ⟨pt, last⟩) _ rfl
  · exact .done rfl
  apply Early.Align.read
  intro v
  apply Early.Align.draw
  intro c
  apply Early.Align.bind (Early.sumcheck_align ..)
  rintro (_ | ⟨kp, x⟩) _ rfl
  · exact .done rfl
  exact .read fun _ => .done rfl

open NightstreamFPrime.Spec.Compression.Akita.Extract

omit [Fintype F] [DecidableEq F] in
theorem fits {Reply : Type} [Fintype Reply]
    (cs : ∃ f : Reply → Challenges P, Fair f) (scalar : ∃ f : Reply → K, Fair f)
    (point : ∃ f : Reply → Fin vf.columnVars → K, Fair f) :
    Early.Fits Reply (post vf st W V τ) (P.witnessVars + (P.laneVars + P.keyBlockVars) + 2) := by
  refine ⟨by omega, cs, fun u => ?_⟩
  rw [show P.witnessVars + (P.laneVars + P.keyBlockVars) + 2 - 1 =
      P.witnessVars + (P.laneVars + P.keyBlockVars + 1) by omega]
  apply Early.fits_bind (Early.sumcheck_fits scalar ..)
  rintro (_ | ⟨pt, last⟩)
  · trivial
  intro v
  refine ⟨by omega, point, fun c => ?_⟩
  rw [Nat.add_sub_cancel, ← Nat.add_zero (P.laneVars + P.keyBlockVars)]
  apply Early.fits_bind (Early.sumcheck_fits scalar ..)
  rintro (_ | ⟨kp, x⟩)
  · trivial
  exact fun _ => trivial

end Split
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Split.accepts_iff
#audit_axioms ProtogaLattice.Akita.K30.Split.after_key
#audit_axioms ProtogaLattice.Akita.K30.Split.after_main
#audit_axioms ProtogaLattice.Akita.K30.Split.rejoin
#audit_axioms ProtogaLattice.Akita.K30.Split.avoids
#audit_axioms ProtogaLattice.Akita.K30.Split.density_left
#audit_axioms ProtogaLattice.Akita.K30.Split.density
#audit_axioms ProtogaLattice.Akita.K30.Split.align
#audit_axioms ProtogaLattice.Akita.K30.Split.fits
