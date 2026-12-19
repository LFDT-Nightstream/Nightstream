import ProtogaLattice.Proofs.Compression.Game.RestorationDrawBudget
import ProtogaLattice.Proofs.IVC.Verifier.FinalKnowledge

/-!
# Draw counts on accepting compressed verifier paths

`freshGame` draws alpha and gamma before its sum-check.
`afterTables` draws the lookup, batching and column challenges and runs two sum-checks.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressSetup

open ProtogaLattice.Math Compression Compression.Game Compression.Verifier
open Exec.Compress.Lane

abbrev Present {α : Type} (o : Option α) : Prop := o.isSome

theorem none_min {α : Type} (n : ℕ) :
    MinDraws (.pure (none : Option α)) n Present := by
  simp [MinDraws, Present]

theorem none_ends {α : Type} :
    (Game.pure (none : Option α)).Ends (fun b => ¬ Present b) := by
  simp [Game.Ends, Present]

section Sumcheck

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

theorem sumcheck_min (d : ℕ) (round : List F → Polynomial F) (n : ℕ)
    (point : List F) (claim : F) : MinDraws (sumcheck d round n point claim) n Present := by
  induction n generalizing point claim with
  | zero => exact MinDraws.zero _ _
  | succ n ih =>
    rw [sumcheck]
    intro body
    dsimp only
    split
    · intro x
      exact ih _ _
    · exact none_min _

variable {σ : Type}

theorem fresh_min (n d : ℕ) (H G : ℕ → F)
    (tables : (Fin n → F) → σ → ℕ → F) (comb : F → MvPolynomial σ F) :
    MinDraws (freshGame n d H G tables comb) (n + 2) Present := by
  unfold freshGame
  intro α γ
  have rounds : n + 2 - 1 - 1 = n := by omega
  simpa only [Nat.add_zero,rounds] using (MinDraws.bind (n := n) (m := 0)
    (sumcheck_min d _ n [] 0)
    (by
      apply Ends.of_forall
      intro r absent
      cases r with
      | none => exact none_ends
      | some r => simp [Present] at absent)
    (fun r _ => MinDraws.zero (.pure (r.map fun pv => (α, γ, pv.1, pv.2))) Present))

end Sumcheck

theorem all_min {α : Type} (n d : ℕ) (g : Fin n → Game (Option α))
    (each : ∀ i, MinDraws (g i) d Present) :
    MinDraws (allOf n g) (n*d) Present := by
  induction n with
  | zero => simpa only [allOf,Nat.zero_mul] using (MinDraws.zero (.pure (some (Fin.elim0 : Fin 0 → α))) Present)
  | succ n ih =>
    rw [allOf, Nat.succ_mul, Nat.add_comm (n*d)]
    apply MinDraws.bind (P := Present) (each 0)
    · apply Ends.of_forall
      intro a absent
      cases a with
      | none => exact none_ends
      | some a => simp [Present] at absent
    · intro a present
      cases a with
      | none => simp [Present] at present
      | some a =>
        simpa only [Nat.add_zero] using (MinDraws.bind (n := n*d) (m := 0) (P := Present)
          (ih (fun c => g c.succ) (fun c => each c.succ))
          (by
            apply Ends.of_forall
            intro b absent
            cases b with
            | none => exact none_ends
            | some b => simp [Present] at absent)
          (fun b _ => MinDraws.zero (.pure (b.map fun f => Fin.cons (α := fun _ => α) a f)) Present))

section Argument

open Compression.Lib

variable {F E : Type} [Field F] [Fintype F] [DecidableEq F] [Field E] [Fintype E] [DecidableEq E]
  [Algebra F E] {P : Compression.Verifier.Params F E} (vf : VerifierData P)

omit [Fintype F] [DecidableEq F] in
theorem after_main_min (st : Statement P) (W V : ℕ → F) (τ : Fin P.lookups → F)
    (ch : Challenges P) (r : Option (List E × E)) :
    MinDraws (afterMain vf st W V τ ch r) (P.laneVars + P.keyBlockVars + 1) Present := by
  cases r with
  | none => exact none_min _
  | some r =>
    obtain ⟨p,y⟩ := r
    intro vals col
    have rounds : P.laneVars + P.keyBlockVars + 1 - 1 = P.laneVars + P.keyBlockVars := by omega
    simpa only [Nat.add_zero,rounds] using (MinDraws.bind (n := P.laneVars + P.keyBlockVars) (m := 0)
      (sumcheck_min 2 _ (P.laneVars + P.keyBlockVars) [] vals.2.2)
      (by
        apply Ends.of_forall
        intro o absent
        cases o with
        | none => exact none_ends
        | some o => simp [Present] at absent)
      (fun _ _ => MinDraws.zero _ _))

theorem after_tables_min (st : Statement P) (W : ℕ → F) :
    MinDraws (afterTables vf st W) (P.witnessVars + P.laneVars + P.keyBlockVars + 3) Present := by
  intro τ V ch
  have rounds : P.witnessVars + P.laneVars + P.keyBlockVars + 3 - 1 - 1 =
      P.witnessVars + (P.laneVars + P.keyBlockVars + 1) := by omega
  simpa only [rounds] using (MinDraws.bind (n := P.witnessVars)
    (m := P.laneVars + P.keyBlockVars + 1)
    (sumcheck_min 3 _ P.witnessVars [] (claimedSum P st ch))
    (by
      apply Ends.of_forall
      intro o absent
      cases o with
      | none => exact none_ends
      | some o => simp [Present] at absent)
    (fun o _ => after_main_min vf st W V τ ch o))

end Argument

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  (S : CompressSetup X)

theorem query_floor_for (event : Option (Outcome X) → Prop) (reject : ¬ event none) (extra : ℕ)
    (bound : ∀ o : Outcome X, (∀ c, (o.1 c).Pre) → event (some o) →
      extra ≤ (S.argParams (stepsOf o.1)).witnessVars + (S.argParams (stepsOf o.1)).keyBlockVars) :
    MinDraws S.game (k * (ℓ₀ + ℓ₁ + 2) + (ℓ₀ + 3 + extra)) event := by
  classical
  unfold game
  intro runs
  dsimp only
  split
  next pre =>
    intro W
    apply MinDraws.bind (P := Present) (all_min k _ _ (fun c => fresh_min _ _ _ _ _ _))
    · apply Ends.of_forall
      intro fo absent
      cases fo with
      | none => exact reject
      | some f => simp [Present] at absent
    · intro fo present
      cases fo with
      | none => simp [Present] at present
      | some f =>
        intro st
        let P := S.argParams (stepsOf runs)
        by_cases yes : event (some ⟨runs,f,st,W⟩)
        case neg =>
          apply MinDraws.of_ends
          apply (ends_bind _ _ _).2
          apply Ends.of_forall
          intro out
          cases out with
          | none => exact reject
          | some p =>
            simp only [Option.bind,Ends]
            split
            · exact yes
            · exact reject
        have h := MinDraws.bind (n := P.witnessVars + P.laneVars + P.keyBlockVars + 3) (m := 0)
          (f := fun o : Option (Statement P × (ℕ → ZMod q)) => Game.pure (o.bind fun p =>
            if Checks runs f st ∧ p = (st,W) then some (⟨runs,f,st,W⟩ : Outcome X) else none))
          (after_tables_min (S.vf (stepsOf runs)) st W)
          (by
            apply Ends.of_forall
            intro o absent
            cases o with
            | none => exact reject
            | some o => simp [Present] at absent)
          (fun _ _ => MinDraws.zero _ event)
        apply h.mono
        have fit : extra ≤ P.witnessVars + P.keyBlockVars := bound ⟨runs,f,st,W⟩ pre yes
        have lanes : P.laneVars = ℓ₀ := rfl
        omega
  next _ => exact fun bad => (reject bad).elim

/-- Each accepted path crosses every fresh draw and both argument sum-checks.
The extra term is any uniform lower bound on the main and key-block round counts. -/
theorem query_floor (extra : ℕ)
    (bound : ∀ runs : Runs X, (∀ c, (runs c).Pre) →
      extra ≤ (S.argParams (stepsOf runs)).witnessVars + (S.argParams (stepsOf runs)).keyBlockVars) :
    MinDraws S.game (k * (ℓ₀ + ℓ₁ + 2) + (ℓ₀ + 3 + extra)) (fun result => result.isSome) :=
  S.query_floor_for _ (by simp) extra (fun o pre _ => bound o.1 pre)

theorem false_history_below_query_floor (extra : ℕ)
    (bound : ∀ runs : Runs X, (∀ c, (runs c).Pre) →
      extra ≤ (S.argParams (stepsOf runs)).witnessVars + (S.argParams (stepsOf runs)).keyBlockVars)
    (c : Fin k) (st : Strategy (Result X)) (queries : ℕ)
    (short : queries < k * (ℓ₀ + ℓ₁ + 2) + (ℓ₀ + 3 + extra)) :
    prob st (restore S.game queries []) (FalseHistory c) = 0 := by
  let event (o : Option (Outcome X)) := FalseHistory c (some o)
  have minimum := (S.query_floor extra bound).of_imp (Q := event) (by
    rintro _ ⟨o,equal,_⟩
    cases Option.some.inj equal
    exact rfl)
  have eq : (fun r => ∃ x, r = some x ∧ event x) = FalseHistory c := by
    funext r
    apply propext
    constructor
    · rintro ⟨o,rfl,win⟩
      exact win
    · rintro ⟨o,rfl,wrong⟩
      exact ⟨some o,rfl,o,rfl,wrong⟩
  rw [← eq]
  exact restore_zero_of_lt S.game st event _ queries minimum short

end ProtogaLattice.Exec.IVC.Lane.CompressSetup
