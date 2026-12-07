import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge

/-!
# Coupling the history extractor and primitive evidence machines on a common tape

DR-018 A2–A4. A single seed-dependent evidence machine samples the original attacker's coins
and the extractor's coins successively. Splitting its tape preserves both uniform marginals.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Protocols.IVC
open scoped BigOperators

abbrev Coins (n : ℕ) := Fin n → Bool

def splitCoins (a e : ℕ) : Coins (a + e) ≃ Coins a × Coins e where
  toFun t := (fun i => t (i.castAdd e), fun j => t (Fin.natAdd a j))
  invFun t := Fin.append t.1 t.2
  left_inv t := Fin.append_castAdd_natAdd
  right_inv t := by simp only [Fin.append_left, Fin.append_right, Prod.mk.eta]

def framedLength (n r : ℕ) := n + 1 + n + r

theorem extractorInput_length (x y : List Bool) :
    (extractorInput x y).length = framedLength x.length y.length := by
  simp [extractorInput, framedLength]
  omega

def jointBits (a e : ℕ → ℕ) (n : ℕ) := a n + e (framedLength n (a n))

def privateCoins {a e : ℕ → ℕ} (x : List Bool) (r : Coins (a x.length))
    : Coins (e (framedLength x.length (a x.length))) ≃ Coins (e (extractorInput x (List.ofFn r)).length) :=
  Equiv.cast (by rw [extractorInput_length, List.length_ofFn])

/-- The evidence producer reruns the attacker and extractor on the two blocks of its own
tape. Its output formatter receives the public input and both outputs on those exact coins. -/
def jointOutput {a e : ℕ → ℕ} (A : Run a) (E : Run e)
    (pack : List Bool → List Bool → List Bool → List Bool) : Run (jointBits a e) :=
  fun x t =>
    let (r,v) := splitCoins (a x.length) (e (framedLength x.length (a x.length))) t
    pack x (A x r) (E (extractorInput x (List.ofFn r)) (privateCoins x r v))

open Classical in
theorem tape_share (a e : ℕ) (P : Coins a → Coins e → Prop) :
    ((Finset.univ.filter fun t => P ((splitCoins a e) t).1 ((splitCoins a e) t).2).card : ℚ) /
      2 ^ (a + e) = (∑ r, ((Finset.univ.filter (P r)).card : ℚ) / 2 ^ e) / 2 ^ a := by
  classical
  let good : {t : Coins (a + e) // P ((splitCoins a e) t).1 ((splitCoins a e) t).2} ≃
      (r : Coins a) × {v : Coins e // P r v} :=
    ((splitCoins a e).subtypeEquiv (p := fun t => P ((splitCoins a e) t).1 ((splitCoins a e) t).2)
      (q := fun p => P p.1 p.2) (fun _ => Iff.rfl)).trans (Equiv.subtypeProdEquivSigmaSubtype P)
  rw [← Fintype.card_subtype, Fintype.card_congr good, Fintype.card_sigma, Nat.cast_sum,
    ← Finset.sum_div, pow_add]
  simp only [Fintype.card_subtype]
  ring

open Classical in
theorem joint_output_chance {a e : ℕ → ℕ} (n : ℕ) (A : Run a) (E : Run e)
    (pack : List Bool → List Bool → List Bool → List Bool) (event : List UInt8 → List Bool → Prop) :
    evidenceChance n (jointOutput A E pack) event =
      advantage n (fun s atk ext => event s (pack (seedBits s) atk ext)) A E := by
  classical
  unfold evidenceChance advantage
  congr 1
  apply Finset.sum_congr rfl
  intro z _
  let seed := List.ofFn z
  let x := seedBits seed
  let P (r : Coins (a x.length)) (v : Coins (e (framedLength x.length (a x.length)))) :=
    event seed (pack x (A x r) (E (extractorInput x (List.ofFn r)) (privateCoins x r v)))
  change _ = (∑ r, loss _ A E seed r) / 2 ^ a x.length
  rw [show ((Finset.univ.filter fun t => event seed (jointOutput A E pack x t)).card : ℚ) /
      2 ^ jointBits a e x.length =
        (∑ r, ((Finset.univ.filter (P r)).card : ℚ) / 2 ^ e (framedLength x.length (a x.length))) /
          2 ^ a x.length from tape_share _ _ P]
  congr 1
  apply Finset.sum_congr rfl
  intro r _
  unfold loss
  dsimp only
  have len : (extractorInput x (List.ofFn r)).length = framedLength x.length (a x.length) := by
    rw [extractorInput_length, List.length_ofFn]
  let win := fun v => event seed (pack x (A x r) (E (extractorInput x (List.ofFn r)) v))
  have eqc := Fintype.card_congr ((privateCoins (e := e) x r).subtypeEquiv
    (p := P r) (q := win) fun _ => Iff.rfl)
  simp only [Fintype.card_subtype] at eqc
  change _ = ((Finset.univ.filter win).card : ℚ) / 2 ^ e (extractorInput x (List.ofFn r)).length
  rw [eqc]
  exact congrArg (fun m => ((Finset.univ.filter win).card : ℚ) / 2 ^ e m) len.symm

abbrev Event := List UInt8 → List Bool → List Bool → Prop

open Classical in
theorem loss_union {a e : ℕ → ℕ} (A : Run a) (E : Run e) (P Q : Event)
    (seed : List UInt8) (r : Coins (a (seedBits seed).length)) :
    loss (fun s x y => P s x y ∨ Q s x y) A E seed r ≤ loss P A E seed r + loss Q A E seed r := by
  classical
  unfold loss
  dsimp only
  rw [← add_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  norm_cast
  apply le_trans _ (Finset.card_union_le _ _)
  apply Finset.card_le_card
  intro v hv
  simp only [Finset.mem_filter] at hv
  rcases hv.2 with hp | hq
  · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hp⟩)
  · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hq⟩)

theorem advantage_union {a e : ℕ → ℕ} (n : ℕ) (A : Run a) (E : Run e) (P Q : Event) :
    advantage n (fun s x y => P s x y ∨ Q s x y) A E ≤ advantage n P A E + advantage n Q A E := by
  unfold advantage
  rw [← add_div, ← Finset.sum_add_distrib]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro z _
  rw [← add_div, ← Finset.sum_add_distrib]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact Finset.sum_le_sum fun r _ => loss_union A E P Q _ r

theorem advantage_mono {a e : ℕ → ℕ} (n : ℕ) (A : Run a) (E : Run e) {P Q : Event}
    (h : ∀ s x y, P s x y → Q s x y) : advantage n P A E ≤ advantage n Q A E := by
  classical
  unfold advantage
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro z _
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Finset.sum_le_sum
  intro r _
  unfold loss
  apply div_le_div_of_nonneg_right _ (by positivity)
  norm_cast
  apply Finset.card_le_card
  intro v hv
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, h _ _ _ (Finset.mem_filter.mp hv).2⟩

abbrev EvidenceOutput := List Bool → List Bool → List Bool → List Bool

def residualMiss (wire : Wire) (depth : ℕ) (hash sis : EvidenceOutput) : Event :=
  fun seed x y => missingHistory wire depth seed x y ∧
    ¬ collisionWins wire seed (hash (seedBits seed) x y) ∧ ¬ solutionWins wire seed (sis (seedBits seed) x y)

/-- The two evidence machines sample the same distribution of seed, prover tape and private
extractor tape as the history experiment. Every other accepted miss is charged to residualMiss. -/
theorem shared_tape_bound {a e : ℕ → ℕ} (n depth : ℕ) (wire : Wire) (A : Run a) (E : Run e)
    (hash sis : EvidenceOutput) :
    advantage n (missingHistory wire depth) A E ≤ advantage n (residualMiss wire depth hash sis) A E +
      evidenceChance n (jointOutput A E hash) (collisionWins wire) +
      evidenceChance n (jointOutput A E sis) (solutionWins wire) := by
  classical
  let H : Event := fun s x y => collisionWins wire s (hash (seedBits s) x y)
  let M : Event := fun s x y => solutionWins wire s (sis (seedBits s) x y)
  let bad := residualMiss wire depth hash sis
  have cover : ∀ s x y, missingHistory wire depth s x y → (bad s x y ∨ H s x y) ∨ M s x y := by
    intro s x y missed
    by_cases hm : M s x y
    · exact Or.inr hm
    by_cases hh : H s x y
    · exact Or.inl (Or.inr hh)
    exact Or.inl (Or.inl ⟨missed, hh, hm⟩)
  rw [joint_output_chance, joint_output_chance]
  exact (advantage_mono n A E cover).trans ((advantage_union n A E _ M).trans
    (add_le_add_left (advantage_union n A E bad H) _))

attribute [local instance] Circuit.fact_nonSquare_v1

def terminalBytes (wire : Wire) (seed : List UInt8) (a : Application) :
    Extraction (a.lane seed).types → List Bool
  | .history ws => (wire.history seed a).encode ws
  | .collision x y => (wire.collision seed).encode ⟨a, x, y⟩
  | .broken b => (wire.solution seed).encode ⟨a, b⟩

def reportEvidence : EvidenceOutput := fun _ _ out => out

/-- On the same accepted statement, the terminal bytes recover a history or win one of
the two evidence games. Reachability supplies the counter bounds required by the hash game. -/
theorem terminal_covers (wire : Wire) (depth : ℕ) (seed : List UInt8) (a : Application)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (attack : List Bool)
    (decoded : (wire.statement seed).decode attack = some ⟨a,c⟩)
    (within : c.steps < Params.v1Modulus) (result : Extraction (a.lane seed).types)
    (reached : Reached a seed c (.done result))
    (valid : result.Valid (a.scheme seed) (a.relation seed) c) :
    ¬ residualMiss wire depth reportEvidence reportEvidence seed attack (terminalBytes wire seed a result) := by
  rintro ⟨miss, noHash, noSIS⟩
  cases result with
  | history ws =>
    obtain ⟨a', c', equal, _, _, missing⟩ := miss
    rw [decoded] at equal
    cases Option.some.inj equal
    exact missing ⟨ws, ((wire.history seed a).canonical _ _).mpr rfl, valid⟩
  | collision x y =>
    have bounds := reachedCounterSafe a seed c within reached
    exact noHash ⟨a, x, y, ((wire.collision seed).canonical _ _).mpr rfl,
      bounds.1, bounds.2, valid⟩
  | broken b => exact noSIS ⟨a, b, ((wire.solution seed).canonical _ _).mpr rfl, valid⟩

/-- A machine that returns terminal bytes can be rerun on the combined tape for both evidence
games. Its admission in the two solver budgets and the remaining recursive failures are charged
separately. -/
theorem reduction_of_terminal_machine (depth : ℕ) (wire : Wire)
    (attack extract collide solve : MachineProfile) (ε : ℚ)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), extract.Admits e E ∧
        collide.Admits (jointBits a e) (jointOutput A E reportEvidence) ∧
        solve.Admits (jointBits a e) (jointOutput A E reportEvidence) ∧
        advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    EvidenceReduction depth wire attack extract collide solve ε := by
  intro a A admitted
  obtain ⟨e, E, efficient, collisionCost, solverCost, bound⟩ := machines a A admitted
  exact ⟨e, jointBits a e, jointBits a e, E, jointOutput A E reportEvidence, jointOutput A E reportEvidence,
    efficient, collisionCost, solverCost, (shared_tape_bound 32 depth wire A E reportEvidence reportEvidence).trans
      (add_le_add_left (add_le_add_left bound _) _)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
