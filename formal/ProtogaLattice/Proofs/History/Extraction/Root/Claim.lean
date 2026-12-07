import ProtogaLattice.Proofs.History.Extraction.Opening.Chain
import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport

/-! # Selecting the initial history claim from the submitted clear-proof bytes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryRootClaim

open Protocols.IVC HistoryChainExperiment HistoryChainLoss InitialHistoryRecord PhysicalBitProgram
open SeededRecursiveUpdate (Seed)

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Statement (z : Seed) := (app : Application) × Claim (app.lane (List.ofFn z)).types
  (app.lane (List.ofFn z)).types.RunningWitness

def input (z : Seed) (v : Statement z) : Input := ⟨⟨z,v.1⟩,v.2⟩

def rejected (app : Application) (z : Seed) : Statement z := ⟨app,⟨1,0,0,none⟩⟩

def select (base : Wire) (fallback : Application) (z : Seed) (bs : List Bool) : Statement z :=
  ((base.statement (List.ofFn z)).decode bs).getD (rejected fallback z)

def claim (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) (u : Root a) : Input :=
  input u.1 (select base fallback u.1 (attackOutput A u))

theorem setup (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) (u : Root a) :
    (claim base fallback A u).1.seed = u.1 := rfl

theorem decoded (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) (u : Root a) :
    decodedStatement base (claim base fallback A u) (attackOutput A u) := by
  change ∀ d : Statement u.1, (base.statement (List.ofFn u.1)).decode (attackOutput A u) = some d → _
  intro d read
  change d = select base fallback u.1 (attackOutput A u)
  simp only [select,read,Option.getD_some]

theorem accepted_iff (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) (depth : ℕ) (u : Root a) :
    accepted depth (claim base fallback A u) ↔ ∃ v : Statement u.1,
      (base.statement (List.ofFn u.1)).decode (attackOutput A u) = some v ∧
      v.2.steps ≤ depth ∧ clearAccepts v.1 (List.ofFn u.1) v.2 := by
  let read := (base.statement (List.ofFn u.1)).decode (attackOutput A u)
  change accepted depth (input u.1 (read.getD (rejected fallback u.1))) ↔ ∃ v, read = some v ∧ _
  cases read with
  | none =>
    simp only [Option.getD_none, reduceCtorEq, false_and, exists_false, iff_false]
    intro ok
    have bad := ok.2
    change (fallback.lane (List.ofFn u.1)).verify 1 0 0 none = .ok () at bad
    simp only [LaneIVC.verify, Nat.one_ne_zero, false_and, ite_false] at bad
    cases bad
  | some v =>
    simp only [Option.getD_some,Option.some.injEq,exists_eq_left']
    rfl

def size (z : Seed) (v : Statement z) := (source (input z v)).length

noncomputable def width (base : Wire) (fallback : Application) (attack : MachineProfile) : ℕ :=
  max ((OutputSupport.range attack (fun z => base.statement (List.ofFn z)) size).sup id)
    (Finset.univ.sup (fun z => size z (rejected fallback z)))

attribute [local irreducible] OutputSupport.range OutputSupport.cap

theorem sized (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile}
    (admitted : attack.Admits a A) (u : Root a) :
    (source (claim base fallback A u)).length ≤ width base fallback attack := by
  classical
  change size u.1 (select base fallback u.1 (attackOutput A u)) ≤ _
  cases h : (base.statement (List.ofFn u.1)).decode (attackOutput A u) with
  | none =>
    simp only [select,h,Option.getD_none]
    exact (Finset.le_sup (f := fun z => size z (rejected fallback z)) (Finset.mem_univ u.1)).trans (le_max_right ..)
  | some v =>
    simp only [select,h,Option.getD_some]
    have mem : size u.1 v ∈ OutputSupport.range attack (fun z => base.statement (List.ofFn z)) size :=
      OutputSupport.in_range admitted _ size u.1 (attackerCoins a u.1 u.2) h
    exact (Finset.le_sup (f := id) mem).trans (le_max_left ..)

/-- This finite table budgets every encoded seed and attacker tape prefix before choosing the attacker. -/
noncomputable def profile (base : Wire) (fallback : Application) (attack : MachineProfile) :=
  FiniteStageAdvance.boundedProfile (513 + attack.tape.eval 256) (width base fallback attack)

theorem producer (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile}
    (admitted : attack.Admits a A) : Nonempty (PhysicalRecursiveStage.TapeMachine (profile base fallback attack)
      (rootEncoding a) raw (source ∘ claim base fallback A)) := by
  apply PhysicalRecursiveStage.of_realizes
  apply FiniteStageAdvance.realizes_with_bounds
  · intro u
    change (extractorInput (seedBits (List.ofFn u.1)) (List.ofFn u.2)).length ≤ _
    rw [extractorInput_length,seedBits_length,List.length_ofFn,List.length_ofFn]
    exact Nat.add_le_add_left (admitted.1 256) 513
  · exact sized base fallback A admitted

open Protocols.IVC HistoryOpeningChain in
noncomputable def submittedProfile (base : Wire) (fallback : Application) (attack : MachineProfile)
    (depth : ℕ) (budget : Schedule) (rc sc : ℕ) (rt st : Polynomial ℕ) : MachineProfile :=
  let w := Polynomial.C (HistoryRootClaim.width base fallback attack)
  let root := AdaptiveUpdateStage.boundedProfile (HistoryRootClaim.profile base fallback attack) w rc rt
  profileAfter budget sc st depth 0 root ((Polynomial.X + 1 + rt * Polynomial.C rc).comp w)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryRootClaim
