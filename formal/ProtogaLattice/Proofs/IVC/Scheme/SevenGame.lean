import ProtogaLattice.Proofs.IVC.Scheme.SevenFresh
import ProtogaLattice.Proofs.IVC.Scheme.RadixFold

/-! # The split compression game on radix-7 lanes -/

namespace ProtogaLattice.Exec.IVC.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane
open scoped Matrix

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

variable [Fact q.Prime] [Fact (NonSquare q r)] {k : ℕ}

def sevenBound (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (steps : Fin k → ℕ) (c : Fin k) : ℕ :=
  (steps c - 1) * 128 * ((X c).b - 1)

structure SevenSetup (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q (2 ^ ℓ₀))
  key : ∀ c, (X c).key = A
  idx : ∀ c, (X c).idx = binEquiv ℓ₀
  gate : Runs X → Prop
  lookups : ℕ
  rowVars : ℕ
  layout : (steps : Fin k → ℕ) → Compress.Layout (claimCount steps)
  columnVars : (Fin k → ℕ) → ℕ
  zeros : (Fin k → ℕ) → ℕ

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))
def SevenFreshOK (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) : Prop :=
  Y.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ Y.b - 1) ∧
    Y.dk.cs.satC (RadixSeven.pubZC Y.lay Y.dk.cs u.2 w) = true

omit [Fact (NonSquare q r)] in

theorem sevenFreshOK_of (Y : LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (u : Y.types.Fresh)
    (w : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀))
    (commit : Y.key.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = fun i => RqC.toRq (u.1 i))
    (norm : (negaNorm q (2 ^ ℓ₀)).vecNorm (fun j => RqC.toRq (w j)) ≤ Y.b - 1)
    (sat : Y.dk.cs.toSpec.Sat (pubSubst Y.dk.cs.pubSet (Y.dk.cs.pubVals u.2)
      (Seven.freshZ Y.lay.span fun j => RqC.toRq (w j)))) :
    SevenFreshOK Y u w := by
  refine ⟨funext fun i => RqC.toRq_injective ?_, fun j => ?_, ?_⟩
  · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit]
    exact congrFun commit i
  · rw [RqC.infNorm_eq_negaInfNorm]
    have := (negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff.mp norm j
    rwa [negaNorm_norm] at this
  · rw [FqCCS.satC_iff, RadixSeven.toZ_pubZC]
    exact sat
namespace SevenSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : SevenSetup X)

noncomputable abbrev argParams (steps : Fin k → ℕ) :
    Compression.Verifier.Params (ZMod q) (Fq2 q r) :=
  Seven.params (E := Fq2 q r) (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => sevenBound X steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps)

noncomputable def vf (steps : Fin k → ℕ) : VerifierData (S.argParams steps) :=
  Seven.laneVerifier (S.A.map RqC.toRq) (fun i => layOf X (claimAt steps i).1)
    (fun i => privOf X (claimAt steps i).1) (fun i => sevenBound X steps (claimAt steps i).1)
    (fun i => (claimAt steps i).2) S.lookups S.rowVars (S.layout steps) (S.columnVars steps)
    (S.zeros steps)

noncomputable def freshSlice (steps : Fin k → ℕ) (W : ℕ → ZMod q) (c : Fin k) :
    Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀) :=
  sliceWitness W ((S.layout steps).witness (claimIndex steps (c, false) (mem_fresh steps c)))

noncomputable abbrev freshTablesOf (runs : Runs X) (c : Fin k)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin (ℓ₀ + ℓ₁) → Fq2 q r) → Fin (s + 2) → ℕ → Fq2 q r :=
  Seven.freshTables (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
    (layOf X c) w

noncomputable def freshRun (runs : Runs X) (W : ℕ → ZMod q) (c : Fin k) :
    Game (Option (FreshOut (Fq2 q r) (ℓ₀ + ℓ₁))) :=
  freshGame (ℓ₀ + ℓ₁) (freshDegree (X c))
    (freshNCTable (X c).b (S.freshSlice (stepsOf runs) W c))
    (Seven.freshCCSTable (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
      (layOf X c) (S.freshSlice (stepsOf runs) W c))
    (freshTablesOf runs c (S.freshSlice (stepsOf runs) W c))
    (freshComb (X c).dk.cs.toSpec (X c).b)

structure Fits (ε : ℝ) (steps : Fin k → ℕ) : Prop where
  wf : WellFormed (S.argParams steps)
  counts : CountsNonzero (S.argParams steps)
  columns : S.lookups ≤ 2 ^ (S.vf steps).columnVars
  rows : κ ≤ 2 ^ S.rowVars
  key_fits : ∀ i, ((S.layout steps).witness i).vars - ℓ₀ ≤ (S.layout steps).keyBlockVars
  error_le : error (S.vf steps) ≤ ε
  fresh_le : ∀ c, ((ℓ₀ + ℓ₁ + freshDegree (X c) : ℕ) : ℝ) / Fintype.card (Fq2 q r) ≤ ε

def Premises (ε : ℝ) : Prop :=
  0 ≤ ε ∧ ∀ steps : Fin k → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ (X c).L) → S.Fits ε steps

noncomputable def game (link : StateLinks X := fun _ => RunProof.stateLink) : Game (Option (Outcome X)) :=
  .recv (Runs X) fun runs => by
    classical
    exact if S.gate runs ∧ ∀ c, (runs c).Pre (link c) then
      .recv (ℕ → ZMod q) fun W =>
        Game.bind (allOf k (S.freshRun runs W)) fun fo => match fo with
          | none => .pure none
          | some f => .recv (Statement (S.argParams (stepsOf runs))) fun st =>
              Game.bind (afterTables (S.vf (stepsOf runs)) st W) fun res =>
                .pure (res.bind fun o =>
                  if CompressSetup.Checks runs f st ∧ o = (st, W) then some ⟨runs, f, st, W⟩ else none)
    else .pure none

noncomputable def runningWitness (o : Outcome X) (c : Fin k) : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀) :=
  if h : 2 ≤ (o.1 c).steps then
    sliceWitnessC o.2.2.2 ((S.layout (stepsOf o.1)).witness
      (claimIndex (stepsOf o.1) (c, true) (mem_running h)))
  else 0

noncomputable def freshWitness (o : Outcome X) (c : Fin k) : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀) :=
  sliceWitnessC o.2.2.2 ((S.layout (stepsOf o.1)).witness
    (claimIndex (stepsOf o.1) (c, false) (mem_fresh _ c)))

def Clear (o : Outcome X) (link : StateLinks X := fun _ => RunProof.stateLink) : Prop :=
  ∀ c, (o.1 c).Pre (link c) ∧ RadixSeven.laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (sevenBound X (stepsOf o.1) c) (o.1 c).running (S.runningWitness o c) = true ∧
    SevenFreshOK (X c) (o.1 c).fresh (S.freshWitness o c)

end SevenSetup
namespace SevenSetup

variable {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {S : SevenSetup X}
theorem clear_of_layout {runs : Runs X} {link : StateLinks X}
    (wf : WellFormed (S.argParams (stepsOf runs))) (pre : ∀ c, (runs c).Pre (link c))
    {f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)}
    {st : Fin (claimCount (stepsOf runs)) → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (holds : Relation (S.argParams (stepsOf runs)) st W) (checks : CompressSetup.Checks runs f st)
    (fresh : ∀ c, (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
        (freshTablesOf runs c (S.freshSlice (stepsOf runs) W c) (f c).1)
        (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1 →
      (∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := Fq2 q r) (X c).b
        (S.freshSlice (stepsOf runs) W c) i = 0) ∧
      ∀ i < 2 ^ (ℓ₀ + ℓ₁), Seven.freshCCSTable (E := Fq2 q r) (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (S.freshSlice (stepsOf runs) W c) i = 0)
    (lengths : ∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁) :
    S.Clear ⟨runs, f, st, W⟩ link := by
  intro c
  refine ⟨pre c, ?_, ?_⟩
  · by_cases two : 2 ≤ (runs c).steps
    · have at_i : claimAt (stepsOf runs) (claimIndex (stepsOf runs) (c, true) (mem_running two)) =
          (c, true) := claimAt_claimIndex _ _ _
      have check := checks (claimIndex (stepsOf runs) (c, true) (mem_running two))
      rw [at_i] at check
      have rel := Seven.claim_sound bF (S.A.map RqC.toRq) (fun i => layOf X (claimAt (stepsOf runs) i).1)
        (fun i => privOf X (claimAt (stepsOf runs) i).1)
        (fun i => sevenBound X (stepsOf runs) (claimAt (stepsOf runs) i).1)
        (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs))
        (fun _ => toLaneAcc (binEquiv ℓ₀) (X c).bits (runs c).running)
        (fun _ => laneScale (X c).bits (runs c).running) st W wf.blocks_fit holds
        (claimIndex (stepsOf runs) (c, true) (mem_running two)) (by simp only [at_i])
        (toLaneAcc_G_zero _ _) (by simp only [at_i]; exact check)
      simp only [at_i] at rel
      have hd : RadixSeven.laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
          (sevenBound X (stepsOf runs) c) (runs c).running
          (sliceWitnessC W ((S.layout (stepsOf runs)).witness
            (claimIndex (stepsOf runs) (c, true) (mem_running two)))) = true := by
        rw [RadixSeven.laneDecide_iff, S.key c, S.idx c]
        have same : (fun j => RqC.toRq (sliceWitnessC (lv := ℓ₀) W
            ((S.layout (stepsOf runs)).witness
              (claimIndex (stepsOf runs) (c, true) (mem_running two))) j)) =
            sliceWitness W ((S.layout (stepsOf runs)).witness
              (claimIndex (stepsOf runs) (c, true) (mem_running two))) :=
          funext fun j => toRq_sliceWitnessC (lv := ℓ₀) (ℓ₁ := ℓ₁) W _ j
        rw [same]
        exact rel
      have witness : S.runningWitness ⟨runs, f, st, W⟩ c =
          sliceWitnessC W ((S.layout (stepsOf runs)).witness
            (claimIndex (stepsOf runs) (c, true) (mem_running two))) := by
        rw [runningWitness, dite_eq_left two]
      rw [witness]
      exact hd
    · have one : (runs c).steps = 1 := by have := (pre c).1; omega
      have zero : S.runningWitness ⟨runs, f, st, W⟩ c = 0 := by
        rw [runningWitness, dite_eq_right two]
      rw [zero, (pre c).2.2.2 one]
      have bound : sevenBound X (stepsOf runs) c = 0 := by
        simp only [sevenBound, stepsOf, one, Nat.sub_self, zero_mul]
      rw [bound]
      exact (RadixSeven.laneDecide_iff _ _ _ _ _ _ _ _).mpr (RadixSeven.laneInitAcc_valid _ _ _ _ _)
  · have at_i : claimAt (stepsOf runs) (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c)) =
        (c, false) := claimAt_claimIndex _ _ _
    have check := checks (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c))
    rw [at_i] at check
    obtain ⟨commit, final⟩ := Seven.freshCheck_truth (S.A.map RqC.toRq)
      (fun i => layOf X (claimAt (stepsOf runs) i).1) (fun i => privOf X (claimAt (stepsOf runs) i).1)
      (fun i => sevenBound X (stepsOf runs) (claimAt (stepsOf runs) i).1)
      (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs)) st W
      holds (claimIndex (stepsOf runs) (c, false) (mem_fresh _ c)) (X c).b (X c).dk.cs.toSpec
      (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c)
      (by simp only [at_i]) (by simp only [at_i, privOf]) (fun i => RqC.toRq ((runs c).fresh.1 i))
      (f c).1 (f c).2.1 (pointFn (ℓ₀ + ℓ₁) (f c).2.2.1) (f c).2.2.2 check
    rw [ofFn_pointFn (lengths c)] at final
    obtain ⟨hNC, hCCS⟩ := fresh c final
    obtain ⟨norm, sat⟩ := Seven.fresh_valid _ _ _ _ _ _ hNC hCCS
    have same : (fun j => RqC.toRq (S.freshWitness ⟨runs, f, st, W⟩ c j)) =
        S.freshSlice (stepsOf runs) W c :=
      funext fun j => toRq_sliceWitnessC (lv := ℓ₀) (ℓ₁ := ℓ₁) W _ j
    refine sevenFreshOK_of (X c) _ _ ?_ ?_ ?_
    · rw [S.key c, same]
      exact commit
    · rw [same]
      exact norm
    · rw [same]
      exact sat

variable (S)
theorem game_ends (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Ends fun res => ∀ o, res = some o → (S.gate o.1 ∧ ∀ c, (o.1 c).Pre (link c)) ∧
    (∀ c, (o.2.1 c).2.2.1.length = ℓ₀ + ℓ₁) ∧ CompressSetup.Checks o.1 o.2.1 o.2.2.1 := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    rw [ends_bind]
    refine (allOf_ends k (S.freshRun runs W) (fun _ o => o.2.2.1.length = ℓ₀ + ℓ₁)
      fun c => freshGame_ends).mono fun fo lengths => ?_
    rcases fo with _ | f
    · intro o ho
      cases ho
    · intro st
      rw [ends_bind]
      refine Ends.of_forall (fun res o ho => ?_) _
      rcases res with _ | a
      · cases ho
      · simp only [Option.bind_some] at ho
        split_ifs at ho with hc
        cases ho
        exact ⟨pre, lengths f rfl, hc.1⟩
  · intro o ho
    cases ho

theorem game_avoids {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).Avoids fun res => ∀ o, res = some o → S.Clear o link := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    have fits := prem.2 _ (CompressSetup.steps_of_pre pre.2)
    rw [avoids_bind]
    have fresh := (allOf_avoids k (S.freshRun runs W) _ fun c =>
      freshGame_avoids (Seven.freshTruth (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
        (S.freshSlice (stepsOf runs) W c))).and_ends
      (allOf_ends k (S.freshRun runs W) (fun _ o => o.2.2.1.length = ℓ₀ + ℓ₁)
        fun c => freshGame_ends)
    refine fresh.mono fun fo ⟨hfo, lengths⟩ => ?_
    rcases fo with _ | f
    · intro o ho
      cases ho
    · intro st
      rw [avoids_bind]
      have main : (afterTables (S.vf (stepsOf runs)) st W).Avoids fun res =>
          ∀ a, res = some a → Relation (S.argParams (stepsOf runs)) a.1 a.2 :=
        Compression.Verifier.game_avoids (S.vf (stepsOf runs)) fits.wf
          fits.counts
          (Seven.matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) fits.columns fits.rows fits.key_fits st W
      refine main.mono fun res hres o ho => ?_
      rcases res with _ | a
      · cases ho
      · simp only [Option.bind_some] at ho
        split_ifs at ho with hc
        cases ho
        obtain ⟨checks, same⟩ := hc
        have rel := hres a rfl
        rw [same] at rel
        exact clear_of_layout fits.wf pre.2 rel checks (fun c => hfo f rfl c) (lengths f rfl)
  · intro o ho
    cases ho

theorem game_densityLe {ε : ℝ} (prem : S.Premises ε) (link : StateLinks X := fun _ => RunProof.stateLink) :
    (S.game link).DensityLe ε := by
  intro runs
  dsimp only
  split_ifs with pre
  · intro W
    have fits := prem.2 _ (CompressSetup.steps_of_pre pre.2)
    refine densityLe_bind (allOf_densityLe k _ fun c =>
      (freshGame_densityLe (Seven.freshTruth (X c).dk.cs.toSpec (X c).dk.cs.pubSet
        ((X c).dk.cs.pubVals (runs c).fresh.2) (layOf X c) (X c).b
        (S.freshSlice (stepsOf runs) W c)) (Nat.le_add_right 1 _)).mono
        (fits.fresh_le c)) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun fo _ => ?_
    rcases fo with _ | f
    · trivial
    · intro st
      exact densityLe_bind
        (((Compression.Verifier.game_densityLe (S.vf (stepsOf runs)) fits.wf).mono
          fits.error_le) st W) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
        fun _ _ => trivial
  · trivial

theorem sound {ε : ℝ} (prem : S.Premises ε) (st : Strategy (Option (Option (Outcome X))))
    (Q : ℕ) (link : StateLinks X := fun _ => RunProof.stateLink) :
    prob st (restore (S.game link) Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o link) ≤ Q * ε :=
  restore_sound (S.game link) st (fun res => ∀ o, res = some o → S.Clear o link) ε (S.game_avoids prem link)
    (S.game_densityLe prem link) prem.1 Q

end SevenSetup
end ProtogaLattice.Exec.IVC.Lane
