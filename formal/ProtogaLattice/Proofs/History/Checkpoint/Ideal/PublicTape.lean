import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicBudget

/-! # The finite input to the machine contains only the seed and three uniform bit strings -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)

abbrev FiniteTrial (b cap J h : ℕ) := Seed × Word b × Word cap × Word (publicWords J h)

def rawTrial {b cap J h : ℕ} (x : FiniteTrial b cap J h) :=
  seedBits (List.ofFn x.1) ++ List.ofFn x.2.1 ++ List.ofFn x.2.2.1 ++ List.ofFn x.2.2.2

theorem raw_length {b cap J h : ℕ} (x : FiniteTrial b cap J h) :
    (rawTrial x).length = 256 + b + cap + 1024*h*J := by
  simp only [rawTrial,seedBits_length,List.length_ofFn,List.length_append,publicWords]

def readRaw (b cap J h : ℕ) (xs : List Bool) : Option (FiniteTrial b cap J h) := do
  let z ← takeSeed xs
  let (t,ys) ← takeWord b (xs.drop 256)
  let (u,bs) ← takeWord cap ys
  let (r,rest) ← takeWord (publicWords J h) bs
  if rest = [] then some (z,t,u,r) else none

theorem read_raw {b cap J h : ℕ} (x : FiniteTrial b cap J h) : readRaw b cap J h (rawTrial x) = some x := by
  obtain ⟨z,t,u,r⟩ := x
  simp only [readRaw,rawTrial,List.append_assoc,(seed_prefix z _).1,(seed_prefix z _).2,
    word_prefix,Option.bind_eq_bind,Option.bind_some]
  have tail := word_prefix r []
  rw [List.append_nil] at tail
  rw [tail]
  rfl

noncomputable def finiteMean {b cap J h : ℕ} (g : FiniteTrial b cap J h → ℝ) :=
  𝔼 z, 𝔼 t, 𝔼 u, 𝔼 r, g (z,t,u,r)

theorem uniform_trial {b cap J h : ℕ} (g : FiniteTrial b cap J h → ℝ) :
    finiteMean g = 𝔼 x, g x := by
  unfold FiniteTrial at *
  simp only [finiteMean,← expect_product',univ_product_univ]

variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "T" => FiniteTrial b cap (limit N m) h
noncomputable def finiteRun (x : T) :=
  simulate F slack m n N k cap h x.1 x.2.1 x.2.2.1 x.2.2.2

noncomputable def returned (x : T) : Entry :=
  ((finiteRun F slack m n N k cap h x).map entryOf).getD ⟨(F x.1 x.2.1).1,List.ofFn x.1,none⟩

noncomputable def reportProgram (bits : List Bool) :=
  ((readRaw b cap (limit N m) h bits).map (packed ∘ returned F slack m n N k cap h)).getD []

theorem report_program :
    reportProgram F slack m n N k cap h ∘ rawTrial = packed ∘ returned F slack m n N k cap h := by
  funext x
  rw [Function.comp_apply,reportProgram,read_raw]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
