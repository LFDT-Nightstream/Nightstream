import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaClock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitProfile

/-! # One random word for selective gamma replay and the private sampler -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open Lazy (Word Source)
open Restoration (GammaWords decodeTape gammaLimit gammaClock finiteLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)

def randomWidth (B s h : ℕ) := (128+s)*h + B

def randomSplit (B s h : ℕ) : Word (randomWidth B s h) ≃ GammaWords s h × Word B :=
  (Source.splitBits ((128+s)*h) B).trans ((Source.packetBits (128+s) h).prodCongr (Equiv.refl _))

def randomLimit (N n L B s h : ℕ) := gammaLimit N s h + clockLimit N n L B

noncomputable def randomRun (p : World) (w : Word (randomWidth B s h)) (ticks : ℕ) :
    Option (Option E × Option (Option (ReturnProof a seed))) :=
  let parts := randomSplit B s h w
  gammaClock a seed A s h p parts.1 (fun z left =>
    (timed a seed A slack m n N d L p B parts.2 left).map fun out => (z.1,out)) ticks

local notation "runBoth" => randomRun a seed A slack m n N d L B s h
local notation "samplerOut" => compact a seed A slack m n N d L
attribute [local irreducible] result Finset.expect timed compact Restoration.program randomSplit

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem random_cutoff (p : World) (w : Word (randomWidth B s h)) :
    let parts := randomSplit B s h w
    let gamma := (Restoration.program a seed A h (decodeTape s h parts.1)).run p
    ∃ used ≤ randomLimit N n L B s h, ∀ ticks, runBoth p w ticks =
      if used ≤ ticks then some (gamma.1,samplerOut p B parts.2) else none := by
  intro parts gamma
  obtain ⟨u,cap,eq⟩ := timed_cutoff a seed A slack m n N d L p budget B parts.2
  have trace := Restoration.gamma_worst a seed A s h p parts.1 N budget
  refine ⟨_,Nat.add_le_add trace cap,fun ticks => ?_⟩
  rw [randomRun]
  rw [Restoration.gamma_clock,Restoration.pay]
  rw [eq]
  unfold parts
  split_ifs <;> first | rfl | omega

theorem random_exact (p : World) (w : Word (randomWidth B s h)) (ticks : ℕ)
    (enough : randomLimit N n L B s h ≤ ticks) :
    let parts := randomSplit B s h w
    runBoth p w ticks =
      some (((Restoration.program a seed A h (decodeTape s h parts.1)).run p).1,samplerOut p B parts.2) := by
  obtain ⟨u,cap,eq⟩ := random_cutoff a seed A slack m n N d L B s h budget p w
  rw [eq,ite_eq_left (cap.trans enough)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
