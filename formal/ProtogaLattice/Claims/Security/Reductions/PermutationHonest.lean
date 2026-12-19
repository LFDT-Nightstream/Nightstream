import ProtogaLattice.Proofs.History.Checkpoint.Honest.Depth

/-! # Exact predecessor recovery for the oracle-dependent v1 fold producer -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointBlockChosen (World)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open Restoration (edit)
open HistoryHonest (stateAfter producer initialState referenceProducer)
open Rows.Sampler (compact reserve)
open Kind14Verifier (reference)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Finset.expect compact reserve result Restoration.program
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)

theorem permutation_honest_calls :
    MixedBound (CheckpointPermutation.guard a seed (verified a seed (producer a seed ps))) 135252 :=
  HistoryHonest.calls a seed ps

theorem permutation_honest_accept (z : Fin (a.lane seed).zw → Fin Params.v1Modulus) (i : ℕ)
    (honest : LaneIVC.Honest Params.nega64ChallengeSet z i ps) (pos : 1 ≤ i) (cap : i ≤ 64) (p : World) :
    result (producer a seed ps) (environment a seed p) =
      some (HistoryHonest.response a seed ps (Duplex.oracle ⟨p⟩ (CheckpointPermutation.tag a seed))) :=
  HistoryHonest.result_eq a seed ps z i honest pos cap p

theorem permutation_honest_report (slack m n N d L : ℕ) (p : World) (B : ℕ) (t : Lazy.Word B)
    (e : ReturnProof a seed)
    (out : compact a seed (producer a seed ps) slack m n N d L p B t = some (some e)) :
    e = .inl (.inl (ps.run.w,ps.w)) :=
  HistoryHonest.evidence a seed ps slack m n N d L p B t e out

theorem permutation_honest_changed (n : ℕ) (p : World) (t : Retry.Tape E n) (g : E)
    (hit : ((Restoration.program a seed (producer a seed ps) n t).run p).1 = some g) :
    ∃ r, result (producer a seed ps) (environment a seed p) = some r ∧
      let q := edit (rawInput a seed r.1 p) p g
      ∃ s, result (producer a seed ps) (environment a seed q) = some s ∧
        statement a seed r.1 = statement a seed s.1 ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) :=
  HistoryHonest.changed a seed ps n p t g hit

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus)

theorem permutation_honest_first (p : World) :
    (result (referenceProducer salt x) (environment reference (List.ofFn salt) p)).isSome = true :=
  HistoryHonest.first_accept salt x p

theorem permutation_honest_exact :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w))))) :=
  HistoryHonest.first_exact salt x

theorem permutation_honest_smaller :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^23) (2^23)
        135252 3 (2^41) p (reserve 16 (2^23) 3 (2^41)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w))))) :=
  HistoryHonest.first_smaller salt x

theorem permutation_honest_joint :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w)))) ∧
        (((Restoration.program reference (List.ofFn salt) (referenceProducer salt x) (2^142)) t).run p).1.isSome) :=
  HistoryHonest.first_joint salt x

theorem permutation_honest_depth (i : ℕ) (hi : i < 64) :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (producer reference (List.ofFn salt) (stateAfter salt x i)) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((stateAfter salt x i).run.w,(stateAfter salt x i).w))))) :=
  HistoryHonest.depth_exact salt x i hi

end ProtogaLattice.Claims.Security
