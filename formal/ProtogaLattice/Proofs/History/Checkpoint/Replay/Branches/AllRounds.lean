import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.ProbeCollection
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Trial

/-! # Collecting one physical alternate for each round of the same extraction -/

namespace ProtogaLattice.Exec.IVC.CheckpointAllRounds
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation
  CheckpointLambdaProgram CheckpointNestedBlock OracleComp OracleSpec
open Finset Fintype
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
abbrev Child := World → Option (Sixteen a seed)
abbrev Alternates := Fin 25 → World × Sixteen a seed

noncomputable def probe (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) (j : Fin 25) :
    Option (World × Sixteen a seed) × ℕ :=
  let result := CheckpointRoundTrial.counted a seed A j child n slack bits p
  (result.1.map Prod.snd,result.2)

noncomputable def run (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) :
    Option (Sixteen a seed × Alternates a seed) × ℕ :=
  CheckpointProbeCollection.run (child p) 25 (probe a seed A child n slack bits p)

theorem probe_hit (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) (j : Fin 25)
    (alt : World × Sixteen a seed)
    (hit : (probe a seed A child n slack bits p j).1 = some alt) :
    ∃ orig, child p = some orig ∧ CheckpointRoundTrial.run a seed A j child n slack bits p = some (orig,alt) := by
  change ((CheckpointRoundTrial.counted a seed A j child n slack bits p).1.map Prod.snd) = some alt at hit
  rw [CheckpointRoundTrial.counted_result] at hit
  obtain ⟨⟨orig,q,out⟩,raw,eq⟩ := Option.map_eq_some_iff.mp hit
  change (q,out) = alt at eq
  subst alt
  exact ⟨orig,(CheckpointRoundTrial.run_result a seed A j child n slack bits p orig q out raw).1,raw⟩

theorem run_result (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) (orig : Sixteen a seed) (alts : Alternates a seed)
    (hit : (run a seed A child n slack bits p).1 = some (orig,alts)) :
    child p = some orig ∧ ∀ j, CheckpointRoundTrial.run a seed A j child n slack bits p = some (orig,alts j) := by
  obtain ⟨original,all⟩ := (CheckpointProbeCollection.run_values (child p) 25 _ orig alts).mp hit
  refine ⟨original,?_⟩
  intro j
  obtain ⟨r,orig',retry⟩ := probe_hit a seed A child n slack bits p j (alts j) (all j)
  have eq : r = orig := Option.some.inj (orig'.symm.trans original)
  exact eq ▸ retry

theorem probe_win (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) (j : Fin 25) :
    win (probe a seed A child n slack bits p j).1 =
      win (CheckpointRoundTrial.run a seed A j child n slack bits p) := by
  change win ((CheckpointRoundTrial.counted a seed A j child n slack bits p).1.map Prod.snd) = _
  rw [CheckpointRoundTrial.counted_result]
  cases CheckpointRoundTrial.run a seed A j child n slack bits p <;> rfl

theorem marginal_loss (child : Child a seed) (n slack : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : World) :
    win (child p) - win (run a seed A child n slack bits p).1 ≤
      ∑ j, (win (child p) - win (CheckpointRoundTrial.run a seed A j child n slack bits p)) := by
  have prop (j : Fin 25) : (probe a seed A child n slack bits p j).1.isSome → (child p).isSome := by
    cases got : (probe a seed A child n slack bits p j).1 with
    | none => simp
    | some alt =>
      obtain ⟨orig,yes,_⟩ := probe_hit a seed A child n slack bits p j alt got
      simp [yes]
  simpa only [run,probe_win] using CheckpointProbeCollection.loss (child p) 25 _ prop

variable {S : Type} [Fintype S]

theorem mean_loss (child : S → Child a seed) (n slack : ℕ)
    (bits : S → Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : S → World) :
    (𝔼 s, win (child s (p s))) - (𝔼 s, win (run a seed A (child s) n slack (bits s) (p s)).1) ≤
      ∑ j, ((𝔼 s, win (child s (p s))) -
        (𝔼 s, win (CheckpointRoundTrial.run a seed A j (child s) n slack (bits s) (p s)))) := by
  simp only [← expect_sub_distrib]
  rw [← expect_sum_comm]
  exact expect_le_expect fun s _ => marginal_loss a seed A (child s) n slack (bits s) (p s)

theorem mean_work (child : S → Child a seed) (n slack : ℕ)
    (bits : S → Retry.Tape (CheckpointFullTrial.Coin slack) n) (p : S → World) :
    (𝔼 s, ((run a seed A (child s) n slack (bits s) (p s)).2 : ℝ)) ≤
      ∑ j, 𝔼 s, ((CheckpointRoundTrial.counted a seed A j (child s) n slack (bits s) (p s)).2 : ℝ) :=
  CheckpointProbeCollection.mean_work (fun s => child s (p s)) 25
    (fun s => probe a seed A (child s) n slack (bits s) (p s))

end ProtogaLattice.Exec.IVC.CheckpointAllRounds
