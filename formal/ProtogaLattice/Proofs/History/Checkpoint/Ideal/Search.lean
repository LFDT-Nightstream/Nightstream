import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Rate

/-! # Searching private copies of one original byte execution -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype
open scoped BigOperators
attribute [local irreducible] Hit fails Good candidate trial result attempt BadRead

variable {a : Application} {seed : List UInt8} {B : Type} (A : Prover a seed)
  (H : Environment) (G : B → Environment) (s : Statement seed) (m : ℕ)

noncomputable def eligible (b : B) := (attempt A H (G b)).isSome
noncomputable def collisionAt (b : B) := (attempt A H (G b)).any fun x => decide (DigestCollision x)

noncomputable def stop (u : Tape B m) :=
  if Selected A H s then search (eligible A H G) m u else (none,0)

noncomputable def retry (u : Tape B m) := ((stop A H G s m u).1.map G).getD H

theorem idle : attempt A H H = none := by
  cases h : attempt A H H with
  | none => rfl
  | some x =>
    obtain ⟨same,again⟩ := (attempt_iff A H H x).mp h
    exact (x.property.different (by rw [same,again])).elim

theorem found (u : Tape B m) (b : B) (ok : (search (eligible A H G) m u).1 = some b) :
    (attempt A H (G b)).isSome = true := by
  induction m with
  | zero => simp [search] at ok
  | succ m ih =>
    obtain ⟨i,rest⟩ := u
    cases h : eligible A H G i with
    | true =>
      simp only [search,h,ite_true,Option.some.injEq] at ok
      subst b
      exact h
    | false => exact ih rest (by simpa only [search,h,Bool.false_eq_true,ite_false] using ok)

noncomputable def missedPair (u : Tape B m) :=
  let R := retry A H G s m u
  indicator (Selected A H s ∧ attempt A H R = none) +
    indicator (∃ x, attempt A H R = some x ∧ input x = s ∧ DigestCollision x)

theorem score (u : Tape B m) :
    missedPair A H G s m u =
      if Selected A H s then miss (collisionAt A H G) (search (eligible A H G) m u).1 else 0 := by
  by_cases sel : Selected A H s
  · cases h : (search (eligible A H G) m u).1 with
    | none => simp [missedPair,retry,stop,sel,h,idle,indicator,miss]
    | some b =>
      obtain ⟨x,hit⟩ := Option.isSome_iff_exists.mp (found A H G m u b h)
      have eq := (selected A H (G b) s x hit).mp sel
      simp [missedPair,retry,stop,sel,h,hit,eq,indicator,miss,collisionAt]
  · simp [missedPair,retry,stop,sel,idle,indicator]

variable [Fintype B] [Nonempty B]

noncomputable def innerLoss :=
  let r := rejects (eligible A H G)
  if Selected A H s then r^m + badMass (eligible A H G) (collisionAt A H G) * calls r m else 0

noncomputable def innerWork :=
  if Selected A H s then calls (rejects (eligible A H G)) m else 0

theorem inner_loss : (𝔼 u, missedPair A H G s m u) = innerLoss A H G s m := by
  by_cases sel : Selected A H s
  · simp only [score,innerLoss,sel,ite_true,HistoryAdaptiveFork.ChosenFile.Retry.failure]
  · simp [score,innerLoss,sel]

theorem inner_work : (𝔼 u, ((stop A H G s m u).2:ℝ)) = innerWork A H G s m := by
  by_cases sel : Selected A H s
  · simp only [stop,innerWork,sel,ite_true,cost]
  · simp [stop,innerWork,sel]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
