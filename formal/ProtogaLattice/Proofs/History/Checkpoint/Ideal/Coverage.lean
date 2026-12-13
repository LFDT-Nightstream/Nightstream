import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Address

/-! # The challenge path and its coverage in the verifier trace -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C
private theorem all_paths : paths = stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ C) C := rfl
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

variable (J : Answers) (t : Transcript)

theorem before_pos (k : Key) (h : k ∈ before t) : 0 < remaining k := by
  simp only [before,List.mem_append,List.mem_cons,List.not_mem_nil,or_false,List.mem_ofFn] at h
  rcases h with ((rfl|rfl|rfl)|⟨i,rfl⟩)|(rfl|rfl|rfl|rfl)
  all_goals first | exact lt_of_lt_of_le (by decide : 0 < 5) (round_bound _ _ _) | simp [remaining]

theorem prefix_congr (U : Answers) (agree : ∀ k ∈ before t, J k = U k) :
    prefixOf J t = prefixOf U t := by
  have pt : point J t.rounds = point U t.rounds := by
    funext i
    unfold point
    rw [agree _ (by simp only [before,List.mem_append,List.mem_ofFn]; exact .inl (.inr ⟨i,rfl⟩))]
  unfold prefixOf
  simp only [pt,agree .fresh (by simp [before]),agree .running (by simp [before]),
    agree .batch (by simp [before]),agree (.mix (claims t).reads) (by simp [before]),
    agree (.sigma (claims t)) (by simp [before]),agree (.delta (claims t)) (by simp [before]),
    agree (.alpha (claims t) t.foldCoefficients) (by simp [before])]

theorem allowed_path :
    leaf (prefixOf J t) (challenge (J (lastKey t))) ∈ paths := by
  rw [all_paths]
  simp only [leaf,prefixOf,stepTuples,stackPaths,mergedPaths,mem_product]
  exact ⟨⟨⟨⟨(J .fresh).1.property,(J .running).2.1.property,(J .batch).2.2.2.1.property,
    Fintype.mem_piFinset.mpr fun i => (J (rounds .start t.rounds i)).2.2.2.1.property⟩,
    (J (.mix (claims t).reads)).2.2.1.property⟩,(J (.sigma (claims t))).2.2.2.2.property⟩,
    (J (.delta (claims t))).2.2.2.2.property,
    (J (.alpha (claims t) t.foldCoefficients)).2.2.2.2.property,(J (lastKey t)).2.2.2.2.property⟩

variable (log : Log)

theorem rounds_seen {n : ℕ} (p : Past n) (g : Fin n → Polynomial E)
    (recorded : ∀ i, log (stage J (rounds p g i)) (J (rounds p g i))) :
    RoundsSeen (loggedRound log) (prior J p) (fun i _ => g i)
      (fun i => scalar (J (rounds p g i))) := by
  induction n with
  | zero => exact trivial
  | succ n ih =>
    rw [RoundsSeen]
    have first := recorded 0
    simp only [rounds,Fin.cons_zero] at first
    constructor
    · refine ⟨_,first,?_⟩
      simp only [rounds,Fin.cons_zero]
    · have rest := ih (.step p (g 0)) (Fin.tail g) (fun j => by
        simpa only [rounds,Fin.cons_succ] using recorded j.succ)
      simp only [prior] at rest
      simp only [SumcheckProver.msgs,rounds,Fin.cons_zero,Fin.tail_def,Fin.cons_succ]
      exact rest

theorem covered (seen : ∀ k ∈ schedule t, log (stage J k) (J k)) :
    CoveredAt log (Replay.answers t) (prefixOf J t) t.foldCoefficients := by
  have take (k : Key) (h : k ∈ before t) := seen k (List.mem_append_left _ h)
  refine ⟨⟨⟨_,take .fresh (by simp [before]),rfl⟩,⟨_,take .running (by simp [before]),rfl⟩,
    ⟨_,take .batch (by simp [before]),rfl⟩,?_,⟨_,take (.mix (claims t).reads) (by simp [before]),rfl⟩⟩,
    ⟨_,take (.sigma (claims t)) (by simp [before]),rfl⟩,
    ⟨_,take (.alpha (claims t) t.foldCoefficients) (by simp [before]),rfl⟩⟩
  exact rounds_seen J log .start t.rounds fun i => take _
    (by simp only [before,List.mem_append,List.mem_ofFn]; exact .inl (.inr ⟨i,rfl⟩))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
