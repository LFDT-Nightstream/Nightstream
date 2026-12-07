import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reports.ReportFork

/-! # Nested accepting sum-check forks on one independently sampled round table -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundTree

open AdaptiveFoldGame HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport
  CheckpointReportFork CheckpointTableRetry OracleComp Finset Fintype
open HistoryAdaptiveFork.ChosenFile (Submission)
open CheckpointGamma (E)
open scoped BigOperators

abbrev Schedule := List (Fin 25 × ℕ)

def Tree (B : Type) : Schedule → Type
  | [] => B
  | _::ss => Tree B ss × E × Tree B ss

def root {B : Type} : (ss : Schedule) → Tree B ss → B
  | [],x => x
  | _::ss,p => root ss p.1

def Coins : Schedule → Type
  | [] => Unit
  | s::ss => Coins ss × HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2

instance : (ss : Schedule) → Fintype (Coins ss)
  | [] => inferInstanceAs (Fintype Unit)
  | s::ss => letI := instFintypeCoins ss; inferInstanceAs (Fintype (Coins ss × HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2))

instance : (ss : Schedule) → Nonempty (Coins ss)
  | [] => ⟨()⟩
  | s::ss => letI := instNonemptyCoins ss; inferInstanceAs (Nonempty (Coins ss × HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2))

variable {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed) (A : Reports B)

noncomputable def build : (ss : Schedule) → Coins ss → Program (Option (Tree B ss))
  | [],_ => validate a seed row A
  | s::ss,(inner,outer) => pairReports a seed (row ∘ root ss) (build ss inner) s.1 s.2 outer

theorem leaf (H : Oracle) (xs : Coins []) :
    evalWithAnswerFn (answer H) (build a seed row A [] xs) = evalWithAnswerFn (answer H) (validate a seed row A) := rfl

theorem node (H : Oracle) (s : Fin 25 × ℕ) (ss : Schedule) (inner : Coins ss) (outer : HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2) :
    evalWithAnswerFn (answer H) (build a seed row A (s::ss) (inner,outer)) =
      (evalWithAnswerFn (answer H) (fork a seed (row ∘ root ss) (build a seed row A ss inner) s.1 s.2 outer)).1 :=
  evalWithAnswerFn_map ..

theorem checked_root (H : Oracle) (ss : Schedule) (xs : Coins ss) :
    evalWithAnswerFn (answer H) (validate a seed (row ∘ root ss) (build a seed row A ss xs)) =
      evalWithAnswerFn (answer H) (build a seed row A ss xs) := by
  cases ss with
  | nil =>
    cases got : evalWithAnswerFn (answer H) (build a seed row A [] xs) with
    | none => simp [validate,got]
    | some r => exact (validation a seed _ _ H r).2 ⟨got,((validation a seed row A H r).1 got).2⟩
  | cons s ss => exact pair_valid a seed (row ∘ root ss) _ s.1 H s.2 xs.2

noncomputable def errorSum (base : Oracle) : Schedule → ℝ
  | [] => 0
  | s::ss => errorSum base ss +
      (𝔼 inner : Coins ss, readBound a seed (row ∘ root ss) (build a seed row A ss inner) s.1 base) * loss s.2

theorem success (base : Oracle) (ss : Schedule) :
    let H := oracle _ base (CheckpointRound.fieldEntry a seed)
    (𝔼 t, if (evalWithAnswerFn (answer (H t)) (validate a seed row A)).isSome then (1:ℝ) else 0) -
      errorSum a seed row A base ss ≤
      𝔼 t, 𝔼 xs : Coins ss, if (evalWithAnswerFn (answer (H t)) (build a seed row A ss xs)).isSome then (1:ℝ) else 0 := by
  intro H
  induction ss with
  | nil =>
    simp_rw [leaf]
    rw [errorSum,sub_zero]
    apply expect_le_expect
    intro t _
    exact (Finset.expect_const (s := (univ : Finset (Coins []))) univ_nonempty _).ge
  | cons s ss ih =>
    have localBound (inner : Coins ss) := (bounded a seed (row ∘ root ss) (build a seed row A ss inner) s.1 base s.2).1
    simp only [checked_root] at localBound
    let prob (t : Table a seed) (inner : Coins ss) := if (evalWithAnswerFn (answer (H t)) (build a seed row A ss inner)).isSome then (1:ℝ) else 0
    let win (t : Table a seed) (inner : Coins ss) (outer : HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2) :=
      if (evalWithAnswerFn (answer (H t)) (build a seed row A (s::ss) (inner,outer))).isSome then (1:ℝ) else 0
    have per (inner : Coins ss) : (𝔼 t, prob t inner) -
        readBound a seed (row ∘ root ss) (build a seed row A ss inner) s.1 base * loss s.2 ≤
        (𝔼 t, 𝔼 outer, win t inner outer) := by
      simp only [prob,win,node]
      exact localBound inner
    have avg := expect_le_expect (s := univ) fun inner _ => per inner
    rw [expect_sub_distrib,← expect_mul,expect_comm,expect_comm (f := fun inner t => 𝔼 outer, win t inner outer)] at avg
    have split (t : Table a seed) :
        (𝔼 xs : Coins (s::ss), if (evalWithAnswerFn (answer (H t)) (build a seed row A (s::ss) xs)).isSome then (1:ℝ) else 0) =
          𝔼 inner, 𝔼 outer, win t inner outer := by
      change (𝔼 x : Coins ss × HistoryAdaptiveFork.ChosenFile.Retry.Tape E s.2, win t x.1 x.2) = _
      rw [← univ_product_univ,expect_product]
    simp_rw [split]
    rw [errorSum,sub_add_eq_sub_sub]
    exact (sub_le_sub_right ih _).trans avg

def compatible (H : Oracle) (j : Fin 25) (f g : HistoryAdaptiveFork.ChosenFile.File a seed) (y : E) : Prop :=
  let addr := CheckpointRound.addr a seed f j
  let G := replace H addr y
  let ch := fun (K : Oracle) (p : HistoryAdaptiveFork.ChosenFile.File a seed) =>
    laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof K) (HistoryFoldCollision.fileStatement a seed p) p.proof
  CheckpointRound.addr a seed g j = addr ∧
    (∀ i ≤ j, f.proof.msgs i = g.proof.msgs i) ∧ (∀ i < j, (ch H f).ρ i = (ch G g).ρ i) ∧
    (ch H f).ρ j ≠ (ch G g).ρ j ∧ (ch G g).ρ j = y

theorem compatible_of_hit (H : Oracle) (j : Fin 25) (f g : HistoryAdaptiveFork.ChosenFile.File a seed) (y : E)
    (same : CheckpointRound.addr a seed g j = CheckpointRound.addr a seed f j)
    (diff : y ≠ sampleE Params.v1Modulus 2 (H (CheckpointRound.addr a seed f j) 16)) :
    compatible a seed H j f g y := by
  let addr := CheckpointRound.addr a seed f j
  let G := replace H addr y
  have changed : sampleE Params.v1Modulus 2 (G (CheckpointRound.addr a seed g j) 16) = y := by
    simp only [same,G,addr,replace,CheckpointEntryRetry.replaceEntry,ite_true]
    rw [List.take_of_length_le (show (encodeFq2 y).length ≤ 16 by rw [length_encodeFq2])]
    exact HistoryPathFeed.field_one _
  refine ⟨same,CheckpointRound.typed_messages a seed f g j same.symm,
    CheckpointRound.prior a seed H G f g j same.symm (fun tr n ne => by simp [G,addr,replace,CheckpointEntryRetry.replaceEntry,ne]),?_,?_⟩
  · simp only [CheckpointRound.verifier_challenge,show replace H (CheckpointRound.addr a seed f j) y = G from rfl,changed]
    exact diff.symm
  · exact (CheckpointRound.verifier_challenge a seed G g j).trans changed

def Valid (H : Oracle) : (ss : Schedule) → Tree B ss → Prop
  | [],r => evalWithAnswerFn (answer H) (validate a seed row A) = some r
  | s::ss,(first,y,second) =>
    let addr := CheckpointRound.addr a seed (row (root ss first)).1 s.1
    Valid H ss first ∧ Valid (replace H addr y) ss second ∧
      compatible a seed H s.1 (row (root ss first)).1 (row (root ss second)).1 y

theorem valid (ss : Schedule) (xs : Coins ss) (H : Oracle) (tree : Tree B ss)
    (got : evalWithAnswerFn (answer H) (build a seed row A ss xs) = some tree) :
    Valid a seed row A H ss tree := by
  induction ss generalizing H with
  | nil => exact got
  | cons s ss ih =>
    rcases xs with ⟨inner,outer⟩
    rcases tree with ⟨first,y,second⟩
    have returned := retained a seed (row ∘ root ss) (build a seed row A ss inner) s.1 H s.2 outer first second y
    have found : (evalWithAnswerFn (answer H)
        (fork a seed (row ∘ root ss) (build a seed row A ss inner) s.1 s.2 outer)).1 = some (first,y,second) := by
      exact (node a seed row A H s ss inner outer).symm.trans got
    obtain ⟨left,right,same,diff⟩ := returned found
    rw [checked_root] at left right
    exact ⟨ih inner H first left,ih inner _ second right,compatible_of_hit a seed H s.1 _ _ y same diff⟩

end ProtogaLattice.Exec.IVC.CheckpointRoundTree
