import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.Distinct

/-! # Sum-check trees with three checked final rows at each leaf -/

namespace ProtogaLattice.Exec.IVC.CheckpointFoldTree

open AdaptiveFoldGame HistoryAddressPrefixes HistoryByteSubmission HistoryAddressResume HistoryJointOracle CheckpointSupport
  CheckpointTableRetry CheckpointReportFork CheckpointDistinct OracleComp Finset Fintype
open HistoryAdaptiveFork.ChosenFile (File Submission)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open CheckpointFinalEntry (Words)
open CheckpointRoundTree (Schedule Coins Tree)
open scoped BigOperators

variable (a : Application) (seed : List UInt8)

theorem round_end (tr : Transcript) (ms : List (List UInt8)) (h : ms ≠ []) :
    (CheckpointRound.extend tr ms).getLast? = some (squeeze "sum/r" kindE 1) := by
  induction ms using List.reverseRecOn with
  | nil => contradiction
  | append_singleton xs x ih =>
    simp [CheckpointRound.extend,roundOps,List.flatten_append,List.getLast?_append]

theorem disjoint : Disjoint (CheckpointRound.roundKeys a seed) (CheckpointFinalEntry.keys a seed) := by
  apply Finset.disjoint_left.mpr
  intro addr hr hf
  obtain ⟨⟨k,ms,j⟩,_,rfl⟩ := Finset.mem_image.mp hr
  obtain ⟨⟨f,p⟩,_,eq⟩ := Finset.mem_image.mp hf
  have fin : (f.val ++ CheckpointFinalEntry.suffix p).getLast? = some (squeeze "fold/c" kindC 1) := by
    simp [CheckpointFinalEntry.suffix,blocks,List.flatten_append,List.getLast?_append]
  have nonempty : ((CheckpointRound.roundBytes ms).take (j.val+1)) ≠ [] := by
    intro empty
    have len := congrArg List.length empty
    simp [CheckpointRound.roundBytes] at len
  have clash := fin.symm.trans ((congrArg List.getLast? eq).trans (round_end _ _ nonempty))
  exact (by decide : kindC ≠ kindE) (List.cons.inj (congrArg Op.payload (Option.some.inj clash))).1

abbrev RoundTable := CheckpointReportFork.Table a seed
abbrev FinalTable := CheckpointFinalFork.Table a seed

noncomputable def fields (base : Oracle) (t : RoundTable a seed) := oracle _ base (CheckpointRound.fieldEntry a seed) t
noncomputable def finals (base : Oracle) (t : FinalTable a seed) := oracle _ base (CheckpointFinalEntry.entry a seed) t

theorem commute (base : Oracle) (t : RoundTable a seed) (u : FinalTable a seed) :
    fields a seed (finals a seed base u) t = finals a seed (fields a seed base t) u := by
  funext tr n
  by_cases mem : tr ∈ CheckpointRound.roundKeys a seed
  · have no := Finset.disjoint_left.mp (disjoint a seed) mem
    simp [fields,finals,oracle,mem,no]
  · simp [fields,finals,oracle,mem]

variable {B : Type} (row : B → Submission a seed) (A : Reports B)

def first (r : Three B) := r.1.1

noncomputable def leaves (n : ℕ) (xs ys : Tape Words n) : Program (Option (Three B)) :=
  Prod.fst <$> three a seed row A n xs ys

noncomputable def build (n : ℕ) (xs ys : Tape Words n) (ss : Schedule) (cs : Coins ss) :=
  CheckpointRoundTree.build a seed (row ∘ first) (leaves a seed row A n xs ys) ss cs

theorem checked_leaves (H : Oracle) (n : ℕ) (xs ys : Tape Words n) :
    evalWithAnswerFn (answer H) (validate a seed (row ∘ first) (leaves a seed row A n xs ys)) =
      (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 := by
  have raw : evalWithAnswerFn (answer H) (leaves a seed row A n xs ys) =
      (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 := evalWithAnswerFn_map ..
  cases hit : (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 with
  | none => simp [validate,raw,hit]
  | some r =>
    rcases r with ⟨⟨r,x,s⟩,y,u⟩
    obtain ⟨p,_,_⟩ := returned_pairs a seed row A H n xs ys r s u x y hit
    exact (validation a seed _ _ H _).2 ⟨raw.trans hit,(CheckpointFinalFork.row_evidence a seed row A H n xs r s x p).1⟩

noncomputable def readLoss (base : Oracle) (n : ℕ) :=
  (𝔼 t : RoundTable a seed, CheckpointFinalFork.readBound a seed row A (fields a seed base t)) *
    (2*CheckpointFinalFork.loss n + (1+1/2^171)/5^64)

noncomputable def roundLoss (base : Oracle) (n : ℕ) (ss : Schedule) :=
  𝔼 u : FinalTable a seed, 𝔼 xs : Tape Words n, 𝔼 ys : Tape Words n,
    CheckpointRoundTree.errorSum a seed (row ∘ first) (leaves a seed row A n xs ys) (finals a seed base u) ss

attribute [local irreducible] CheckpointRound.roundKeys CheckpointFinalEntry.keys three CheckpointForkStage.fork

theorem success (base : Oracle) (n : ℕ) (ss : Schedule) :
    let H := fun t u => fields a seed (finals a seed base u) t
    (𝔼 t, 𝔼 u, seen (evalWithAnswerFn (answer (H t u)) (validate a seed row A))) -
      readLoss a seed row A base n - roundLoss a seed row A base n ss ≤
      𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs,
        seen (evalWithAnswerFn (answer (H t u)) (build a seed row A n xs ys ss cs)) := by
  intro H
  let original t u := seen (evalWithAnswerFn (answer (H t u)) (validate a seed row A))
  let triples t u xs ys := seen (evalWithAnswerFn (answer (H t u)) (three a seed row A n xs ys)).1
  let trees t u xs ys cs := seen (evalWithAnswerFn (answer (H t u)) (build a seed row A n xs ys ss cs))
  let error u xs ys := CheckpointRoundTree.errorSum a seed (row ∘ first) (leaves a seed row A n xs ys) (finals a seed base u) ss
  have leafBound (t : RoundTable a seed) :
      (𝔼 u, original t u) - CheckpointFinalFork.readBound a seed row A (fields a seed base t) *
        (2*CheckpointFinalFork.loss n+(1+1/2^171)/5^64) ≤ 𝔼 u, 𝔼 xs, 𝔼 ys, triples t u xs ys := by
    have eq : H t = finals a seed (fields a seed base t) := funext (commute a seed base t)
    simp only [original,triples,eq]
    exact (CheckpointDistinct.success a seed row A (fields a seed base t) n).1
  have avg := expect_le_expect (s := univ) fun t _ => leafBound t
  rw [expect_sub_distrib,← expect_mul] at avg
  have per (u : FinalTable a seed) (xs ys : Tape Words n) :
      (𝔼 t, triples t u xs ys) - error u xs ys ≤ 𝔼 t, 𝔼 cs, trees t u xs ys cs := by
    have b := CheckpointRoundTree.success a seed (row ∘ first) (leaves a seed row A n xs ys) (finals a seed base u) ss
    simp only [checked_leaves] at b
    exact b
  have all := expect_le_expect (s := univ) fun u _ => expect_le_expect (s := univ) fun xs _ =>
    expect_le_expect (s := univ) fun ys _ => per u xs ys
  simp only [expect_sub_distrib] at all
  have swap {T U X Y : Type} [Fintype T] [Fintype U] [Fintype X] [Fintype Y]
      (f : T → U → X → Y → ℝ) : (𝔼 u, 𝔼 x, 𝔼 y, 𝔼 t, f t u x y) = 𝔼 t, 𝔼 u, 𝔼 x, 𝔼 y, f t u x y := by
    calc
      _ = 𝔼 u, 𝔼 x, 𝔼 t, 𝔼 y, f t u x y := by
        apply expect_congr rfl; intro u _
        apply expect_congr rfl; intro x _
        exact expect_comm _ _ _
      _ = 𝔼 u, 𝔼 t, 𝔼 x, 𝔼 y, f t u x y := by
        apply expect_congr rfl; intro u _
        exact expect_comm _ _ _
      _ = _ := expect_comm _ _ _
  rw [swap triples,swap (fun t u xs ys => 𝔼 cs, trees t u xs ys cs)] at all
  exact (sub_le_sub_right avg _).trans all

def Certified (H : Oracle) (n : ℕ) (xs ys : Tape Words n) : (ss : Schedule) → Tree (Three B) ss → Prop
  | [],p => (evalWithAnswerFn (answer H) (three a seed row A n xs ys)).1 = some p
  | s::ss,(l,y,r) =>
    let f := (row (first (CheckpointRoundTree.root ss l))).1
    let g := (row (first (CheckpointRoundTree.root ss r))).1
    let addr := CheckpointRound.addr a seed f s.1
    Certified H n xs ys ss l ∧ Certified (CheckpointReportFork.replace H addr y) n xs ys ss r ∧
      CheckpointRoundTree.compatible a seed H s.1 f g y

theorem certified (H : Oracle) (n : ℕ) (xs ys : Tape Words n) (ss : Schedule) (cs : Coins ss) (tr : Tree (Three B) ss)
    (got : evalWithAnswerFn (answer H) (build a seed row A n xs ys ss cs) = some tr) :
    Certified a seed row A H n xs ys ss tr := by
  have valid := CheckpointRoundTree.valid a seed (row ∘ first) (leaves a seed row A n xs ys) ss cs H tr got
  clear got cs
  induction ss generalizing H with
  | nil => exact (checked_leaves a seed row A H n xs ys).symm.trans valid
  | cons s ss ih =>
    rcases tr with ⟨l,y,r⟩
    obtain ⟨vl,vr,compat⟩ := valid
    exact ⟨ih H l vl,ih _ r vr,compat⟩

end ProtogaLattice.Exec.IVC.CheckpointFoldTree
