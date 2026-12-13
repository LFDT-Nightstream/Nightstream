import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Coverage
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Charges

/-! # Restriction of the message-prefix oracle to a finite address set -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

noncomputable section

abbrev Addr (I : Type) (D : Finset Key) := I × ↥D

def blank : Word := Classical.choice inferInstance

variable {I : Type} {D : Finset Key}

def answers (T : Addr I D → Word) (i : I) : Answers :=
  fun k => if h : k ∈ D then T (i,⟨k,h⟩) else blank

theorem answers_at (T : Addr I D → Word) (i : I) (k : ↥D) :
    answers T i k.val = T (i,k) := by simp [answers,k.property]

def book (I : Type) (D : Finset Key) : Book (Addr I D) := fun k other =>
  stage (answers (fun j => if h : j ≠ k then other ⟨j,h⟩ else blank) k.1) k.2.val

theorem reconstruct (T : Addr I D → Word) (k : Addr I D) :
    atKey (book I D) T k = stage (answers T k.1) k.2.val := by
  apply stage_congr
  intro j lt
  by_cases h : j ∈ D
  · have ne : (k.1,(⟨j,h⟩ : ↥D)) ≠ k := by
      intro eq
      have e : j = k.2.val := congrArg (fun a : Addr I D => a.2.val) eq
      exact (ne_of_lt lt) (congrArg remaining e.symm)
    simp [answers,h,ne]
  · simp [answers,h]

def final (k : Addr I D) : Prop := remaining k.2.val = 0

theorem separate : Adaptive.Separate (book I D) final := by
  intro T k last
  rw [reconstruct]
  unfold final at last
  cases e : k.2.val <;> rw [e] at last <;> simp [remaining] at last
  rfl

def Fits (D : Finset Key) (t : Transcript) := ∀ k ∈ schedule t, k ∈ D

theorem last_mem (t : Transcript) : lastKey t ∈ schedule t := by simp [schedule]

def address (i : I) (t : Transcript) (fits : Fits D t) (k : Key) : Addr I D :=
  (i,if h : k ∈ D then ⟨k,h⟩ else ⟨lastKey t,fits _ (last_mem t)⟩)

theorem address_val (i : I) (t : Transcript) (fits : Fits D t) (k : Key) (mem : k ∈ schedule t) :
    (address i t fits k).2.val = k := by simp [address,fits k mem]

theorem address_answer (i : I) (t : Transcript) (fits : Fits D t) (T : Addr I D → Word)
    (k : Key) (mem : k ∈ schedule t) :
    T (address i t fits k) = answers T i k := by simp [address,answers,fits k mem]

variable {B : Type} (f : Key → B)

def collect : List Key → OracleComp B Word Answers
  | [] => .pure (fun _ => blank)
  | k :: ks => .query (f k) fun b => (fun table => Function.update table k b) <$> collect ks

theorem collect_trace (ks : List Key) (T : B → Word) :
    ((collect f ks).trace T).map Prod.fst = ks.map f := by
  induction ks with
  | nil => rfl
  | cons k ks ih =>
    rw [collect,OracleComp.trace]
    rw [OracleComp.trace_map,List.map_cons,ih,List.map_cons]

theorem collect_answer (ks : List Key) (T : B → Word) (k : Key) (mem : k ∈ ks) :
    (collect f ks).run T k = T (f k) := by
  induction ks with
  | nil => contradiction
  | cons x xs ih =>
    rw [collect,OracleComp.run]
    rw [OracleComp.run_map]
    by_cases h : k = x
    · subst k
      rw [Function.update_self]
    · rw [Function.update_of_ne h]
      exact ih (List.mem_cons.mp mem |>.resolve_left h)

end

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
