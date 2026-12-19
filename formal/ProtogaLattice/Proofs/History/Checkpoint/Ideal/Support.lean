import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Extraction

/-! # A finite domain containing all prover and verifier queries -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

abbrev StrategyTree (I : Type) := OracleComp (I × Key) Word (I × Transcript)

variable {I : Type} {D : Finset Key}

noncomputable def support : StrategyTree I → Finset Key
  | .pure x => (schedule x.2).toFinset
  | .query k next => insert k.2 (univ.biUnion fun w => support (next w))

variable (A : StrategyTree I)

theorem query_mem (k : I × Key) (next : Word → StrategyTree I)
    (sub : support (.query k next) ⊆ D) : k.2 ∈ D :=
  sub (by rw [support]; exact mem_insert_self _ _)

theorem child_subset (k : I × Key) (next : Word → StrategyTree I)
    (sub : support (.query k next) ⊆ D) (w : Word) : support (next w) ⊆ D := by
  intro j mem
  apply sub
  rw [support]
  exact mem_insert_of_mem (mem_biUnion.mpr ⟨w,mem_univ _,mem⟩)

noncomputable def restrictTree : (B : StrategyTree I) → support B ⊆ D → Prover I D
  | .pure x,_ => .pure x
  | .query k next,h => .query (k.1,⟨k.2,query_mem k next h⟩) fun w =>
      restrictTree (next w) (child_subset k next h w)

def restrictTable (D : Finset Key) (T : I × Key → Word) : Addr I D → Word :=
  fun q => T (q.1,q.2.val)

noncomputable def extendTable (T : Addr I D → Word) : I × Key → Word :=
  fun q => answers T q.1 q.2

theorem restrict_run (sub : support A ⊆ D) (T : I × Key → Word) :
    (restrictTree A sub).run (restrictTable D T) = A.run T := by
  induction A with
  | pure => rfl
  | query k next ih =>
    rw [restrictTree,OracleComp.run,OracleComp.run]
    exact ih (T k) _

theorem extend_run (sub : support A ⊆ D) (T : Addr I D → Word) :
    (restrictTree A sub).run T = A.run (extendTable T) := by
  have eq : restrictTable D (extendTable T) = T := by
    funext k
    exact answers_at T k.1 k.2
  exact (congrArg (restrictTree A sub).run eq.symm).trans (restrict_run A sub (extendTable T))

theorem support_fits (T : I × Key → Word) : Fits (support A) (A.run T).2 := by
  induction A with
  | pure x =>
    intro k mem
    rw [support,List.mem_toFinset]
    exact mem
  | query k next ih =>
    rw [OracleComp.run]
    exact fun j h => child_subset k next (Subset.refl _) (T k) (ih (T k) j h)

theorem restrict_bound (sub : support A ⊆ D) (q : ℕ) (limit : A.QueryBound q) :
    (restrictTree A sub).QueryBound q := by
  induction limit with
  | pure => rw [restrictTree]; exact .pure _ _
  | query _ ih => rw [restrictTree]; exact .query fun w => ih w _

variable {seed : List UInt8} (stmt : I → Statement seed)

noncomputable def finiteTree := restrictTree A (Subset.refl (support A))

def Accepts (T : I × Key → Word) : Prop :=
  let x := A.run T
  checkedPath (stmt x.1) x.2 (fun k => T (x.1,k))

theorem restrict_accepts (T : I × Key → Word) :
    Accepted stmt (finiteTree A) (restrictTable (support A) T) ↔ Accepts A stmt T := by
  let x := A.run T
  let J := answers (restrictTable (support A) T) x.1
  have fits := support_fits A T
  have eq (k : Key) (mem : k ∈ schedule x.2) : J k = T (x.1,k) := by
    simp [J,answers,fits k mem,restrictTable]
  have pre := prefix_congr J x.2 (fun k => T (x.1,k))
    (fun k h => eq k (List.mem_append_left _ h))
  unfold Accepted finiteTree
  rw [restrict_run]
  change Fits (support A) x.2 ∧ checkedPath (stmt x.1) x.2 J ↔ checkedPath _ _ _
  rw [and_iff_right fits]
  unfold checkedPath
  rw [pre,eq _ (last_mem x.2)]

theorem extend_accepts (T : Addr I (support A) → Word) :
    Accepted stmt (finiteTree A) T ↔ Accepts A stmt (extendTable T) := by
  have eq : restrictTable (support A) (extendTable T) = T := by
    funext k
    exact answers_at T k.1 k.2
  simpa only [eq] using restrict_accepts A stmt (extendTable T)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
