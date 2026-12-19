import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Table

/-! # Acceptance and final-address binding for the ideal message verifier -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

abbrev Prover (I : Type) (D : Finset Key) := OracleComp (Addr I D) Word (I × Transcript)

variable {I : Type} {D : Finset Key} {seed : List UInt8} (stmt : I → Statement seed)
  (P : Prover I D)

def checkedPath (s : Statement seed) (t : Transcript) (J : Answers) : Prop :=
  Replay.checks seed s (leaf (prefixOf J t) (challenge (J (lastKey t)))) t

def Accepted (T : Addr I D → Word) : Prop :=
  let x := P.run T
  Fits D x.2 ∧ checkedPath (stmt x.1) x.2 (answers T x.1)

noncomputable def finish (x : I × Transcript) (fit : Fits D x.2) (J : Answers) :
    Adaptive.Verdict I ↥D :=
  ⟨if checkedPath (stmt x.1) x.2 J then some (address x.1 x.2 fit (lastKey x.2)) else none,
   prefixOf J x.2,x.2⟩

noncomputable def verifier (D : Finset Key) (x : I × Transcript) : OracleComp (Addr I D) Word (Adaptive.Verdict I ↥D) :=
  if h : Fits D x.2 then
    finish stmt x h <$> collect (address x.1 x.2 h) (schedule x.2)
  else .pure ⟨none,prefixOf (fun _ => blank) x.2,x.2⟩

noncomputable def program := P.bind (verifier stmt D)

theorem verify_run (x : I × Transcript) (fit : Fits D x.2) (T : Addr I D → Word) :
    (verifier stmt D x).run T = finish stmt x fit (answers T x.1) := by
  rw [verifier,dite_eq_left fit,OracleComp.run_map]
  let J := (collect (address x.1 x.2 fit) (schedule x.2)).run T
  have eq (k : Key) (h : k ∈ schedule x.2) : J k = answers T x.1 k :=
    (collect_answer _ _ _ _ h).trans (address_answer _ _ _ _ _ h)
  have pre := prefix_congr J x.2 (answers T x.1) (fun k h => eq k (List.mem_append_left _ h))
  change finish stmt x fit J = _
  have same : checkedPath (stmt x.1) x.2 J ↔ checkedPath (stmt x.1) x.2 (answers T x.1) := by
    unfold checkedPath
    rw [pre,eq _ (last_mem x.2)]
  by_cases h : checkedPath (stmt x.1) x.2 (answers T x.1) <;> simp [finish,same,h,pre]

theorem acceptance (T : Addr I D → Word) :
    ((program stmt P).run T).key.isSome = true ↔ Accepted stmt P T := by
  rw [program,OracleComp.run_bind]
  by_cases fit : Fits D (P.run T).2
  · rw [verify_run stmt _ fit]
    simp only [finish,Accepted,fit,true_and]
    split <;> simp_all only [Option.isSome_none,Option.isSome_some,Bool.false_eq_true]
  · simp [verifier,Accepted,fit]

variable (J : Adaptive.Grid I ↥D)

def submission := P.run (Function.uncurry J)

theorem selected (i : I) (k : ↥D)
    (h : (Adaptive.verdict (program stmt P) J).key = some (i,k)) :
    let x := submission P J
    let v := Adaptive.verdict (program stmt P) J
    let a := answers (Function.uncurry J) i
    x.1 = i ∧ lastKey x.2 = k.val ∧ Fits D x.2 ∧ checkedPath (stmt i) x.2 a ∧
      v.msg = x.2 ∧ v.pre = prefixOf a x.2 := by
  let x := submission P J
  have accepted := (acceptance stmt P (Function.uncurry J)).mp (by
    change (Adaptive.verdict (program stmt P) J).key.isSome = true
    rw [h]; rfl)
  have fit : Fits D x.2 := accepted.1
  have res : Adaptive.verdict (program stmt P) J =
      finish stmt x fit (answers (Function.uncurry J) x.1) := by
    rw [Adaptive.verdict,program,OracleComp.run_bind]
    exact verify_run _ _ fit _
  have check : checkedPath (stmt x.1) x.2 (answers (Function.uncurry J) x.1) := accepted.2
  rw [res,finish,ite_eq_left check] at h
  have addr := Option.some.inj h
  have hi : x.1 = i := congrArg Prod.fst addr
  have hk : lastKey x.2 = k.val :=
    (address_val _ _ fit _ (last_mem x.2)).symm.trans (congrArg (fun q => q.2.val) addr)
  subst i
  exact ⟨rfl,hk,fit,check,congrArg Adaptive.Verdict.msg res,congrArg Adaptive.Verdict.pre res⟩

theorem checked : Adaptive.Checked stmt (program stmt P) := by
  intro T r k h
  obtain ⟨_,last,_,check,msg,pre⟩ := selected stmt P T r k h
  let a := answers (Function.uncurry T) r
  have eq : a (lastKey (submission P T).2) = T r k := by
    rw [last]
    exact answers_at _ _ _
  dsimp only
  rw [msg,pre,← eq]
  exact ⟨check,allowed_path _ _⟩

theorem binding : Adaptive.Bound (program stmt P) := by
  intro T U r k first second outside
  obtain ⟨_,last,fit,_,msg,pre⟩ := selected stmt P T r k first
  obtain ⟨_,other,_,_,msg',pre'⟩ := selected stmt P U r k second
  have equal := same_messages _ _ (last.trans other.symm)
  rw [msg,msg',pre,pre']
  refine ⟨?_,equal⟩
  rw [← equal]
  apply prefix_congr
  intro j hj
  have mem : j ∈ D := fit _ (List.mem_append_left _ hj)
  have ne : (r,(⟨j,mem⟩ : ↥D)) ≠ (r,k) := by
    intro e
    have ej : j = k.val := congrArg (fun q : Addr I D => q.2.val) e
    have pos := before_pos _ j hj
    rw [ej,← last] at pos
    exact Nat.lt_irrefl 0 pos
  simp only [answers,dite_eq_left mem,Function.uncurry]
  exact (outside _ ne).symm

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
