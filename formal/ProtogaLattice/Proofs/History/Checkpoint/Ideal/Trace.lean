import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Verdict

/-! # Deriving the extraction hypotheses from the verifier's own queries -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

variable {I : Type} {D : Finset Key} {seed : List UInt8} (stmt : I → Statement seed)
  (P : Prover I D) (x : I × Transcript) (T : Addr I D → Word)

theorem trace_keys (fit : Fits D x.2) :
    ((verifier stmt D x).trace T).map Prod.fst = (schedule x.2).map (address x.1 x.2 fit) := by
  rw [verifier,dite_eq_left fit,OracleComp.trace_map,collect_trace]

theorem collect_bound {B : Type} (f : Key → B) (ks : List Key) :
    (collect f ks).QueryBound ks.length := by
  induction ks with
  | nil => exact .pure _ _
  | cons k ks ih =>
    rw [collect,List.length_cons]
    exact .query fun _ => ih.map

theorem verifier_bound : (verifier stmt D x).QueryBound 33 := by
  unfold verifier
  split
  next h =>
    have hq := collect_bound (address x.1 x.2 h) (schedule x.2)
    rw [schedule_length] at hq
    exact hq.map
  next => exact .pure _ _

theorem queries (q : ℕ) (limit : P.QueryBound q) : (program stmt P).QueryBound (q+33) :=
  limit.bind (OracleComp.Ensures.of_forall (fun _ => trivial) P) fun y _ => verifier_bound stmt y

theorem trace_length (fit : Fits D x.2) : ((verifier stmt D x).trace T).length = 33 := by
  simpa only [List.length_map,schedule_length] using congrArg List.length (trace_keys stmt x T fit)

private theorem in_trace {B α : Type} (A : OracleComp B Word α) (U : B → Word) (b : B) :
    b ∈ visited A U ↔ b ∈ (A.trace U).map Prod.fst := List.mem_toFinset

theorem trace_entry (q : Addr I D) (mem : q ∈ visited (verifier stmt D x) T) :
    q.1 = x.1 ∧ q.2.val ∈ schedule x.2 := by
  rw [in_trace] at mem
  by_cases fit : Fits D x.2
  · rw [trace_keys stmt x T fit] at mem
    obtain ⟨j,h,rfl⟩ := List.mem_map.mp mem
    exact ⟨rfl,(address_val x.1 x.2 fit j h).symm ▸ h⟩
  · simp [verifier,fit] at mem

theorem one_row (J : Adaptive.Grid I ↥D) :
    (AddressCharge.rows (verifier stmt D (P.run (Function.uncurry J))) J).card ≤ 1 := by
  apply Finset.card_le_one.mpr
  intro a ha b hb
  obtain ⟨u,hu,rfl⟩ := mem_image.mp ha
  obtain ⟨v,hv,rfl⟩ := mem_image.mp hb
  exact (trace_entry stmt _ _ u hu).1.trans (trace_entry stmt _ _ v hv).1.symm

theorem only_last (q : Addr I D) (mem : q ∈ (visited (verifier stmt D x) T).filter final) :
    q.1 = x.1 ∧ q.2.val = lastKey x.2 := by
  obtain ⟨seen,eq⟩ := mem_filter.mp mem
  obtain ⟨i,stage⟩ := trace_entry stmt x T q seen
  refine ⟨i,?_⟩
  rcases List.mem_append.mp stage with earlier | last
  · exact ((before_pos _ _ earlier).ne eq.symm).elim
  · exact List.mem_singleton.mp last

theorem one_key :
    ((visited (verifier stmt D (P.run T)) T).filter final).card ≤ 1 := by
  apply Finset.card_le_one.mpr
  intro a ha b hb
  obtain ⟨r,s⟩ := only_last stmt _ T a ha
  obtain ⟨u,v⟩ := only_last stmt _ T b hb
  exact Prod.ext (r.trans u.symm) (Subtype.ext (s.trans v.symm))

theorem scheduled : Scheduled (book I D) P (verifier stmt D) := by
  intro T
  let x := P.run T
  by_cases fit : Fits D x.2
  · rw [trace_keys stmt x T fit,List.map_map]
    have eq :
        (schedule x.2).map ((fun k => fee (atKey (book I D) T k)) ∘ address x.1 x.2 fit) =
        (schedule x.2).map (fun k => fee (stage (answers T x.1) k)) := by
      apply List.map_congr_left
      intro k hk
      rw [Function.comp_apply,reconstruct,address_val _ _ _ _ hk]
      rfl
    rw [eq]
    exact schedule_prices _ _
  · simp [verifier,show ¬Fits D (P.run T).2 from fit]

theorem visited_key (fit : Fits D (P.run T).2) (k : Key) (hk : k ∈ schedule (P.run T).2) :
    ((P.run T).1,(⟨k,fit k hk⟩ : ↥D)) ∈ visited (program stmt P) T := by
  rw [in_trace,program,OracleComp.trace_bind,List.map_append,trace_keys _ _ _ fit]
  exact List.mem_append_right _ (List.mem_map.mpr ⟨k,hk,by simp [address,fit k hk]⟩)

theorem visits : Adaptive.Visits (program stmt P) final := by
  intro J i k chosen
  obtain ⟨row,last,fit,_⟩ := selected stmt P J i k chosen
  have seen := visited_key stmt P (Function.uncurry J) fit _ (last_mem _)
  have eq : ((⟨lastKey (submission P J).2,fit _ (last_mem _)⟩ : ↥D)) = k := Subtype.ext last
  unfold submission at eq row
  rw [eq,row] at seen
  exact ⟨seen,by change remaining k.val = 0; rw [← last]; rfl⟩

theorem logs : Adaptive.Logs (program stmt P) (book I D) := by
  intro J i k chosen
  obtain ⟨row,_,fit,_,msg,pre⟩ := selected stmt P J i k chosen
  dsimp only
  rw [msg,pre]
  apply covered
  intro u hu
  let v : ↥D := ⟨u,fit u hu⟩
  have seen := visited_key stmt P (Function.uncurry J) fit u hu
  change ((submission P J).1,v) ∈ _ at seen
  rw [row] at seen
  refine ⟨v,seen,reconstruct _ _,?_⟩
  exact (answers_at (Function.uncurry J) i v).symm

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
