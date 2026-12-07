import ProtogaLattice.Proofs.Compression.Akita.Terminal.Nonce.Pair

/-!
# Terminal matrix and evaluation openings with concrete prefix-collision evidence
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileOpenings

open AkitaTerminalFileSearch AkitaTerminalFileFork AkitaTerminalFileColumns AkitaTerminalAbsorption
  AkitaAbsorbedWords AkitaTerminalCheck AkitaTerminalCheckpointSearch AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit
  AkitaTerminalFork AkitaTerminalBinding AkitaTerminalPool AkitaTerminalObservedGroup CompressedArgument RoK

def Outcome (pre : Predecessor) (u v : Record) (A : Matrix) (r s : Response) (xs ys : List ℤ) (k : Fin 5) : Prop :=
  Collides u.trace v.trace ∨ collision (tBytes pre A r (ringZ xs)) (tBytes pre A s (ringZ ys)) ∨
  collision (bytes (eLast u.prepared r (ringZ xs))) (bytes (eLast v.prepared s (ringZ ys))) ∨
  let z := source (r.challenges k - s.challenges k) (ringZ xs) (ringZ ys)
  (∀ i, matVec A z i = fullT pre A r (ringZ xs) i k) ∧ eTarget u.prepared z = fullE u.prepared r (ringZ xs) k

def Openings (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Answers) : Prop :=
  ∃ x r u A xs fields, (submit b a).run (PermQuery.answer p)=some (x,r) ∧ Checked u b a p x r ∧
    loadMatrix b.budget=some A ∧ payload r.zPayload=some xs ∧ out=some fields ∧
    ∀ k, ∃ (word : Choice) (q : World) (s : Response) (v : Record) (ys : List ℤ), fields k=some word.val ∧
      (submit b a).run (PermQuery.answer q)=some (x,s) ∧ Checked v b a q x s ∧ s.challenges k=ring word ∧
      payload s.zPayload=some ys ∧ Outcome b.entry.predecessor u v A r s xs ys k

theorem certified_openings (b : Boundary) (a : OracleRun Bytes) (p : World) (out : Option Answers)
    (cert : Certified b a p out) : Openings b a p out := by
  obtain ⟨x,r,fields,original,output,pairs⟩ := certified_pairs b a p out cert
  obtain ⟨u,left⟩ := submitted_record _ _ _ _ _ original
  obtain ⟨A,xs,key,read,leq⟩ := left.checked
  refine ⟨x,r,u,A,xs,fields,original,left,key,read,output,fun k => ?_⟩
  obtain ⟨word,q,s,result,accepted,chosen,sibs,unit⟩ := pairs k
  obtain ⟨v,right⟩ := submitted_record _ _ _ _ _ accepted
  obtain ⟨B,ys,otherKey,yr,req⟩ := right.checked
  cases Option.some.inj (otherKey.symm.trans key)
  refine ⟨word,q,s,v,ys,result,accepted,right,chosen,yr,?_⟩
  rcases same_input_data b a p q x r s u v left right with bad | ⟨pos,e,digest⟩
  · exact Or.inl bad
  · exact Or.inr (equations_extract _ _ _ _ _ _ _ _ _ k leq req rfl rfl e digest pos sibs unit)

theorem failure (b : Boundary) (a : OracleRun Bytes) (base : Tuple) (n k : ℕ) (positive : 0<k)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : Q+114 ≤ 2^1088) :
    let A := Q+38
    PermutationVisits.mass [] (fun p t => ((submit b a).run (PermQuery.answer p)).isSome=true ∧
      ¬Openings b a p ((extract b a base n t).run (PermQuery.answer p))) ≤
      (permEscapeSum (fun _ => 2^1494) (2^1600) 0 Q + (A+38)*AkitaTerminalCheckpointCoverage.capLoss (A+38) +
        (A+38)*loss n k) * PermutationVisits.mass (S := State) [] (fun _ (_ : Tape n) => True) := by
  apply le_trans _ (AkitaTerminalNoncePair.search_loss b a base n k positive Q bounded room)
  apply PermutationVisits.mono
  rintro p _ t ⟨ok,failed⟩
  exact ⟨ok,fun cert => failed (certified_openings b a p _ cert)⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFileOpenings
