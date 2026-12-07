import ProtogaLattice.Proofs.History.Extraction.Fold.Readback

/-! # A common strategy for transcripts that agree on shared prefixes -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open Math Protocols
local notation "E" => Fq2 Params.v1Modulus 2
local notation "R" => NegaQ Params.v1Modulus 64

def roundPrefix (i : Fin 25) (y : Path) :=
  let (a,b,g,r) := y.1.1.1
  (a,b,g,Fin.take i i.isLt.le r)

variable {I : Type*} (path : I → Path) (row : I → Transcript)

structure PrefixConsistent : Prop where
  rounds (i : Fin 25) : Function.FactorsThrough (fun t => (row t).rounds i) (fun t => roundPrefix i (path t))
  values : Function.FactorsThrough (fun t => ((row t).freshValues,(row t).runningValues)) (fun t => (path t).1.1.1)
  claims : Function.FactorsThrough (fun t => ((row t).freshClaims,(row t).runningClaims)) (fun t => (path t).1.1)
  coefficients : Function.FactorsThrough (fun t => (row t).foldCoefficients) (fun t => ((path t).1,(path t).2.1))
  polynomial : Function.FactorsThrough (fun t => (row t).foldPolynomial) (fun t => ((path t).1,(path t).2.1,(path t).2.2.1))
  opening : Function.FactorsThrough (fun t => (row t).opening) path

noncomputable def replayStrategy (fallback : Transcript) : Strategy :=
  let values := Function.extend (fun t => (path t).1.1.1) (fun t => ((row t).freshValues,(row t).runningValues))
    (fun _ => (fallback.freshValues,fallback.runningValues))
  let claims := Function.extend (fun t => (path t).1.1) (fun t => ((row t).freshClaims,(row t).runningClaims))
    (fun _ => (fallback.freshClaims,fallback.runningClaims))
  { rp := fun _ => {
      sc := fun a b g i r => Function.extend (fun t => roundPrefix i (path t)) (fun t => (row t).rounds i)
        (fun _ => fallback.rounds i) (a,b,g,r)
      v1 := fun a b g r => (values (a,b,g,r)).1
      v0 := fun a b g r => (values (a,b,g,r)).2
      Y1 := fun a b g r l => (claims ((a,b,g,r),l)).1
      Y0 := fun a b g r l => (claims ((a,b,g,r),l)).2 }
    fold := fun p => {
      F := fun d => Function.extend (fun t => ((path t).1,(path t).2.1)) (fun t => (row t).foldCoefficients)
        (fun _ => fallback.foldCoefficients) (p 0,d)
      G := fun d f => Function.extend (fun t => ((path t).1,(path t).2.1,(path t).2.2.1))
        (fun t => (row t).foldPolynomial) (fun _ => fallback.foldPolynomial) (p 0,d,f)
      out := fun d f c => Function.extend path (fun t => (row t).opening) (fun _ => fallback.opening) (p 0,d,f,c 0) } }

theorem transcript_ext {a b : Transcript} (rounds : a.rounds = b.rounds)
    (fresh : a.freshValues = b.freshValues) (running : a.runningValues = b.runningValues)
    (freshClaims : a.freshClaims = b.freshClaims) (runningClaims : a.runningClaims = b.runningClaims)
    (coeff : a.foldCoefficients = b.foldCoefficients) (poly : a.foldPolynomial = b.foldPolynomial)
    (out : a.opening = b.opening) : a = b := by
  cases a
  cases b
  congr

set_option maxRecDepth 4000 in
theorem transcript_replayStrategy (agree : PrefixConsistent path row) (fallback : Transcript) (t : I) :
    transcript (replayStrategy path row fallback) (path t) = row t := by
  have values := agree.values.extend_apply (fun _ => (fallback.freshValues,fallback.runningValues)) t
  have claims := agree.claims.extend_apply (fun _ => (fallback.freshClaims,fallback.runningClaims)) t
  have rounds := fun i => (agree.rounds i).extend_apply (fun _ => fallback.rounds i) t
  have coeff := agree.coefficients.extend_apply (fun _ => fallback.foldCoefficients) t
  have poly := agree.polynomial.extend_apply (fun _ => fallback.foldPolynomial) t
  have out := agree.opening.extend_apply (fun _ => fallback.opening) t
  exact transcript_ext (funext rounds) (congrArg Prod.fst values) (congrArg Prod.snd values)
    (congrArg Prod.fst claims) (congrArg Prod.snd claims) coeff poly out

theorem prefixConsistent_of_strategy (pr : Strategy) :
    PrefixConsistent path (fun i => transcript pr (path i)) where
  rounds j := fun _ _ eq =>
    congrArg (fun p : (Fin 25 → E) × (Fin 6 → E) × E × (Fin j → E) => (pr.rp 0).sc p.1 p.2.1 p.2.2.1 j p.2.2.2) eq
  values := fun _ _ eq =>
    congrArg (fun p : MergedPath E 6 25 => ((pr.rp 0).v1 p.1 p.2.1 p.2.2.1 p.2.2.2,(pr.rp 0).v0 p.1 p.2.1 p.2.2.1 p.2.2.2)) eq
  claims := fun _ _ eq =>
    congrArg (fun p : StackPath E 6 25 3 => ((pr.rp 0).Y1 p.1.1 p.1.2.1 p.1.2.2.1 p.1.2.2.2 p.2,
      (pr.rp 0).Y0 p.1.1 p.1.2.1 p.1.2.2.1 p.1.2.2.2 p.2)) eq
  coefficients := fun _ _ eq => congrArg (fun p : (StackPath E 6 25 3 × R) × R => (pr.fold fun _ => p.1).F p.2) eq
  polynomial := fun _ _ eq => congrArg (fun p : (StackPath E 6 25 3 × R) × R × R => (pr.fold fun _ => p.1).G p.2.1 p.2.2) eq
  opening := fun _ _ eq => congrArg (fun p => (transcript pr p).opening) eq

theorem strategy_iff (fallback : Transcript) :
    (∃ pr : Strategy, ∀ i, transcript pr (path i) = row i) ↔ PrefixConsistent path row := by
  constructor
  · rintro ⟨pr,agrees⟩
    rw [← show (fun i => transcript pr (path i)) = row from funext agrees]
    exact prefixConsistent_of_strategy path pr
  · intro agree
    exact ⟨_,transcript_replayStrategy path row agree fallback⟩

end ProtogaLattice.Exec.IVC.InteractiveGame

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

open Protocols.IVC InteractiveGame

variable (a : Application) (seed : List UInt8)

noncomputable def fileTranscript (h : FoldClaim (a.lane seed).types) : InteractiveGame.Transcript :=
  transcript (fileStrategy a seed h) (filePath a seed h)

set_option maxRecDepth 4000 in
theorem matched_family {I : Type*} (f : FoldClaim (a.lane seed).types) (leaf : I → FoldClaim (a.lane seed).types)
    (accepted : ∀ i, (leaf i).Accepted (a.scheme seed) (a.relation seed))
    (folds : ∀ i, (leaf i).folds = f.folds) (running : ∀ i, (leaf i).running = f.running)
    (fresh : ∀ i, (leaf i).fresh = f.fresh)
    (agree : PrefixConsistent (filePath a seed ∘ leaf) (fileTranscript a seed ∘ leaf)) :
    ∃ pr : Strategy, ∀ i, MatchedLeaf a seed f (leaf i) pr (filePath a seed (leaf i)) := by
  obtain ⟨pr,same⟩ := (strategy_iff _ _ (fileTranscript a seed f)).mpr agree
  exact ⟨pr,fun i => (matched_of_transcript a seed f (leaf i) (accepted i) (folds i)
    (running i) (fresh i) pr (same i).symm).2⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
