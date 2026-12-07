import ProtogaLattice.Proofs.History.Checkpoint.Physical.Fold

/-! # Interpolating a predecessor candidate from a retained final-challenge pair -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalPair
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock
  CheckpointSelectedCharge CheckpointNestedBlock CheckpointAlphaBlock CheckpointBlockAlpha
  CheckpointFourExperiment CheckpointEightProgram CheckpointLambdaProgram CheckpointBlockFamily
  CheckpointFourRate CheckpointBlockYield RoK.PermQuery RoK.SelectedCheckpoint Finset Fintype
open OracleComp OracleSpec

noncomputable def resume {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5) (read : World → Option α)
    (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (original : α) : Option (α × World × α) × ℕ :=
  let retried := trial p fresh room read slack n inner
  (retried.1.map (fun v => (original,v)),retried.2)

theorem resume_count {α : Type} {x : Block} {h : History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5) (read : World → Option α)
    (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (original : α) :
    (resume p fresh room read slack n inner original).2 ≤ n :=
  (trial_count p fresh room read slack n inner).le.trans (search_calls_le ..)

theorem tree_first {α : Type} {x : Block} {h : History} (p : Completion h)
    (f : x ∉ h.map Prod.fst) (r : h.length < Params.v1Modulus^5) (read : World → Option α) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m) (l v : α × World × α) (q : World)
    (hit : tree f r read slack n m inner outer p.val = some (l,q,v)) :
    (resume p f r read slack n inner l.1).1 = some l := by
  let leaf := branch f r read slack n inner
  let test := fun w : World => leaf (w.trans CheckpointAlphaBlock.exchange.symm)
  have first := (branch_parts (worldEquiv h p) (fresh_swap h f) (swapRoom r) test slack m outer l q v hit).1
  change leaf ((p.val.trans exchange).trans exchange.symm) = some l at first
  simp only [Equiv.trans_assoc,Equiv.self_trans_symm,Equiv.trans_refl] at first
  obtain ⟨_,alt⟩ := branch_parts p f r read slack n inner l.1 l.2.1 l.2.2 first
  change (trial p f r read slack n inner).1 = some l.2 at alt
  simp only [resume,alt,Option.map_some]

variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def counted (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :
    Option (CheckpointFourExperiment.Pair a seed) × ℕ :=
  let B := forward (checkedProgram a seed A)
  match B.run (answer p) with
  | none => (none,0)
  | some original =>
    let x := finalInput a seed original.1 p
    match (inspect x B []).run (answer p) with
    | .found s => if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 then
        resume ⟨p,live.1⟩ live.2.1 live.2.2 (report a seed x s.next s.before) slack n inner original
      else (none,0)
    | _ => (none,0)

theorem retries_le (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :
    (counted a seed A slack n inner p).2 ≤ n := by
  classical
  unfold counted
  dsimp only
  split <;> try exact Nat.zero_le _
  split <;> try exact Nat.zero_le _
  split <;> first | exact Nat.zero_le _ | exact resume_count ..

theorem from_four (A : Producer a seed) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (mid : Retry.Tape (Coin slack) m) (p : World) (t : Four a seed)
    (hit : CheckpointFourExperiment.run a seed A slack n m inner mid p = some t) :
    (counted a seed A slack n inner p).1 = some t.1 := by
  classical
  unfold CheckpointFourExperiment.run at hit
  unfold counted
  dsimp only at hit ⊢
  cases raw : (forward (checkedProgram a seed A)).run (answer p) with
  | none => simp [raw] at hit
  | some original =>
    simp only [raw] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := finalInput a seed original.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (answer p) with
    | found s =>
      simp only [← show x = finalInput a seed original.1 p from rfl,site] at hit ⊢
      split at hit
      next live =>
        rw [dite_eq_left live]
        have actual := (guard_value a seed p (verified a seed A)).symm.trans ((forward_run p _).symm.trans raw)
        have eq := (CheckpointFourOpening.tree_evidence a seed A original s ⟨p,live.1⟩ actual esc site live.2.1 live.2.2
          slack n m inner mid t.1.1 t.1.2.1 t.1.2.2 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2 hit).1
        let read := report a seed x s.next s.before
        let start : Completion s.before := ⟨p, live.1⟩
        have ret := tree_first start live.2.1 live.2.2 read slack n m inner mid t.1 t.2.2 t.2.1 hit
        exact (congrArg (fun v => (resume start live.2.1 live.2.2 read slack n inner v).1) eq).trans ret
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = finalInput a seed original.1 p from rfl,site] at hit; contradiction

noncomputable def recovered (p : World) (pair : CheckpointFourExperiment.Pair a seed) :=
  let first := CheckpointLeaf.read a seed (CheckpointBlockLeaf.leafOracle a seed p) pair.1
  let alternative := CheckpointLeaf.read a seed (CheckpointBlockLeaf.leafOracle a seed pair.2.1) pair.2.2
  (pair.1.1,asOpening (CheckpointPredecessor.candidate first alternative))

noncomputable def run (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) :=
  let pair := counted a seed A slack n inner p
  (pair.1.map (recovered a seed p), pair.2)

variable (A : Producer a seed) (slack n m k u z cap : ℕ)
  (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
  (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
  (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) cap) (p : World)

local notation "eight" => CheckpointEightProgram.run a seed A slack n m k inner middle sigma
local notation "sixteen" => CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda
local notation "collection" => CheckpointAllRounds.run a seed A sixteen z slack rounds p
local notation "probe" => CheckpointInitialTrial.counted a seed A eight cap slack bits p
local notation "full" => CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p

theorem projection (root : Sixteen a seed) (alts : CheckpointAllRounds.Alternates a seed)
    (q : World) (alt : Eight a seed) (hit : full.1 = some ((root,alts),q,alt)) :
    (counted a seed A slack n inner p).1 = some root.1.1.1 := by
  obtain ⟨col,_⟩ := CheckpointPhysicalFold.attach_result collection.1 (fun () => probe) (root,alts) (q,alt) hit
  have orig := (CheckpointAllRounds.run_result a seed A sixteen z slack rounds p root alts col).1
  have child := CheckpointRealRound.child_run a seed A slack n m k u inner middle sigma lambda p root orig
  exact from_four a seed A slack n m inner middle p root.1.1
    (CheckpointLambdaPair.original_child a seed A slack n m k inner middle sigma p root.1 child)

theorem projected_opening (root : Sixteen a seed) (alts : CheckpointAllRounds.Alternates a seed)
    (q : World) (alt : Eight a seed) (hit : full.1 = some ((root,alts),q,alt)) :
    let f := root.1.1.1.1.1
    let op := asOpening (CheckpointLambdaPair.opening a seed p root.1)
    (run a seed A slack n inner p).1 = some (f,op) ∧
      CheckpointRealInitial.ExtractedOrBreak a seed p root alts q alt := by
  intro f op
  refine ⟨?_,CheckpointPhysicalFold.run_result a seed A slack n m k u z cap inner middle sigma lambda rounds bits p root alts q alt hit⟩
  simp only [run,projection a seed A slack n m k u z cap inner middle sigma lambda rounds bits p root alts q alt hit]
  rfl


def Succeeded (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) (p : World) : Prop :=
  ∃ (row : Row a seed), ∃ o, evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some row ∧
    (run a seed A slack n inner p).1 = some (row.1,o) ∧ row.1.Extracted (a.relation seed) o

def Reported (root : Sixteen a seed) (alts : CheckpointAllRounds.Alternates a seed)
    (q : World) (alt : Eight a seed) (p : World) : Prop :=
  CheckpointLambdaPair.Break a seed (fun b : Bool => if b then root.2.1 else p)
    (fun b : Bool => if b then root.2.2 else root.1) ∨
    (∃ j : Fin 25, CheckpointLambdaPair.Break a seed (fun b : Bool => if b then (alts j).1 else p)
      (fun b : Bool => (if b then (alts j).2 else root).1)) ∨
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then q else p)
      (fun b : Bool => if b then alt else root.1)

def FoundBreak : Prop := ∃ root alts q alt, full.1 = some ((root,alts),q,alt) ∧ Reported a seed root alts q alt p

open scoped Classical in
theorem project_success :
    win full.1 ≤ (if Succeeded a seed A slack n inner p then 1 else 0) +
      (if FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p then 1 else 0) := by
  classical
  cases got : full.1 with
  | none => simp only [win,Option.isSome_none,Bool.false_eq_true,↓reduceIte]; split <;> split <;> norm_num
  | some result =>
    obtain ⟨⟨root,alts⟩,q,alt⟩ := result
    obtain ⟨hit,choice⟩ := projected_opening a seed A slack n m k u z cap inner middle sigma lambda rounds bits p root alts q alt got
    have charge (br : Reported a seed root alts q alt p) :
        FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p :=
      ⟨root,alts,q,alt,got,br⟩
    have either : Succeeded a seed A slack n inner p ∨ FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p := by
      rcases choice with b | b | b | opened
      · exact Or.inr (charge (Or.inl b))
      · exact Or.inr (charge (Or.inr (Or.inl b)))
      · exact Or.inr (charge (Or.inr (Or.inr b)))
      · obtain ⟨col,_⟩ := CheckpointPhysicalFold.attach_result collection.1 (fun () => probe) (root,alts) (q,alt) got
        have orig := (CheckpointAllRounds.run_result a seed A sixteen z slack rounds p root alts col).1
        have checked := (CheckpointRoundEvidence.rooted a seed A slack n m k u inner middle sigma lambda p root orig).1
        exact Or.inl ⟨_,_,checked,hit,opened⟩
    simp only [win,Option.isSome_some,↓reduceIte]
    rcases either with yes | yes <;> simp only [yes,↓reduceIte] <;> split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointPhysicalPair
