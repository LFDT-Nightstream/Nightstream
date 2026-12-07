import ProtogaLattice.Proofs.History.Checkpoint.Block.Emulate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block

/-! # The finite-bit final challenge retry using a forward permutation oracle -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairOracle
open CheckpointPermutation CheckpointBlockChosen CheckpointBlockEmulate CheckpointBlockWork CheckpointBlockExposure
  CheckpointNestedBlock CheckpointBlockVisit CheckpointBlockFamily CheckpointFinalBlock CheckpointUnusedSampler
  CheckpointSampledWork AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockSampling
open RoK.SelectedCheckpoint (Program Site locate)
open RoK.PermQuery (answer)

local notation "Q" => Params.v1Modulus
abbrev Calls (α : Type) := RoK.OracleComp Block Block α
variable {α β : Type}

inductive Forward : Program Block α → Prop
  | pure (v : α) : Forward (.pure v)
  | ask (x : Block) (k : Block → Program Block α) (ok : ∀ b, Forward (k b)) : Forward (.query (.inl x) k)

def lower (P : Program Block α) : Calls α := P.mapQuery (Sum.elim id id)

theorem lower_law (p : World) {P : Program Block α} (ok : Forward P) :
    (lower P).run p = P.run (answer p) ∧ ((lower P).trace p).length = (P.trace (answer p)).length := by
  induction ok with
  | pure => exact ⟨rfl,rfl⟩
  | ask x k _ ih => exact ⟨(ih (p x)).1,congrArg Nat.succ (ih (p x)).2⟩

theorem forward_bind {P : Program Block α} (ok : Forward P) (k : α → Program Block β) (tail : ∀ b, Forward (k b)) :
    Forward (P.bind k) := by
  induction ok with
  | pure v => exact tail v
  | ask x f _ ih => exact .ask x _ ih

theorem forward_map {P : Program Block α} (ok : Forward P) (f : α → β) : Forward (f <$> P) :=
  forward_bind ok _ (fun _ => .pure _)

theorem of_lowered (A : OracleComp PermSpec α) : Forward (forward A) := by
  induction A using OracleComp.inductionOn with
  | pure v => exact .pure v
  | query_bind x next ih => exact .ask x _ ih

theorem at_location {x : Block} {P : Program Block α} (ok : Forward P) (h) (p : World) (s : Site Block α)
    (hit : (locate x P h).run (answer p) = .found s) : ∀ b, Forward (s.next b) := by
  induction ok generalizing h with
  | pure => contradiction
  | ask t k all ih =>
    by_cases eq : t = x
    · simp [locate,eq] at hit
      subst s
      exact all
    · simp only [locate,ite_eq_right eq,RoK.OracleComp.run] at hit
      exact ih (p t) _ hit

theorem input_forward (a : Application) (seed) (r : Row a seed) : Forward (inputProgram a seed r.1) := by
  unfold inputProgram
  generalize (fun out => out.1.block) <$> absorbProgram (tag a seed) (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F) = P
  induction P with
  | pure v => exact .pure v
  | query x k ih => exact .ask x _ ih

theorem logged_forward (change : Equiv.Perm Block) {P : Program Block α} (ok : Forward P) (prior) :
    Forward (logged change P prior) := by
  induction ok generalizing prior with
  | pure => exact .pure _
  | ask x k _ ih => exact .ask x _ fun b => ih (change b) _

theorem report_forward (a : Application) (seed) (x old center : Block) (h) (y : Words)
    (k : Block → Machine a seed) (valid : ∀ b, Forward (k b)) :
    Forward (readReport (Duplex.rootOf (tag a seed)) h x old center y k (fun r => inputProgram a seed r.1)) := by
  apply forward_bind (logged_forward _ (valid _) _)
  rintro ⟨row,trace⟩
  cases row with
  | none => exact .pure _
  | some r =>
    let t := outputChange old center y
    unfold finish
    exact forward_map (logged_forward t (input_forward a seed r) []) _

noncomputable def readAt (a : Application) (seed) (x old : Block) (h : CheckpointBlockVisits.History) (k : Block → Machine a seed) (y : Words) : Calls (Option (Row a seed)) :=
  lower (readReport (Duplex.rootOf (tag a seed)) h x old (hub old h) y k (fun r => inputProgram a seed r.1))

noncomputable def next {x : Block} {h : CheckpointBlockVisits.History} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (y : UnusedWords (key x h p) h) : World :=
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  (e ((e.symm (own x h p room)).1,y)).val

theorem readAt_law (a : Application) (seed) (x : Block) (h) (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (y : UnusedWords (key x h p) h)
    (k : Block → Machine a seed) (valid : ∀ b, Forward (k b)) :
    let q := next p fresh room y
    let call := readAt a seed x (p.val x) h k y.val
    call.run p.val = report a seed x k h q ∧
      (call.trace p.val).length ≤ ((k (q x)).trace (answer q)).length +
        (((k (q x)).run (answer q)).map fun r => inputCalls a seed r.1).getD 0 := by
  obtain ⟨v,c⟩ := lower_law p.val (report_forward a seed x (p.val x) (key x h p) h y.val k valid)
  obtain ⟨u,b⟩ := candidate_report a seed x h p fresh room y k
  exact ⟨v.trans u,c.le.trans b⟩

def first {S V : Type} (probe : S → Calls (Option V)) : (n : ℕ) → Retry.Tape S n → Calls (Option V)
  | 0,_ => .pure none
  | n+1,(y,ys) => (probe y).bind fun
    | some out => .pure (some out)
    | none => first probe n ys

theorem first_law {S V U : Type} (p : World) (probe : S → Calls (Option V)) (vals : S → Option U)
    (project : U → V) (same : ∀ y, (probe y).run p = (vals y).map project) (n : ℕ) (ys : Retry.Tape S n) :
    (first probe n ys).run p = (CheckpointPathProbe.firstValue vals n ys).1.map project := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨y,ys⟩ := ys
    simp only [first,RoK.OracleComp.run_bind,same]
    cases hit : vals y <;> simp [CheckpointPathProbe.firstValue,hit,ih]

theorem first_stopped_cost {S V : Type} (p : World) (probe : S → Calls (Option V)) (test : S → Bool) (price : ℕ)
    (same : ∀ y, ((probe y).run p).isSome = test y) (bounded : ∀ y, ((probe y).trace p).length ≤ price)
    (n : ℕ) (ys : Retry.Tape S n) : ((first probe n ys).trace p).length ≤ (Retry.search test n ys).2 * price := by
  induction n with
  | zero => simp [first,Retry.search]
  | succ n ih =>
    obtain ⟨y,ys⟩ := ys
    rw [first,RoK.OracleComp.trace_bind,List.length_append,Retry.search,←same]
    cases h : (probe y).run p with
    | none => simpa only [Option.isSome_none,Bool.false_eq_true,ite_false,Nat.succ_mul,Nat.add_comm price]
                using Nat.add_le_add (bounded y) (ih ys)
    | some v => simpa [RoK.OracleComp.trace] using bounded y

theorem first_cost {S V : Type} (p : World) (probe : S → Calls (Option V)) (B : ℕ)
    (bound : ∀ y, ((probe y).trace p).length ≤ B) (n : ℕ) (ys : Retry.Tape S n) :
    ((first probe n ys).trace p).length ≤ n*B := by
  exact (first_stopped_cost p probe _ B (fun _ => rfl) bound n ys).trans
    (Nat.mul_le_mul_right B (search_calls_le ..))

theorem original_law (a : Application) (seed) (x : Block) (h) (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (k : Block → Machine a seed)
    (valid : ∀ b, Forward (k b)) :
    let call := readAt a seed x (p.val x) h k (finalWords (p.val x))
    call.run p.val = report a seed x k h p.val ∧
      (call.trace p.val).length ≤ ((k (p.val x)).trace (answer p.val)).length +
        (((k (p.val x)).run (answer p.val)).map fun r => inputCalls a seed r.1).getD 0 := by
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let own' := own x h p room
  let y := (e.symm own').2
  have eq : next p fresh room y = p.val := congrArg Subtype.val (e.apply_symm_apply own')
  have row := readAt_law a seed x h p fresh room y k valid
  dsimp only at row
  rw [eq] at row
  exact row

theorem next_words {x : Block} {h} (p : Completion h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Q^5) (y : UnusedWords (key x h p) h) :
    finalWords (next p fresh room y x) = y.val := by
  change finalWords (retryPerm _ x y.val x) = _
  rw [retry_output,withFinal_words]

def pack {α : Type} (x : Block) (v : World × α) := (finalWords (v.1 x),v.2)

noncomputable def scan (a : Application) (seed) (x old : Block) (h : CheckpointBlockVisits.History)
    (k : Block → Machine a seed) (room : h.length < Q^5) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    Calls (Option (Words × Row a seed)) :=
  let b := hub old h
  let ys := mapTape (draw b h room (padding b h slack)) n (coinsEquiv b h room slack n bits)
  let probe := fun y : UnusedWords b h =>
    (fun row => row.map fun r =>
      if decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (finalWords old))
      then none else some (y.val,r)) <$> readAt a seed x old h k y.val
  Option.join <$> first probe n ys

theorem scan_law (a : Application) (seed) (x : Block) (h) (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (k : Block → Machine a seed)
    (valid : ∀ b, Forward (k b)) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n) :
    (scan a seed x (p.val x) h k room slack n bits).run p.val =
      (trial p fresh room (report a seed x k h) slack n bits).1.map (pack x) := by
  let b := key x h p
  let ys := mapTape (draw b h room (padding b h slack)) n (coinsEquiv b h room slack n bits)
  let bad := fun y : UnusedWords b h => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode (finalWords (p.val x)))
  let fn := next p fresh room
  let vals := fun y : UnusedWords b h => (report a seed x k h (fn y)).map
    (fun r => if bad y then none else some (fn y,r))
  let probe := fun y : UnusedWords b h => (fun row : Option (Row a seed) => row.map (fun r =>
    if bad y then none else some (y.val,r))) <$> readAt a seed x (p.val x) h k y.val
  have same (y) : (probe y).run p.val = (vals y).map (Option.map (pack x)) := by
    rw [show (probe y).run p.val = _ from RoK.OracleComp.run_map ..,(readAt_law a seed x h p fresh room y k valid).1]
    unfold vals
    cases report a seed x k h (fn y) <;> cases bad y <;> simp [pack,fn,next_words]
  have found := first_law p.val probe vals (Option.map (pack x)) same n ys
  change ((Option.join <$> first probe n ys).run p.val) = ((CheckpointPathProbe.firstValue vals n ys).1.join.map (pack x))
  rw [RoK.OracleComp.run_map,found]
  cases (CheckpointPathProbe.firstValue vals n ys).1 <;> rfl

end ProtogaLattice.Exec.IVC.CheckpointPairOracle
