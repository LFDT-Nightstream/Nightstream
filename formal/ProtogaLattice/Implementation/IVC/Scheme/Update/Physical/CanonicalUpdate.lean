import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Prefix
import ProtogaLattice.Proofs.History.Extraction.Physical.StageLayout

/-!
# Affine-time advancement of the canonical v1 extraction record

At fixed application and seed, a finite table handles the two bounded states, clear proof,
and opening. The bit program carries the original claim, arbitrary parent counter and
witness history through the update. HyperNova Appendix H.3, Lemma 18. -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalCanonicalUpdate

open Protocols.IVC PhysicalBitProgram PhysicalUpdateFields
open FoldProjectionMachine (frame)
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types

def summaryFields (r : Opened (T a seed)) : List (List Bool) :=
  [[r.sameFields],(CanonicalStageWire.hashInput a seed).encode r.expected,
   (CanonicalStageWire.hashInput a seed).encode r.next,[decide (r.iteration=0)],
   CanonicalStageWire.nat.encode r.iteration,(CanonicalStageWire.state a seed).encode r.zi,
   (CanonicalStageWire.witness a seed).encode r.witness]

def summary : Opened (T a seed) ⊕ (T a seed).Break → List Bool
  | .inr b => true :: (CanonicalStageWire.solution a seed).encode b
  | .inl r => false :: (summaryFields a seed r).foldr frame ((CanonicalStageWire.foldClaim a seed).encode r.predecessor)

def initialState (record : Expr) : Expr := record.fst.fst.tail.fst.snd

def currentState (record : Expr) : Expr := record.fst.fst.tail.fst.fst.snd

noncomputable def tableInput (row : Expr) : Expr :=
  let record := row.fst
  let proof := record.snd.tail.fst.snd
  .frame (.frame (initialState record) (.frame (currentState record) (PhysicalUpdatePrefix.takeRunning proof))) row.snd

def doneRecord (original extraction : Expr) : Expr :=
  .frame (.frame (.tag true extraction) original) (.const [false])

def activeRecord (original i z0 zi hist predecessor : Expr) : Expr :=
  .frame (.frame (.tag false (.frame (.frame (.frame hist zi) z0) i)) original) (.tag true predecessor)

def withCounter (hash counter : Expr) : Expr :=
  .frame (.frame hash.fst.fst counter) hash.snd

def successor (record shaped : Expr) : Expr :=
  let original := record.fst.snd
  let fields := record.fst.fst.tail
  let counter := fields.snd
  let history := fields.fst.fst.fst
  let result := shaped.tail
  let expected := result.snd.fst
  let next := result.snd.snd.fst
  let continuation := result.snd.snd.snd
  let base := continuation.fst
  let iteration := continuation.snd.fst
  let zi := continuation.snd.snd.fst
  let witness := continuation.snd.snd.snd.fst
  let prior := continuation.snd.snd.snd.snd
  let nextHistory := Expr.frame (.tag true history.fst) (.frame witness history.snd)
  let collision := doneRecord original (.tag true (.tag false (.frame next (withCounter expected counter))))
  let advance := Expr.choice base (doneRecord original (.tag false nextHistory))
    (activeRecord original iteration (initialState record) zi nextHistory prior)
  .choice record.fst.fst record (.choice shaped (doneRecord original (.tag true (.tag true result)))
    (.choice result.fst (.choice (.equal counter expected.fst.snd) advance collision) collision))

open PhysicalStageLayout
open PhysicalBitProgram.Split (fst_frame snd_frame)
open CanonicalStageWire (stage claim state witness nat hashInput history)

noncomputable def program : Expr :=
  .seq (.frame (.fst .input)
    (.charged (PhysicalUpdateFields.profile a seed raw (summary a seed)).control 1 1
      (rawTable a seed (summary a seed)) (rawMachine a seed (summary a seed)) (tableInput .input)))
    (successor (.fst .input) (.snd .input))

theorem activeLookup (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ)
    (z0 zi : (T a seed).State) (ws : List (T a seed).Witness) (f : FoldClaim (T a seed)) (o : Opening (2^19)) :
    (tableInput .input).eval (frame ((stage a seed).encode (c,.fold i z0 zi ws f)) (openingEncoding.encode o)) =
      (inputEncoding a seed).encode (oldFields z0 zi f,o) := by
  rw [stage_fold,fold_some,foldClaim_encode,inputEncoding_encode]
  simp only [tableInput,PhysicalUpdatePrefix.takeRunning,initialState,currentState,Expr.eval.eq_1,
    Expr.eval.eq_2,Expr.eval.eq_3,Expr.eval.eq_4,Expr.eval.eq_8,Expr.eval.eq_12,
    fst_frame,snd_frame,List.drop_succ_cons,List.drop_zero,activeFields]
  rw [PhysicalUpdatePrefix.running_prefix]
  rfl

theorem putCounter (h : HashInput (T a seed)) (i : ℕ) :
    frame (frame (Split.fst (Split.fst ((hashInput a seed).encode h))) (nat.encode i))
      (Split.snd ((hashInput a seed).encode h)) = (hashInput a seed).encode {h with iteration := i} := by
  rw [CanonicalStageWire.hashInput_encode, hashInput_setIteration, fst_frame, fst_frame, snd_frame]

theorem counterMatches (i j : ℕ) : (nat.encode i = nat.encode j) ↔ i = j :=
  (StageTapeExtent.encode_injective nat).eq_iff

theorem activeFinish (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ)
    (z0 zi : (T a seed).State) (ws : List (T a seed).Witness) (f : FoldClaim (T a seed))
    (shape : Opened (T a seed) ⊕ (T a seed).Break) :
    (successor (.fst .input) (.snd .input)).eval
      (frame ((stage a seed).encode (c,.fold i z0 zi ws f)) (summary a seed shape)) =
      (stage a seed).encode (c,finish i z0 ws shape) := by
  rcases shape with r | b
  · rw [stage_fold]
    simp only [successor,doneRecord,activeRecord,initialState,withCounter,Expr.eval,summary,summaryFields,List.foldr_cons,List.foldr_nil,activeFields,
      fst_frame,snd_frame,List.headD_cons,List.drop_succ_cons,List.drop_zero,Bool.false_eq_true,ite_false,
      decide_eq_true_eq]
    rw [putCounter, CanonicalStageWire.hashInput_encode a seed r.expected, fst_frame, snd_frame]
    simp only [counterMatches]
    by_cases fields : r.sameFields = true <;> by_cases ctr : i = r.expected.iteration <;> by_cases base : r.iteration = 0 <;>
      simp [fields, ctr, base, finish, CanonicalStageWire.history_encode]
    all_goals first
      | rw [stage_history, history_cons, List.replicate_succ]
      | rw [stage_fold, fold_some, activeFields, history_cons, List.replicate_succ]
      | rw [stage_collision, hashInput_setIteration]
  · rw [stage_fold, finish, stage_broken]
    simp [successor,doneRecord,Expr.eval,summary]

theorem terminal (payload original fold answer : List Bool) :
    (successor (.fst .input) (.snd .input)).eval
      (frame (frame (frame (true :: payload) original) fold) answer) =
      frame (frame (true :: payload) original) fold := by
  simp only [successor, Expr.eval, fst_frame, List.headD_cons, ite_true]

theorem unchanged (c : Claim (T a seed) (T a seed).RunningWitness) (e : Extraction (T a seed))
    (answer : List Bool) :
    (successor (.fst .input) (.snd .input)).eval (frame ((stage a seed).encode (c,.done e)) answer) =
      (stage a seed).encode (c,.done e) := by
  cases e with
  | history ws => rw [stage_history a seed c ws]; apply terminal
  | collision l r => rw [stage_collision a seed c l r]; apply terminal
  | broken b => rw [stage_broken a seed c b]; apply terminal

theorem correct (row : StageProjection.Result (T a seed) × Opening (2^19)) :
    (program a seed).eval ((PhysicalChildFanout.pairEncoding (stage a seed) openingEncoding).encode row) =
      (stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) row) := by
  obtain ⟨⟨c,pending⟩,o⟩ := row
  change (program a seed).eval (frame ((stage a seed).encode (c,pending)) (openingEncoding.encode o)) =
    (stage a seed).encode (c,pending.advance (a.scheme seed) (a.relation seed) o)
  cases pending with
  | fold i z0 zi ws f =>
    simp only [program, Expr.eval, fst_frame]
    rw [activeLookup a seed c i z0 zi ws f o,
      rawTable_encoded a seed (summary a seed) (oldFields z0 zi f,o),
      activeFinish a seed c i z0 zi ws f, advance_eq a seed i z0 zi ws f o]
  | done e =>
    change _ = (stage a seed).encode (c,.done e)
    simp only [program, Expr.eval, fst_frame]
    apply unchanged

theorem runtime :
    At (program a seed).cost (PhysicalChildFanout.pairEncoding (stage a seed) openingEncoding)
      (stage a seed) (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed)) :=
  (program a seed).compileForAtCost _ _ _ (correct a seed)

theorem closure :
    PhysicalRecursiveStage.Closure (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed)
      FoldProjectionMachine.profile (fun p ext => PhysicalTapeUpdate.profile
        (PhysicalChildFanout.childProfile p ext) (program a seed).cost.control
          (program a seed).cost.slope (program a seed).cost.fixed) := by
  obtain ⟨update⟩ := runtime a seed
  exact PhysicalPendingUpdate.canonicalClosure a seed _ _ _ update

theorem prefixCount (n : ℕ) : 2^n ≤ Fintype.card (FiniteStageAdvance.Prefix n) := by
  let key (bits : Fin n → Bool) : FiniteStageAdvance.Prefix n := ⟨List.ofFn bits, by simp⟩
  simpa only [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] using
    (Fintype.card_le_of_injective key (fun _ _ h => List.ofFn_injective (congrArg Subtype.val h)))

theorem framedControlFloor (left middle right n m : ℕ) :
    n ≤ left + (middle + (10+(m+5)*n)+43)+62+right+43 := by
  have scaled : n ≤ (m+5)*n := Nat.le_mul_of_pos_left _ (Nat.succ_pos _)
  omega

theorem controlFloor (a : Application) (seed : List UInt8) :
    2^PhysicalUpdateFields.inputBits ≤ (program a seed).cost.control := by
  exact (prefixCount _).trans (framedControlFloor _ _ _ _ _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalCanonicalUpdate
