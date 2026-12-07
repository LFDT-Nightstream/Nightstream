import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.PriorBytes

/-!
# Updating the canonical recursive record while forwarding its inherited witness
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalInheritedUpdate

open Protocols.IVC PhysicalBitProgram PhysicalChildFanout PhysicalUpdateFields PhysicalOpeningParts PhysicalPriorBytes
open FoldProjectionMachine (frame)
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
private abbrev T := (a.lane seed).types

abbrev Key := Old (T a seed) × WitnessVector (2^19)

def vecWire : Encoding (WitnessVector (2^19)) :=
  CanonicalStageWire.octets RqC.encodeVec (RqC.decodeVec _) (RqC.decodeVec_eq_some_iff (by decide))

def wire := pairEncoding (oldEncoding a seed) vecWire

def inputBits := 2*(2*256+1+(2*256+1+runningBits))+1+vectorBits

theorem wire_encode (k : Key a seed) : (wire a seed).encode k = frame ((oldEncoding a seed).encode k.1) (vecBytes k.2) := by
  simp only [wire,pairEncoding,vecWire,CanonicalStageWire.octets,vecBytes]

theorem width (k : Key a seed) : ((wire a seed).encode k).length ≤ inputBits := by
  have acc : (seedBits (laneAccBytes k.1.running)).length = runningBits := by
    rw [seedBits_length,LaneCost.accumulator_size]; rfl
  rw [wire_encode,old_encode]
  exact frame_size _ _ _ _ (frame_size _ _ _ _ (state_length a seed _).le
    (frame_size _ _ _ _ (state_length a seed _).le acc.le)) (vec_length _).le

noncomputable def value (k : Key a seed) : List Bool :=
  match shape a seed (k.1,.inl (fun _ => 0,k.2)) with
  | .inl r => partialSummary a seed r
  | .inr _ => []

theorem opens (old : Old (T a seed)) (W w : WitnessVector (2^19)) :
    ∃ r, shape a seed (old,.inl (W,w)) = .inl r ∧ value a seed (old,w) = partialSummary a seed r ∧
      r.predecessor.witness = W := by
  refine ⟨_,rfl,?_,rfl⟩
  rfl

noncomputable def table (p : FiniteStageAdvance.Prefix inputBits) :=
  FiniteStageAdvance.tableFor (wire a seed) raw (value a seed) p

noncomputable def budget := FiniteStageAdvance.boundedProfile inputBits
  (Finset.univ.sup fun p => (table a seed p).length)

noncomputable def lookup (xs : List Bool) := table a seed (FiniteStageAdvance.take inputBits xs)

theorem key_size : inputBits = 2147738885 ∧ 2^inputBits ≤ (budget a seed).control := by
  refine ⟨by decide,(PhysicalCanonicalUpdate.prefixCount _).trans ?_⟩
  let count := Fintype.card (FiniteStageAdvance.Prefix inputBits)
  let m := Finset.univ.sup fun p => (table a seed p).length
  change count ≤ 10+(m+5)*count
  have pos : count ≤ (m+5)*count := Nat.le_mul_of_pos_left _ (by omega)
  omega

theorem machine : Nonempty (PhysicalTapeUpdate.AffineMachine (budget a seed).control 1 1 raw raw (lookup a seed)) := by
  have bound (p : FiniteStageAdvance.Prefix inputBits) : (table a seed p).length ≤
      Finset.univ.sup (fun k => (table a seed k).length) := Finset.le_sup (f := fun k => (table a seed k).length) (Finset.mem_univ p)
  exact rawLookupMachine (table a seed) bound

theorem encoded (k : Key a seed) : lookup a seed ((wire a seed).encode k) = value a seed k := by
  simp only [lookup,table,FiniteStageAdvance.tableFor,FiniteStageAdvance.take,
    List.take_of_length_le (width a seed k),((wire a seed).canonical _ k).mpr rfl,
    Option.map_some,Function.comp_apply,Option.getD_some,raw,id_eq]

noncomputable def tableInput (row : Expr) := Expr.frame (PhysicalCanonicalUpdate.tableInput row).fst (fresh row.snd)

noncomputable def source (row : Expr) :=
  Expr.charged (budget a seed).control 1 1 (lookup a seed) (machine a seed) (tableInput row)

noncomputable def shapeWith (row data : Expr) :=
  let fields := Expr.frame (inherited row.snd) data
  Expr.choice row.snd.head (.tag true (breakBody row.snd))
    (.tag false (.seq fields (rewriteLast Expr.input.fst 7 Expr.input.snd)))

noncomputable def shaped (row : Expr) := shapeWith row (source a seed row)

noncomputable def programWith (data : Expr) := Expr.seq (.frame (.fst .input) (shapeWith .input data))
  (PhysicalCanonicalUpdate.successor (.fst .input) (.snd .input))

noncomputable def program := programWith (source a seed .input)

theorem source_control (data : Expr) : data.cost.control ≤ (programWith data).cost.control ∧
    (programWith data).cost.control + 14 = (programWith (.const [])).cost.control + data.cost.control := by
  let context (h y W restore parent finish d : Expr) :=
    Expr.seq (.frame parent (.choice h y (.tag false (.seq (.frame W d) restore)))) finish
  have single (h y W restore parent finish d : Expr) : d.cost.control ≤ (context h y W restore parent finish d).cost.control ∧
      (context h y W restore parent finish d).cost.control+14 =
        (context h y W restore parent finish (.const [])).cost.control+d.cost.control := by
    simp only [context,Expr.cost,Cost.thenDo,Cost.both,List.length_nil]
    constructor
    · omega
    · omega
  exact single _ _ _ _ _ _ data

open CanonicalStageWire (stage)
open PhysicalCanonicalUpdate (summary)

theorem shape_from_source (row : List Bool) (data : Expr) (old : Old (T a seed))
    (W w : WitnessVector (2^19)) (read : Expr.input.snd.eval row = openingEncoding.encode (.inl (W,w)))
    (result : data.eval row = value a seed (old,w)) :
    (shapeWith .input data).eval row = summary a seed (shape a seed (old,.inl (W,w))) := by
  obtain ⟨hw,_,ht⟩ := split_success Expr.input.snd row W w read
  obtain ⟨r,hr,hv,priorW⟩ := opens a seed old W w
  rw [hr,fullSummary]
  have hs := result.trans hv
  let fields := frame ((inherited Expr.input.snd).eval row) (data.eval row)
  have known : Expr.input.snd.eval fields = partialSummary a seed r :=
    (Split.snd_frame ..).trans hs
  have witness : Expr.input.fst.eval fields = vecBytes r.predecessor.witness :=
    (Split.fst_frame ..).trans (priorW ▸ hw)
  have complete := rewrite_spine a seed Expr.input.fst Expr.input.snd fields
    (PhysicalCanonicalUpdate.summaryFields a seed r) r.predecessor known witness
  have tag : ((Expr.input.snd.eval row).take 1).headD false = false := by
    generalize eq : Expr.input.snd.eval row = bs at ht ⊢
    cases bs <;> simp_all
  change (if ((Expr.input.snd.eval row).take 1).headD false then _ else false :: (rewriteLast Expr.input.fst 7 Expr.input.snd).eval fields) = _
  rw [tag]
  exact congrArg (false :: ·) complete

theorem successful_key (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ)
    (z0 zi : (T a seed).State) (history : List (T a seed).Witness) (f : FoldClaim (T a seed)) (W w : WitnessVector (2^19)) :
    let stageBytes := (stage a seed).encode (c,.fold i z0 zi history f)
    let row := frame stageBytes (openingEncoding.encode (.inl (W,w)))
    (tableInput .input).eval row = (wire a seed).encode (oldFields z0 zi f,w) := by
  intro stageBytes row
  have read : Expr.input.snd.eval row = openingEncoding.encode (.inl (W,w)) := Split.snd_frame ..
  obtain ⟨_,hf,_⟩ := split_success Expr.input.snd row W w read
  simp only [tableInput,Expr.eval.eq_4,Expr.eval.eq_2,hf,wire_encode]
  rw [PhysicalCanonicalUpdate.activeLookup a seed c i z0 zi history f (.inl (W,w))]
  exact congrArg (fun left => frame left (vecBytes w)) (Split.fst_frame ..)

theorem successful_shape (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ)
    (z0 zi : (T a seed).State) (history : List (T a seed).Witness) (f : FoldClaim (T a seed)) (W w : WitnessVector (2^19)) :
    let stageBytes := (stage a seed).encode (c,.fold i z0 zi history f)
    let row := frame stageBytes (openingEncoding.encode (.inl (W,w)))
    (shaped a seed .input).eval row = summary a seed (shape a seed (oldFields z0 zi f,.inl (W,w))) := by
  intro stageBytes row
  apply shape_from_source a seed row _ _ W w (Split.snd_frame ..)
  change lookup a seed ((tableInput .input).eval row) = _
  rw [successful_key a seed c i z0 zi history f W w,encoded]

attribute [local irreducible] seedBits encodeFn in
theorem solution_encode (b : WitnessVector (2^19)) : (CanonicalStageWire.solution a seed).encode b = vecBytes b := by
  unfold CanonicalStageWire.solution vecBytes RqC.encodeVec
  rfl

theorem break_from_source (data : Expr) (stageBytes : List Bool) (b : WitnessVector (2^19)) :
    let row := frame stageBytes (openingEncoding.encode (.inr b))
    (shapeWith .input data).eval row = summary a seed (.inr b) := by
  intro row
  have read : Expr.input.snd.eval row = openingEncoding.encode (.inr b) := Split.snd_frame ..
  obtain ⟨body,tag⟩ := split_break Expr.input.snd row b read
  have select : ((Expr.input.snd.eval row).take 1).headD false = true := by
    generalize eq : Expr.input.snd.eval row = bs at tag ⊢
    cases bs <;> simp_all
  change (if ((Expr.input.snd.eval row).take 1).headD false then true :: (breakBody Expr.input.snd).eval row else _) = _
  rw [select,body]
  simp only [summary,solution_encode]
  rfl

theorem broken_shape (stageBytes : List Bool) (b : WitnessVector (2^19)) :
    let row := frame stageBytes (openingEncoding.encode (.inr b))
    (shaped a seed .input).eval row = summary a seed (.inr b) :=
  break_from_source a seed (source a seed .input) stageBytes b

def ReadsFresh (data : Expr) : Prop :=
  ∀ (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ) (z0 zi : (T a seed).State)
    (ws : List (T a seed).Witness) (f : FoldClaim (T a seed)) (W w : WitnessVector (2^19)),
    data.eval (frame ((stage a seed).encode (c,.fold i z0 zi ws f)) (openingEncoding.encode (.inl (W,w)))) =
      value a seed (oldFields z0 zi f,w)

theorem correct_with (data : Expr) (onSuccess : ReadsFresh a seed data)
    (row : StageProjection.Result (T a seed) × Opening (2^19)) :
    (programWith data).eval ((pairEncoding (stage a seed) openingEncoding).encode row) =
      (stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) row) := by
  obtain ⟨⟨c,pending⟩,o⟩ := row
  change (programWith data).eval (frame ((stage a seed).encode (c,pending)) (openingEncoding.encode o)) =
    (stage a seed).encode (c,pending.advance (a.scheme seed) (a.relation seed) o)
  cases pending with
  | fold i z0 zi ws f =>
    simp only [programWith,Expr.eval.eq_13,Expr.eval.eq_4,Expr.eval.eq_2,Expr.eval.eq_1,Split.fst_frame]
    have same : (shapeWith .input data).eval (frame ((stage a seed).encode (c,.fold i z0 zi ws f)) (openingEncoding.encode o)) =
        summary a seed (shape a seed (oldFields z0 zi f,o)) := by
      rcases o with ⟨W,w⟩ | b
      · exact shape_from_source a seed _ data _ W w (Split.snd_frame ..) (onSuccess c i z0 zi ws f W w)
      · exact break_from_source a seed data _ b
    rw [same,PhysicalCanonicalUpdate.activeFinish a seed c i z0 zi ws f,advance_eq]
  | done e =>
    simp only [programWith,Expr.eval.eq_13,Expr.eval.eq_4,Expr.eval.eq_2,Expr.eval.eq_1,Split.fst_frame]
    exact PhysicalCanonicalUpdate.unchanged a seed c e _

theorem correct (row : StageProjection.Result (T a seed) × Opening (2^19)) :
    (program a seed).eval ((pairEncoding (stage a seed) openingEncoding).encode row) =
      (stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) row) := by
  apply correct_with
  intro c i z0 zi ws f W w
  change lookup a seed ((tableInput .input).eval _) = _
  rw [successful_key a seed c i z0 zi ws f W w,encoded]

theorem runtime :
    At (program a seed).cost (pairEncoding (stage a seed) openingEncoding) (stage a seed)
      (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed)) :=
  (program a seed).compileForAtCost _ _ _ (correct a seed)

theorem closure :
    PhysicalRecursiveStage.Closure (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed)
      FoldProjectionMachine.profile (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (program a seed).cost.control (program a seed).cost.slope (program a seed).cost.fixed) := by
  obtain ⟨update⟩ := runtime a seed
  exact PhysicalPendingUpdate.canonicalClosure a seed _ _ _ update

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalInheritedUpdate
