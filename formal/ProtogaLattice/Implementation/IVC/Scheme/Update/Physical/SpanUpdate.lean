import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.SpanPrefix

/-!
# Recursive successor using the occupied part of the fresh opening

DR-033 and DR-018. The inherited witness is forwarded in full. The lookup for the
augmented-circuit assignment retains the prefix ending at the last occupied ring element.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalSpanUpdate

open Protocols.IVC Circuit PhysicalBitProgram PhysicalChildFanout PhysicalUpdateFields PhysicalOpeningParts
open FoldProjectionMachine (frame)
attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

def keyBits := 255237 + FreshSpanPrefix.bits a

def vecWire : Encoding (WitnessVector (FreshSpanPrefix.count a)) :=
  CanonicalStageWire.octets RqC.encodeVec (RqC.decodeVec _) (RqC.decodeVec_eq_some_iff (by decide))

def wire := pairEncoding (oldEncoding a seed) (vecWire a)

theorem take_frame (head tail : List Bool) (n : Nat) :
    (frame head tail).take (2*head.length+1+n) = frame head (tail.take n) := by
  induction head with
  | nil => simp [frame,Nat.add_comm 1 n]
  | cons b bs ih =>
    rw [List.length_cons,show 2*(bs.length+1)+1+n = (2*bs.length+1+n)+1+1 by omega]
    simp only [frame,List.take_succ_cons,ih]

theorem key_prefix (old : Old (a.lane seed).types) (w : WitnessVector (2^19)) :
    ((PhysicalInheritedUpdate.wire a seed).encode (old,w)).take (keyBits a) =
      (wire a seed).encode (old,FreshSpanPrefix.clip a w) := by
  have len : ((oldEncoding a seed).encode old).length = 127618 := by
    rw [old_encode,FramedMSIS.frame_length,FramedMSIS.frame_length,state_length,state_length,
      seedBits_length,LaneCost.accumulator_size]
  rw [PhysicalInheritedUpdate.wire_encode,show keyBits a =
    2*((oldEncoding a seed).encode old).length+1+FreshSpanPrefix.bits a by rw [len]; rfl,take_frame,FreshSpanPrefix.bytes]
  rfl

noncomputable def value (k : Old (a.lane seed).types × WitnessVector (FreshSpanPrefix.count a)) :=
  PhysicalInheritedUpdate.value a seed (k.1,FreshSpanPrefix.extend a k.2)

theorem value_clip (old : Old (a.lane seed).types) (w : WitnessVector (2^19)) :
    value a seed (old,FreshSpanPrefix.clip a w) = PhysicalInheritedUpdate.value a seed (old,w) := by
  have equal : PhysicalFreshRead.read a seed (.inl (fun _ => 0,FreshSpanPrefix.extend a (FreshSpanPrefix.clip a w))) =
      PhysicalFreshRead.read a seed (.inl (fun _ => 0,w)) := by
    simp only [PhysicalFreshRead.read,FreshSpanPrefix.read]
  simp only [value,PhysicalInheritedUpdate.value,shape,equal]

noncomputable def table (p : FiniteStageAdvance.Prefix (keyBits a)) :=
  FiniteStageAdvance.tableFor (wire a seed) raw (value a seed) p

noncomputable def budget := FiniteStageAdvance.boundedProfile (keyBits a)
  (Finset.univ.sup fun p => (table a seed p).length)

noncomputable def lookup (xs : List Bool) := table a seed (FiniteStageAdvance.take (keyBits a) xs)

theorem machine : Nonempty (PhysicalTapeUpdate.AffineMachine (budget a seed).control 1 1 raw raw (lookup a seed)) :=
  rawLookupMachine (table a seed) fun p => Finset.le_sup (f := fun k => (table a seed k).length) (Finset.mem_univ p)

noncomputable def source := Expr.charged (budget a seed).control 1 1 (lookup a seed) (machine a seed)
  (PhysicalInheritedUpdate.tableInput .input)

theorem reads : PhysicalInheritedUpdate.ReadsFresh a seed (source a seed) := by
  intro c i z0 zi ws f W w
  change lookup a seed ((PhysicalInheritedUpdate.tableInput .input).eval _) = _
  rw [PhysicalInheritedUpdate.successful_key a seed c i z0 zi ws f W w]
  simp only [lookup,table,FiniteStageAdvance.tableFor,FiniteStageAdvance.take,key_prefix,
    ((wire a seed).canonical _ _).mpr rfl,Option.map_some,Function.comp_apply,Option.getD_some,raw,id_eq,value_clip]

noncomputable def program := PhysicalInheritedUpdate.programWith (source a seed)

theorem runtime : At (program a seed).cost
    (pairEncoding (CanonicalStageWire.stage a seed) openingEncoding) (CanonicalStageWire.stage a seed)
    (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed)) :=
  (program a seed).compileForAtCost _ _ _ (PhysicalInheritedUpdate.correct_with a seed _ (reads a seed))

theorem closure :
    PhysicalRecursiveStage.Closure (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed)
      FoldProjectionMachine.profile (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext)
        (program a seed).cost.control (program a seed).cost.slope (program a seed).cost.fixed) := by
  obtain ⟨update⟩ := runtime a seed
  exact PhysicalPendingUpdate.canonicalClosure a seed _ _ _ update

theorem key_size :
    keyBits a = 255237 + 4096*spanElements 64 41 v1LaneFirstColumn a.spans ∧
      keyBits a ≤ PhysicalInheritedUpdate.inputBits ∧ 2^(keyBits a) ≤ (program a seed).cost.control := by
  refine ⟨rfl,?_,(PhysicalCanonicalUpdate.prefixCount _).trans ?_⟩
  · have b := FreshSpanPrefix.fits a
    change 255237 + 4096*FreshSpanPrefix.count a ≤ 2147738885
    omega
  · apply le_trans _ (PhysicalInheritedUpdate.source_control (source a seed)).1
    have included : (budget a seed).control ≤ (source a seed).cost.control := by
      change _ ≤ (PhysicalInheritedUpdate.tableInput .input).cost.control+(budget a seed).control+43
      omega
    apply le_trans _ included
    let n := Fintype.card (FiniteStageAdvance.Prefix (keyBits a))
    let m := Finset.univ.sup fun p => (table a seed p).length
    change n ≤ 10+(m+5)*n
    have fit : n ≤ (m+5)*n := Nat.le_mul_of_pos_left _ (by omega)
    omega

theorem reference_key : ∃ app : Application, app.logCols = 17 ∧ app.block = chainApp.block ∧
    app.spans = chainApp.block.fields ∧ keyBits app = 256840965 := by
  have h8 : 4+4 < 2^17 := by decide
  let app : Application := ⟨17,h8,chainApp.block,chainApp.block.fields,
    laneFprimeOn_v1_fits h8 le_rfl⟩
  refine ⟨app,rfl,rfl,rfl,?_⟩
  change 255237 + 4096 * spanElements 64 41 v1LaneFirstColumn chainApp.block.fields = _
  rw [Block.fields,chainApp_block_sized.1,spanElements,spanLanes,List.count_replicate,List.count_replicate]
  decide

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalSpanUpdate
