import W22StageClaims

/-! # W22 root claim from the opening group absorbed by replay -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row)
open Fresh24.W24Link.CanonicalData (unpack unpack_result)
open Fresh24.W24Terminal (Last)
open private rootRun from W22StageClaims

private abbrev pointKey : Replay.Key := ⟨0, "root.point.0", none⟩
private abbrev valuesKey : Replay.Key := ⟨0, "openings", none⟩
private abbrev ops22 := skeleton (layout22 0 0)
private abbrev cut := fusedIndex (layout22 0 0) 0

private theorem frame :
    ((ops22[1]?).any (isAbsorbPoint pointKey 0) &&
      (ops22[2]?).any (isAbsorbValues valuesKey) &&
      frees (ops22.zipIdx.take 1) [pointKey] [] &&
      frees (ops22.zipIdx.take 2) [valuesKey] [] &&
      frees ((ops22.zipIdx.take cut).drop 2) [pointKey] [] &&
      frees ((ops22.zipIdx.take cut).drop 3) [valuesKey] []) = true := by decide +kernel

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

noncomputable def rootRow (point : List E) (value : E) : Row E 4 6 5 7 :=
  unpack (point, value)

omit [Algebra Zq E] [Degree2 E] in
theorem rootRow_result (point : List E) (value : E) (width : point.length = 22) :
    (rootRow point value).result = (point, value) :=
  unpack_result _ width

noncomputable def rootPayload (commitment : ByteArray) (i : Fin 1) : (root.shape i).Payload :=
  payloadOf (root.shape i).chain _ _
    (commitmentRows commitment (payloadCoefficients (root.shape i)))

variable [Fintype E] [DecidableEq E] {pub : Public} {proof : ByteArray}
    {ms : Array Message} {full : Array Fq} {z : Array ℤ} {g : Replay.Statement}

theorem rootAbsorbs (cp : Checkpoints E pub proof ms full z) (group : pub.groups = #[g]) :
    claimPointIn (foldState pub proof ms 0) 0 0 = g.point.toList ∧
    claimsIn (foldState pub proof ms 0) 0 (fold22 0) = g.value := by
  have erased : pub.ops.toList.map Op.erase = ops22 := by
    rw [script_erase (cp.layout ▸ cp.scripted)]; rfl
  have shape := frame
  simp only [Bool.and_eq_true] at shape
  obtain ⟨⟨⟨⟨⟨point, values⟩, firstP⟩, firstV⟩, lastP⟩, lastV⟩ := shape
  have pointAt := erased_absorb erased (erased_matched (fun _ h => isAbsorbPoint_sound h) point)
  have valueAt := erased_absorb erased (erased_matched (fun _ h => isAbsorbValues_sound h) values)
  have pointEq := recorded_before pub proof pointAt (before_of_replay pub proof ms cp.replayed _)
    (fun _ => (pub.groups[0]?.map (·.point)).getD #[])
    (fun s => step_absorb_point pub proof ms 1 _ 0 s)
    (joined_frees_take erased _ _ _ firstP) (by decide : 1 + 1 ≤ cut)
    (joined_frees erased _ _ _ _ lastP)
  have valueEq := recorded_before pub proof valueAt (before_of_replay pub proof ms cp.replayed _)
    (fun _ => pub.groups.flatMap (·.value)) (fun s => step_absorb_values pub proof ms 2 _ s)
    (joined_frees_take erased _ _ _ firstV) (by decide : 2 + 1 ≤ cut)
    (joined_frees erased _ _ _ _ lastV)
  rw [group] at pointEq valueEq
  unfold foldState
  rw [cp.layout]
  refine ⟨congrArg Array.toList pointEq, ?_⟩
  simp at valueEq
  exact valueEq

theorem rootOfCheckpoints (cp : Checkpoints E pub proof ms full z) (group : pub.groups = #[g])
    {row : Row E 4 6 5 7} {hidden : Last}
    {payload : (i : Fin 1) → (root.shape i).Payload}
    (committed : payload = rootPayload g.commitment)
    (point : row.coords = g.point.toList.map Ext.into)
    (value : row.value = (dot #[Ext.one] g.value).into) :
    Root ⟨foldState pub proof ms, lastState pub proof ms, row, hidden, z⟩ pub payload := by
  obtain ⟨absorbed, opened⟩ := rootAbsorbs cp group
  constructor
  · intro i
    have source : (rootRun i).source = .root i.val := batchRun_source root i
    have count : (rootRun i).degree * (rootRun i).count = payloadCoefficients (root.shape i) := by
      fin_cases i; decide
    simp only [dataIn, source, group, count, committed]
    obtain rfl : i = 0 := Subsingleton.elim _ _
    rfl
  · exact (congrArg (List.map Ext.into) absorbed).trans point.symm
  · exact (congrArg (fun v => (dot #[Ext.one] v).into) opened).trans value.symm

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "K" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := Fresh24.challengeDegreeTwo

theorem rootOfOpeningGroup (cp : Checkpoints K pub proof ms full z)
    {commitment : ByteArray} {point : List K} {value : K}
    (group : pub.groups = #[Fresh24.openingGroup commitment point value])
    (width : point.length = 22) {hidden : Last}
    {payload : (i : Fin 1) → (root.shape i).Payload}
    (committed : payload = rootPayload commitment) :
    Root ⟨foldState pub proof ms, lastState pub proof ms, rootRow point value, hidden, z⟩ pub payload := by
  have eq := rootRow_result point value width
  apply rootOfCheckpoints cp group committed
  · simp [Fresh24.openingGroup, Function.comp_def]
    refine (congrArg Prod.fst eq).trans ?_
    exact (List.map_id point).symm.trans (List.map_congr_left fun x _ => (Fresh24.openingWord_into x).symm)
  · simp [Fresh24.openingGroup, into_dot_one]
    exact (congrArg Prod.snd eq).trans (Fresh24.openingWord_into value).symm

end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.rootRow_result
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.rootAbsorbs
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.rootOfCheckpoints
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.rootOfOpeningGroup
