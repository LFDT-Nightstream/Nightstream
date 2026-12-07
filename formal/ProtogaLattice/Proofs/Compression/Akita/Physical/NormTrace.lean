import ProtogaLattice.Proofs.Compression.Akita.Physical.Sumcheck

/-! # Restoration of a false physical norm on the parsed Akita transcript
Akita d50f700, `stages/physical_l2_norm.rs` and `akita-sumcheck/src/proof_stream.rs::verify_sumcheck_rounds`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalSumcheck

open Compression Compression.Lib CompressedArgument AkitaTerminalPhysicalRange
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev WireRound := AkitaSumcheckWire.Round fused

def coefficients (claim : E) (body : AkitaSumcheckWire.Body fused) : Fin 6 → E :=
  ![body 0,claim - body 0 - body 0 - body 1 - body 2 - body 3 - body 4,body 1,body 2,body 3,body 4]

theorem coefficient_check (claim : E) (body : AkitaSumcheckWire.Body fused) :
    (coeffPoly (coefficients claim body)).eval 0 + (coeffPoly (coefficients claim body)).eval 1 = claim := by
  rw [coeffPoly_check]
  simp [coefficients,Fin.sum_univ_succ]
  ring

theorem advance_eval (claim : E) (r : WireRound) :
    advance claim r = (coeffPoly (coefficients claim r.body)).eval r.challenge := by
  rw [← AkitaFactored.horner_eq]
  rfl

noncomputable def roundRoots (t : Tables) (leaf : Leaf) (quartets : Nat) (merge : E)
    (previous : List E) (claim : E) (body : AkitaSumcheckWire.Body fused) :=
  zeros (coeffPoly (coefficients claim body) - rounds t leaf.point quartets leaf.gamma merge previous)

theorem round_card (t : Tables) (leaf : Leaf) (quartets : Nat) (merge : E)
    (previous : List E) (claim : E) (body : AkitaSumcheckWire.Body fused) (within : previous.length < leaf.point.length) :
    (roundRoots t leaf quartets merge previous claim body).card ≤ 5 :=
  zeros_card_le_of_natDegree_le ((Polynomial.natDegree_sub_le ..).trans
    (max_le (coeffPoly_natDegree _) ((model t leaf.point quartets leaf.gamma merge).degree previous within)))

theorem trace_restoration (t : Tables) (leaf : Leaf) (quartets : Nat) (merge : E) (trace : List WireRound)
    (previous : List E) (claim : E) (fits : previous.length + trace.length ≤ leaf.point.length)
    (wrong : claim ≠ truth t leaf.point quartets leaf.gamma merge previous)
    (restored : trace.foldl advance claim = truth t leaf.point quartets leaf.gamma merge
      (previous ++ trace.map (·.challenge))) :
    ∃ pre r post, trace = pre ++ r :: post ∧ r.challenge ∈ roundRoots t leaf quartets merge
      (previous ++ pre.map (·.challenge)) (pre.foldl advance claim) r.body := by
  induction trace generalizing previous claim with
  | nil => exact (wrong (by simpa using restored)).elim
  | cons r tail ih =>
    have room : previous.length < leaf.point.length := by simp only [List.length_cons] at fits; omega
    by_cases hit : advance claim r = truth t leaf.point quartets leaf.gamma merge (previous ++ [r.challenge])
    · refine ⟨[],r,tail,rfl,?_⟩
      simp only [List.map_nil,List.append_nil,List.foldl_nil]
      by_contra outside
      have different : coeffPoly (coefficients claim r.body) ≠ rounds t leaf.point quartets leaf.gamma merge previous := by
        intro eqn
        apply wrong
        rw [← coefficient_check claim r.body,eqn,(model t leaf.point quartets leaf.gamma merge).halves previous room]
      apply eval_ne_of_not_mem_zeros different outside
      rw [← advance_eval,(model t leaf.point quartets leaf.gamma merge).binds previous r.challenge room]
      exact hit
    · have smaller : (previous ++ [r.challenge]).length + tail.length ≤ leaf.point.length := by
        simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using fits
      obtain ⟨pre,r',post,split,mem⟩ := ih (previous ++ [r.challenge]) (advance claim r) smaller hit
        (by simpa using restored)
      exact ⟨r::pre,r',post,by simp [split],by simpa using mem⟩

theorem checked_inputs (t : Tables) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (wrong : leaf.input ≠ t.rangeClaim leaf.point quartets leaf.gamma ∨ (wordValue (leaf.remaining.take 16) : E) ≠ t.norm leaf.point.length)
    (imageBound : out.image = mle out.point t.image)
    (responseBound : out.virtual = mle out.point t.response) :
    ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge : Draw) (trace : AkitaSumcheckWire.Trace fused),
      let reported := wordValue bytes.val
      let start := ((AkitaOrdinaryChild.Cursor.mk leaf.state 0).word reported.toUInt64).word 0
      let claim := leaf.input + merge.challenge * (reported : E)
      leaf.remaining = bytes.val ++ raw ∧ draw 1 start raw = some merge ∧
      AkitaSumcheckWire.readRounds fused leaf.point.length true
        (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining = some trace ∧
      (merge.challenge ∈ batchRoots t leaf.point quartets leaf.gamma leaf.input (reported : E) ∨
        ∃ pre r post, trace.rounds = pre ++ r :: post ∧ r.challenge ∈ roundRoots t leaf quartets merge.challenge
          (pre.map (·.challenge)) (pre.foldl advance claim) r.body) := by
  obtain ⟨bytes,raw,merge,eta,tr,v,tail,split,_,_,merged,parsed,point,endpoint,_,_,virt,_⟩ :=
    direct_range_checked _ _ _ _ accepted
  have normBytes : leaf.remaining.take 16 = bytes.val := by
    rw [split]
    simpa only [bytes.property] using (List.take_left : (bytes.val ++ raw).take bytes.val.length = bytes.val)
  rw [normBytes] at wrong
  refine ⟨bytes,raw,merge,tr,split,merged,parsed,?_⟩
  let claim := leaf.input + merge.challenge * (wordValue bytes.val : E)
  by_cases masked : claim = truth t leaf.point quartets leaf.gamma merge.challenge []
  · exact Or.inl (inputs_root _ _ _ _ _ _ _ wrong masked)
  · have len := ((AkitaSumcheckWire.readRounds_iff ..).mp parsed).1
    have restored : tr.rounds.foldl advance claim = truth t leaf.point quartets leaf.gamma merge.challenge
        ([] ++ tr.rounds.map (·.challenge)) := by
      rw [List.nil_append,← point,final _ _ _ _ _ _ (by simpa [point] using len)]
      simpa only [← imageBound,← responseBound,virt,pow_two] using endpoint
    simpa only [List.nil_append] using Or.inr
      (trace_restoration t leaf quartets merge.challenge tr.rounds [] claim (by simp [len]) masked restored)

theorem checked_restoration (t : Tables) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out)
    (wrong : (wordValue (leaf.remaining.take 16) : E) ≠ t.norm leaf.point.length)
    (imageBound : out.image = mle out.point t.image)
    (responseBound : out.virtual = mle out.point t.response) :
    ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge : Draw) (trace : AkitaSumcheckWire.Trace fused),
      let reported := wordValue bytes.val
      let start := ((AkitaOrdinaryChild.Cursor.mk leaf.state 0).word reported.toUInt64).word 0
      let claim := leaf.input + merge.challenge * (reported : E)
      leaf.remaining = bytes.val ++ raw ∧ draw 1 start raw = some merge ∧
      AkitaSumcheckWire.readRounds fused leaf.point.length true
        (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining = some trace ∧
      (merge.challenge ∈ batchRoots t leaf.point quartets leaf.gamma leaf.input (reported : E) ∨
        ∃ pre r post, trace.rounds = pre ++ r :: post ∧ r.challenge ∈ roundRoots t leaf quartets merge.challenge
          (pre.map (·.challenge)) (pre.foldl advance claim) r.body) :=
  checked_inputs t leaf quartets cap out accepted (Or.inr wrong) imageBound responseBound

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalSumcheck
