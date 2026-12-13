import W24CanonicalDataLengths

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2400000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal

noncomputable section

private abbrev sk := skeleton (layout24 0 0)

def Stable (level : Fin 6) (page : ℕ) (keys : List Replay.Key) : Bool :=
  let end_ := fusedIndex (layout24 0 0) level
  decide (Work.index page ≤ end_) && frees ((sk.zipIdx.take end_).drop (Work.index page)) keys []

def commitPage (j : Fin 5) := Work.start j.castSucc.castSucc + 1
def openPage (j : Fin 6) := if j.val = 1 then 149 else Work.start j.castSucc

private theorem commits (j : Fin 5) :
    Stable j.succ (commitPage j) [⟨j, "next_witness", none⟩] = true := by
  fin_cases j <;> decide +kernel

private theorem openings (j : Fin 6) :
    Stable j (openPage j) [⟨j, "opening_payload", none⟩] = true := by
  fin_cases j <;> decide +kernel

private theorem weights : Stable 1 150 [⟨1, "row_coefficients", none⟩] = true := by decide +kernel

private theorem tensors (t : TraceStage) :
    Stable t.level (openPage t.level) (tensorKeys t.previous) = true := by
  cases t <;> decide +kernel

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Replay.Message} {full : Array Fq} {z : Array ℤ}
  {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

include layout scripted

private theorem kept (proof : ByteArray) (messages : Array Replay.Message)
    {level : Fin 6} {page : ℕ} {keys : List Replay.Key}
    (h : Stable level page keys = true) (key : Replay.Key) (hk : key ∈ keys) :
    recordedIn (foldState pub proof messages level) key =
      recordedIn (Work.state pub proof messages (Work.index page)) key ∧
    (foldState pub proof messages level).fields.get? key =
      (Work.state pub proof messages (Work.index page)).fields.get? key := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  simp only [Stable, Bool.and_eq_true, decide_eq_true_eq] at h
  have cut : fusedIndex pub.layout level = fusedIndex (layout24 0 0) level := by rw [layout]; rfl
  unfold foldState
  rw [cut]
  exact (stateBefore_frees pub proof messages h.1 (joined_frees erased _ _ _ _ h.2)).1 key hk

theorem commit_eq (proof : ByteArray) (messages : Array Replay.Message) (j : Fin 5) :
    (foldState pub proof messages j.succ).fields.get? ⟨j, "next_witness", none⟩ =
    (Work.state pub proof messages (Work.index (commitPage j))).fields.get? ⟨j, "next_witness", none⟩ :=
  (kept layout scripted proof messages (commits j) _ List.mem_cons_self).2

theorem open_eq (proof : ByteArray) (messages : Array Replay.Message) (j : Fin 6) :
    (foldState pub proof messages j).fields.get? ⟨j, "opening_payload", none⟩ =
    (Work.state pub proof messages (Work.index (openPage j))).fields.get? ⟨j, "opening_payload", none⟩ :=
  (kept layout scripted proof messages (openings j) _ List.mem_cons_self).2

theorem weight_eq (proof : ByteArray) (messages : Array Replay.Message) :
    recordedIn (foldState pub proof messages 1) ⟨1, "row_coefficients", none⟩ =
    recordedIn (Work.state pub proof messages (Work.index 150)) ⟨1, "row_coefficients", none⟩ :=
  (kept layout scripted proof messages weights _ List.mem_cons_self).1

theorem tensor_eq (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (proof : ByteArray) (messages : Array Replay.Message) (t : TraceStage) :
    tensorResult E (tensorState pub proof messages (some t)) t.previous =
    tensorResult E (Work.state pub proof messages (Work.index (openPage t.level))) t.previous := by
  have same (key : Replay.Key) (hk : key ∈ tensorKeys t.previous) :=
    (kept layout scripted proof messages (tensors t) key hk).1
  change tensorResult E (foldState pub proof messages t.level) t.previous = _
  unfold tensorResult firstIn
  rw [same ⟨t.previous, "fused.point", none⟩ (by simp [tensorKeys]),
    same ⟨t.previous.val + 1, "tensor.sumcheck.point", none⟩ (by simp [tensorKeys]),
    same ⟨t.previous.val + 1, "tensor.eta", none⟩ (by simp [tensorKeys]),
    same ⟨t.previous.val + 1, "tensor.final_claims", none⟩ (by simp [tensorKeys])]

omit scripted in
theorem earlier : fusedIndex pub.layout 0 ≤ Work.index 149 ∧ fusedIndex pub.layout 1 ≤ Work.index 223 := by
  rw [layout]
  exact (by decide +kernel : fusedIndex (layout24 0 0) 0 ≤ Work.index 149 ∧
    fusedIndex (layout24 0 0) 1 ≤ Work.index 223)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.commit_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.open_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.weight_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.tensor_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.earlier

end
end ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData
