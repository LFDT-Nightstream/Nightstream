import W22SparseWork
import NightstreamFPrime.Spec.Compression.Akita.Replay.DigestFree

/-! # W22 replay cuts and response nonces -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Work (state nonce)

private abbrev sk := skeleton (layout22 0 0)

private theorem ordered (ops : List Op) :
    ((ops.zipIdx.filter fun x => isWorkOp x.1).map Prod.snd).Pairwise (· < ·) := by
  have sorted : ops.zipIdx.Pairwise (fun x y => x.2 < y.2) := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj hij
    simpa only [List.getElem_zipIdx, Nat.zero_add] using hij
  exact List.pairwise_map.mpr (sorted.filter _)

theorem index_mono {i j : ℕ} (le : i ≤ j) (hi : j < 507) : index i ≤ index j := by
  rcases (Nat.sub_le_sub_right le 71).eq_or_lt with eq | lt
  · unfold index
    rw [eq]
  have left : i - 71 < indices.length := by rw [stageCount]; omega
  have right : j - 71 < indices.length := by rw [stageCount]; omega
  unfold index
  rw [List.getD_eq_getElem _ _ left, List.getD_eq_getElem _ _ right]
  exact (List.Pairwise.rel_getElem_of_lt left right (ordered sk) lt).le

def lastCut := sk.length - 1

theorem index_le (k : ℕ) : index k ≤ lastCut := by
  by_cases h : k < 507
  · exact (index_mono (show k ≤ 506 by omega) (by decide)).trans (by decide +kernel)
  have outside : indices.length ≤ k - 71 := by rw [stageCount]; omega
  simp [index, List.getD, List.getElem?_eq_none outside]

theorem earlier :
    fusedIndex Registered.layout 0 ≤ index 123 ∧ fusedIndex Registered.layout 1 ≤ index 171 := by
  decide +kernel

private theorem free : (sk.take lastCut).all (fun op => !op.isTerminal) = true := by
  decide +kernel

variable {pub : Public} {proof : ByteArray} {ms : Array Message} {k : ℕ}

theorem state_withDigest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (digest : ByteArray → ByteArray) (proof : ByteArray) (ms : Array Message)
    {off : ℕ} (le : off ≤ lastCut) :
    state (pub.withDigest digest) proof ms off = state pub proof ms off := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  apply stateBefore_withDigest pub digest proof ms pub.ops off
  intro j below level found
  have at_ : (sk.take lastCut)[j]? = some (.terminal level) := by
    rw [List.getElem?_take_of_lt (below.trans_le le), ← erased, List.getElem?_map,
      Array.getElem?_toList, found]
    rfl
  exact Bool.false_ne_true (List.all_eq_true.mp free _ (List.mem_of_getElem? at_))

def nonce32 (pub : Public) (proof : ByteArray) (ms : Array Message) (k : ℕ) : Fin (2 ^ 32) :=
  if ∃ j : Fin 7, start j = k then Fin.ofNat _ (nonce ms (state pub proof ms (index k - 1)))
  else 0

theorem nonce32_eq (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ran : (replay pub pub.ops proof ms).1 = none) (j : Fin 7) :
    (nonce32 pub proof ms (start j)).val = nonce ms (state pub proof ms (index (start j) - 1)) := by
  rw [nonce32, ite_eq_left (show ∃ i : Fin 7, start i = start j from ⟨j, rfl⟩)]
  exact Nat.mod_eq_of_lt ((Work.response_lt layout scripted ran j).trans (by decide))

theorem nonce32_lt (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (ran : (replay pub pub.ops proof ms).1 = none) (j : Fin 7) :
    (nonce32 pub proof ms (start j)).val < responseTries := by
  rw [nonce32_eq layout scripted ran]
  exact Work.response_lt layout scripted ran j

theorem nonce32_replace {other : Public} {ideal : Option (List Duplex.Event → ℕ → ByteArray)}
    (same : ∀ off ≤ index k, state other proof ms off = reideal (state pub proof ms off) ideal) :
    nonce32 other proof ms k = nonce32 pub proof ms k := by
  unfold nonce32
  rw [same _ (Nat.sub_le _ 1)]
  rfl

theorem nonce32_withDigest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (digest : ByteArray → ByteArray) (proof : ByteArray) (ms : Array Message) (k : ℕ) :
    nonce32 (pub.withDigest digest) proof ms k = nonce32 pub proof ms k := by
  unfold nonce32
  rw [state_withDigest layout scripted digest proof ms ((Nat.sub_le _ 1).trans (index_le k))]

end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.index_mono
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.index_le
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.earlier
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.state_withDigest
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.nonce32_eq
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.nonce32_lt
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.nonce32_replace
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.nonce32_withDigest
