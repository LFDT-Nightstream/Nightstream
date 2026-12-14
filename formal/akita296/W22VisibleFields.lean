import W22VisibleCuts
import W22StagePages

/-! # Opening fields retained between the W22 work cuts and replay checkpoints -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (tensorResult)
open Fresh24.W24Link.Work (state)

private abbrev sk := skeleton (layout22 0 0)

def foldCut (j : Fin 6) := fusedIndex Registered.layout j

def localFold (pub : Public) (proof : ByteArray) (ms : Array Message) (k : ℕ) (j : Fin 6) :=
  state pub proof ms (min (index k) (foldCut j))

def localLast (pub : Public) (proof : ByteArray) (ms : Array Message) (k : ℕ) :=
  state pub proof ms (index k)

private def Held (cut page : ℕ) (keys : List Replay.Key) :=
  frees ((sk.zipIdx.take cut).drop (index page)) keys []

private theorem commits (j : Fin 5) :
    Held (foldCut j.succ) (start j.castSucc.castSucc + 1) [⟨j, "next_witness", none⟩] = true := by
  fin_cases j <;> decide +kernel

private theorem openings (j : Fin 6) :
    Held (foldCut j) (start j.castSucc) [⟨j, "opening_payload", none⟩] = true := by
  fin_cases j <;> decide +kernel

private theorem tensors (t : TraceStage) :
    Held (foldCut t.level) (start t.level.castSucc) (tensorKeys t.previous) = true := by
  cases t <;> decide +kernel

private def stateKeys : List Replay.Key :=
  [⟨5, "terminal_t", none⟩, ⟨5, "terminal_t_last_block_digest", none⟩]

private def partialKeys : List Replay.Key :=
  [⟨6, "terminal.e", none⟩, ⟨6, "terminal.e_last_block_digest", none⟩]

private theorem early : Held lastCut 413 stateKeys = true := by decide +kernel
private theorem late : Held lastCut 506 partialKeys = true := by decide +kernel
private theorem finalTensor : Held lastCut 506 (tensorKeys 5) = true := by decide +kernel

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {pub : Public} {proof : ByteArray} {ms : Array Message} {k : ℕ}
    (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops) (hi : k < 507)

private def Retains (s t : Replayer) (keys : List Replay.Key) :=
  ∀ key ∈ keys, recordedIn s key = recordedIn t key ∧
    s.fields.get? key = t.fields.get? key ∧ bytesIn s key = bytesIn t key

private theorem Retains.tensor {s t : Replayer} {j : ℕ} (same : Retains s t (tensorKeys j)) :
    tensorResult E s j = tensorResult E t j := by
  unfold tensorResult firstIn
  rw [(same ⟨j, "fused.point", none⟩ (by simp [tensorKeys])).1,
    (same ⟨j+1, "tensor.sumcheck.point", none⟩ (by simp [tensorKeys])).1,
    (same ⟨j+1, "tensor.eta", none⟩ (by simp [tensorKeys])).1,
    (same ⟨j+1, "tensor.final_claims", none⟩ (by simp [tensorKeys])).1]

include layout scripted hi

private theorem retained (proof : ByteArray) (ms : Array Message)
    {cut page : ℕ} {keys : List Replay.Key} (held : Held cut page keys = true)
    (le : page ≤ k) :
    Retains (state pub proof ms (min (index k) cut)) (state pub proof ms cut) keys := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  rcases le_total cut (index k) with done | inside
  · rw [min_eq_right done]
    exact fun _ _ => ⟨rfl, rfl, rfl⟩
  rw [min_eq_left inside]
  have free := frees_drop (joined_frees erased _ _ _ _ held) (index k - index page)
  rw [List.drop_drop, Nat.add_sub_of_le (index_mono le hi)] at free
  let ops := pub.ops.zipIdx.toList
  have split : ops.take cut = ops.take (index k) ++ (ops.take cut).drop (index k) := by
    conv_lhs => rw [← List.take_append_drop (index k) (ops.take cut)]
    rw [List.take_take, Nat.min_eq_left inside]
  intro key mem
  have kept := lookup_later pub proof ms (ops.take (index k))
    ((ops.take cut).drop (index k)) (channelStart pub) key (frees_writes free mem)
  rw [← split] at kept
  exact ⟨kept.1.symm, kept.2.1.symm, congrArg (fun v => v.getD ByteArray.empty) kept.2.2.2.symm⟩

private theorem folded (proof : ByteArray) (ms : Array Message)
    {j : Fin 6} {page : ℕ} {keys : List Replay.Key}
    (held : Held (foldCut j) page keys = true) (le : page ≤ k) :
    Retains (localFold pub proof ms k j) (foldState pub proof ms j) keys := by
  unfold foldState
  rw [layout]
  exact retained layout scripted hi proof ms held le

theorem localHandle (proof : ByteArray) (ms : Array Message) (j : Fin 5)
    (le : start j.castSucc.castSucc + 1 ≤ k) :
    handle (localFold pub proof ms k) j.succ = handle (foldState pub proof ms) j.succ := by
  have same := (folded layout scripted hi proof ms (commits j) le _ List.mem_cons_self).2.1
  exact congrArg (fun v => v.getD #[]) same

theorem localOpening (proof : ByteArray) (ms : Array Message) (j : Fin 6)
    (le : start j.castSucc ≤ k) :
    opening (localFold pub proof ms k) j = opening (foldState pub proof ms) j :=
  congrArg (fun v => v.getD #[])
    (folded layout scripted hi proof ms (openings j) le _ List.mem_cons_self).2.1

theorem localTensor (proof : ByteArray) (ms : Array Message) (t : TraceStage)
    (le : start t.level.castSucc ≤ k) :
    tensorResult E (localFold pub proof ms k t.level) t.previous =
      tensorResult E (foldState pub proof ms t.level) t.previous :=
  (folded layout scripted hi proof ms (tensors t) le).tensor

private theorem final (proof : ByteArray) (ms : Array Message)
    {page : ℕ} {keys : List Replay.Key} (held : Held lastCut page keys = true) (le : page ≤ k) :
    Retains (localLast pub proof ms k) (lastState pub proof ms) keys := by
  have erased : pub.ops.toList.map Op.erase = sk := by rw [script_erase (layout ▸ scripted)]; rfl
  have same := retained layout scripted hi proof ms held le
  rw [min_eq_left (index_le k)] at same
  unfold lastState
  rw [size_skeleton erased]
  exact same

theorem localState (proof : ByteArray) (ms : Array Message) (le : 413 ≤ k) :
    let a := terminalMessagesIn (localLast pub proof ms k) 6
    let b := terminalMessagesIn (lastState pub proof ms) 6
    a.t = b.t ∧ a.tDigest = b.tDigest := by
  have h := final layout scripted hi proof ms early le
  exact ⟨congrArg (fun v => v.getD #[])
    (h ⟨5, "terminal_t", none⟩ (by simp [stateKeys])).2.1,
    (h ⟨5, "terminal_t_last_block_digest", none⟩ (by simp [stateKeys])).2.2⟩

theorem localPartials (proof : ByteArray) (ms : Array Message) (le : 506 ≤ k) :
    let a := terminalMessagesIn (localLast pub proof ms k) 6
    let b := terminalMessagesIn (lastState pub proof ms) 6
    a.e = b.e ∧ a.eDigest = b.eDigest := by
  have h := final layout scripted hi proof ms late le
  exact ⟨congrArg (fun v => v.getD #[])
    (h ⟨6, "terminal.e", none⟩ (by simp [partialKeys])).2.1,
    (h ⟨6, "terminal.e_last_block_digest", none⟩ (by simp [partialKeys])).2.2⟩

theorem localTerminalTensor (proof : ByteArray) (ms : Array Message) (le : 506 ≤ k) :
    tensorResult E (localLast pub proof ms k) 5 = tensorResult E (lastState pub proof ms) 5 :=
  (final layout scripted hi proof ms finalTensor le).tensor

end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localHandle
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localOpening
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localTensor
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localState
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPartials
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localTerminalTensor
