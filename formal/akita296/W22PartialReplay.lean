import W22CausalState
import W22CausalCellsAll
import W22VisibleDigest

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native.PartialReplay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row)
open Fresh24.W24Link.Work (state)
open Fresh24.W24Terminal (Last)

noncomputable section

def other (pub : Public) (y' : Coupling.Y) (digest : ByteArray → ByteArray) : Public :=
  {pub with sponge := Timeline.sponge y', digest}

theorem first (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (ms : Array Message) :
    globalCells E [] pub proof ms 71 = Extract.cellsOf [] 71 :=
  globalCells_early [] le_rfl

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E] [DecidableEq E]
    {pub : Public} {proof : ByteArray} {ms : Array Message} {full : Array Fq} {z : Array ℤ}
    {k j : ℕ} {y y' : Coupling.Y}
    (cp : Checkpoints E pub proof ms full z) (initial : pub.sponge = Timeline.sponge y)
    (lo : 71 ≤ k) (hi : k < 507)
    (same : ∀ i : Timeline.Stage, Timeline.stage i < k → y i = y' i)
    (digest : ByteArray → ByteArray)

include cp initial lo hi same

theorem state_eq (le : j ≤ k) (off : ℕ) (bound : off ≤ index j) :
    state (other pub y' digest) proof ms off =
      reideal (state pub proof ms off) (Timeline.sponge y').ideal := by
  have cut := bound.trans (Stage.index_mono le hi)
  refine (Stage.state_withDigest (pub := {pub with sponge := Timeline.sponge y'})
    cp.layout cp.scripted digest proof ms (cut.trans (Stage.index_le k))).trans ?_
  exact (Timeline.replace initial cp.layout cp.scripted cp.replayed lo hi same off cut).2

theorem pages (row : Row E 4 6 5 7) (hidden : Last) (le : j ≤ k) :
    Stage.localPages (other pub y' digest) proof ms row hidden j =
      Stage.pages ⟨foldState pub proof ms, lastState pub proof ms, row, hidden, #[]⟩ j := by
  have valid := le.trans_lt hi
  refine (Stage.localPages_replace row (state_eq cp initial lo hi same digest le)
    (fun _ => rfl) (fun _ => rfl)).trans ?_
  exact (Stage.localPages_eq cp row hidden valid).trans
    (Stage.beforeResponse ⟨foldState pub proof ms, lastState pub proof ms, row, hidden, z⟩
      #[] valid).symm

theorem nonce (le : j ≤ k) :
    Stage.nonce32 (other pub y' digest) proof ms j = Stage.nonce32 pub proof ms j :=
  Stage.nonce32_replace (state_eq cp initial lo hi same digest le)

theorem cells (start : 72 ≤ j) (le : j ≤ k) :
    CausalCells.prefixCells E (other pub y' digest) proof ms j =
      globalCells E [] pub proof ms j := by
  unfold CausalCells.prefixCells
  rw [state_eq cp initial lo hi same digest le _ le_rfl]
  refine Eq.trans ?_ (CausalCells.localCells_eq E [] cp.layout cp.scripted cp.replayed start (by omega))
  exact CausalCells.localCells_core E rfl rfl rfl j

theorem tDigest (le : 413 ≤ k) :
    (terminalMessagesIn (Stage.localLast (other pub y' digest) proof ms 413) 6).tDigest =
      (terminalMessagesIn (lastState pub proof ms) 6).tDigest := by
  unfold Stage.localLast
  rw [state_eq cp initial lo hi same digest le _ le_rfl]
  exact (Stage.localState cp.layout cp.scripted (k := 413) (by decide) proof ms le_rfl).2

theorem eDigest (le : 506 ≤ k) :
    (terminalMessagesIn (Stage.localLast (other pub y' digest) proof ms 506) 6).eDigest =
      (terminalMessagesIn (lastState pub proof ms) 6).eDigest := by
  unfold Stage.localLast
  rw [state_eq cp initial lo hi same digest le _ le_rfl]
  exact (Stage.localPartials cp.layout cp.scripted (k := 506) (by decide) proof ms le_rfl).2

end
end ProtogaLattice.Akita.W22.Native.PartialReplay

#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.first
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.state_eq
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.pages
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.nonce
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.cells
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.tDigest
#audit_axioms ProtogaLattice.Akita.W22.Native.PartialReplay.eDigest
