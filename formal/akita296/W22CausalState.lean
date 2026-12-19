import W22Timeline
import W24CausalState

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 700000

namespace ProtogaLattice.Akita.W22.Native.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Work (state)
open Fresh24.W24Link.Timeline (count)
open Fresh24.W24Link.CausalState (PrefixOK agree callback)

variable {y y' : Coupling.Y} {pub : Public} {proof : ByteArray} {ms : Array Message}

theorem earlier (i : Stage) (same : ∀ j : Stage, stage j < stage i → y j = y' j)
    (events : List Duplex.Event) (n : ℕ) (h : count events < offset i) :
    answer y events n = answer y' events n := by
  have lt : locate (count events) < i.val := by
    unfold locate
    unfold offset at h
    omega
  let j : Stage := ⟨locate (count events), lt.trans i.isLt⟩
  have eq := same j (Nat.add_lt_add_left lt 71)
  have key : atIndex y (count events) = atIndex y' (count events) := by
    unfold atIndex
    rw [dite_eq_left j.isLt, dite_eq_left j.isLt]
    dsimp only
    rw [eq]
  simp only [answer, key]

theorem covered (k : ℕ) (lo : 71 ≤ k) (hi : k < 507) : ∃ i : Stage, stage i = k :=
  ⟨⟨k - 71, by omega⟩, Nat.add_sub_of_le lo⟩

theorem replace {k : ℕ} (initial : pub.sponge = sponge y)
    (layout : pub.layout = Registered.layout) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof ms).1 = none) (lo : 71 ≤ k) (hi : k < 507)
    (same : ∀ i : Stage, stage i < k → y i = y' i) (off : ℕ) (le : off ≤ index k) :
    PrefixOK {pub with sponge := sponge y'} proof ms off ∧
      state {pub with sponge := sponge y'} proof ms off =
        reideal (state pub proof ms off) (sponge y').ideal := by
  obtain ⟨i, rfl⟩ := covered k lo hi
  have ideal : pub.sponge.ideal = some (answer y) := by rw [initial]; rfl
  have size := (aligned initial layout scripted replayed i 0 (by decide)).2
  have agreeAt := agree size.le (earlier i same)
  have h := callback (proof := proof) (ms := ms) (cut := index (stage i)) ideal
    (before_of_replay pub proof ms replayed (index (stage i))) agreeAt off le
  have eq : pub.reideal (some (answer y')) = {pub with sponge := sponge y'} := by
    unfold Public.reideal Public.withSponge
    rw [initial]
    rfl
  rwa [eq] at h

end ProtogaLattice.Akita.W22.Native.Timeline

#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.earlier
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.covered
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.replace
