import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace
import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

def DuplexBound (s : Duplex) : Prop :=
  s.lanes.size = 25 ∧ s.absorbPos ≤ 136 ∧ s.squeezePos ≤ 136

namespace DuplexBound

variable {s : Duplex}

theorem empty : DuplexBound Duplex.empty := by unfold DuplexBound; decide +kernel

private theorem absorbLoop (bs : ByteArray) (x : Array UInt64 × ℕ)
    (f : UInt8 → Array UInt64 × ℕ → Id (ForInStep (Array UInt64 × ℕ)))
    (lanes : x.1.size = 25) (pos : x.2 ≤ 136)
    (next : ∀ b (y : Array UInt64 × ℕ), y.1.size = 25 → y.2 ≤ 136 →
      ∃ z : Array UInt64 × ℕ, f b y = .yield z ∧ z.1.size = 25 ∧ z.2 ≤ 136) :
    (forIn bs x f : Id (Array UInt64 × ℕ)).1.size = 25 ∧ (forIn bs x f).2 ≤ 136 := by
  suffices ∀ i (hi : i ≤ bs.size), (ByteArray.forIn.loop bs f i hi x).1.size = 25 ∧
      (ByteArray.forIn.loop bs f i hi x).2 ≤ 136 from this bs.size le_rfl
  intro i hi
  induction i generalizing x with
  | zero => exact ⟨lanes, pos⟩
  | succ i ih =>
    obtain ⟨z, eq, l, p⟩ := next bs[bs.size - 1 - i] x lanes pos
    rw [ByteArray.forIn.loop, eq]
    exact ih z l p (by omega)

private theorem squeezeLoop (ls : List ℕ) (x : Array UInt64 × ℕ × ByteArray)
    (f : ℕ → Array UInt64 × ℕ × ByteArray → Id (ForInStep (Array UInt64 × ℕ × ByteArray)))
    (lanes : x.1.size = 25) (pos : x.2.1 ≤ 136)
    (next : ∀ i (y : Array UInt64 × ℕ × ByteArray), y.1.size = 25 → y.2.1 ≤ 136 →
      ∃ z : Array UInt64 × ℕ × ByteArray, f i y = .yield z ∧ z.1.size = 25 ∧ z.2.1 ≤ 136) :
    (forIn ls x f : Id (Array UInt64 × ℕ × ByteArray)).1.size = 25 ∧
      (forIn ls x f).2.1 ≤ 136 := by
  induction ls generalizing x with
  | nil => exact ⟨lanes, pos⟩
  | cons i rest ih =>
    obtain ⟨z, eq, l, p⟩ := next i x lanes pos
    rw [List.forIn_cons, eq]
    exact ih z l p

private theorem permuted (a : Array UInt64) : (Keccak.permute a).size = 25 := rfl

theorem absorb (h : DuplexBound s) (bs : ByteArray) : DuplexBound (s.absorb bs) := by
  unfold Duplex.absorb
  split
  · exact h
  · have valid : (s.absorbed bs).1.size = 25 ∧ (s.absorbed bs).2 ≤ 136 := by
      simp only [Duplex.absorbed, bind, pure, Id.run]
      refine absorbLoop _ _ _ h.1 h.2.1 ?_
      intro b y lanes pos
      split
      · exact ⟨_, rfl, Array.size_modify.trans (permuted _), (by decide : 1 ≤ 136)⟩
      · refine ⟨_, rfl, Array.size_modify.trans lanes, ?_⟩
        dsimp only
        unfold Duplex.rate at *
        omega
    exact ⟨valid.1, valid.2, le_rfl⟩

theorem squeeze (h : DuplexBound s) (n : ℕ) : DuplexBound (s.squeeze n).2 := by
  unfold Duplex.squeeze
  split
  · exact h
  · split
    · exact h
    · have valid : (s.squeezed n).2.1.size = 25 ∧ (s.squeezed n).2.2 ≤ 136 := by
        simp only [Duplex.squeezed, Std.Legacy.Range.forIn_eq_forIn_range', bind, pure, Id.run]
        refine squeezeLoop _ _ _ h.1 h.2.2 ?_
        intro i y lanes pos
        split
        · exact ⟨_, rfl, permuted _, (by decide : 1 ≤ 136)⟩
        · refine ⟨_, rfl, lanes, ?_⟩
          dsimp only
          unfold Duplex.rate at *
          omega
      exact ⟨valid.1, Nat.zero_le _, valid.2⟩

theorem start (pub : Public) (h : DuplexBound pub.sponge) : DuplexBound (channelStart pub).sponge :=
  ((h.absorb sessionId).absorb (bytesMsg pub.session)).absorb (protocolTag ++ bytesMsg pub.descriptor)

private def Preserves (a b : Duplex) : Prop := DuplexBound a → DuplexBound b

private theorem path : Path Preserves := ⟨fun _ h => h, fun first second h => second (first h)⟩

private theorem movesAbsorb (bs : ByteArray) : Moves Preserves (Replayer.absorb bs) :=
  fun _ h => h.absorb bs

private theorem movesSqueeze (n : ℕ) : Moves Preserves (Replayer.squeeze n) :=
  fun _ h => h.squeeze n

attribute [local irreducible] Replayer.absorb Replayer.squeeze

theorem step (pub : Public) (proof : ByteArray) (ms : Array Message) (i : ℕ) (op : Op)
    (s : Replayer) (h : DuplexBound s.sponge) :
    DuplexBound (((Replayer.step pub proof ms i op).run.run s).2.sponge) := by
  have moves : Moves Preserves (Replayer.step pub proof ms i op) := by
    cases op <;> simp only [Replayer.step] <;> replay_moves_step path
    all_goals first | with_reducible exact movesAbsorb _ | with_reducible exact movesSqueeze _
  exact moves s h

#audit_axioms ProtogaLattice.Akita.Fresh24.DuplexBound.empty
#audit_axioms ProtogaLattice.Akita.Fresh24.DuplexBound.absorb
#audit_axioms ProtogaLattice.Akita.Fresh24.DuplexBound.squeeze
#audit_axioms ProtogaLattice.Akita.Fresh24.DuplexBound.start
#audit_axioms ProtogaLattice.Akita.Fresh24.DuplexBound.step

end DuplexBound
end ProtogaLattice.Akita.Fresh24
