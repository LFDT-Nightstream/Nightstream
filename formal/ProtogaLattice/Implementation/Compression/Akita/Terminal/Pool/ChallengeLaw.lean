import ProtogaLattice.Proofs.Compression.Akita.Pool.Shared.Cost
import ProtogaLattice.Proofs.Compression.Akita.Matrix.DenseAlphabet
import ProtogaLattice.Proofs.Compression.Akita.Pool.Shared.Table

/-!
# Conditional law of the registered five terminal ring challenges

Akita d50f700 `fold/terminal.rs` and `sampler/stream.rs::first_accepted` use one 5,112-byte
message for all five coordinates. Conditioning below is on uniform bytes at this interface.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPool

open AkitaRecursiveGroups AkitaTerminalCheck AkitaSharedPool Finset

abbrev group : Group := ⟨.selective64,5,64⟩
abbrev count := 312
abbrev Raw := Message group count
abbrev Good := Success group count
abbrev Choice := Symbol .selective64

set_option maxRecDepth 8192 in
theorem dimensions :
    Shell.selective64.pool 5 = some count ∧ Shell.selective64.width = 131 ∧ group.messageBytes count = 5112 :=
  by decide +kernel

def ring (c : Choice) := denseChallenge (value c)

theorem parsed (c : Choice) : candidate .selective64 c.val.val = some (value c) :=
  ((decode_iff ..).mp (Option.eq_some_of_isSome c.property)).1

theorem ring_injective : Function.Injective ring := by
  intro a b eqn
  exact value_injective (AkitaDenseAlphabet.dense_injective (parsed a) (parsed b) eqn)

noncomputable def alphabet : Finset Ring := univ.image ring

theorem alphabet_card : alphabet.card = Nat.card Choice := by
  classical
  rw [alphabet,card_image_of_injective _ ring_injective,card_univ,Nat.card_eq_fintype_card]

def decodeRing (m : Raw) : Option (Vector Ring 5) := (group.decodePool count m.toList).map (Vector.map denseChallenge)

abbrev RingFiber (t : Vector Ring 5) := {m : Raw // decodeRing m = some t}

theorem reads (m : Raw) (t : Vector Choice 5) :
    decodeRing m = some (t.map ring) ↔ group.decodePool count m.toList = some (t.map value) := by
  constructor
  · intro h
    obtain ⟨out,ok,same⟩ := Option.map_eq_some_iff.mp h
    let good : Good := ⟨m,Option.isSome_of_eq_some ok⟩
    let src := symbols group count good
    have atSrc := original group count good
    change group.decodePool count m.toList = some (src.map value) at atSrc
    have eqOut := Option.some.inj (atSrc.symm.trans ok)
    rw [← eqOut] at same
    have eqn : src.map ring = t.map ring := by
      simp only [Vector.map_map] at same
      exact same
    have sameSrc : src=t := Vector.toList_inj.mp (List.map_injective_iff.mpr ring_injective
      (by simpa only [Vector.toList_map] using congrArg Vector.toList eqn))
    rwa [sameSrc] at atSrc
  · intro ok
    simp [decodeRing,ok,ring,Vector.map_map,Function.comp_def]

def ringFiberEquiv (t : Vector Choice 5) : Fiber group count (t.map value) ≃ RingFiber (t.map ring) :=
  Equiv.subtypeEquivRight fun m => (reads m t).symm

def conditionRing (t : Vector Choice 5) (m : Good) : RingFiber (t.map ring) :=
  ringFiberEquiv t (condition group count t m)

theorem ring_law (t : Vector Choice 5) (event : RingFiber (t.map ring) → Prop) :
    0 < Nat.card (RingFiber (t.map ring)) ∧
      Nat.card Good = alphabet.card^5 * Nat.card (RingFiber (t.map ring)) ∧
      Nat.card {m : Good // event (conditionRing t m)} = alphabet.card^5 * Nat.card {m : RingFiber (t.map ring) // event m} := by
  have shape : Nat.card (Vector Choice 5) = alphabet.card^5 := by
    rw [alphabet_card,Nat.card_congr (asVector (α := Choice) (n := 5)).symm,Nat.card_fun,Nat.card_fin]
  have same := Nat.card_congr (ringFiberEquiv t)
  let eventMap := (ringFiberEquiv t).subtypeEquiv (p := fun m => event (ringFiberEquiv t m)) (q := event) (fun _ => Iff.rfl)
  obtain ⟨pos,all,hits⟩ := pool_law group count (by decide) t (fun m => event (ringFiberEquiv t m))
  rw [same] at pos all
  rw [shape] at all hits
  exact ⟨pos,all,hits.trans (congrArg (_*·) (Nat.card_congr eventMap))⟩

set_option maxRecDepth 8192 in
theorem sampler_cost (cap : ℕ) (t : Vector Choice 5) :
    Nat.card Good = 2^24 * RoK.FilteredPool.filled (2^131) alphabet.card 312 5 ∧
      AkitaSharedPoolCost.meanDraws group count cap ≤ ((256^5112 : ℕ) : ℚ) / Nat.card Good := by
  constructor
  · rw [alphabet_card]
    have padding : 8*5112-131*count = 24 := by decide +kernel
    simpa only [AkitaSharedPoolCost.successfulWords, dimensions.2.2, dimensions.2.1, padding] using
      AkitaSharedPoolCost.success_count group count
  · simpa only [dimensions.2.2] using AkitaSharedPoolCost.retry_cost group count cap (by decide) t

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPool
