import W24SparseReadoutStage

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 300000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer SparseCoupling
open Work.Law (Stage stage)

noncomputable section

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  (s : Supply) (read : Reader Wire) (d : Wire → Data E)
  (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
  (p : Path E Wire) (pub : Public) (proof : ByteArray) (messages : Array Message)

def FoldReply {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak Result : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
    (a : ℕ) (c : (i : Block) → Ring i) : Prop :=
  ∃ reply, p.reply a = some reply ∧ ∀ i, T.decode i (reply (T.block i)) = some (c i)

local notation "state" => foldState pub proof messages

structure SparseReadout : Prop where
  tier₀ : FoldReply p (tier₀ s read d payload) 75
    (fun b => batchChallenge root (state 0) 0 b.1 b.2)
  tier₁ : FoldReply p (tier₁ s read d) 150
    (fun b => batchChallenge offload (state 1) 1 b.1 b.2)
  tier₂ : FoldReply p (tier₂ s read d) 223 (packingChallenge (state 2))
  tier₃ : FoldReply p (tier₃ s read d) 310 (traceChallenge (state 3) 3 trace₃.shape)
  tier₄ : FoldReply p (tier₄ s read d) 395 (traceChallenge (state 4) 4 trace₄.shape)
  tier₅ : FoldReply p (tier₅ s read d) 473 (traceChallenge (state 5) 5 trace₅.shape)
  terminal : ∃ r, p.reply 567 = some r ∧ W24Terminal.Decodes (W24Terminal.before pub proof messages) r

variable {pub proof messages} {zMax rice : ℕ}

theorem sparseReadout
    (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)
    (complete : p.rest.length = 568)
    (decoded : ∀ i : Stage, ∀ reply, p.reply (stage i) = some reply →
      Decoded pub proof messages i reply) :
    SparseReadout s read d payload p pub proof messages := by
  have sparseAt := sparseDecoded layout scripted replayed p complete decoded
  constructor
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 0
    refine ⟨r, got, ?_⟩
    rintro ⟨g, i⟩
    obtain ⟨record, len⟩ := drawsAt g
    have inside : i.val < (cs g).length := by rw [len]; exact i.isLt
    change drawnIn (state 0) 0 g = (cs g).map (ambient (group₀ g)) at record
    have ok : CodeSlot.open Key20.open128 Key20.open128_fits (r (some (index₀ ⟨g, i⟩))) =
        ((cs g)[i.val]?).map (Sparse.ring 128) := code g i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    simp only [batchChallenge, drawnCarrier, Equiv.apply_symm_apply]
    rw [record]
    exact carrier_drawn (G := group₀ g) (dCar := root.carrierDegree g)
      (k := (root.shape g).innerDegree / root.carrierDegree g) rfl (by fin_cases g; decide)
      (cs g) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 1
    refine ⟨r, got, ?_⟩
    rintro ⟨g, i⟩
    obtain ⟨record, len⟩ := drawsAt g
    have inside : i.val < (cs g).length := by rw [len]; exact i.isLt
    change drawnIn (state 1) 1 g = (cs g).map (ambient (group₁ g)) at record
    have ok : CodeSlot.open Key20.open128 Key20.open128_fits (r (some (index₁ ⟨g, i⟩))) =
        ((cs g)[i.val]?).map (Sparse.ring 128) := code g i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    simp only [batchChallenge, drawnCarrier, Equiv.apply_symm_apply]
    rw [record]
    exact carrier_drawn (G := group₁ g) (dCar := offload.carrierDegree g)
      (k := (offload.shape g).innerDegree / offload.carrierDegree g) rfl (by fin_cases g <;> decide)
      (cs g) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 2
    refine ⟨r, got, ?_⟩
    intro i
    obtain ⟨record, len⟩ := drawsAt 0
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (state 2) 2 0 = (cs 0).map (ambient group₂) at record
    have ok : CodeSlot.open Key20.open64 Key20.open64_fits (r (some (index₂ i))) =
        ((cs 0)[i.val]?).map (Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    unfold packingChallenge
    rw [record]
    exact carrier_drawn (G := group₂) (dCar := packing.opening.carrierDegree)
      (k := packing.shape.innerDegree / packing.opening.carrierDegree) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 3
    refine ⟨r, got, ?_⟩
    intro i
    obtain ⟨record, len⟩ := drawsAt 0
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (state 3) 3 0 = (cs 0).map (ambient group₃) at record
    have ok : CodeSlot.kept128 (r (some (index₃ i))) =
        ((cs 0)[i.val]?).map (Sparse.ring 128) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    unfold traceChallenge
    rw [record]
    exact trace_drawn (G := group₃) (d := 128) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 4
    refine ⟨r, got, ?_⟩
    intro i
    obtain ⟨record, len⟩ := drawsAt 0
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (state 4) 4 0 = (cs 0).map (ambient group₄) at record
    have ok : CodeSlot.open Key20.open128 Key20.open128_fits (r (some (index₄ i))) =
        ((cs 0)[i.val]?).map (Sparse.ring 128) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    unfold traceChallenge
    rw [record]
    exact trace_drawn (G := group₄) (d := 128) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 5
    refine ⟨r, got, ?_⟩
    intro i
    obtain ⟨record, len⟩ := drawsAt 0
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (state 5) 5 0 = (cs 0).map (ambient group₅) at record
    have ok : CodeSlot.kept64 (r (some (index₅ i))) =
        ((cs 0)[i.val]?).map (Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    unfold traceChallenge
    rw [record]
    exact trace_drawn (G := group₅) (d := 64) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, drawsAt⟩ := sparseAt 6
    refine ⟨r, got, ?_⟩
    intro i
    obtain ⟨record, len⟩ := drawsAt 0
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (W24Terminal.before pub proof messages) 6 0 = (cs 0).map (ambient groupL) at record
    have ok : CodeSlot.kept64 (r (some (indexL i))) =
        ((cs 0)[i.val]?).map (Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    show Poly.toRq 64 (Poly.ofSparse 64 ((drawnIn (W24Terminal.before pub proof messages) 6 0).getD i [])) = _
    rw [record]
    exact terminal_drawn (G := groupL) (d := 64) rfl (by decide) (cs 0) inside

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.sparseReadout

end
end ProtogaLattice.Akita.Fresh24.W24Link.Coupling
