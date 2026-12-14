import W22SparseRecorded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.W22.Native.Sparse

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

variable {E Wire : Type} (p : Path E Wire)

def FoldReply {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak Result : Type}
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
    (a : ℕ) (c : (i : Block) → Ring i) : Prop :=
  ∃ reply, p.reply a = some reply ∧ ∀ i, T.decode i (reply (T.block i)) = some (c i)

def TerminalReply (last : Replayer) : Prop :=
  ∃ reply, p.reply 506 = some reply ∧ ∀ i,
    CodeSlot.kept64 (reply (some (indexL i))) = some (challengesOf terminal (terminalChallengesIn last 6) i)

variable [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
    (s : Supply) (read : Reader Wire) (d : Wire → Data E)
    (payload : Wire → (g : Fin 1) → (root.shape g).Payload)
    (folds : Fin 6 → Replayer) (last : Replayer)

structure Readout : Prop where
  tier₀ : FoldReply p (tier₀ s read d payload) 71 (fun b => rootChallenge (folds 0) b.1 b.2)
  tier₁ : FoldReply p (tier₁ s read d) 123 (packingChallenge .first (folds 1))
  tier₂ : FoldReply p (tier₂ s read d) 171 (packingChallenge .second (folds 2))
  tier₃ : FoldReply p (tier₃ s read d) 237 (traceChallenge (folds 3) 3 trace₃.shape)
  tier₄ : FoldReply p (tier₄ s read d) 318 (traceChallenge (folds 4) 4 trace₄.shape)
  tier₅ : FoldReply p (tier₅ s read d) 412 (traceChallenge (folds 5) 5 trace₅.shape)
  terminal : TerminalReply p last

private theorem traceSlot {S : Shape} {st : Replayer} {ℓ : ℕ} {cs : List Replay.Sparse}
    (same : S.innerDegree = 64) (record : drawnIn st ℓ 0 = cs.map (ambient (filtered S)))
    (len : cs.length = S.blocks) (i : Fin S.blocks) {x : Option (Rq S.innerDegree)}
    (code : x = (cs[i.val]?).map (Replay.Sparse.ring S.innerDegree)) :
    x = some (traceChallenge st ℓ S i) := by
  have inside : i.val < cs.length := by rw [len]; exact i.isLt
  rw [code, List.getElem?_eq_getElem inside, Option.map_some, traceChallenge, record]
  exact congrArg some (trace_drawn (G := filtered S) (d := S.innerDegree) same
    (by show 0 < 64; decide) cs inside).symm

variable {p folds last}

theorem DrawsAt.readout (h : DrawsAt p folds last) : Readout p s read d payload folds last := by
  constructor
  · obtain ⟨r, cs, got, code, record, len⟩ := h 0
    refine ⟨r, got, ?_⟩
    rintro ⟨g, i⟩
    fin_cases g
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (folds 0) 0 0 = (cs 0).map (ambient group₀) at record
    have ok : CodeSlot.open Key20.open64 Key20.open64_fits (r (some (index₀ ⟨0, i⟩))) =
        ((cs 0)[i.val]?).map (Replay.Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    simp only [rootChallenge, drawnCarrier, Equiv.apply_symm_apply]
    change Poly.toRq 64 (((drawnIn (folds 0) 0 0).map fun c =>
      Poly.ofSparse 64 (c.map fun x => (x.1 / 16, x.2))).getD i (Poly.zero 64)) = _
    rw [record]
    exact carrier_drawn (G := group₀) (dCar := 64) (k := 16) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, record, len⟩ := h 1
    refine ⟨r, got, ?_⟩
    intro i
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (folds 1) 1 0 = (cs 0).map (ambient group₁) at record
    have ok : CodeSlot.open Key20.open128 Key20.open128_fits (r (some (index₁ i))) =
        ((cs 0)[i.val]?).map (Replay.Sparse.ring 128) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    dsimp only [packingChallenge, PackingStage.level]
    erw [record]
    exact carrier_drawn (G := group₁) (dCar := 128) (k := 2) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, record, len⟩ := h 2
    refine ⟨r, got, ?_⟩
    intro i
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn (folds 2) 2 0 = (cs 0).map (ambient group₂) at record
    have ok : CodeSlot.open Key20.open64 Key20.open64_fits (r (some (index₂ i))) =
        ((cs 0)[i.val]?).map (Replay.Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    dsimp only [packingChallenge, PackingStage.level]
    erw [record]
    exact carrier_drawn (G := group₂) (dCar := 64) (k := 2) rfl (by decide) (cs 0) inside
  · obtain ⟨r, cs, got, code, record, len⟩ := h 3
    exact ⟨r, got, fun i => traceSlot (S := trace₃.shape) (st := folds 3) (ℓ := 3) (cs := cs 0)
      rfl record len i (code i)⟩
  · obtain ⟨r, cs, got, code, record, len⟩ := h 4
    exact ⟨r, got, fun i => traceSlot (S := trace₄.shape) (st := folds 4) (ℓ := 4) (cs := cs 0)
      rfl record len i (code i)⟩
  · obtain ⟨r, cs, got, code, record, len⟩ := h 5
    exact ⟨r, got, fun i => traceSlot (S := trace₅.shape) (st := folds 5) (ℓ := 5) (cs := cs 0)
      rfl record len i (code i)⟩
  · obtain ⟨r, cs, got, code, record, len⟩ := h 6
    refine ⟨r, got, ?_⟩
    intro i
    have inside : i.val < (cs 0).length := by rw [len]; exact i.isLt
    change drawnIn last 6 0 = (cs 0).map (ambient groupL) at record
    have ok : CodeSlot.kept64 (r (some (indexL i))) =
        ((cs 0)[i.val]?).map (Replay.Sparse.ring 64) := code i
    rw [List.getElem?_eq_getElem inside, Option.map_some] at ok
    refine ok.trans (congrArg some ?_)
    symm
    show Poly.toRq 64 (Poly.ofSparse 64 ((drawnIn last 6 0).getD i [])) = _
    rw [record]
    exact terminal_drawn (G := groupL) (d := 64) rfl (by decide) (cs 0) inside

end
end ProtogaLattice.Akita.W22.Native.Sparse

#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.DrawsAt.readout
