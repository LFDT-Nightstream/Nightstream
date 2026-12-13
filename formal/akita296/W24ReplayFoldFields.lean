import W24ReplayFoldLinked

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 300000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint
open Replayer

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {pub : Public} {proof : ByteArray} {messages : Array Message}
  {full : Array Fq} {z : Array ℤ}

local notation "state" => foldState pub proof messages

private theorem segments {a b c f : ℕ} (r : Row E a b c f) {xs : List Ext}
    (h : xs.map Ext.into = r.coords) :
    ((xs.drop (a + b + c)).map Ext.into = List.ofFn r.block) ∧
    (((xs.drop (a + b)).take c).map Ext.into = List.ofFn r.position) ∧
    ((xs.take a).map Ext.into = List.ofFn r.pack) ∧
    (((xs.drop a).take b).map Ext.into = List.ofFn r.tail) := by
  have cut (n : ℕ) (g : Fin n → E) (ys : List E) :
      (List.ofFn g ++ ys).take n = List.ofFn g ∧ (List.ofFn g ++ ys).drop n = ys := by simp
  have x := cut a r.pack (List.ofFn r.tail ++ (List.ofFn r.position ++ List.ofFn r.block))
  have y := cut b r.tail (List.ofFn r.position ++ List.ofFn r.block)
  have w := cut c r.position (List.ofFn r.block)
  simp only [List.map_drop, List.map_take, h, ← List.drop_drop, Row.coords, x.1, x.2, y.1, y.2,
    w.1, w.2, and_self]

theorem rowPointOf {a b c f : ℕ} {S : Shape} (O : OpeningShape S) (r : Row E a b c f)
    {xs : List Ext} (pack : Nat.log 2 O.stride = a) (tail : Nat.log 2 O.carrierDegree = b)
    (pos : Nat.log 2 S.blockLength = c) (h : xs.map Ext.into = r.coords) :
    pointOf O xs = r.segment O := by
  obtain ⟨block, position, packed, last⟩ := segments r h
  simp only [pointOf, pack, tail, pos, block, position, packed, last, Row.segment]

structure FoldPayload (pub : Public) (proof : ByteArray) (messages : Array Message)
    {S : Shape} (O : OpeningShape S) (level : Fin 6) (commitment : S.Payload)
    (opening : O.Payload) : Prop where
  committed : payloadOf S.chain _ _ (((foldState pub proof messages level).fields.get?
    ⟨level.val - 1, "next_witness", none⟩).getD #[]) = commitment
  opened : payloadOf O.chain _ _ (((foldState pub proof messages level).fields.get?
    ⟨level, "opening_payload", none⟩).getD #[]) = opening

structure FoldFields (s : Supply) (pub : Public) (proof : ByteArray) (messages : Array Message)
    {S : Shape} (O : OpeningShape S) (level : Fin 6) (commitment : S.Payload)
    (opening : O.Payload) : Prop extends
    FoldPayload pub proof messages O level commitment opening where
  key : Key.ofSetup (flatOf (foldSetup pub level)) S = Key.ofSetup s S
  openKey : OpeningKey.ofSetup (flatOf (foldSetup pub level)) O = OpeningKey.ofSetup s O

variable [Fintype E] [DecidableEq E]

theorem packingStatement_of_fields (cp : Checkpoints E pub proof messages full z)
    {Wire : Type} {wire : Wire} {d : Wire → Data E}
    (fields : FoldFields s pub proof messages packing.opening 2 (d wire).commit₂ (d wire).opening₂)
    (out : (d wire).row₂.result = foldResult E (state 1) 1) :
    secondStatementIn pub proof messages E =
      (claim₂ d wire).statement (Key.ofSetup s packing.shape) (OpeningKey.ofSetup s packing.opening) := by
  have link := cp.packing
  dsimp only [packingLinked] at link
  obtain ⟨_, _, _, _, _, eq⟩ := link
  have point := rowPointOf packing.opening (d wire).row₂
    (xs := (recordedIn (state 1) ⟨1, "fused.point", none⟩).toList)
    (by decide) (by decide) (by decide) (congrArg Prod.fst out.symm)
  have val : ((firstIn (state 1) ⟨1, "witness_evaluation", none⟩).into : E) = (d wire).row₂.value :=
    congrArg Prod.snd out.symm
  unfold pointOf at point
  dsimp only at point
  rw [fields.key, fields.openKey, val, point] at eq
  unfold claim₂
  rw [← fields.committed, ← fields.opened]
  exact eq

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.rowPointOf
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.packingStatement_of_fields

theorem traceStatement_of_fields (cp : Checkpoints E pub proof messages full z)
    (stage : TraceStage) {a c f : ℕ} (r : Row E a 0 c f) (scale : E)
    (quarter : 4 * (stage.spec.shape.innerDegree / 4) = stage.spec.shape.innerDegree)
    (pack : Nat.log 2 (stage.spec.shape.innerDegree / 2) = a)
    (position : Nat.log 2 stage.spec.shape.blockLength = c)
    {commitment : stage.spec.shape.Payload} {opening : stage.spec.opening.Payload}
    (fields : FoldFields s pub proof messages stage.spec.opening stage.level commitment opening)
    (out : r.tensor scale = tensorResult E (state stage.level) stage.previous) :
    traceStatementIn pub proof messages E stage =
      (r.trace quarter commitment opening scale).statement (Key.ofSetup s stage.spec.shape)
        (OpeningKey.ofSetup s stage.spec.opening) := by
  have linked := cp.tensors stage
  dsimp only [traceLinked] at linked
  obtain ⟨_, _, _, _, _, eq⟩ := linked
  let xs := (recordedIn (state stage.level) ⟨stage.previous.val + 1, "tensor.sumcheck.point", none⟩).toList
  have coords : xs.map Ext.into = r.coords := by
    have h := congrArg Prod.fst out.symm
    simpa [Row.tensor, tensorResult, xs, Row.coords] using h
  obtain ⟨b, pos, pk, _⟩ := segments r coords
  simp only [Nat.add_zero] at b pos
  dsimp only [packPoint, positionPoint, blockPoint] at eq
  rw [pack, position, fields.key, fields.openKey, b, pos, pk] at eq
  have vals := congrArg Prod.snd out.symm
  dsimp only [Row.tensor, tensorResult] at vals
  rw [(Prod.mk.inj vals).1, (Prod.mk.inj vals).2] at eq
  rw [← fields.committed, ← fields.opened]
  cases stage <;> exact eq

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.traceStatement_of_fields

end
end ProtogaLattice.Akita.Fresh24.W24Link
