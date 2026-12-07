import ProtogaLattice.Proofs.History.Extraction.Physical.Output
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak

/-! # Reading Poseidon2 collision evidence from a terminal recursive record -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryHash

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage FramedStateHash
open PhysicalOpeningParts (take append append_eval)
open KeyedAccumulatorBreak (keyedStateBranchCollision unkeyedAccumulatorBranch)

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def counterWord (e : Expr) : Expr := take 64 (append e (.const (List.replicate 64 false)))

theorem counter_word (e : Expr) (bs : List Bool) (i : ℕ) (bound : i < Params.v1Modulus)
    (h : e.eval bs = CanonicalStageWire.nat.encode i) :
    (counterWord e).eval bs = seedBits (wordBytes 8 (Fin.ofNat Params.v1Modulus i).val) := by
  have fits : i < 2^64 := bound.trans_le (by decide)
  have padded := FreshCounter.padded i 64 fits
  have len := congrArg List.length padded
  simp only [List.length_ofFn,List.length_append,List.length_replicate] at len
  simp only [counterWord, take, Expr.eval.eq_12, append_eval, Expr.eval.eq_5, h,
    FreshCounter.canonical_bits, Fin.val_ofNat, Nat.mod_eq_of_lt bound,
    FreshStateWitness.encoded_word,padded,List.take_append,List.take_replicate,
    List.take_of_length_le (show i.bits.length ≤ 64 by omega), min_eq_left (Nat.sub_le ..)]

noncomputable def fieldRecord : Expr :=
  let data := Expr.input.fst.fst
  append Expr.input.snd (append (counterWord Expr.input.fst.snd)
    (append data.snd (append data.fst.snd data.fst.fst)))

theorem field_record (a : Application) (seed : List UInt8) (x : HashInput (a.lane seed).types)
    (bound : x.iteration < Params.v1Modulus) :
    fieldRecord.eval ((CanonicalStageWire.hashInput a seed).encode x) =
      seedBits (fields.encode (parts x).2) := by
  let bs := (CanonicalStageWire.hashInput a seed).encode x
  have count : Expr.input.fst.snd.eval bs = CanonicalStageWire.nat.encode x.iteration := by
    simp only [bs,CanonicalStageWire.hashInput_encode,Expr.eval,Split.fst_frame,Split.snd_frame]
  change fieldRecord.eval bs = _
  rw [fieldRecord,append_eval,append_eval, counter_word _ _ _ bound count,append_eval,append_eval]
  simp only [bs,CanonicalStageWire.hashInput_encode,CanonicalStageWire.hashState,Expr.eval,
    Split.fst_frame,Split.snd_frame]
  simp only [fields,parts,LaneAccCodec.Fixed.pair,seedBits,List.flatMap_append]
  apply congrArg₂ List.append rfl
  apply congrArg₂ List.append rfl
  apply congrArg₂ List.append rfl
  apply congrArg₂ List.append rfl
  trans seedBits (laneAccBytes x.running)
  · apply congrArg seedBits
    rfl
  · rfl

def pair := Expr.input.snd.fst.fst.tail.tail.tail

noncomputable def extract := Expr.seq pair (append (.seq Expr.input.snd fieldRecord) (.seq Expr.input.fst fieldRecord))

noncomputable def output (r : Record) := extract.eval (bits r)

theorem collision {r : Record} {x y : HashInput r.1.lane.types} (done : r.2.2 = .done (.collision x y))
    (hx : x.iteration < Params.v1Modulus) (hy : y.iteration < Params.v1Modulus) :
    output r = seedBits (payload.encode (pack (seed := List.ofFn r.1.seed) ⟨r.1.app,x,y⟩).2) := by
  obtain ⟨s,c,p⟩ := r
  change HashInput s.lane.types at x y
  change x.iteration < Params.v1Modulus at hx
  change y.iteration < Params.v1Modulus at hy
  change p = .done (.collision x y) at done
  subst p
  have carried : pair.eval (bits ⟨s,c,.done (.collision x y)⟩) =
      FoldProjectionMachine.frame ((CanonicalStageWire.hashInput s.app (List.ofFn s.seed)).encode y)
        ((CanonicalStageWire.hashInput s.app (List.ofFn s.seed)).encode x) := by
    simp only [pair,Expr.eval,bits,Split.snd_frame]
    rw [PhysicalStageLayout.stage_collision s.app (List.ofFn s.seed) c x y, Split.fst_frame,Split.fst_frame]
    rfl
  change extract.eval (bits ⟨s,c,.done (.collision x y)⟩) = _
  simp only [extract,Expr.eval.eq_13,append_eval,carried,Expr.eval.eq_2,Expr.eval.eq_3,Expr.eval.eq_1,
    Split.fst_frame,Split.snd_frame,field_record _ _ x hx,field_record _ _ y hy]
  exact (List.flatMap_append ..).symm

noncomputable def profile (p : MachineProfile) :=
  PhysicalTapeUpdate.profile p extract.cost.control extract.cost.slope extract.cost.fixed

theorem producer {τ : Type} [Fintype τ] {enc : Encoding τ} {r : τ → Record} {p : MachineProfile}
    (records : TapeMachine p enc raw (bits ∘ r)) :
    Nonempty (TapeMachine (profile p) enc raw (output ∘ r)) := by
  obtain ⟨reader⟩ := extract.compileAtCost
  exact PhysicalTapeUpdate.thenRun (f := bits ∘ r) (g := extract.eval) records reader

def ReachedAccumulator (r : Record) : Prop :=
  clearAccepts r.1.app (List.ofFn r.1.seed) r.2.1 ∧
    ∃ x y, r.2.2 = .done (.collision x y) ∧
      Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done (.collision x y)) ∧
      (Extraction.collision x y).Valid r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) r.2.1 ∧
      unkeyedAccumulatorBranch (List.ofFn r.1.seed) (output r)

theorem covered {r : Record} {x y : HashInput r.1.lane.types}
    (accept : clearAccepts r.1.app (List.ofFn r.1.seed) r.2.1)
    (done : r.2.2 = .done (.collision x y))
    (reached : Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done (.collision x y)))
    (valid : (Extraction.collision x y).Valid r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) r.2.1) :
    keyedStateBranchCollision (List.ofFn r.1.seed) (output r) ∨ ReachedAccumulator r := by
  have steps := (ClearVerifierDepth.accepted_steps _ _ _ accept).trans_lt (show 64 < Params.v1Modulus by decide)
  have safe := reachedCounterSafe _ _ _ steps reached
  have key := KeyedStateHash.keyed_reached _ _ _ _ reached
  have win : keyedStructuredCollision (List.ofFn r.1.seed) (output r) := by
    rw [collision done safe.1 safe.2]
    refine ⟨(pack (seed := List.ofFn r.1.seed) ⟨r.1.app,x,y⟩).2,?_,⟨r.1.app,key⟩,
      messages_win r.1.app (List.ofFn r.1.seed) x y safe.1 safe.2 valid.1 valid.2⟩
    rw [readOctets_seedBits,Option.bind_some]
    exact (payload.canonical _ _).mpr rfl
  rcases (KeyedAccumulatorBreak.keyedStructuredCollision_iff_branches ..).mp win with h | h
  · exact Or.inl h
  · exact Or.inr ⟨accept,x,y,done,reached,valid,h⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryHash
