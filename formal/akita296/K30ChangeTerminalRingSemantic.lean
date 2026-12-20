import K30ChangeTerminalRingInverse
import K30ChangeOpeningHandoff
import K30ChangeFinalChecks

/-! # DR-039. Terminal arithmetic for supplied opening challenges -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument AkitaTerminalCheck
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

theorem inverse_kept {slot : Replay.CodeSlot E} {x : Rq 64}
    (kept : Replay.CodeSlot.kept64 slot = some x) :
    let y : AkitaTerminalCheck.Ring := RqC.ofRq x
    y * AkitaTerminalPower.challengeInverse y = 1 := by
  apply AkitaTerminalPower.challengeInverse_correct
  erw [RqC.toRq_ofRq]
  have norm : normInf x = 2 := normInf_of_mem (Replay.kept64_mem kept).1
  apply isUnit_of_short 5 rfl
  · intro h
    rw [h, normInf_zero] at norm
    contradiction
  · rw [norm]
    decide

theorem ring_ofRq (x : Rq 64) : ring (RqC.ofRq x) = x := by
  erw [ring_toRq, RqC.toRq_ofRq]

def nativePre (raw : Written) (answers : Replies) : Predecessor :=
  ⟨row,witnessLength,coords answers 700 openingArity,false,
    fun i j => RqC.ofRq (Replay.ringOf 64 (raw.atStage 641).fields (8*i.val+j.val)),
    (raw.atStage 641).digest.data.toList⟩

def nativeResponse (raw : Written) (c : Challenge) : AkitaTerminalCheck.Response :=
  ⟨fun i => RqC.ofRq (Replay.ringOf 64 (raw.atStage 734).fields i.val),
    (raw.atStage 734).digest.data.toList,(raw.atStage 735).payload.data.toList,
    fun i => RqC.ofRq (c i),AkitaTerminalPower.challengeInverse (RqC.ofRq (c (4 : Fin 5))),[]⟩

def prepared (raw : Written) (answers : Replies) : Prepared :=
  (AkitaTerminalCheck.prepare (tensorPoint answers 717 16) (tensorScale answers 717 16)
    (scalarAt raw 734 "tensor.final_claims") ⟨#[],0⟩ []).get (by
      have len : (tensorPoint answers 717 16).length = 16 := List.length_ofFn
      simp only [AkitaTerminalCheck.prepare, len, guard, Nat.reduceLeDiff, and_self,
        ↓reduceIte, pure, Option.bind_eq_bind, Option.bind_some, Option.isSome_some])

def nativeT (s : Supply) (raw : Written) (answers : Replies) (c : Challenge) (zs : List ℤ) :=
  tLast (nativePre raw answers) (setupMatrix s) (nativeResponse raw c) (ringZ zs)

def nativeE (raw : Written) (answers : Replies) (c : Challenge) (zs : List ℤ) :=
  eLast (prepared raw answers) (nativeResponse raw c) (ringZ zs)

def lastT (s : Supply) (raw : Written) (answers : Replies) (c : Challenge) (zs : List ℤ) : LastT :=
  fun j => ring (nativeT s raw answers c zs j)

def lastE (raw : Written) (answers : Replies) (c : Challenge) (zs : List ℤ) : LastE :=
  ring (nativeE raw answers c zs)

variable (s : Supply) (req : Requests) (raw : Written) (answers : Replies) (c : Challenge) (zs : List ℤ)

theorem state_eq :
    state (nativePre raw answers) (setupMatrix s) (nativeResponse raw c) (ringZ zs) =
      terminalT raw (lastT s raw answers c zs) := by
  funext i j
  unfold state terminalT
  by_cases h : i.val < 4
  · rw [dite_eq_left h, ite_eq_left h]
    exact ring_ofRq _
  · rw [dite_eq_right h, ite_eq_right h]
    rfl

theorem partials_eq :
    partials (prepared raw answers) (nativeResponse raw c) (ringZ zs) =
      terminalE raw (lastE raw answers c zs) := by
  funext i
  unfold partials terminalE
  by_cases h : i.val < 4
  · rw [dite_eq_left h, ite_eq_left h]
    exact ring_ofRq _
  · rw [dite_eq_right h, ite_eq_right h]
    rfl

private theorem split_point (x : Readers.Tensor E Key30.terminal) :
    (padded x.coords).drop 13 = List.ofFn x.block ∧
    ((padded x.coords).drop 5).take 8 = List.ofFn x.position ∧
    (padded x.coords).take 5 = List.ofFn x.pack := by
  have h₁ : (List.ofFn x.pack).length = 5 := List.length_ofFn
  have h₂ : (List.ofFn x.position).length = 8 := List.length_ofFn
  have h₃ : (List.ofFn x.block).length = 3 := List.length_ofFn
  have h₄ : (List.ofFn x.pack ++ List.ofFn x.position).length = 13 := by
    rw [List.length_append,h₁,h₂]
  have eq : padded x.coords = List.ofFn x.pack ++ (List.ofFn x.position ++ List.ofFn x.block) := by
    unfold padded Fresh24.W24Link.Row.coords
    rw [List.ofFn_zero,List.nil_append,List.length_append,List.length_append,h₁,h₂,h₃]
    exact List.append_nil _
  rw [eq]
  refine ⟨?_,?_,List.take_left' h₁⟩
  · rw [← List.append_assoc,List.drop_left' h₄]
  · rw [List.drop_left' h₁,List.take_left' h₂]

local notation "msg" => semantic req raw answers (lastT s raw answers c zs)
  (lastE raw answers c zs) (response zs)

theorem statement_eq :
    statement (nativePre raw answers) (setupMatrix s) (nativeResponse raw c) (ringZ zs)
      (tensorPoint answers 717 16) (tensorScale answers 717 16)
      (scalarAt raw 734 "tensor.final_claims") = (msg).terminalStatement (supply .v29w29 s) := by
  obtain ⟨coords_eq, value_eq⟩ := semantic_last req raw answers (lastT s raw answers c zs)
    (lastE raw answers c zs) (response zs)
  obtain ⟨block_eq, pos_eq, pack_eq⟩ := split_point (msg).last
  unfold statement Readers.Message.terminalStatement
  rw [← coords_eq, ← value_eq, block_eq, pos_eq, pack_eq, matrix_setup, state_eq]
  rfl

attribute [local irreducible] AkitaTerminalPower.challengeInverse RqC.ofRq

open Protocols.IVC in
theorem finalChecks
    (paid : answers 734 none ∈ workZeros (Replay.CodeSlot E) (foldWorkBits 5 (setBits true 64)))
    (kept : ∀ i, Replay.CodeSlot.kept64 (answers 734 (some (terminalIndex i))) = some (c i))
    (found : AkitaTerminalCheck.payload (raw.atStage 735).payload.data.toList = some zs)
    (value : traceEval (prepared raw answers) (nativeResponse raw c) (ringZ zs) =
      scalarAt raw 734 "tensor.final_claims") :
    FinalChecks s (msg) answers c := by
  refine ⟨paid,kept,?_,short found⟩
  have prep : AkitaTerminalCheck.prepare (tensorPoint answers 717 16)
      (tensorScale answers 717 16) (scalarAt raw 734 "tensor.final_claims") ⟨#[],0⟩ [] =
      some (prepared raw answers) := (Option.some_get _).symm
  have inv : (nativeResponse raw c).challenges 4 * (nativeResponse raw c).lastInverse = 1 := by
    dsimp only [nativeResponse]
    exact inverse_kept (kept (4 : Fin 5))
  have accepted := accepts (nativePre raw answers) (setupMatrix s) (prepared raw answers)
    (nativeResponse raw c) (ringZ zs) _ _ _ _ _ prep inv value
  have challenges : (fun i : Fin 5 => ring ((nativeResponse raw c).challenges i)) = c :=
    funext fun i => ring_ofRq (c i)
  erw [statement_eq s req raw answers c zs, partials_eq, challenges] at accepted
  exact accepted

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks


#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.inverse_kept
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.ring_ofRq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.nativePre
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.nativeResponse
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.prepared
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.nativeT
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.nativeE
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.lastT
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.lastE
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.state_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.partials_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.statement_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.finalChecks
