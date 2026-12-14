import W24CompactExecutionBase
import W24LaneHashState

set_option autoImplicit false
set_option maxRecDepth 16000
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.Compact

open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.CompactLane
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
open ProtogaLattice.Exec.IVC.HeterogeneousFresh
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "Q" => Memory.fieldModulus

noncomputable section

variable (r : Registered) (w : NightstreamFPrime.Spec.Compression.Akita.Table) (c : Fin 3)

open ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.Circuit.CompactLane (nativeWords nativeDigest compactLen)
open ProtogaLattice.Protocols.IVC (HashInput)
open Starstream.LaneHash (candidate StateInput StatePair stateFrame_injective raw_eq stateFrame rawDigest)

inductive Domain
  | state
  | accumulator

def Domain.width : Domain → ℕ
  | .state => 17
  | .accumulator => compactLen 64 17 6 19 4 3 1

def Domain.tag : Domain → Fin Q × Fin Q
  | .state => Duplex.tag "ProtogaLattice/v2/state-c0/poseidon2" Params.v1.words
      (StackIVC.statePattern 4 4)
  | .accumulator => Circuit.CompactLane.tag Params.v1.words Domain.accumulator.width

structure LanePair where
  domain : Domain
  left : List (Fin Q)
  right : List (Fin Q)

def LanePair.Wins (p : LanePair) : Prop :=
  p.left.length = p.domain.width ∧ p.right.length = p.domain.width ∧ p.left ≠ p.right ∧
    Duplex.hash Duplex.v1 p.domain.tag p.left 4 = Duplex.hash Duplex.v1 p.domain.tag p.right 4

abbrev LaneInput := HashInput (compactTypes (r.lane c))

namespace RunHash

variable {cols : ℕ} (R : HeterogeneousCreate.Run cols) (seed : List UInt8)

abbrev lane :=
  Circuit.CompactLane.assembled (Circuit.CompactLane.base R.colFits seed R.block R.spans) R.colFits

abbrev Input := HashInput (compactTypes (lane R seed))

def pair (x y : Input R seed) : LanePair :=
  let a := compactStateWords (lane R seed) x
  let b := compactStateWords (lane R seed) y
  if a ≠ b ∧ Duplex.hash Duplex.v1 Domain.state.tag a 4 = Duplex.hash Duplex.v1 Domain.state.tag b 4
  then ⟨.state, a, b⟩
  else ⟨.accumulator, nativeWords x.running, nativeWords y.running⟩

theorem nativeLength (x : Input R seed) :
    (nativeWords x.running).length = Domain.accumulator.width := by
  simp only [nativeWords, Circuit.vecElems, Circuit.eElems, Circuit.rElems, List.length_append,
    List.length_ofFn, List.length_flatMap, List.length_cons, List.length_nil, smul_eq_mul,
    List.map_ofFn, Function.comp_def, List.sum_ofFn, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin]
  rfl

theorem stateLength (x : Input R seed) :
    (compactStateWords (lane R seed) x).length = Domain.state.width := by
  simp only [compactStateWords, nativeDigest, List.length_append, List.length_ofFn, List.length_cons,
    List.length_nil, length_hash]
  rfl

theorem pairWins (x y : Input R seed)
    (hx : x.iteration < Q) (hy : y.iteration < Q) (ne : x ≠ y)
    (hash : compactStateHash (lane R seed) x = compactStateHash (lane R seed) y) :
    (pair R seed x y).Wins := by
  have hit := compactStateHash_binds (lane R seed) x y hx hy ne hash
  unfold pair
  dsimp only
  split
  · rename_i h
    exact ⟨stateLength R seed x, stateLength R seed y, h⟩
  · rename_i h
    exact ⟨nativeLength R seed x, nativeLength R seed y, hit.resolve_left (fun hs => h hs)⟩

end RunHash

def pair (x y : LaneInput r c) : LanePair :=
  RunHash.pair (r.claims.run c) r.claims.seed x y

theorem nativeLength (x : LaneInput r c) :
    (nativeWords x.running).length = Domain.accumulator.width :=
  RunHash.nativeLength (r.claims.run c) r.claims.seed x

theorem stateLength (x : LaneInput r c) :
    (compactStateWords (r.lane c) x).length = Domain.state.width :=
  RunHash.stateLength (r.claims.run c) r.claims.seed x

theorem pairWins (x y : LaneInput r c)
    (hx : x.iteration < Q) (hy : y.iteration < Q) (ne : x ≠ y)
    (hash : compactStateHash (r.lane c) x = compactStateHash (r.lane c) y) :
    (pair r c x y).Wins :=
  RunHash.pairWins (r.claims.run c) r.claims.seed x y hx hy ne hash

def Bounded : LaneReport r c → Prop
  | .lane x y => x.iteration < Q ∧ y.iteration < Q
  | .memory .. => True

theorem counterBound (cleared : ClearedRows r w) : Bounded r c (reports r w c) := by
  let X := r.lane c
  let z := pubZC X.lay X.dk.cs (r.hdr c).state (witness r w c)
  have cap := (sound r c z (pubZC_zero X.lay X.dk.cs (r.hdr c).state (witness r w c))
    (fresh r w c cleared).2.2).2.2.2
  have read : (r.read c).read z = (r.read c).read (X.lay.decodeLaneC (witness r w c)) :=
    (r.read c).read_priv _ _ fun col hc => by
      change X.dk.cs.isPub col = false at hc
      simp only [z, pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  rw [read] at cap
  unfold reports IVC.CompactLane.Direct.ThreeRun.Registered.evidence oneStepEvidence
  dsimp only
  split
  · exact trivial
  · exact ⟨cap, (by decide : 1 < Q)⟩

def lanePair : LaneReport r c → Option LanePair
  | .lane x y => some (pair r c x y)
  | .memory .. => none

def LaneWin (pkt : Reports r) : Prop :=
  ∃ i p, lanePair r i (pkt i) = some p ∧ p.Wins

theorem laneHit (pkt : Reports r) (safe : Bounded r c (pkt c))
    (hit : Application.LaneHit (memory r c) (pkt c)) : LaneWin r pkt := by
  refine ⟨c, ?_⟩
  generalize pkt c = a at *
  cases a with
  | memory => exact False.elim hit
  | lane x y =>
    dsimp only [Application.LaneHit, memory, compactScheme] at hit
    exact ⟨_, rfl, pairWins r c x y safe.1 safe.2 hit.1 hit.2⟩

def statePair : LaneReport r c → Option StatePair
  | .lane .. => none
  | .memory first last _ _ =>
    some (if (candidate first).Wins then candidate first else candidate last)

def StateWin (pkt : Reports r) : Prop :=
  ∃ i p, statePair r i (pkt i) = some p ∧ p.Wins

theorem RunHash.candidateWins {cols : ℕ} (R : HeterogeneousCreate.Run cols)
    (x y : StateInput R.app.width)
    (collision : R.binding.Collision x y) : (candidate (x, y)).Wins := by
  refine ⟨fun eq => collision.1 (stateFrame_injective _ eq), funext fun j => ?_⟩
  change rawDigest (stateFrame x) j = rawDigest (stateFrame y) j
  rw [raw_eq, raw_eq]
  exact congrFun collision.2 j

theorem candidateWins
    (x y : StateInput (r.claims.run c).app.width)
    (collision : (memory r c).binding.Collision x y) : (candidate (x, y)).Wins :=
  RunHash.candidateWins (r.claims.run c) x y collision

theorem stateHit (pkt : Reports r)
    (hit : Application.StateHit (memory r c) (pkt c)) : StateWin r pkt := by
  refine ⟨c, ?_⟩
  generalize pkt c = a at *
  cases a with
  | lane => exact False.elim hit
  | memory first last _ _ =>
    refine ⟨_, rfl, ?_⟩
    split
    · assumption
    · rename_i bad
      exact candidateWins r c _ _ (Or.resolve_left hit fun h => bad (candidateWins r c _ _ h))

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.RunHash.pairWins
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.pairWins
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.counterBound
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.laneHit
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.RunHash.candidateWins
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.stateHit
end
end ProtogaLattice.Akita.Fresh24.Compact
