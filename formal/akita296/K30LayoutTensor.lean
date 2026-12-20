-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Extract/TraceLink.lean.
import NightstreamFPrime.Spec.Compression.Akita.Extract.OffTower

import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game Polynomial
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]

section Tensored

variable {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Wk Wire Coord : Type}

noncomputable def Tier.batchTensor
    (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord
      Slot (Option (List E × E)) Table) (ν : ℕ) :
    Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot
      (Option (List E × E × E)) Table where
  method := T.method
  claim := T.claim
  block := T.block
  decode := T.decode
  read := T.read
  digits := T.digits
  check wire challenge table := (T.check wire challenge table).bind fun
    | none => .pure none
    | some (r2, v) => tensorCheck ν table r2 v
  passes table result := ∃ ρ θ v, result = some (ρ, θ, v) ∧ v = θ * mle ρ (packed table)
  costs := T.costs ++ tensorCosts E ν
  bits := T.bits ++ (tensorLosses ν).map workBits
  foldBits := T.foldBits
  start := T.start

variable [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
  {T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot
    (Option (List E × E)) Table}
  {ν : ℕ}

theorem Tier.batchTensor_valid (valid : T.Valid)
    (passes : ∀ (table : Table) r2 v, v = mle r2 (lifted E table) →
      T.passes table (some (r2, v)))
    (staged : ∀ wire challenge table (rest : List ℝ)
      (tail : Option (List E × E) → List ℝ → Prop),
      (∀ costs, tail none costs) → (∀ final, tail (some final) rest) →
      StagedTo (Coord → Slot) (T.check wire challenge table) (T.costs ++ rest) tail) :
    (T.batchTensor ν).Valid where
  injective := valid.injective
  avoid := valid.avoid
  merges := valid.merges
  sound wire challenge table :=
    (avoids_bind _ _ _).mpr ((valid.sound wire challenge table).mono fun result implies => by
      rcases result with _ | ⟨r2, v⟩
      · rintro ⟨_, _, _, ended, _⟩
        simp at ended
      · exact (tensorCheck_avoids ν table r2 v).mono fun _ opened ⟨ρ, θ, value, ended, opening⟩ =>
          implies (passes table r2 v (opened ρ θ value ended opening)))
  staged wire challenge table :=
    (stagedTo_bind _ _ _ _).mpr (staged wire challenge table (tensorCosts E ν) _
      (fun _ => trivial) fun final => tensorCheck_staged ν table final.1 final.2)
  nonnegative cost member :=
    (List.mem_append.mp member).elim (valid.nonnegative cost)
      (tensorCosts_nonnegative (E := E) ν cost)
  draws := List.append_ne_nil_of_left_ne_nil valid.draws _
  aligned := by
    show (T.bits ++ (tensorLosses ν).map workBits).length = (T.costs ++ tensorCosts E ν).length
    rw [List.length_append, List.length_append, List.length_map, valid.aligned,
      tensorLosses_length (E := E)]

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] [Fintype Slot] [Nonempty Slot]
  [FieldSlot Slot E] in
theorem Tier.batchTensor_uniform
    (uniform : ∀ wire challenge table other,
      bare (T.check wire challenge table) = bare (T.check wire challenge other))
    (wire : Wire) (challenge : (b : Block) → Ring b) (table other : Table) :
    bare ((T.batchTensor ν).check wire challenge table) =
      bare ((T.batchTensor ν).check wire challenge other) :=
  bare_bind_congr (uniform wire challenge table other) fun result => by
    rcases result with _ | ⟨r2, v⟩
    · rfl
    · exact tensorCheck_bare ν table other r2 v

end Tensored

section Receiver

variable {Block : Type} {Ring : Block → Type} {Wit Wk : Type} {S' : Shape} {O' : OpeningShape S'}
  {fold' : Descriptor} {Stmt Brk Wire Coord Slot Result' Source' : Type}
  [Fintype Block] [∀ b, Zero (Ring b)]
  (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord Slot
    (Option (List E × E × E))
    Table)
  {total : ℕ} [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord]
  {Inner BreakT CandT KeyT : Type} {m : ℕ}

def Tier.BatchTraceLinked {Brk' : Type}
    (N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E) Brk'
      (Witness O' fold') (Weak O') Wire Coord Slot Result' Source')
    (quarter : 4 * m = S'.innerDegree) (commit : Wire → S'.Payload)
    (point : Prefix Wire (Option Coord → Slot) total) : Prop :=
  T.finish ≤ point.rest.length ∧ T.Decodes point ∧
    ∃ block position pack θ v openPayload,
      T.game (fun _ => 0) point = .pure (some (pack ++ (position ++ block), θ, v)) ∧
      S'.blocks ≤ 2 ^ block.length ∧ S'.blockLength = 2 ^ position.length ∧
      2 * m = 2 ^ pack.length ∧
      N.claim (point.wire N.start) = TraceClaim.ofPoint quarter
        (commit (point.wire (T.start + 1))) openPayload block position pack θ v

variable {key' : Key S'} {openKey' : OpeningKey O'} {weight' : ℕ}
  {N : Tier (Fin S'.blocks) (fun _ => Rq S'.innerDegree) (TraceClaim O' E)
    (LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S')) (Witness O' fold')
    (Weak O') Wire Coord Slot Result' Source'}

variable {T} {accept : Prefix Wire (Option Coord → Slot) total → Prop}
  {tail : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire) Inner
    BreakT CandT
    KeyT (Option (Weak O'))}
  {error : ℝ} {loops tree : ℕ}

omit [Fintype E] [DecidableEq E] in
theorem Tier.suffix_batch_trace {blocks : ℕ} (card : Fintype.card Block = blocks) (valid : T.Valid)
    (traced : N.method = trace key' openKey' weight') (next : N.start = T.finish)
    (quarter : 4 * m = S'.innerDegree) (commit : Wire → S'.Payload) (fits : T.finish ≤ total)
    (uniform : ∀ wire challenge table other,
      bare (T.check wire challenge table) = bare (T.check wire challenge other))
    (passes : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T.passes table (some (ρ, θ, v)))
    (linked : ∀ point, accept point → T.BatchTraceLinked N quarter commit point)
    (embed : LevelBreak key' openKey' (2 * (2 * weight') * fold'.sourceBound S') → BreakT)
    (embedded : ∀ solution, solution.isSome → tail.breaks (embed solution))
    (later : Tier.Suffix accept N.start N.Opens tail error loops tree) :
    Tier.Suffix accept T.start T.Opens
      (T.over accept tail
        (fun inner =>
          flatten (E := E) (unpackTable S'.innerDegree m (tableOf (tail.witness inner))))
        (fun inner other => embed (Tier.collide key' openKey'
          (2 * (2 * weight') * fold'.sourceBound S') (tail.witness inner) (tail.witness other))))
      (T.levelError + error) (blocks + 1 + loops)
      (2 * (blocks + 1) * tree) := by
  refine Tier.suffix_committed card (factorBound := 2 * weight')
    (sourceBound := fold'.sourceBound S') valid next commit fits
    (fun point accepted => (linked point accepted).2.1) key' openKey' (le_of_eq (by ring))
    (fun table => flatten (E := E) (unpackTable S'.innerDegree m table)) ?_ ?_ embed embedded later
  · rintro point ω accepted ⟨_, same, opens⟩
    obtain rfl := Option.some.inj same
    rw [traced] at opens
    obtain ⟨_, _, block, position, pack, θ, v, openPayload, _, _, _, _, claimed⟩ :=
      linked _ accepted
    have left : ω.TraceOpens (2 * weight') (fold'.sourceBound S')
        ((N.claim (point.wire N.start)).statement key' openKey') (S'.decode ω.source) := opens
    rw [claimed] at left
    exact left.certified
  · rintro point ω accepted ⟨_, same, opens⟩
    obtain rfl := Option.some.inj same
    rw [traced] at opens
    obtain ⟨long, decodes, block, position, pack, θ, v, openPayload, ended, blocks, length,
      width, claimed⟩ := linked _ accepted
    have left : ω.TraceOpens (2 * weight') (fold'.sourceBound S')
        ((N.claim (point.wire N.start)).statement key' openKey') (S'.decode ω.source) := opens
    rw [claimed] at left
    refine ⟨long, decodes, _, ended_of_bare T.read (uniform _ _ _ _) ended, passes _ _ _ _ ?_⟩
    rw [packed_flatten]
    exact (traceOpens_evaluation left blocks length width).symm

end Receiver

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.batchTensor_valid
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.batchTensor_uniform
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.Tier.suffix_batch_trace

end NightstreamFPrime.Spec.Compression.Akita.Extract
