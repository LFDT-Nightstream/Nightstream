import Batteries.Tactic.OpenPrivate
import W22StagePages
import W22StageLengths
import W22DriveStatements
import W24ReplayFoldFields

/-! # W22 claims and handle links from staged replay data -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 400000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row foldResult tensorResult rowPointOf)
open Fresh24.W24Link.CanonicalData (unpack unpack_result unpack_tensor)
open private Fresh24.W24Link.segments from W24ReplayFoldFields

noncomputable section

variable {E Wire : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {x : Source E} {d : Wire → Data E} {p : Path E Wire}
    (data : ∀ k ≤ 507, d (p.wire k) = pages x k)

include data in
theorem links : FoldLinks d p := by
  constructor <;> rw [data _ (by decide), data _ (by decide)] <;> rfl

include data in
theorem results (len : Lengths E x.state x.last) : FoldResults d p x.state x.last := by
  constructor <;> rw [data _ (by decide)]
  · exact unpack_result (a := 1) (b := 7) (c := 9) (k := 6) _ len.first
  · exact unpack_result (a := 1) (b := 6) (c := 9) (k := 5) _ len.second
  · exact unpack_tensor (a := 5) (c := 10) (k := 4) _ len.third
  · exact unpack_tensor (a := 5) (c := 9) (k := 3) _ len.fourth
  · exact unpack_tensor (a := 5) (c := 8) (k := 3) _ len.fifth
  · exact unpack_tensor (a := 5) (c := 8) (k := 3) _ len.terminal

variable {s : Supply} {pub : Public}

structure Keys (s : Supply) (pub : Public) : Prop where
  rootKey : (fun i => Key.ofSetup (flatOf (foldSetup pub 0)) (root.shape i)) = keys s
  rootOpen : Batch.OpenKey.ofSetup (flatOf (foldSetup pub 0)) root = Batch.OpenKey.ofSetup s root
  packKey : ∀ i : PackingStage, Key.ofSetup (flatOf (foldSetup pub i.level)) i.spec.shape =
    Key.ofSetup s i.spec.shape
  packOpen : ∀ i : PackingStage, OpeningKey.ofSetup (flatOf (foldSetup pub i.level)) i.spec.opening =
    OpeningKey.ofSetup s i.spec.opening
  traceKey : ∀ i : TraceStage, Key.ofSetup (flatOf (foldSetup pub i.level)) i.spec.shape =
    Key.ofSetup s i.spec.shape
  traceOpen : ∀ i : TraceStage, OpeningKey.ofSetup (flatOf (foldSetup pub i.level)) i.spec.opening =
    OpeningKey.ofSetup s i.spec.opening

private abbrev rootRun (i : Fin 1) := groupRun (fun k => root.shape (groupOrder 1 k)) root.openRank
  root.chain (fun k => .root (groupOrder 1 k).val) ((groupOrder 1).symm i)

structure Root (x : Source E) (pub : Public) (payload : (i : Fin 1) → (root.shape i).Payload) :
    Prop where
  committed : ∀ i, payloadOf (root.shape i).chain _ _ (dataIn pub (x.state 0) 0 (rootRun i)) = payload i
  point : (claimPointIn (x.state 0) 0 0).map Ext.into = x.row.coords
  value : (dot #[Ext.one] (claimsIn (x.state 0) 0 (fold22 0))).into = x.row.value

variable {payload : Wire → (g : Fin 1) → (root.shape g).Payload}

include data in
private theorem root_statement (key : Keys s pub) (fields : Root x pub (payload (p.wire 71))) :
    rootStatementIn pub x.state E =
      (claim₀ d payload (p.wire 71)).statement (keys s) (Batch.OpenKey.ofSetup s root) := by
  have point (i : Fin 1) :
      pointOf (root.opening i) (claimPointIn (x.state 0) 0 i) = x.row.segment (root.opening i) := by
    fin_cases i
    exact rowPointOf _ _ (by decide) (by decide) (by decide) fields.point
  have opened : dataIn pub (x.state 0) 0 (openRun (fun k : Fin 1 => root.shape (groupOrder 1 k))
      root.openRank root.openDegree root.chain) = opening x.state 0 :=
    dataIn_payload _ _ _ (pathRun_source _ _ _ _ _ _)
  unfold rootStatementIn batchStatementFor claim₀ Batch.Claim.statement
  rw [data 71 (by decide), key.rootKey, opened,
    show rowsIn (x.state 0) 0 (fold22 0) = #[Ext.one] from rfl, fields.value]
  rw [Batch.Statement.mk.injEq]
  refine ⟨rfl, key.rootOpen, funext fields.committed, rfl, funext point, ?_, rfl⟩
  · funext i
    fin_cases i
    exact Ext.into_one

variable [Fintype E] [DecidableEq E] {full : Array Fq}

private theorem packing_statement (key : Keys s pub)
    (cp : ReplayChecks E pub x.state x.last full x.z)
    (i : PackingStage) {a b c k : ℕ} (r : Row E a b c k)
    (pack : Nat.log 2 i.spec.opening.stride = a)
    (tail : Nat.log 2 i.spec.opening.carrierDegree = b)
    (pos : Nat.log 2 i.spec.shape.blockLength = c)
    (out : r.result = foldResult E (x.state i.previous) i.previous) :
    packingStatementIn pub x.state E i =
      (⟨payloadOf i.spec.shape.chain _ _ (handle x.state i.level),
        payloadOf i.spec.opening.chain _ _ (opening x.state i.level),
        r.segment i.spec.opening, r.value⟩ : Claim i.spec.opening E).statement
          (Key.ofSetup s i.spec.shape) (OpeningKey.ofSetup s i.spec.opening) := by
  have link := cp.packingLinks i
  dsimp only [packingLinked] at link
  obtain ⟨_, _, _, _, _, eq⟩ := link
  have point := rowPointOf i.spec.opening r
    (xs := (recordedIn (x.state i.previous) ⟨i.previous, "fused.point", none⟩).toList)
    pack tail pos (congrArg Prod.fst out.symm)
  have value : ((firstIn (x.state i.previous) ⟨i.previous, "witness_evaluation", none⟩).into : E) =
      r.value := congrArg Prod.snd out.symm
  dsimp only [pointOf] at point
  rw [key.packKey, key.packOpen, point, value] at eq
  cases i <;> exact eq

private theorem trace_statement (key : Keys s pub)
    (cp : ReplayChecks E pub x.state x.last full x.z)
    (i : TraceStage) {a c k : ℕ} (r : Row E a 0 c k) (scale : E)
    (quarter : 4 * (i.spec.shape.innerDegree / 4) = i.spec.shape.innerDegree)
    (pack : Nat.log 2 (i.spec.shape.innerDegree / 2) = a)
    (pos : Nat.log 2 i.spec.shape.blockLength = c)
    (out : r.tensor scale = tensorResult E (x.state i.level) i.previous) :
    traceStatementIn pub x.state E i =
      (r.trace (O := i.spec.opening) quarter (payloadOf i.spec.shape.chain _ _ (handle x.state i.level))
        (payloadOf i.spec.opening.chain _ _ (opening x.state i.level)) scale).statement
          (Key.ofSetup s i.spec.shape) (OpeningKey.ofSetup s i.spec.opening) := by
  have link := cp.tensors i
  dsimp only [traceLinked] at link
  obtain ⟨_, _, _, _, _, eq⟩ := link
  let xs := (recordedIn (x.state i.level) ⟨i.previous.val + 1, "tensor.sumcheck.point", none⟩).toList
  have coords : xs.map Ext.into = r.coords := by
    simpa [Row.tensor, tensorResult, xs, Row.coords] using congrArg Prod.fst out.symm
  obtain ⟨block, position, packed, _⟩ := Fresh24.W24Link.segments r coords
  simp only [Nat.add_zero] at block position
  dsimp only [packPoint, positionPoint, blockPoint] at eq
  rw [pack, pos, key.traceKey, key.traceOpen, block, position, packed] at eq
  have vals := congrArg Prod.snd out.symm
  dsimp only [Row.tensor, tensorResult] at vals
  rw [(Prod.mk.inj vals).1, (Prod.mk.inj vals).2] at eq
  cases i <;> exact eq

include data in
theorem statements (key : Keys s pub) (fields : Root x pub (payload (p.wire 71)))
    (cp : ReplayChecks E pub x.state x.last full x.z) (len : Lengths E x.state x.last) :
    FoldStatements s d payload p pub x.state := by
  have res := results data len
  refine ⟨root_statement data key fields, ?_, ?_, ?_, ?_, ?_⟩
  · unfold claim₁
    have eq := packing_statement key cp .first _ (by decide) (by decide) (by decide) res.result₀
    rw [data 123 (by decide)] at eq ⊢
    exact eq
  · unfold claim₂
    have eq := packing_statement key cp .second _ (by decide) (by decide) (by decide) res.result₁
    rw [data 171 (by decide)] at eq ⊢
    exact eq
  · unfold claim₃
    have eq := trace_statement key cp .third _ _ (by decide) (by decide) (by decide) res.result₂
    rw [data 237 (by decide)] at eq ⊢
    exact eq
  · unfold claim₄
    have eq := trace_statement key cp .fourth _ _ (by decide) (by decide) (by decide) res.result₃
    rw [data 318 (by decide)] at eq ⊢
    exact eq
  · unfold claim₅
    have eq := trace_statement key cp .fifth _ _ (by decide) (by decide) (by decide) res.result₄
    rw [data 412 (by decide)] at eq ⊢
    exact eq

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.links
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.results
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.statements
