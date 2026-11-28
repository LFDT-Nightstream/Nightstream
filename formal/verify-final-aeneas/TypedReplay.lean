import FreshWords
import CompressionEvents
import StatementEvents
import LayoutWidth

open Aeneas Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open Nightstream.TranscriptEvents
open neo_reductions.engines neo_reductions.engines.pi_ccs_joint_protocol
open lifecycle.bounded_depth.compression

namespace Nightstream.TypedReplay

def FromStatement (st : Statement) (claim : Claim) : Prop :=
  ∃ c blocks norm cells, Statement.impl.claim st = .ok c ∧ Statement.blocks st = .ok blocks ∧
    Statement.impl.norm st = .ok norm ∧
    neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok cells ∧
    cells.val.length = c.m_in.val ∧ claim = ClaimRows.asClaim c blocks norm cells

private theorem typedRows {source : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (accepted : ns_compress.layout source blocks = .ok (.Ok shape))
    {st : List Statement} {rows : List ClaimRows.Words}
    (enc : List.Forall₂ (fun s r => claim_words s = .ok r) st rows)
    (subset : st ⊆ source.val) :
    ∃ claims, List.Forall₂ FromStatement st claims ∧ rows.map (fun r => fields r.val) = claims.map Claim.words := by
  induction enc with
  | nil => exact ⟨[], .nil, rfl⟩
  | @cons s r ss rs h _ ih =>
    obtain ⟨c,b,n,cells,hc,hb,hn,hx,eq⟩ := ClaimRows.acceptedProtocolWords s r h
    obtain ⟨tail, sources, same⟩ := ih (fun _ mem => subset (List.mem_cons_of_mem _ mem))
    have width := LayoutWidth.cellWidths accepted s (subset (by simp)) c cells hc hx
    exact ⟨ClaimRows.asClaim c b n cells :: tail, .cons ⟨c,b,n,cells,hc,hb,hn,hx,width,rfl⟩ sources,
      congrArg₂ List.cons (eq width) same⟩

def sourceRun (input : List U64) (proof : pi_ccs_protocol.PiCcsProof) (out : List U64)
    (bytes : alloc.vec.Vec U8) (claims : List Claim) (p : Proof) : Run where
  fresh := fields input
  ccsRounds := proof.sumcheck_rounds.val.map FreshReplay.roundWords
  ccsOutput := fields out
  argument := CompressionEvents.proofMessages (bytes.val.map Frame.byteValue) claims p

def sourceSizes (run : Run) : Sizes where
  fresh := run.fresh.length
  rounds := run.ccsRounds.length
  roundWords := run.ccsRounds.head?.map List.length |>.getD 0
  output := run.ccsOutput.length

def sourceShape (claims : List Claim) (layout : layout.Layout) (tables : Usize) : Compression.Rust.Shape where
  claims := claims.map fun c => (c.cells.length, c.point.length / 2, c.evalA.length / 128)
  tables := tables.val
  spanVars := layout.table_witness_vars.val
  witnessVars := layout.witness_vars.val
  keyBlockVars := layout.key_vars.val - Compression.Rust.laneVars - Compression.Rust.rowVars

theorem plan {key : key.VerificationKey} {st : Slice Statement} {statementWords : List (List F)} {p : Proof}
    {children : alloc.vec.Vec U64} {profile : FoldProfile}
    (packed : transcript.byte_words p.witness_commitment.deref = .ok children)
    (prof : BoundedDepth.compression_profile children.deref = .ok profile)
    (prefixWords : StatementEvents.PrefixWords key st statementWords)
    {blocks : Usize} {layout : layout.Layout} (accepted : ns_compress.layout st blocks = .ok (.Ok layout))
    (input : List U64) (proof : pi_ccs_protocol.PiCcsProof) (out : List U64) (tables : Usize) :
    ∃ bytes claims, key.to_bytes = .ok bytes ∧ List.Forall₂ FromStatement st.val claims ∧
      let run := sourceRun input proof out bytes claims p
      FreshReplay.freshPlan profile.domain.val (input ++ profile.children.val) proof.sumcheck_rounds.val out ++
        (statementWords.map Operation.absorb ++ CompressionEvents.evaluationPlan p tables.val layout.table_witness_vars.val) =
        operations (pieces (sourceSizes run) (sourceShape claims layout tables) run) := by
  obtain ⟨bytes, rows, hb, hr, _, words⟩ := prefixWords
  obtain ⟨claims, sources, cs⟩ := typedRows accepted (ClaimRows.ordered _ _ hr) (fun _ mem => mem)
  obtain ⟨hd, hchildren, _⟩ := FreshReplay.profile_domain prof
  have hc := Frame.byteWords_eq _ _ packed
  let run := sourceRun input proof out bytes claims p
  refine ⟨bytes, claims, hb, sources, ?_⟩
  change _ = operations (pieces (sourceSizes run) (sourceShape claims layout tables) run)
  have front := FreshReplay.plan_eq_ccsPieces (sourceSizes run) run profile.domain.val
    (input ++ profile.children.val) proof.sumcheck_rounds.val out hd (by
      simp only [fields, List.map_append, hchildren]
      apply congrArg (fields input ++ ·)
      have lane : ReadCoin.fieldLane = Frame.wordValue := by funext x; rfl
      simpa only [run, sourceRun, CompressionEvents.proofMessages, alloc.vec.Vec.deref, Slice.from_val, lane] using hc) rfl (by simp [sourceSizes, run, sourceRun]) rfl
  have back := CompressionEvents.argumentOperations (sourceShape claims layout tables) (bytes.val.map Frame.byteValue) claims p
  rw [pieces, operations, List.flatMap_append]
  change _ = operations (ccsPieces (sourceSizes run) run) ++ operations (argumentPieces (sourceShape claims layout tables) run.argument)
  change operations (argumentPieces _ run.argument) = _ at back
  rw [front, back, words, cs]
  simp [List.map_map, sourceShape, Function.comp_def]

end Nightstream.TypedReplay
