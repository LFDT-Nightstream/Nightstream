import InitialReplay
import FreshEvents
import FreshWords
import FreshClaimBinding
import PriorDigest
import TypedReplay
import CompressionEvents
import PublicTrace
import IdealOpeningValues
import SumcheckGame
import ClaimedSumReplay
import StartingShape
import TerminalBounds
import TerminalProfile
import TerminalAcceptance
import TerminalClosedIdeal
import TerminalStatements

open Aeneas Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open Nightstream Nightstream.TranscriptEvents CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open lifecycle.bounded_depth.compression.BoundedDepth
open neo_reductions.engines neo_reductions.engines.pi_ccs_joint_protocol

open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (observe)
open scoped NightstreamFPrime.Spec.Compression.Production

namespace RecursiveTrace

def ConstructedBounds (self : BoundedDepth) (slots : List (ClaimRows.CE × U64)) (shape : layout.Layout) : Prop :=
  ∀ (c : circuit.Circuit) engine bits (v : circuit.Verifier),
    circuit.Circuit.verifier c engine bits = .ok (.Ok v) → v.lifecycle = self →
    ∀ size : shape.cells.val.length = slots.length + 1,
      TerminalClosed.ProductionBounds shape size (fun i => (slots.get i).2.val)

def Replayed (self : BoundedDepth) (slots : List (ClaimRows.CE × U64)) (key : key.VerificationKey) (st : Slice Statement) (p : Proof)
    (params : neo_params.NeoParams) (rows : neo_ccs.relations.CcsStructure F)
    (fresh : Slice FreshReplay.Input) (running outputs : Slice FreshReplay.Output)
    (proof : pi_ccs_protocol.PiCcsProof) (profile : FoldProfile) (post finish : Transcript) : Prop :=
  ∃ first digest coins point statementWords blocks shape tables e sessionBytes parameters akita openings,
    fresh.val.head? = some first ∧ neo_transcript.prior_digest_v1_2 first.x.deref = .ok digest ∧
    FreshReplay.UsedChallenges SpongeAbsorb.zero params rows fresh running outputs proof profile coins point ∧
    StatementEvents.PrefixWords key st statementWords ∧
    key.blocks = .ok blocks ∧ ns_compress.layout st blocks = .ok (.Ok shape) ∧ ns_compress.statement_tables Statement.Insts.Ns_compressCheckClaim st = .ok tables ∧
    verifier.read_evaluations post key st p shape = .ok (.Ok e, finish) ∧
    (∃ startTime durations, e.check startTime shape st p = .ok (.Ok durations)) ∧
    TerminalReplay.Checked slots e shape st p ∧
    shape.cells.val.map (fun c => c.table.isSome) = List.replicate slots.length true ++ [false] ∧
    EvaluationTrace post finish key st p shape e ∧ SumcheckGame.Both st p shape e ∧
    transcript.session finish SESSION = .ok sessionBytes ∧ shape.shape = .ok parameters ∧
    ns_compress.key.VerificationKey.impl.akita key parameters = .ok (.Ok akita) ∧
    ns_compress.akita.verifier.opening_requests key p e.key_point e.row_point.to_slice e.rho shape = .ok openings ∧
    IdealRow e ∧ CheckedRequests key p e shape openings ∧
    (∀ (keyTable : ℕ → K) (W V : ℕ → NightstreamFPrime.Spec.F),
      IdealOpeningValues.Matches (openings.val.map observe)
        [keyTable, (algebraMap NightstreamFPrime.Spec.F K) ∘ W, (algebraMap NightstreamFPrime.Spec.F K) ∘ V] ↔
      IdealOpeningValues.SourceEquations p e shape keyTable W V) ∧
    ns_compress.akita.verifier.Verifier.verify akita openings p.opening.deref sessionBytes.deref = .ok (.Ok ()) ∧
    let base := (FreshReplay.Prior.words first.x.val).map PoseidonReplay.word ++ fresh.val.flatMap FreshReplay.inputWords
    let input := base ++ profile.children.val
    let output := outputs.val.flatMap FreshReplay.outputWords
    let rounds := proof.sumcheck_rounds.val
    let front := FreshReplay.events profile.domain.val input coins rounds point output
    let back := statementWords.map Operation.absorb ++ CompressionEvents.evaluationEvents p e
    TranscriptEvents.Steps SpongeAbsorb.zero front post ∧ TranscriptEvents.Steps post back finish ∧
    replay NightstreamFPrime.Lifecycle.Transcript.initialState 0
      (FreshReplay.freshPlan profile.domain.val input rounds output ++
        (statementWords.map Operation.absorb ++ CompressionEvents.evaluationPlan p tables.val shape.table_witness_vars.val)) =
      front ++ back ∧
    ∃ bytes claims, key.to_bytes = .ok bytes ∧ List.Forall₂ TypedReplay.FromStatement st.val claims ∧
      TerminalLayout.SameCells shape claims ∧ ClaimedSumReplay.IdealStart st slots claims p shape e ∧
      TerminalClosed.TypedPart st slots claims p shape e ∧
      (∀ c engine bits (v : circuit.Verifier), circuit.Circuit.verifier c engine bits = .ok (.Ok v) →
        v.lifecycle = self → TerminalReplay.AtPoint slots st claims p shape e) ∧
      let run := TypedReplay.sourceRun base proof output bytes claims p
      checkTrace (TypedReplay.sourceSizes run) (TypedReplay.sourceShape claims shape tables) run (front ++ back) = true

private theorem replayed_of_success {post finish : Transcript} {params rows fresh running outputs proof profile}
    {key : key.VerificationKey} {st : Slice Statement} {p : Proof}
    {children : alloc.vec.Vec U64}
    {slots : List (ClaimRows.CE × U64)} {freshOutput : ClaimRows.CE}
    {self : BoundedDepth}
    (bounds : ∀ {blocks shape}, ns_compress.layout st blocks = .ok (.Ok shape) → ConstructedBounds self slots shape)
    (shapeSource : StartingShape.SourceRows st slots freshOutput)
    (packed : transcript.byte_words p.witness_commitment.deref = .ok children)
    (prof : BoundedDepth.compression_profile children.deref = .ok profile)
    (h : optimized_engine.verify.optimized_verify_with_profile SpongeAbsorb.zero params rows fresh running outputs proof profile =
      .ok (.Ok true, post)) (accepted : AcceptedOpenings post finish key st p) :
    Replayed self slots key st p params rows fresh running outputs proof profile post finish := by
  obtain ⟨zero, dims, coins, point, input, output, hz, hi, ho, _, _, used, front, frontPlan⟩ := FreshReplay.accepted_plan h
  rw [SpongeAbsorb.new_zero] at hz
  cases Result.ok.injEq.mp hz
  obtain ⟨first, digest, head, hd, hi⟩ := FreshReplay.statement_words _ _ _ _ hi
  have decoded := FreshReplay.Prior.digest_words _ _ hd
  simp only [alloc.vec.Vec.deref, Slice.from_val] at decoded
  rw [decoded] at hi
  have ho := FreshReplay.output_words _ _ _ ho
  obtain ⟨blocks, shape, e, sessionBytes, parameters, akita, openings,
    hb, hl, readOk, trace, terminalCheck, hs, hp, hv, hr, row, checked, ha⟩ := accepted
  obtain ⟨startTime, durations, guarded⟩ := terminalCheck
  obtain ⟨statementWords, prefixWords, back⟩ := CompressionEvents.evaluations
    (fun s t => StatementEvents.statementPrefix s t key st) trace
  obtain ⟨tables, ht, backPlan⟩ := CompressionEvents.eraseEvaluations trace
  refine ⟨first, digest, coins, point, statementWords, blocks, shape, tables, e, sessionBytes, parameters, akita, openings,
    head, hd, used, prefixWords, hb, hl, ht, readOk, ⟨startTime, durations, guarded⟩, TerminalReplay.of_read hl shapeSource trace row guarded, TerminalLayout.slotTags hl shapeSource, trace, SumcheckGame.of_read readOk, hs, hp, hv, hr, row, checked, IdealOpeningValues.checkedRequests_iff checked, ha, ?_⟩
  dsimp only
  rw [← hi, ← ho]
  refine ⟨front, back, ?_⟩
  have replayed := initial_replay (TranscriptEvents.append front back)
  have prefixPlan : (statementWords.map (Operation.absorb (Coin := NightstreamFPrime.Spec.K))).map erase =
      statementWords.map (Operation.absorb (Coin := Unit)) := by
    simp [List.map_map, Function.comp_def, erase]
  rw [List.map_append, List.map_append, frontPlan, prefixPlan, backPlan] at replayed
  refine ⟨replayed, ?_⟩
  let base := (FreshReplay.Prior.words first.x.val).map PoseidonReplay.word ++ fresh.val.flatMap FreshReplay.inputWords
  obtain ⟨bytes, claims, hb, sources, plan⟩ := TypedReplay.plan packed prof prefixWords hl
    base proof output.val tables
  obtain ⟨o, size, dims, _⟩ := TerminalReplay.of_read hl shapeSource trace row guarded
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _,
  _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, n, count, xi, lam, beta⟩ := trace
  have num := shapeSource.tables _ count
  have initial := ClaimedSumReplay.of_typed hl shapeSource.size shapeSource.dimensions
    sources (xi.trans num) (lam.trans num) beta (SumcheckGame.of_read readOk)
  have tags := TerminalLayout.slotTags hl shapeSource
  have closed := TerminalClosed.of_typed initial o size dims tags
  refine ⟨bytes, claims, hb, sources, TerminalLayout.typed hl sources, initial, closed,
    fun c engine bits v setup same => TerminalReplay.atPoint closed row tags (bounds hl c engine bits v setup same), ?_⟩
  apply decide_eq_true
  have inputEq : input.val = base ++ profile.children.val := hi
  rw [inputEq, plan] at replayed
  rw [inputEq]
  exact replayed.symm

def ReplayedSteps (self : BoundedDepth) (key : key.VerificationKey) (iteration : U64)
    (z0 current : Array F 4#usize) (steps : lifecycle.bounded_depth.compression.Steps) : Prop :=
  ∃ slots fresh output params rows input running out profile words statements post finish,
    final_slots self iteration steps = .ok (.Ok slots) ∧
    final_fresh_claims self key iteration z0 current steps slots.deref = .ok (.Ok (fresh, output)) ∧
    FreshClaimBinding.Bound self key iteration z0 current steps slots.deref fresh output ∧
    UsesRelation self steps.pc params rows ∧
    (input : Slice FreshReplay.Input).val = [fresh] ∧ (running : Slice FreshReplay.Output).val = [] ∧
    (out : Slice FreshReplay.Output).val = [output] ∧
    transcript.byte_words steps.argument.witness_commitment.deref = .ok words ∧
    compression_profile words.deref = .ok profile ∧ fields profile.domain.val = ccsDomain ∧
    profile.children = words.deref ∧ profile.norm = .Fresh ∧
    fields profile.children.val = CompressionEvents.commitmentWords steps.argument.witness_commitment ∧
    compression_statements self steps.pc slots.deref output = .ok statements ∧
    optimized_engine.verify.optimized_verify_with_profile SpongeAbsorb.zero params rows input running out steps.pi_ccs profile = .ok (.Ok true, post) ∧
    TerminalStatements.Rows self steps.pc slots.deref output statements ∧
    slots.val = steps.slots.val ∧ StartingShape.SourceRows statements.deref slots.val output ∧
    Replayed self slots.val key statements.deref steps.argument params rows input running out steps.pi_ccs profile post finish

theorem acceptedBounds {self : BoundedDepth} {iteration steps slots fresh statements blocks shape}
    (hs : final_slots self iteration steps = .ok (.Ok slots))
    (built : TerminalStatements.Rows self steps.pc slots.deref fresh statements)
    (hl : ns_compress.layout statements.deref blocks = .ok (.Ok shape)) : ConstructedBounds self slots.val shape := by
  intro c engine bits vk setup same size
  have listEq : slots.deref.val = slots.val := by simp only [alloc.vec.Vec.deref, Slice.from_val]
  have cap : ∀ slot ∈ slots.deref.val, slot.2.val ≤ 64 := by
    rw [listEq]
    exact fun slot mem => ((FinalClaimDimensions.slots hs).2 slot mem).2
  have all (sz : shape.cells.val.length = slots.deref.val.length + 1) :
      TerminalClosed.ProductionBounds shape sz (fun j => (slots.deref.val.get j).2.val) := by
    apply TerminalClosed.productionBounds built hl sz
    intro j b read
    rw [← same] at read
    exact TerminalProfile.accumulator_bound setup (cap _ (List.get_mem _ _)) read
  rw [listEq] at all
  exact all size

theorem public_verify_final_replay (v : circuit.Verifier) (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof)
    (accepted : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ())) :
    proof.iteration = caller.iteration ∧ proof.z0 = caller.z0 ∧ proof.current = caller.current ∧
    caller.iteration < neo_params.nightstream_p64_k14.Q ∧
    match proof.steps with
    | none => caller.iteration = 0#u64 ∧ caller.current = caller.z0
    | some steps => ReplayedSteps v.lifecycle key caller.iteration caller.z0 caller.current steps := by
  obtain ⟨hi, hz, hc, hq, calls⟩ := public_verify_final_openings _ _ _ _ accepted
  refine ⟨hi, hz, hc, hq, ?_⟩
  cases branch : proof.steps with
  | none => rw [branch] at calls; exact calls
  | some s =>
    rw [branch] at calls
    obtain ⟨slots, fresh, output, initial, post, params, rows, input, empty, out, profile, words, statements, finish,
      hs, hf, hzero, relationUsed, hin, hempty, hout, hw, hprof, hcheck, hst, hopen⟩ := calls
    obtain ⟨domain, children, norm⟩ := FreshReplay.profile_domain hprof
    have packed : fields profile.children.val = CompressionEvents.commitmentWords s.argument.witness_commitment := by
      rw [children]
      have same : Frame.wordValue = ReadCoin.fieldLane := rfl
      simpa only [alloc.vec.Vec.deref, Slice.from_val, fields, CompressionEvents.commitmentWords, same]
        using Frame.byteWords_eq _ _ hw
    rw [SpongeAbsorb.new_zero] at hzero
    cases Result.ok.injEq.mp hzero
    obtain ⟨slotIds, shapeSource⟩ := StartingShape.source_rows hs hf hst
    have built := TerminalStatements.of_source hst
    exact ⟨slots, fresh, output, params, rows, input, empty, out, profile, words, statements, post, finish, hs, hf,
      FreshClaimBinding.final_fresh_claims _ _ _ _ _ _ _ _ _ hf, relationUsed, hin, hempty, hout,
      hw, hprof, domain, children, norm, packed, hst, hcheck, built, slotIds, shapeSource, replayed_of_success (acceptedBounds hs built) shapeSource hw hprof hcheck hopen⟩

end RecursiveTrace

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let base ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_openings
  let setup ← liftCoreM <| collectAxioms ``circuit.Circuit.verifier
  let extra := deps.toList.filter fun n => !base.contains n && !setup.contains n
  unless extra.isEmpty do
    throwError m!"Unexpected assumptions in public_verify_final_replay: {extra}"
