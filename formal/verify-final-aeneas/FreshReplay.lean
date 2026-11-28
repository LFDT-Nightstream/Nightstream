import VerifyFinal
import CompressionDraws
import NightstreamFPrime.Export.BoundedDepth.CompressionSponge

open Aeneas Aeneas.Std Result ControlFlow Error nightstream CompressionTrace
set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section
open neo_reductions.engines neo_reductions.engines.pi_ccs_joint_protocol
open neo_reductions.engines.optimized_engine.verify
set_option autoImplicit false
namespace FreshReplay

abbrev F := neo_math.field.Fq
abbrev K := p3_field.extension.binomial_extension.BinomialExtensionField F F 2#usize
abbrev Input := neo_ccs.relations.CcsClaim neo_ajtai.types.Commitment F
abbrev Output := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment F K
abbrev Transcript := neo_transcript.poseidon2.Poseidon2Transcript

theorem accepted_trace (start finish : Transcript) (params : neo_params.NeoParams)
    (rows : neo_ccs.relations.CcsStructure F) (fresh : Slice Input) (running outputs : Slice Output)
    (proof : pi_ccs_protocol.PiCcsProof) (profile : FoldProfile)
    (accepted : optimized_verify_with_profile start params rows fresh running outputs proof profile =
      .ok (.Ok true, finish)) :
    ∃ trace, verify_with_trace start params rows fresh running outputs proof profile =
      .ok (.Ok (true, trace), finish) := by
  unfold optimized_verify_with_profile at accepted
  obtain ⟨⟨result, post⟩, run, accepted⟩ := returned accepted
  cases result with
  | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at accepted
  | Ok pair =>
    rcases pair with ⟨ok, trace⟩
    simp [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at accepted
    exact ⟨trace, accepted.1 ▸ accepted.2 ▸ run⟩

def UsedChallenges (start : Transcript) (params : neo_params.NeoParams) (rows : neo_ccs.relations.CcsStructure F)
    (fresh : Slice Input) (running outputs : Slice Output) (proof : pi_ccs_protocol.PiCcsProof) (profile : FoldProfile)
    (coins : pi_ccs_protocol.Challenges) (coordinates : List K) : Prop :=
  ∃ trace dims bound before prior initial point last checked after terminal,
    pi_ccs_joint.ProtocolTrace.Insts.CoreDefaultDefault.default = .ok trace ∧
    bind_and_sample_with_trace start trace params rows fresh running profile = .ok (.Ok (dims, coins), bound, before) ∧
    verifier_initial rows running dims coins = .ok (.Ok (prior, initial)) ∧
    verify_phase bound before dims initial proof.sumcheck_rounds.deref = .ok (.Ok (point, last), checked, after) ∧
    coordinates = point.val ∧ validate_outputs rows fresh running outputs point.deref dims = .ok (.Ok ()) ∧
    verifier_terminal rows params coins fresh.len running.len profile prior point.deref outputs = .ok (.Ok terminal)

theorem accepted_stages (start finish : Transcript) (params : neo_params.NeoParams)
    (rows : neo_ccs.relations.CcsStructure F) (fresh : Slice Input) (running outputs : Slice Output)
    (proof : pi_ccs_protocol.PiCcsProof) (profile : FoldProfile)
    (accepted : optimized_verify_with_profile start params rows fresh running outputs proof profile =
      .ok (.Ok true, finish)) :
    ∃ trace dims coins bound before initial point value checked after terminal digest finalTrace,
      bind_and_sample_with_trace start trace params rows fresh running profile = .ok (.Ok (dims, coins), bound, before) ∧
      verify_phase bound before dims initial (alloc.vec.Vec.deref proof.sumcheck_rounds) = .ok (.Ok (point, value), checked, after) ∧
      absorb_outputs checked { after with terminal_components := terminal } outputs dims = .ok (.Ok digest, finish, finalTrace) ∧
      UsedChallenges start params rows fresh running outputs proof profile coins point.val := by
  obtain ⟨finalTrace, h⟩ := accepted_trace _ _ _ _ _ _ _ _ _ accepted
  unfold verify_with_trace at h
  obtain ⟨trace, hdefault, h⟩ := returned h
  obtain ⟨⟨r, bound, before⟩, hb, h⟩ := returned h
  cases r
  case Err e => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok dp =>
    simp [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at h
  rcases dp with ⟨dims, coins⟩
  obtain ⟨ri, hi, h⟩ := returned h
  cases ri
  case Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok pi =>
    simp [Std.bind_ok] at h
  rcases pi with ⟨prior, initial⟩
  obtain ⟨⟨rr, checked, after⟩, hr, h⟩ := returned h
  cases rr
  case Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok pv =>
    simp [Std.bind_ok] at h
  rcases pv with ⟨point, value⟩
  obtain ⟨rv, hv, h⟩ := returned h
  cases rv
  case Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  simp [Std.bind_ok] at h
  obtain ⟨rt, ht, h⟩ := returned h
  cases rt
  case Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok terminal =>
    simp [Std.bind_ok] at h
  obtain ⟨⟨ro, post, written⟩, ho, h⟩ := returned h
  cases ro
  case Err e => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok digest =>
    simp [Std.bind_ok] at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨⟨bad, _⟩, _, h⟩ := returned h
  cases bad
  · obtain ⟨_, _, h⟩ := returned h
    have equal : post = finish := congrArg Prod.snd (Result.ok.injEq.mp h)
    exact ⟨trace, dims, coins, bound, before, initial, point, value, checked, after, terminal, digest, written, hb, hr, equal ▸ ho,
      trace, dims, bound, before, prior, initial, point, value, checked, after, terminal, hdefault, hb, hi, hr, rfl, hv, ht⟩
  · obtain ⟨_, _, h⟩ := returned h
    cases Result.ok.injEq.mp h

private theorem roundFieldsLoop (xs : Slice K) (p : alloc.vec.Vec U64) (i : Usize) (out : alloc.vec.Vec U64)
    (h : round_fields_loop xs p i = .ok out) :
    out.val = p.val ++ (xs.val.drop i.val).flatMap (fun x => x.value.val) := by
  unfold round_fields_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold round_fields_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < xs.val.length at guard
    obtain ⟨x, index, body⟩ := returned body
    have idx := Slice.index_usize_spec xs i guard
    rw [index] at idx
    have xEq : x = xs.val[i.val] := by simpa only [WP.spec_ok] using idx
    have sz := x.value.property
    obtain ⟨a, coeff, body⟩ := returned body
    simp [neo_math.field.coefficients, Std.Array.index_usize, sz] at coeff
    subst a
    simp [Std.Array.index_usize, lift] at body
    obtain ⟨p', hp, body⟩ := returned body
    obtain ⟨p'', hp', body⟩ := returned body
    cases Result.ok.injEq.mp body
    have iNext : (i.wrapping_add 1#usize).val = i.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have lim := xs.property
        change i.val + 1 < UScalar.size .Usize
        have := UScalar.hSize xs.len
        change xs.val.length < _ at this
        omega
    have ih := roundFieldsLoop xs p'' (i.wrapping_add 1#usize) out tail
    rw [ih, pushValue hp', pushValue hp, iNext, List.drop_eq_getElem_cons guard, ← xEq]
    simp [List.flatMap_cons]
    have xv : x.value.val = [x.value.val[0], x.value.val[1]] := by
      apply List.ext_getElem (by simp)
      intro n valid _
      have two : n < 2 := by simpa using valid
      interval_cases n <;> rfl
    exact congrArg (· ++ _) xv.symm
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬i.val < xs.val.length at guard
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt guard)]
termination_by xs.val.length - i.val
decreasing_by omega


theorem fields_of_round (xs : Slice K) (words : alloc.vec.Vec F) (h : round_fields xs = .ok words) :
    words.val = xs.val.flatMap (fun x => x.value.val) := by
  unfold round_fields at h
  simp only [lift, Std.bind_ok] at h
  simpa [alloc.vec.Vec.with_capacity] using roundFieldsLoop xs _ _ words h

open Nightstream.DrawLoops

theorem coin {start finish : Transcript} {before after : pi_ccs_joint.ProtocolTrace} {value : K}
    {tag : U64} {index : Option Usize} (success : read_coin start before tag index = .ok (value, finish, after)) :
    ExpectedDraw start value finish := by
  unfold read_coin at success
  obtain ⟨⟨c, post⟩, hc, success⟩ := returned success
  obtain ⟨v, hv, success⟩ := returned success
  obtain ⟨_, _, success⟩ := returned success
  have result : v = value ∧ post = finish := by
    split at success
    · repeat' obtain ⟨_, _, success⟩ := returned success
      exact ⟨congrArg Prod.fst (Result.ok.injEq.mp success), congrArg (fun x => x.2.1) (Result.ok.injEq.mp success)⟩
    · exact ⟨congrArg Prod.fst (Result.ok.injEq.mp success), congrArg (fun x => x.2.1) (Result.ok.injEq.mp success)⟩
  rcases result with ⟨rfl, rfl⟩
  apply expectedDraw
  simp [ns_compress.transcript.challenge, hc, hv, Std.bind_ok]

private theorem sampleLoop (t : Transcript) (trace : pi_ccs_joint.ProtocolTrace) (count : Usize)
    (p out : alloc.vec.Vec K) (finish : Transcript) (after : pi_ccs_joint.ProtocolTrace)
    (bound : p.val.length ≤ count.val)
    (h : sample_alpha_loop t trace count p = .ok (out, finish, after)) :
    ∃ xs, out.val = p.val ++ xs ∧ xs.length = count.val - p.val.length ∧ Draws t xs finish := by
  unfold sample_alpha_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold sample_alpha_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨⟨x, post, nextTrace⟩, read, body⟩ := returned body
    obtain ⟨p', push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have more := pushValue push
    have length : p'.val.length = p.val.length + 1 := by simp [more]
    change p.val.length < count.val at guard
    obtain ⟨xs, hv, hl, draws⟩ := sampleLoop post nextTrace count p' out finish after (by omega) tail
    exact ⟨x :: xs, by simp [hv, more], by simp; omega, .cons (coin read) draws⟩
  next guard =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬p.val.length < count.val at guard
    exact ⟨[], by simp, by simp; omega, .nil _⟩
termination_by count.val - p.val.length

theorem alpha (start finish : Transcript) (before after : pi_ccs_joint.ProtocolTrace) (count : Usize)
    (point : alloc.vec.Vec K) (h : sample_alpha start before count = .ok (point, finish, after)) :
    point.val.length = count.val ∧ Draws start point.val finish := by
  obtain ⟨xs, same, len, draws⟩ := sampleLoop start before count (alloc.vec.Vec.with_capacity K count) point finish after (Nat.zero_le _) h
  simp [alloc.vec.Vec.with_capacity] at same len
  exact same ▸ ⟨len, draws⟩

theorem append_absorb {t post : Transcript} {before after : pi_ccs_joint.ProtocolTrace}
    {words : alloc.vec.Vec F} (h : append t before words = .ok (post, after)) :
    t.absorb_v1_2 words.deref = .ok post := by
  unfold append at h
  obtain ⟨t', ha, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  have same : t' = post := congrArg Prod.fst (Result.ok.injEq.mp h)
  exact same ▸ ha

inductive RoundReads : Transcript → List (alloc.vec.Vec K) → List K → Transcript → Prop where
  | nil (t) : RoundReads t [] [] t
  | cons {t absorbed post finish coeffs rest x xs words} :
      words.val = coeffs.val.flatMap (fun k => k.value.val) →
      t.absorb_v1_2 words = .ok absorbed → ExpectedDraw absorbed x post →
      RoundReads post rest xs finish → RoundReads t (coeffs :: rest) (x :: xs) finish

private theorem verifyLoop (t finish : Transcript) (before after : pi_ccs_joint.ProtocolTrace)
    (rounds : Slice (alloc.vec.Vec K)) (claim last : K) (p out : alloc.vec.Vec K)
    (h : verify_phase_loop t before.events before.alpha before.gamma before.pre_sumcheck_state before.initial_claim
      before.rounds before.round_challenges before.round_states before.round_claims before.terminal_claim
      before.terminal_components before.outgoing_state before.final_digest rounds claim p =
      .ok (.Ok (out,last), finish, after.events, after.alpha, after.gamma, after.pre_sumcheck_state, after.initial_claim,
        after.rounds, after.round_challenges, after.round_states, after.round_claims, after.terminal_claim,
        after.terminal_components, after.outgoing_state, after.final_digest)) :
    ∃ xs, out.val = p.val ++ xs ∧ RoundReads t (rounds.val.drop p.val.length) xs finish := by
  unfold verify_phase_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold verify_phase_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change p.val.length < rounds.val.length at guard
    obtain ⟨coeffs, indexed, body⟩ := returned body
    have idx := Slice.index_usize_spec rounds p.len guard
    rw [indexed, WP.spec_ok] at idx
    obtain ⟨r, hr, body⟩ := returned body
    cases r
    case Err err =>
      simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Std.bind_ok, Bind.bind] at body
      cases body
      cases Result.ok.injEq.mp tail
    simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at body
    obtain ⟨words, hw, body⟩ := returned body
    obtain ⟨⟨absorbed, traced⟩, ha, body⟩ := returned body
    obtain ⟨tag, _, body⟩ := returned body
    obtain ⟨⟨x, post, nextTrace⟩, hc, body⟩ := returned body
    obtain ⟨claim', _, body⟩ := returned body
    obtain ⟨p', hp, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨states, _, body⟩ := returned body
    obtain ⟨claims, _, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have more := pushValue hp
    have length : p'.val.length = p.val.length + 1 := by simp [more]
    obtain ⟨xs, same, tailRead⟩ := verifyLoop post finish {nextTrace with round_states := states, round_claims := claims}
      after rounds claim' last p' out tail
    rw [length] at tailRead
    refine ⟨x :: xs, by simp [same, more], ?_⟩
    change coeffs = rounds.val[p.val.length] at idx
    rw [List.drop_eq_getElem_cons guard, ← idx]
    exact .cons (words := words.deref) (by simpa [alloc.vec.Vec.deref] using fields_of_round coeffs.deref words hw) (append_absorb ha) (coin hc) tailRead
  next guard =>
    obtain ⟨r, _, body⟩ := returned body
    obtain ⟨cs, _, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have eq := Result.ok.injEq.mp tail
    have points : p = out := by simpa using congrArg (fun z => z.1) eq |> core.result.Result.Ok.inj |> congrArg Prod.fst
    have states : t = finish := congrArg (fun z => z.2.1) eq
    change ¬ p.val.length < rounds.val.length at guard
    rw [List.drop_eq_nil_of_le (Nat.le_of_not_gt guard)]
    exact ⟨[], by simp [points], states ▸ .nil _⟩
termination_by rounds.val.length - p.val.length

theorem round_reads (t finish : Transcript) (before after : pi_ccs_joint.ProtocolTrace)
    (dims : pi_ccs_joint.JointDims) (rounds : Slice (alloc.vec.Vec K)) (claim last : K) (out : alloc.vec.Vec K)
    (h : verify_phase t before dims claim rounds = .ok (.Ok (out, last), finish, after)) :
    RoundReads t rounds.val out.val finish := by
  unfold verify_phase at h
  obtain ⟨r, _, h⟩ := returned h
  cases r
  case Err err =>
    simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Std.bind_ok, Bind.bind] at h
  simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at h
  obtain ⟨⟨res, t', ev, a, g, pre, ic, rs, rc, rstates, rclaims, tc, comps, outgoing, digest⟩, hloop, h⟩ := returned h
  cases Result.ok.injEq.mp h
  obtain ⟨xs, same, hr⟩ := verifyLoop t finish {before with initial_claim := claim} ⟨ev,a,g,pre,ic,rs,rc,rstates,rclaims,tc,comps,outgoing,digest⟩ rounds claim last
    (alloc.vec.Vec.with_capacity K dims.variables) out hloop
  simpa [alloc.vec.Vec.with_capacity] using same ▸ hr

end FreshReplay
