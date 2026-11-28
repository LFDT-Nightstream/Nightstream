import TranscriptEvents
import FreshReplay

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open neo_reductions.engines neo_reductions.engines.pi_ccs_joint_protocol
open neo_reductions.engines.optimized_engine.verify
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open Nightstream.TranscriptEvents Nightstream.DrawLoops
set_option autoImplicit false
namespace FreshReplay
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge

def draws (coins : List K) : List Event :=
  coins.map fun x => .draw (decodeNative x)

def roundEvents (rounds : List (alloc.vec.Vec K)) (coins : List K) : List Event :=
  (rounds.zip coins).flatMap fun (r,x) => [.absorb (fields (r.val.flatMap (fun c => c.value.val))), .draw (decodeNative x)]

private theorem drawStep {s post finish : Transcript} {x : K} {rest : List Event}
    (draw : ExpectedDraw s x post) (tail : Steps post rest finish) :
    Steps s (.draw (decodeNative x) :: rest) finish := by
  obtain ⟨coin, read, _⟩ := rawChallenge _ _ _ draw.1
  exact .draw read (draw.2 ▸ Nightstream.ReadCoin.returned_coin_eq_readK _ _ _ read) tail

theorem drawSteps {s finish : Transcript} {xs : List K} (run : Draws s xs finish) :
    Steps s (draws xs) finish := by
  induction run with
  | nil => exact .nil _
  | cons draw _ ih => exact drawStep draw ih

theorem roundSteps {s finish : Transcript} {rs : List (alloc.vec.Vec K)} {xs : List K}
    (run : RoundReads s rs xs finish) :
    Steps s (roundEvents rs xs) finish := by
  induction run with
  | nil => exact .nil _
  | cons hw ha draw _ ih => simpa [roundEvents, hw] using Steps.absorb ha (drawStep draw ih)

theorem bind_events {start bound : Transcript} {params : neo_params.NeoParams}
    {rows : neo_ccs.relations.CcsStructure F} {fresh : Slice Input} {running : Slice Output}
    {profile : FoldProfile} {before after : pi_ccs_joint.ProtocolTrace} {dims : pi_ccs_joint.JointDims}
    {coins : pi_ccs_protocol.Challenges}
    (h : bind_and_sample_with_trace start before params rows fresh running profile = .ok (.Ok (dims, coins), bound, after)) :
    ∃ zero words, neo_transcript.poseidon2.Poseidon2Transcript.new_v1_2 = .ok zero ∧
      statement_fields params fresh profile.children = .ok (.Ok words) ∧ coins.alpha.val.length = dims.variables.val ∧
      Steps zero (.absorb (fields profile.domain.val) :: .absorb (fields words.val) ::
        (draws coins.alpha.val ++ [.draw (decodeNative coins.gamma)])) bound := by
  unfold bind_and_sample_with_trace at h
  obtain ⟨r, hr, h⟩ := returned h
  cases r
  case Err err => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Std.bind_ok, Bind.bind] at h
  simp only [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok, lift] at h
  obtain ⟨zero, hz, h⟩ := returned h
  obtain ⟨dom, hd, h⟩ := returned h
  obtain ⟨⟨s1, tr1⟩, h1, h⟩ := returned h
  obtain ⟨rw, hwords, h⟩ := returned h
  cases rw
  case Err err => simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok words => simp [Std.bind_ok] at h
  obtain ⟨⟨s2, tr2⟩, h2, h⟩ := returned h
  obtain ⟨⟨alphaPoint, s3, tr3⟩, ha, h⟩ := returned h
  obtain ⟨tag, _, h⟩ := returned h
  obtain ⟨⟨g, s4, tr4⟩, hg, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  simp [pi_ccs_protocol.Challenges.new] at h
  obtain ⟨rfl,rfl,rfl,rfl⟩ := h
  have copied := alloc.slice.Slice.to_vec_spec neo_math.field.Fq.Insts.CoreCloneClone profile.domain.to_slice (by intros; rfl)
  rw [hd, WP.spec_ok] at copied
  have domEq : dom.deref.val = profile.domain.val := by simpa [alloc.vec.Vec.deref, Array.to_slice, alloc.vec.Vec.val] using congrArg Slice.val copied.symm
  have wordsEq : words.deref.val = words.val := by simp [alloc.vec.Vec.deref]
  obtain ⟨length, reads⟩ := alpha _ _ _ _ _ _ ha
  refine ⟨zero, words, hz, hwords, length, ?_⟩
  rw [← domEq, ← wordsEq]
  exact .absorb (append_absorb h1) (.absorb (append_absorb h2) (Nightstream.TranscriptEvents.append (drawSteps reads) (drawStep (coin hg) (.nil _))))

theorem output_events {checked finish : Transcript} {before after : pi_ccs_joint.ProtocolTrace} {outputs : Slice Output}
    {dims : pi_ccs_joint.JointDims} {digest : Aeneas.Std.Array U8 32#usize}
    (h : absorb_outputs checked before outputs dims = .ok (.Ok digest, finish, after)) :
    ∃ words, output_message_fields outputs dims = .ok (.Ok words) ∧
      Steps checked [.absorb (fields words.val)] finish := by
  unfold absorb_outputs at h
  obtain ⟨r, hw, h⟩ := returned h
  cases r
  case Err err => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  case' Ok words => simp [core.result.Result.Insts.CoreOpsTry.branch, Std.bind_ok] at h
  obtain ⟨⟨post, tr⟩, ha, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨_, _, h⟩ := returned h
  have eq : post = finish := congrArg (fun z => z.2.1) (Result.ok.injEq.mp h)
  refine ⟨words, hw, ?_⟩
  have he := Steps.absorb (append_absorb ha) (.nil _)
  simpa [alloc.vec.Vec.deref, eq] using he

def events (domain statement : List F) (coins : pi_ccs_protocol.Challenges)
    (rounds : List (alloc.vec.Vec K)) (point : List K) (output : List F) : List Event :=
  (.absorb (fields domain) :: .absorb (fields statement) :: (draws coins.alpha.val ++ [.draw (decodeNative coins.gamma)])) ++
    roundEvents rounds point ++ [.absorb (fields output)]

theorem profile_domain {commitment : Slice F} {profile : FoldProfile}
    (h : lifecycle.bounded_depth.compression.BoundedDepth.compression_profile commitment = .ok profile) :
    fields profile.domain.val = ccsDomain ∧ profile.children = commitment ∧ profile.norm = .Fresh := by
  unfold lifecycle.bounded_depth.compression.BoundedDepth.compression_profile at h
  cases Result.ok.injEq.mp h
  exact ⟨rfl, rfl, rfl⟩

private theorem roundCount {start finish : Transcript} {before after : pi_ccs_joint.ProtocolTrace}
    {dims : pi_ccs_joint.JointDims} {rounds : Slice (alloc.vec.Vec K)} {claim last : K} {point : alloc.vec.Vec K}
    (h : verify_phase start before dims claim rounds = .ok (.Ok (point,last),finish,after)) :
    rounds.val.length = dims.variables.val := by
  unfold verify_phase at h
  obtain ⟨r, hs, h⟩ := returned h
  cases r
  case Err e =>
    simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, Std.bind_ok] at h
  unfold check_round_shape at hs
  dsimp only at hs
  split at hs
  next guard =>
    obtain ⟨_, _, hs⟩ := returned hs
    cases Result.ok.injEq.mp hs
  next guard =>
    simpa using guard

private theorem draw_erase (xs : List K) :
    (draws xs).map erase = List.replicate xs.length (.draw ()) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [draws, erase, List.replicate_succ, ← ih] at *

def roundWords (round : alloc.vec.Vec K) := fields (round.val.flatMap (fun x => x.value.val))

private theorem round_erase {start finish : Transcript} {rs : List (alloc.vec.Vec K)} {xs : List K}
    (checked : RoundReads start rs xs finish) :
    xs.length = rs.length ∧ (roundEvents rs xs).map erase =
      rs.flatMap fun r => [.absorb (roundWords r), .draw ()] := by
  induction checked with
  | nil => exact ⟨rfl,rfl⟩
  | cons hw call draw tail ih =>
    refine ⟨congrArg Nat.succ ih.1, ?_⟩
    change _ :: _ :: (roundEvents _ _).map erase = _ :: _ :: _
    rw [ih.2]
    rfl


def freshPlan (domain statement : List F) (rounds : List (alloc.vec.Vec K)) (output : List F) : List (Operation Unit) :=
  [.absorb (fields domain), .absorb (fields statement)] ++ List.replicate (rounds.length + 1) (.draw ()) ++
    (rounds.flatMap fun r => [.absorb (roundWords r), .draw ()]) ++ [.absorb (fields output)]

theorem accepted_plan {start finish : Transcript} {params : neo_params.NeoParams} {rows : neo_ccs.relations.CcsStructure F}
    {fresh : Slice Input} {running outputs : Slice Output} {proof : pi_ccs_protocol.PiCcsProof} {profile : FoldProfile}
    (h : optimized_verify_with_profile start params rows fresh running outputs proof profile = .ok (.Ok true, finish)) :
    ∃ zero dims coins point input output,
      neo_transcript.poseidon2.Poseidon2Transcript.new_v1_2 = .ok zero ∧
      statement_fields params fresh profile.children = .ok (.Ok input) ∧ output_message_fields outputs dims = .ok (.Ok output) ∧
      coins.alpha.val.length = proof.sumcheck_rounds.val.length ∧ point.length = proof.sumcheck_rounds.val.length ∧
      UsedChallenges start params rows fresh running outputs proof profile coins point ∧
      Steps zero (events profile.domain.val input.val coins proof.sumcheck_rounds.val point output.val) finish ∧
      (events profile.domain.val input.val coins proof.sumcheck_rounds.val point output.val).map erase =
        freshPlan profile.domain.val input.val proof.sumcheck_rounds.val output.val := by
  obtain ⟨before, dims, coins, bound, tr1, initial, point, last, checked, tr2, term, digest, tr3, hb, hr, ho, used⟩ := accepted_stages _ _ _ _ _ _ _ _ _ h
  obtain ⟨zero, input, hz, hi, alen, hp⟩ := bind_events hb
  obtain ⟨output, hout, hs⟩ := output_events ho
  have rr := round_reads _ _ _ _ _ _ _ _ _ hr
  have len : proof.sumcheck_rounds.val.length = dims.variables.val := by simpa [alloc.vec.Vec.deref] using roundCount hr
  have rs : RoundReads bound proof.sumcheck_rounds.val point.val checked := by simpa [alloc.vec.Vec.deref] using rr
  obtain ⟨plen, erased⟩ := round_erase rs
  refine ⟨zero,dims,coins,point.val,input,output,hz,hi,hout,alen.trans len.symm,plen,used,?_,?_⟩
  · exact Nightstream.TranscriptEvents.append (Nightstream.TranscriptEvents.append hp (roundSteps rs)) hs
  · simp [events, freshPlan, List.map_append, erase, draw_erase, erased, alen.trans len.symm,
      List.replicate_succ', List.append_assoc]

theorem plan_eq_ccsPieces (sizes : Sizes) (run : Run) (domain statement : List F) (rs : List (alloc.vec.Vec K))
    (out : List F) (hd : fields domain = ccsDomain)
    (hi : fields statement = run.fresh ++ NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords run.argument.witness)
    (hr : rs.map roundWords = run.ccsRounds) (hl : rs.length = sizes.rounds) (ho : fields out = run.ccsOutput) :
    freshPlan domain statement rs out = operations (ccsPieces sizes run) := by
  simp [freshPlan, operations, ccsPieces, roundPieces, hd, hi, ← hr, ← hl, ho, List.flatMap_map,
    List.flatMap_append, List.append_assoc]
  clear hr hl
  induction rs with
  | nil => rfl
  | cons r rs ih => simpa [List.flatMap_cons, List.flatMap_append] using ih

end FreshReplay
