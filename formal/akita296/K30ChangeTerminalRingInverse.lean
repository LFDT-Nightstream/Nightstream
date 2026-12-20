import K30ChangeTerminalRingResponse
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.ChallengeBounds

/-! # DR-039. Invertibility of a terminal challenge reconstructed from the registered sampler -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 350000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument AkitaTerminalCheck
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib (eqAt)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

open Math AkitaRecursiveGroups AkitaCandidateBounds AkitaTerminalChallengeBounds

attribute [local irreducible] negaChallenges candidate denseChallenge readBounded AkitaTerminalPower.challengeInverse

private theorem head_signed {code : ℕ} {xs : Support} (h : candidate .selective64 code = some xs) :
    ∃ i a ys, xs = (i,a) :: ys ∧ (a = 1 ∨ a = -1) := by
  simp only [candidate, guard] at h
  split at h
  next bound =>
    cases h
    have positive : 0 < (64 : ℕ).choose 31 := Nat.choose_pos (by decide)
    have len := (AkitaSparseGroup.unrank_spec 64 31 _ (Nat.mod_lt (code >>> (31 + 11)) positive)).1
    change ∃ i a ys, (((AkitaSparseGroup.unrank 64 31 ((code >>> (31 + 11)) % Nat.choose 64 31)).reverse
      ++ _).zipIdx.map _) = (i,a) :: ys ∧ (a = 1 ∨ a = -1)
    generalize AkitaSparseGroup.unrank 64 31 _ = words at *
    generalize he : words.reverse = first
    have size : first.length = 31 := by rw [← he, List.length_reverse, len]
    cases first with
    | nil => contradiction
    | cons i tail =>
      rw [List.cons_append, List.zipIdx_cons, List.map_cons]
      refine ⟨_,_,_,rfl,?_⟩
      dsimp
      split <;> simp [Shell.countOne]
  next => contradiction

theorem nonzero {code : ℕ} {xs : Support} (h : candidate .selective64 code = some xs) :
    RqC.toRq (denseChallenge xs) ≠ 0 := by
  obtain ⟨i,a,ys,rfl,sign⟩ := head_signed h
  have fresh := (List.nodup_cons.mp (candidate_bounds _ _ _ h).1).1
  have lt : i < 64 := candidate_inside _ _ _ h (i,a) (List.mem_cons_self ..)
  have no : (ys.filterMap fun (j,c) => if i = j then some c else none) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro v mem
    obtain ⟨⟨j,c⟩,member,hit⟩ := List.mem_filterMap.mp mem
    change (if i = j then some c else none) = some v at hit
    split at hit
    next eqn => exact fresh (List.mem_map.mpr ⟨(j,c),member,eqn.symm⟩)
    next => contradiction
  intro zero
  have eq := congrFun (RqC.cf_toRq (denseChallenge ((i,a)::ys))) ⟨i, lt⟩
  rw [zero, map_zero, Pi.zero_apply] at eq
  simp only [denseChallenge, RqC.zcoeff_ofFn, toZ_ofInt] at eq
  simp only [List.filterMap_cons, no] at eq
  rcases sign with rfl | rfl <;> norm_num at eq

theorem inverse_candidate {code : ℕ} {xs : Support}
    (h : candidate .selective64 code = some xs) :
    denseChallenge xs * AkitaTerminalPower.challengeInverse (denseChallenge xs) = 1 := by
  apply AkitaTerminalPower.challengeInverse_correct
  apply Params.nega64_isUnit (nonzero h)
  have hz : (0 : NegaQ Params.v1Modulus 64) ∈ negaChallenges Params.v1Modulus 64 2 := by
    rw [mem_negaChallenges_iff (by decide)]
    simp
  have norm := negaInfNorm_sub_le_of_mem (a := 2) (dense_member _ _ _ h) hz
  rw [sub_zero] at norm
  exact norm

theorem inverse {row : ℕ × ℕ} {p : Prepared} {r : Response} (read : readResponse row p = some r) :
    r.challenges 4 * r.lastInverse = 1 := by
  have last : r.lastInverse = AkitaTerminalPower.challengeInverse (r.challenges 4) := by
    unfold readResponse at read
    obtain ⟨⟨_,_⟩,_,next⟩ := Option.bind_eq_some_iff.mp read
    obtain ⟨_,_,folded⟩ := Option.bind_eq_some_iff.mp next
    obtain ⟨_,_,parsed⟩ := Option.bind_eq_some_iff.mp folded
    split at parsed
    · dsimp only at parsed
      split at parsed
      · simp only [Option.bind_eq_bind, Option.bind_some] at parsed
        obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp parsed
        rw [← Option.some.inj done]
      · contradiction
    · contradiction
  obtain ⟨_,_,h,_,eq⟩ := response_filtered _ _ _ read 4
  rw [last, eq, inverse_candidate h]

theorem controlled (s : Supply) (pre : Predecessor) (ext : AkitaTerminalReplay.Extension)
    (p : Prepared) (r : Response) (zs : List ℤ) (prepared : ext.prepared = some p)
    (inv : r.challenges 4 * r.lastInverse = 1)
    (found : AkitaTerminalCheck.payload r.zPayload = some zs)
    (value : traceEval p r (ringZ zs) = p.target) :
    vecNormSq (response zs) ≤ Key30.normTerminal.limit ∧
      (statement pre (setupMatrix s) r (ringZ zs) ext.rho ext.scale ext.out).Accepts
        (partials p r (ringZ zs)) (fun i => ring (r.challenges i)) (response zs) := by
  let cursor := (ext.rho.take 5 ++ [0] ++ ext.rho.drop 5).foldl AkitaOrdinaryChild.Cursor.element ext.recv
  change AkitaTerminalCheck.prepare ext.rho ext.scale ext.out cursor ext.suffix = some p at prepared
  have target : p.target = ext.out := by
    unfold AkitaTerminalCheck.prepare at prepared
    obtain ⟨_,_,eq⟩ := Option.bind_eq_some_iff.mp prepared
    cases Option.some.inj eq
    rfl
  exact ⟨short found, accepts pre (setupMatrix s) p r (ringZ zs) ext.rho ext.scale ext.out
    cursor ext.suffix prepared inv (value.trans target)⟩

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.nonzero
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.inverse_candidate
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.inverse
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RingChecks.controlled
