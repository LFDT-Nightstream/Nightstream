import ProtogaLattice.Proofs.Compression.Akita.Openings.CandidateBounds
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check
import ProtogaLattice.Spec.Parameters.Ring

/-!
# Unit differences for distinct terminal challenges decoded from the Akita transcript
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalChallengeBounds

open AkitaTerminalCheck AkitaRecursiveGroups AkitaRecursiveFold CompressedArgument AkitaCandidateBounds
open ProtogaLattice.Math

attribute [local irreducible] negaChallenges candidate readAt

def Sampled (g : Drawn) : Prop := ∀ i, ∃ code, candidate g.group.shell code = some (g.supports.get i) ∧
  g.group.shell.keeps (g.supports.get i) = true

theorem drawGroups_sampled (groups : List Group) (start last : AkitaFoldResponse.Stream) (out : List Drawn)
    (ok : drawGroups groups start = some (out,last)) : ∀ g ∈ out, Sampled g := by
  induction groups generalizing start out with
  | nil => cases ok; simp
  | cons g gs ih =>
    obtain ⟨⟨supports,next⟩,first,h⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨others,finish⟩,rest,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    intro group mem
    rcases List.mem_cons.mp mem with rfl | tail
    · obtain ⟨n,_,parsed,_⟩ := (Group.draw_iff ..).mp first
      obtain ⟨vec,_,rfl⟩ := Option.map_eq_some_iff.mp parsed
      intro i
      simpa [Vector.get] using (vec.get i).property
    · exact ih next others rest group tail

theorem readAt_sampled (row : Nat × Nat) (i : Nat) (start : AkitaOrdinaryChild.Cursor)
    (raw : Bytes) (out : Checkpoint) (ok : readAt row (i+1) start raw = some out) :
    ∀ g ∈ out.draws, Sampled g := by
  obtain ⟨levels,l,selected,atLevel,replay⟩ := (readAt_iff ..).mp ok
  have budget := (schedule_bounds row levels selected).2 l (List.mem_of_getElem? atLevel)
  have width : 2^(l.workBits+7) ≤ 128^3 :=
    (Nat.pow_le_pow_right (by decide) (show l.workBits+7 ≤ 15 by omega)).trans (by decide)
  obtain ⟨_,_,_,_,_,drawn⟩ := (read_iff _ _ _ _ width).mp replay
  exact drawGroups_sampled _ _ _ _ drawn

def coefficient (xs : Support) (i : Nat) : ℤ :=
  (xs.filterMap fun (j,c) => if i = j then some c else none).sum

theorem coefficient_bound (xs : Support) (unique : (xs.map Prod.fst).Nodup)
    (mags : ∀ e ∈ xs, e.2.natAbs ≤ 2) (i : Nat) : (coefficient xs i).natAbs ≤ 2 := by
  induction xs with
  | nil => simp [coefficient]
  | cons e tail ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp unique
    by_cases same : i = e.1
    · have no : (tail.filterMap fun (j,c) => if i = j then some c else none) = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro v mem
        obtain ⟨⟨j,c⟩,member,hit⟩ := List.mem_filterMap.mp mem
        change (if i = j then some c else none) = some v at hit
        split at hit
        next eqn => exact fresh (List.mem_map.mpr ⟨(j,c),member,eqn.symm.trans same⟩)
        next => contradiction
      subst i
      simpa [coefficient,no] using mags e (List.mem_cons_self ..)
    · simpa [coefficient,same] using ih nd (fun v hv => mags v (List.mem_cons_of_mem _ hv))

theorem dense_member (shell : Shell) (code : Nat) (xs : Support) (parsed : candidate shell code = some xs) :
    RqC.toRq (denseChallenge xs) ∈ negaChallenges Params.v1Modulus 64 2 := by
  apply (mem_negaChallenges_iff_cf_symm (q := Params.v1Modulus) (N := 64) (a := 2) (x := RqC.toRq (denseChallenge xs))).mpr
  obtain ⟨unique,mags⟩ := candidate_bounds shell code xs parsed
  refine ⟨fun i => coefficient xs i.val,fun i => ?_,?_⟩
  · have h := coefficient_bound xs unique mags i.val
    change -(2 : ℤ) ≤ coefficient xs i.val ∧ coefficient xs i.val ≤ 2
    omega
  · apply RqC.toRq_eq_iff.mpr
    rw [LinearEquiv.apply_symm_apply]
    funext i
    simp only [denseChallenge,RqC.zcoeff_ofFn,toZ_ofInt,coefficient]

attribute [local irreducible] readBounded denseChallenge AkitaTerminalPower.challengeInverse

theorem terminal_shell (row : Nat × Nat) (start : AkitaOrdinaryChild.Cursor) (raw : Bytes)
    (out : Checkpoint) (g : Drawn) (ok : readAt row 7 start raw = some out) (group : out.draws = [g]) :
    g.group.shell = .selective64 := by
  obtain ⟨levels,l,sch,picked,groups,_,_⟩ := selected_response row 6 start raw out ok
  have last : levels[6]? = some (single 3 .selective64 5 64) := by
    unfold schedule at sch
    split at sch <;> first | (cases sch; rfl) | contradiction
  cases Option.some.inj (picked.symm.trans last)
  rw [group] at groups
  exact congrArg (fun l : List Group => (l.map Group.shell).head?) groups |> Option.some.inj

theorem response_filtered (row : Nat × Nat) (p : Prepared) (r : Response)
    (ok : readResponse row p = some r) (i : Fin 5) :
    ∃ code xs, candidate .selective64 code = some xs ∧ AkitaRecursiveNorm.accepts (AkitaRecursiveNorm.table 64) 18 xs = true ∧ r.challenges i = denseChallenge xs := by
  unfold readResponse at ok
  obtain ⟨⟨e,raw⟩,_,next⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,folded⟩ := Option.bind_eq_some_iff.mp next
  obtain ⟨fold,drawn,parsed⟩ := Option.bind_eq_some_iff.mp folded
  split at parsed
  next g eqn =>
    dsimp only at parsed
    split at parsed
    next fit =>
      simp only [Option.bind_eq_bind,Option.bind_some] at parsed
      obtain ⟨⟨_,_⟩,_,done⟩ := Option.bind_eq_some_iff.mp parsed
      rw [← Option.some.inj done]
      have sampled := readAt_sampled row 6 _ _ fold drawn g (by rw [eqn]; simp)
      obtain ⟨code,valid,accepted⟩ := sampled (i.cast fit.symm)
      have shell := terminal_shell row _ _ _ g drawn eqn
      rw [shell] at valid accepted
      exact ⟨code,_,valid,accepted,rfl⟩
    next => contradiction
  next => contradiction

theorem response_sampled (row : Nat × Nat) (p : Prepared) (r : Response)
    (ok : readResponse row p = some r) (i : Fin 5) :
    ∃ shell code xs, candidate shell code = some xs ∧ r.challenges i = denseChallenge xs := by
  obtain ⟨code,xs,valid,_,wire⟩ := response_filtered row p r ok i
  exact ⟨.selective64,code,xs,valid,wire⟩

theorem response_member (row : Nat × Nat) (p : Prepared) (r : Response)
    (ok : readResponse row p = some r) (i : Fin 5) :
    RqC.toRq (r.challenges i) ∈ negaChallenges Params.v1Modulus 64 2 := by
  obtain ⟨shell,code,xs,sampled,wire⟩ := response_sampled row p r ok i
  rw [wire]
  exact dense_member shell code xs sampled

theorem difference_unit (row row' : Nat × Nat) (p p' : Prepared) (r r' : Response)
    (left : readResponse row p = some r) (right : readResponse row' p' = some r') (k : Fin 5)
    (different : r.challenges k ≠ r'.challenges k) :
    IsUnit (RqC.toRq (r.challenges k - r'.challenges k)) := by
  rw [RqC.toRq_sub]
  apply Params.nega64_isUnit (sub_ne_zero.mpr (fun eqn => different (RqC.toRq_injective eqn)))
  exact negaInfNorm_sub_le_of_mem (a := 2) (response_member _ _ _ left k) (response_member _ _ _ right k)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalChallengeBounds
