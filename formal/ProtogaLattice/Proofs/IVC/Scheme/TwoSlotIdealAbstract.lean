import ProtogaLattice.Spec.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange

/-!
# Knowledge soundness of the ideal scheme of variant R with the minimal final verifier

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Theorem 6.5.

The final verifier `IdealAccepts` compares no two exported certificates. The extraction still
goes through, because every dependence points from a later step to an earlier one: the witness
of step `i` comes from the tail certificate or from the certificate of a refresh step `j > i`.
That certificate is the one of the final proof whose statement the witness of step `j` exports:
it is found through the export digest of the running instance after step `j`, which the walk
already holds. The witness of the certificate's new accumulator comes from the decider or from
a certificate of a refresh step after `j`.

A step binds a certificate's statement alone: the pending digest, the old accumulator's digest
and the new accumulator's digest. That is enough. The walk uses of a supplied certificate its
statement, that the final verifier accepted it, and its public inputs and two accumulators. It
never reads the certificate's proof or fresh root through the state, and two certificates with
one statement do no harm: the final proof lists one, and `IdealScheme.extraction_valid` holds
for whichever it lists.

The bound has each kind's step error once, not once a certificate. One adversary against a
kind's compiled step runs the claim's adversary, the final verifier and the compiled verifier on
each of the kind's checked certificates, and outputs the first that fails
(`CompiledStep.firstFail`). The final verifier has run the compiled verifier on every exported
certificate and on the tail certificate, so the trace that the extractor reads holds the calls
on every one of them, and failure on the adversary's longer trace is failure on that trace.

* `chainDigest_concat`, `hash_chainTop`, `chainTop_map_eq_some`: the chain digest of a list is
  the hash of `chainTop`, and a list whose `chainTop` is `(d, x)` ends in `x` after a list of
  digest `d`.
* `IdealWalk.Inv`: what the walk knows before it reads a step: every queued public input has a
  satisfying witness, each queue opens its pending digest, the next step's public input is the
  last of its kind's queue, each kind with an accumulator digest has an accumulator with that
  digest and a witness, and the statements of each kind's unread exports open its export digest,
  and those exports are good.
* `IdealScheme.back_inv`: one step of `back` keeps `IdealWalk.Inv` or ends in two different
  inputs with one hash.
* `IdealScheme.walk_valid`, `IdealScheme.start_inv`, `IdealScheme.extraction_valid`: **the
  extraction of a claim with an accepted final proof is valid**, for any certificates with an
  extractor `ext` that turns a witness of a good certificate's new accumulator into satisfying
  witnesses of its public inputs and a witness of its old accumulator.
* `CompiledStep.EntryGood`, `CompiledStep.AccNear`, `idealExtract_sat`: on the compiled step, a
  good certificate is one the compiled verifier accepts with its calls in the trace and whose
  outcome has `Extracts`, and `idealExtract` is such an extractor for it.
* `CompiledStep.entryGood_of_not_picksFirstBad`, `accNear_of_decideM`: off the bad event of a
  list of certificates with one adversary (`CompiledStep.PicksFirstBad`), the checked
  certificates are good and the decider's witness is near its accumulator.
* `run_kindCheckM`, `run_idealCheckM`, `kindCalls`, `idealCalls`, `idealCalls_eq`,
  `queryBound_idealCheckM` and the `mem_trace` lemmas: the result and the calls of the minimal final verifier.
* `idealPicks`: the certificates of a kind that the final verifier checks.
* `checked_good_of_not_picksFirstBad`: off both kinds' bad events every checked certificate is
  good and the decider's witnesses are near their accumulators.
* `idealExtractionOf_valid`: off both kinds' bad events the extraction of an accepted claim is
  valid.
* `idealError`, `idealError_eq`, `ideal_knowledgeSound_trace`, `ideal_knowledgeSound_plain`: **knowledge
  soundness of the ideal scheme with the minimal final verifier**, from the soundness of each
  kind's compiled step and what the step circuits bind, with each kind's step error once.
-/

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

section Chain

variable {D α : Type} (h : Option (D × α) → D)

theorem chainDigest_concat (l : List α) (x : α) :
    chainDigest h (l ++ [x]) = h (some (chainDigest h l, x)) := by
  simp [chainDigest, List.foldl_append]

/-- The digest of a list is the hash of its `chainTop`. -/
theorem hash_chainTop (l : List α) : h (chainTop h l) = chainDigest h l := by
  rcases List.eq_nil_or_concat l with rfl | ⟨l', x, rfl⟩
  · rfl
  · simp [chainTop, chainDigest_concat]

/-- A list of images whose `chainTop` is `(d, x)` ends in an element of image `x`, after a list
whose images have the digest `d`. -/
theorem chainTop_map_eq_some {β : Type} {f : β → α} {L : List β} {d : D} {x : α}
    (hL : chainTop h (L.map f) = some (d, x)) :
    ∃ e, L.getLast? = some e ∧ f e = x ∧ chainDigest h (L.dropLast.map f) = d := by
  simp only [chainTop, List.getLast?_map, Option.map_map, Option.map_eq_some_iff,
    Function.comp_apply, Prod.mk.injEq] at hL
  obtain ⟨e, he, hd, hx⟩ := hL
  exact ⟨e, he, hx, by rw [List.map_dropLast]; exact hd⟩

/-- A list whose digest is the hash of `a` has `chainTop` equal to `a`, or the two are
different inputs with one hash. -/
theorem chainTop_collides {l : List α} {a : Option (D × α)} (hd : chainDigest h l = h a)
    (hne : chainTop h l ≠ a) : chainTop h l ≠ a ∧ h (chainTop h l) = h a :=
  ⟨hne, (hash_chainTop h l).trans hd⟩

end Chain

/-- A list whose images are `M` followed by `y` ends in an element of image `y`, after a list
of images `M`. -/
theorem getLast?_of_map_eq_concat {α β : Type} {f : β → α} {L : List β} {M : List α} {y : α}
    (hL : L.map f = M ++ [y]) : ∃ e, L.getLast? = some e ∧ f e = y ∧ L.dropLast.map f = M := by
  have hlast := congrArg List.getLast? hL
  have hdrop := congrArg List.dropLast hL
  simp only [List.getLast?_map, List.getLast?_append, List.getLast?_singleton,
    Option.some_or, Option.map_eq_some_iff] at hlast
  obtain ⟨e, he, hy⟩ := hlast
  exact ⟨e, he, hy, by simpa [List.map_dropLast] using hdrop⟩

/-- Looking every element of `L` up among pairs that hold each of them returns pairs whose
first components are `L`. -/
theorem map_fst_filterMap_find {α β : Type} [DecidableEq α] {Z : List (α × β)} :
    ∀ {L : List α}, (∀ x ∈ L, ∃ b, (x, b) ∈ Z) →
      (L.filterMap fun x => Z.find? fun e => e.1 = x).map Prod.fst = L
  | [], _ => rfl
  | x :: L, hL => by
    obtain ⟨b, hb⟩ := hL x (List.mem_cons_self ..)
    cases hf : Z.find? (fun e => decide (e.1 = x)) with
    | none =>
      have := List.find?_eq_none.mp hf _ hb
      simp at this
    | some e =>
      have he : e.1 = x := by simpa using List.find?_some hf
      simp only [List.filterMap_cons, hf, List.map_cons, he, List.cons.injEq, true_and]
      exact map_fst_filterMap_find fun y hy => hL y (List.mem_cons_of_mem _ hy)

variable {T : Types} {I : IdealShape}

/-- **What the walk knows before it reads a step** whose output running instance is `U` and
whose public input is `y`, for witnesses `Sat`, accumulator witnesses `Rel` and certificates
`Good`: every queued public input has a satisfying witness; each queue of another kind than
the step's opens that kind's pending digest; the queue of the step's kind ends in `y` after a
list that opens its pending digest; each kind with an accumulator digest has an accumulator
with that digest and a witness; and the statements of each kind's unread exports open its
export digest, and those exports are good. -/
structure IdealWalk.Inv (R : IdealScheme T I) (Sat : CircuitKind → I.Pub → I.Wit → Prop)
    (Rel : ∀ kind, I.Acc kind → I.Word kind → Prop) (Good : ∀ kind, I.Cert kind → Prop)
    (U : T.Running) (y : I.Pub) (s : IdealWalk I) : Prop where
  sat : ∀ kind, ∀ e ∈ s.queue kind, Sat kind e.1 e.2
  pending : ∀ kind, kind ≠ R.previous U →
    chainDigest R.pendHash ((s.queue kind).map Prod.fst) = R.pend U kind
  top : ∃ w, (s.queue (R.previous U)).getLast? = some (y, w) ∧
    chainDigest R.pendHash ((s.queue (R.previous U)).dropLast.map Prod.fst) =
      R.pend U (R.previous U)
  acc : ∀ kind d, R.hacc U kind = some d →
    ∃ a W, s.acc kind = some (a, W) ∧ R.accHash kind a = d ∧ Rel kind a W
  exports : ∀ kind,
    chainDigest (R.expHash kind) ((s.exports kind).map (R.stmt kind)) = R.exp U kind
  good : ∀ kind, ∀ C ∈ s.exports kind, Good kind C

namespace IdealScheme

variable [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.AccDigest]
  [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)] (R : IdealScheme T I)
  {ext : ∀ kind, I.Cert kind → I.Word kind → List I.Wit × I.Word kind}
  {Sat : CircuitKind → I.Pub → I.Wit → Prop}
  {Rel : ∀ kind, I.Acc kind → I.Word kind → Prop} {Good : ∀ kind, I.Cert kind → Prop}

/-- **One step of `back` keeps what the walk knows, or ends in a collision.** Take a position
whose queues open the pending digests of `U`, whose accumulators and exports are as in
`IdealWalk.Inv` at `U`, and a reading at `x` and `w` whose running instances `Appends` or
`Refreshes` relates to `U`. Then `back` returns two different inputs with one hash, or a
position with `IdealWalk.Inv` at the reading's input running instance and the public input of
the reading's fresh instance. -/
theorem back_inv
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    {kind : CircuitKind} {x : I.Pub} {w : I.Wit} {U : T.Running} {s : IdealWalk I}
    (hsat : ∀ j, ∀ e ∈ s.queue j, Sat j e.1 e.2)
    (hpend : ∀ j, chainDigest R.pendHash ((s.queue j).map Prod.fst) = R.pend U j)
    (hacc : ∀ j d, R.hacc U j = some d →
      ∃ a W, s.acc j = some (a, W) ∧ R.accHash j a = d ∧ Rel j a W)
    (hexp : ∀ j, chainDigest (R.expHash j) ((s.exports j).map (R.stmt j)) = R.exp U j)
    (hgood : ∀ j, ∀ C ∈ s.exports j, Good j C)
    (hb : match kind with
      | .light => R.Appends (R.read kind x w).1.running U (R.read kind x w).1.fresh
      | .refresh => R.Refreshes (R.read kind x w).1.running U (R.read kind x w).1.fresh
          (R.exported x w)) :
    match R.back ext kind x w s with
    | .inl e => ∀ {P : Type} (Col : HashInput T → HashInput T → Prop) (c : Claim T P),
        e.Valid R.toIdealState Col c
    | .inr s' => IdealWalk.Inv R Sat Rel Good (R.read kind x w).1.running
        (R.pub (R.read kind x w).1.fresh) s' := by
  cases kind with
  | light =>
    obtain ⟨hp, hh, he⟩ := hb
    simp only [back]
    split_ifs with htop
    · obtain ⟨e, hlast, hfst, hdrop⟩ := chainTop_map_eq_some R.pendHash htop
      refine ⟨hsat, fun j hj => ?_, ⟨e.2, ?_, hdrop⟩, fun j d hd => hacc j d (hh ▸ hd),
        fun j => (hexp j).trans (congrFun he j), hgood⟩
      · rw [hpend j, hp, Function.update_of_ne hj]
      · rw [hlast, ← hfst]
    · intro P Col c
      exact chainTop_collides R.pendHash
        (by rw [hpend, hp, Function.update_self]) htop
  | refresh =>
    obtain ⟨hin, hp, hold, hh, he⟩ := hb
    simp only [back]
    split_ifs with hexport hempty
    · obtain ⟨C, hlast, hS, hdropE⟩ := chainTop_map_eq_some (R.expHash _) hexport
      have hC := hgood _ C (List.mem_of_getLast? hlast)
      obtain ⟨a, W, hs, ha, hrel⟩ := hacc _ _ (by rw [hh, Function.update_self])
      rw [hlast, hs]
      simp only
      split_ifs with hnew htop
      · subst hnew
        obtain ⟨hws, hrelOld⟩ := hext _ _ W hC hrel
        have hfst : ((I.inputs _ C).zip (ext _ C W).1).map Prod.fst = I.inputs _ C :=
          List.map_fst_zip (le_of_eq hws.length_eq)
        obtain ⟨e, hlast', hfst', hdrop⟩ := chainTop_map_eq_some R.pendHash htop
        refine ⟨fun j e he => ?_, fun j hj => ?_, ⟨e.2, ?_, ?_⟩, fun j d hd => ?_,
          fun j => ?_, fun j C' hC' => ?_⟩
        · by_cases hj : j = R.previous (R.read .refresh x w).1.running
          · subst hj
            simp only [Function.update_self] at he
            exact (List.forall₂_iff_zip.mp hws).2 he
          · simp only [Function.update_of_ne hj] at he
            exact hsat j e he
        · simp only [Function.update_of_ne hj]
          rw [hpend j, hp, Function.update_of_ne hj]
        · simp only [Function.update_self]
          rw [hlast', ← hfst']
        · simpa only [Function.update_self] using hdrop
        · by_cases hj : j = R.previous (R.read .refresh x w).1.running
          · subst hj
            exact ⟨_, _, by simp only [Function.update_self],
              (congrArg ExportStmt.old hS).trans (hold d hd), hrelOld⟩
          · obtain ⟨a', W', hs', ha', hrel'⟩ :=
              hacc j d (by rw [hh, Function.update_of_ne hj]; exact hd)
            exact ⟨a', W', by simp only [Function.update_of_ne hj, hs'], ha', hrel'⟩
        · by_cases hj : j = R.previous (R.read .refresh x w).1.running
          · subst hj
            simpa only [Function.update_self] using hdropE
          · simp only [Function.update_of_ne hj]
            rw [hexp j, he, Function.update_of_ne hj]
        · by_cases hj : j = R.previous (R.read .refresh x w).1.running
          · subst hj
            simp only [Function.update_self] at hC'
            exact hgood _ C' (List.mem_of_mem_dropLast hC')
          · simp only [Function.update_of_ne hj] at hC'
            exact hgood j C' hC'
      · subst hnew
        obtain ⟨hws, -⟩ := hext _ _ W hC hrel
        have hfst : ((I.inputs _ C).zip (ext _ C W).1).map Prod.fst = I.inputs _ C :=
          List.map_fst_zip (le_of_eq hws.length_eq)
        intro P Col c
        exact chainTop_collides R.pendHash
          (by rw [hfst]; exact (congrArg ExportStmt.pend hS).trans hin) htop
      · intro P Col c
        exact ⟨hnew, ha.trans (congrArg ExportStmt.new hS).symm⟩
    · intro P Col c
      exact chainTop_collides R.pendHash (by rw [hpend, hp, Function.update_self]) hempty
    · intro P Col c
      exact chainTop_collides (R.expHash _)
        ((hexp _).trans (by rw [he, Function.update_self])) hexport

/-- **The walk is valid.** Let every satisfying witness of a step circuit read as `Binds`
says, with an input running instance that satisfies `G`, let `ext` turn a witness of a good
certificate's new accumulator into satisfying witnesses of its public inputs and a witness of
its old accumulator, and let `Col` hold of every mismatch of the state hash at a running
instance with `G`. From step `i ≤ n` at a running instance with `G`, a position with
`IdealWalk.Inv` whose next public input carries `hash(vk, i, z_0, z_i, U)`, and witnesses `ws`
a run on the schedule from `z_i` to the claim's `z_n`, whose first step writes the schedule
after `U`'s, the walk's result is valid for the claim. -/
theorem walk_valid {P : Type} (c : Claim T P) (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop) (hbind : ∀ kind x w, Sat kind x w → R.Binds kind x w)
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    (good : ∀ kind x w, Sat kind x w → G (R.read kind x w).1.running)
    (col : ∀ j zi U kind x w, 1 ≤ j → j ≤ c.steps → G U → Sat kind x w →
      (⟨R.scheme.key, j, c.z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, c.z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, c.z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2)) :
    ∀ (i : ℕ) (zi : T.State) (U : T.Running) (s : IdealWalk I) (ws : List T.Witness),
      i ≤ c.steps → G U →
      (0 < i → ∃ y, IdealWalk.Inv R Sat Rel Good U y s ∧
        R.outOf y = R.scheme.hash ⟨R.scheme.key, i, c.z0, zi, U⟩) →
      (i = 0 → zi = c.z0 ∧ R.ScheduledRun base zi ws) → ws.length + i = c.steps →
      (0 < i → R.ScheduledRun ((R.schedule U).advance R.cap) zi ws) →
      ws.foldl R.scheme.step zi = c.zn →
      (R.walk ext i c.z0 zi U s ws).Valid R.toIdealState Col c
  | 0, zi, U, s, ws, _, _, _, base, count, _, ends => by
    obtain ⟨start, run⟩ := base rfl
    rw [start] at run ends
    exact ⟨by simpa using count, run, ends⟩
  | i + 1, zi, U, s, ws, le, hG, inv, _, count, run, ends => by
    have run := run (Nat.succ_pos i)
    obtain ⟨y, inv, hout⟩ := inv (Nat.succ_pos i)
    obtain ⟨w, hlast, hdrop⟩ := inv.top
    have hsat : Sat (R.previous U) y w := inv.sat _ _ (List.mem_of_getLast? hlast)
    obtain ⟨⟨valid, next, hashed, cases⟩, hox, hb, kind, advances⟩ := hbind _ _ _ hsat
    unfold walk
    rw [hlast]
    simp only
    split_ifs with same zero
    · have start : (R.read (R.previous U) y w).1.z0 = c.z0 := congrArg HashInput.z0 same
      have index : (R.read (R.previous U) y w).1.iteration + 1 = i + 1 :=
        congrArg HashInput.iteration same
      have current : (R.read (R.previous U) y w).2.zNext = zi := congrArg HashInput.current same
      have running : (R.read (R.previous U) y w).2.runningNext = U :=
        congrArg HashInput.running same
      rcases cases with ⟨-, first, default⟩ | ⟨later, -, -⟩
      · refine ⟨by simp only [List.length_cons]; omega, ?_, ?_⟩
        · have based : R.schedule U = base := by rw [← running, default, R.schedule_default]
          rw [based] at run
          have kind' : R.kindValid base.previous (R.read (R.previous U) y w).1.zi
              (R.read (R.previous U) y w).1.witness := by
            rw [← based, ← R.previous_schedule]
            exact kind
          rw [← start, ← first]
          exact ⟨kind', by rw [← next, current]; exact run⟩
        · rw [← start, ← first, List.foldl_cons, ← next, current]
          exact ends
      · omega
    · have key : (R.read (R.previous U) y w).1.key = R.scheme.key := congrArg HashInput.key same
      have start : (R.read (R.previous U) y w).1.z0 = c.z0 := congrArg HashInput.z0 same
      have index : (R.read (R.previous U) y w).1.iteration + 1 = i + 1 :=
        congrArg HashInput.iteration same
      have current : (R.read (R.previous U) y w).2.zNext = zi := congrArg HashInput.current same
      have running : (R.read (R.previous U) y w).2.runningNext = U :=
        congrArg HashInput.running same
      rcases cases with ⟨first, -, -⟩ | ⟨later, carried, -⟩
      · omega
      have hb' := hb later
      rw [running] at hb'
      have advanced := advances later
      rw [running] at advanced
      rw [advanced] at run
      have kind' : R.kindValid
          ((R.schedule (R.read (R.previous U) y w).1.running).advance R.cap).previous
          (R.read (R.previous U) y w).1.zi (R.read (R.previous U) y w).1.witness := by
        rw [← advanced, ← R.previous_schedule]
        exact kind
      have stepped := R.back_inv (ext := ext) hext
        (s := ⟨Function.update s.queue (R.previous U) (s.queue (R.previous U)).dropLast, s.acc,
          s.exports⟩)
        (fun j e he => by
          by_cases hj : j = R.previous U
          · subst hj
            simp only [Function.update_self] at he
            exact inv.sat _ e (List.mem_of_mem_dropLast he)
          · simp only [Function.update_of_ne hj] at he
            exact inv.sat j e he)
        (fun j => by
          by_cases hj : j = R.previous U
          · subst hj
            simpa only [Function.update_self] using hdrop
          · simpa only [Function.update_of_ne hj] using inv.pending j hj)
        inv.acc inv.exports inv.good hb'
      generalize R.back ext (R.previous U) y w _ = res at stepped ⊢
      cases res with
      | inl e => exact stepped Col c
      | inr s' =>
        refine walk_valid c Col G hbind hext good col i _ _ s' _ (by omega) (good _ _ _ hsat)
          (fun _ => ⟨_, stepped, ?_⟩) (fun h => absurd h zero)
          (by simp only [List.length_cons]; omega) (fun _ => ⟨kind', ?_⟩) ?_
        · rw [← R.out_pub, carried, Input.prior, key, start,
            show (R.read (R.previous U) y w).1.iteration = i by omega]
        · rw [← next, current]
          exact run
        · rw [List.foldl_cons, ← next, current]
          exact ends
    · exact col (i + 1) zi U _ y w (by omega) le hG hsat (fun h => same h.symm)
        (hout.symm.trans (hox.trans hashed))

omit [DecidableEq I.PendDigest] [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] in
/-- **The walk starts with what it has to know.** At a final proof whose digests open at the
last running instance `U` and fresh instance `u`, whose checked certificates are good and whose
deciders' accumulators have witnesses, the position `start` has `IdealWalk.Inv` at `U` and the
public input of `u`. -/
theorem start_inv
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    {U : T.Running} {u : T.Fresh} {f : IdealFinal I} (hopen : f.Opens R.toIdealState U u)
    (hC : ∀ kind, ∀ C ∈ f.checked kind, Good kind C)
    (hL : ∀ kind a W, f.last kind = some (a, W) → Rel kind a W) :
    IdealWalk.Inv R Sat Rel Good U (R.pub u) (R.start ext U u f) := by
  have hE : ∀ kind, ∀ C ∈ f.exports kind, Good kind C := fun kind C h =>
    hC kind C (List.mem_append_left _ h)
  have hT : ∀ kind C, f.tail kind = some C → Good kind C := fun kind C h =>
    hC kind C (List.mem_append_right _ (by simp [h]))
  have tailed : ∀ kind C, f.tail kind = some C → ∃ W, f.last kind = some (I.new kind C, W) ∧
      (R.start ext U u f).queue kind = ((R.tailInputs U u f kind).filterMap fun x =>
        ((I.inputs kind C).zip (ext kind C W).1).find? fun e => e.1 = x) ∧
      (R.start ext U u f).acc kind = some (I.old kind C, (ext kind C W).2) ∧
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
      Rel kind (I.old kind C) (ext kind C W).2 ∧
      ((R.start ext U u f).queue kind).map Prod.fst = R.tailInputs U u f kind := by
    intro kind C ht
    obtain ⟨hcov, -, W, hW⟩ := hopen.tail kind C ht
    obtain ⟨hws, hrel⟩ := hext kind C W (hT kind C ht) (hL kind _ W hW)
    have hq : (R.start ext U u f).queue kind = ((R.tailInputs U u f kind).filterMap fun x =>
        ((I.inputs kind C).zip (ext kind C W).1).find? fun e => e.1 = x) := by
      simp only [start, ht, hW]
    refine ⟨W, hW, hq, by simp only [start, ht, hW], hws, hrel, ?_⟩
    rw [hq]
    refine map_fst_filterMap_find fun x hx => ?_
    have hmem := hcov x hx
    rw [← List.map_fst_zip (le_of_eq hws.length_eq)] at hmem
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hmem
    exact ⟨e.2, he⟩
  have bare : ∀ kind, f.tail kind = none → (R.start ext U u f).queue kind = [] ∧
      (R.start ext U u f).acc kind = f.last kind := by
    intro kind ht
    constructor <;> simp only [start, ht]
  refine ⟨fun kind e he => ?_, fun kind hk => ?_, ?_, fun kind d hd => ?_, hopen.exports, hE⟩
  · cases ht : f.tail kind with
    | none =>
      rw [(bare kind ht).1] at he
      exact absurd he List.not_mem_nil
    | some C =>
      obtain ⟨W, -, hq, -, hws, -, -⟩ := tailed kind C ht
      rw [hq] at he
      obtain ⟨x, -, hx⟩ := List.mem_filterMap.mp he
      exact (List.forall₂_iff_zip.mp hws).2 (List.mem_of_find?_eq_some hx)
  · have hin : R.tailInputs U u f kind = f.pending kind := by
      simp only [IdealState.tailInputs, hk, ↓reduceIte, List.append_nil]
    cases ht : f.tail kind with
    | none =>
      rw [(bare kind ht).1, ← hopen.pending kind, ← hin, (hopen.bare kind ht).1]
      rfl
    | some C =>
      obtain ⟨W, -, -, -, -, -, hfst⟩ := tailed kind C ht
      rw [hfst, hin, hopen.pending kind]
  · have hin : R.tailInputs U u f (R.previous U) = f.pending (R.previous U) ++ [R.pub u] := by
      simp only [IdealState.tailInputs, ↓reduceIte]
    cases ht : f.tail (R.previous U) with
    | none =>
      have := (hopen.bare _ ht).1
      rw [hin] at this
      simp at this
    | some C =>
      obtain ⟨W, -, -, -, -, -, hfst⟩ := tailed _ C ht
      obtain ⟨e, hlast, he, hdrop⟩ := getLast?_of_map_eq_concat (hfst.trans hin)
      exact ⟨e.2, by rw [hlast, ← he], by rw [hdrop, hopen.pending]⟩
  · cases ht : f.tail kind with
    | none =>
      obtain ⟨a, W, hW, ha⟩ := (hopen.bare kind ht).2 d hd
      exact ⟨a, W, by rw [(bare kind ht).2, hW], ha, hL kind a W hW⟩
    | some C =>
      obtain ⟨W, -, -, hacc, -, hrel, -⟩ := tailed kind C ht
      exact ⟨_, _, hacc, (hopen.tail kind C ht).2.1 d hd, hrel⟩

/-- **The extraction of a claim with an accepted final proof is valid**, for any certificates.
Take the hypotheses of `walk_valid`, a claim that the verifier of Construction 2 accepts with
any decider, and a final proof whose last running instance satisfies `G`, whose digests open
(`IdealFinal.Opens`), whose checked certificates (`IdealFinal.checked`) are good and whose
deciders' accumulators have witnesses. Then the extraction is the witnesses of a run on the schedule
from `z_0` to `z_n`, two hash inputs that `Col` relates, or two different inputs with one hash for
the pending hash, the accumulator hash of a kind or the export hash of a kind. No hypothesis relates
two exported certificates, and none relates a certificate to the state but through its statement. -/
theorem extraction_valid {P : Type} {decide : ℕ → T.Running → P × IdealFinal I → Prop}
    (c : Claim T (P × IdealFinal I)) (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop) (hbind : ∀ kind x w, Sat kind x w → R.Binds kind x w)
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    (good : ∀ kind x w, Sat kind x w → G (R.read kind x w).1.running)
    (col : ∀ j zi U kind x w, 1 ≤ j → j ≤ c.steps → G U → Sat kind x w →
      (⟨R.scheme.key, j, c.z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, c.z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, c.z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    (accepted : R.scheme.Accepts decide c)
    (final : ∀ p, c.proof = some p → G p.running ∧
      p.decider.2.Opens R.toIdealState p.running p.fresh ∧
      (∀ kind, ∀ C ∈ p.decider.2.checked kind, Good kind C) ∧
      ∀ kind a W, p.decider.2.last kind = some (a, W) → Rel kind a W) :
    (R.extraction ext c).Valid R.toIdealState Col c := by
  unfold extraction
  cases proof : c.proof with
  | none =>
    simp only [Scheme.Accepts, proof] at accepted
    exact ⟨accepted.1.symm, True.intro, accepted.2.symm⟩
  | some p =>
    obtain ⟨hG, hopen, hC, hL⟩ := final p proof
    simp only [Scheme.Accepts, proof] at accepted
    obtain ⟨positive, out, -⟩ := accepted
    exact R.walk_valid c Col G hbind hext good col c.steps c.zn p.running _ [] le_rfl hG
      (fun _ => ⟨_, R.start_inv hext hopen hC hL, by rw [← R.out_pub, out]⟩)
      (fun zero => absurd zero (by omega)) (by simp) (fun _ => trivial) rfl

end IdealScheme

end ProtogaLattice.Protocols.IVC

/-! ## The ideal scheme on the compiled accumulation step -/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) {α : Type}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {G : α → BlockComp F r c Bool}
  {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}

/-- **A certificate is good** on `σ` and the trace `tr`: the compiled verifier accepts it on
`σ`, the trace holds the verifier's calls, and the outcome it names on `σ` and `tr` has
`Extracts`. -/
def EntryGood (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)) (σ : Perm (Block F r c))
    (tr : List (PermQuery (Block F r c) × Block F r c)) (C : Z.Entry) : Prop :=
  (Z.verify C.1 C.2.1 C.2.2).run σ = true ∧
    (∀ p ∈ (Z.verify C.1 C.2.1 C.2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ tr) ∧
    Extracts Z.step C₀ Z.coords ec (Z.outcome σ tr C.1 C.2.1 C.2.2)

/-- **A witness is near an accumulator** on the trace `tr`: the accumulator's claim holds of
the witness's word, which is within the radius of the word that `tr` gives the accumulator's
root. It is the hypothesis on the new accumulator and the conclusion on each old one in
`Extracts`. -/
def AccNear (tr : List (PermQuery (Block F r c) × Block F r c))
    (a : AccInstance Z.acc.Digest K m κ ν) (W : AccWitness K k ν) : Prop :=
  a.claim.Holds Z.step.code Z.step.system W.word ∧
    hammingDist (Z.readAcc tr a.root) W.word ≤ Z.step.radius

variable {Z}

omit [Fintype K] in
/-- **Off the bad event with one adversary a checked certificate is good** on the trace of the
log adversary followed by the final check, when the compiled verifier accepts it and that trace
holds the verifier's calls on each of the first `L` picked certificates. -/
theorem entryGood_of_not_picksFirstBad {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) {picks : α → List Z.Entry}
    {L : ℕ} (hgood : ¬ Z.PicksFirstBad C₀ ec roots A G picks L σ)
    (hin : ∀ o ∈ (picks (A.run (answer σ))).take L, ∀ p ∈ (Z.verify o.1 o.2.1 o.2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    {e : Z.Entry} (he : e ∈ (picks (A.run (answer σ))).take L)
    (hacc : (Z.verify e.1 e.2.1 e.2.2).run σ = true) :
    Z.EntryGood C₀ ec σ ((logGame A G).trace (answer σ)) e :=
  ⟨hacc, hin e he, extracts_of_not_picksFirstBad hfl hfn hal han hgood hin he hacc⟩

omit [Fintype K] in
/-- **The decider's witness is near its accumulator**, at distance `0`, on a trace of `σ` with
no escape of `treeEsc` that holds the decider's calls. -/
theorem accNear_of_decideM (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    {tr : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) [] tr)
    {a : AccInstance Z.acc.Digest K m κ ν} {W : AccWitness K k ν}
    (hrun : (Z.decideM a W).run σ = true)
    (hin : ∀ p ∈ (Z.decideM a W).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ tr) :
    Z.AccNear tr a W := by
  obtain ⟨-, -, -, hholds⟩ := (run_decideM σ a W).mp hrun
  refine ⟨hholds, ?_⟩
  rw [readAcc_eq_of_decideM hal han had har htr hEa hrun fun p hp =>
    mem_known.mpr (Or.inr ⟨_, hin p hp, rfl⟩), hammingDist_self]
  exact Nat.zero_le _

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Protocols.IVC

open Finset Equiv ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {T : Types} {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  [Fintype F] [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ} {PD AD ED : Type}
  {hl : 0 < l₂} {P : Type}

/-- Two lists of the values of two functions on `Fin n` are related entry by entry when the
values are. -/
theorem forall₂_ofFn {α β : Type} {R : α → β → Prop} {n : ℕ} {f : Fin n → α} {g : Fin n → β}
    (h : ∀ i, R (f i) (g i)) : List.Forall₂ R (List.ofFn f) (List.ofFn g) := by
  refine List.forall₂_iff_get.mpr ⟨by simp, fun i h₁ h₂ => ?_⟩
  simpa using h ⟨i, by simpa using h₁⟩

omit [Fintype F] [Fintype K] in
/-- **The extractor of one certificate, on a good certificate.** On a trace of `σ`, from a
witness near the new accumulator of a good certificate, `idealExtract` returns witnesses that
satisfy the system with the certificate's public inputs, in order, and a witness near the
certificate's first old accumulator. -/
theorem idealExtract_sat {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) {kind : CircuitKind} {C : (Zs kind).Entry}
    {W : AccWitness K k ν} (hC : (Zs kind).EntryGood C₀ ec σ tr C)
    (hW : (Zs kind).AccNear tr C.2.1 W) :
    List.Forall₂ (fun x w => (Zs kind).step.system.Sat x w) (List.ofFn C.1.xs)
        (idealExtract hl C₀ ec tr kind C W).1 ∧
      (Zs kind).AccNear tr (C.1.olds ⟨0, hl⟩) (idealExtract hl C₀ ec tr kind C W).2 := by
  obtain ⟨hacc, hin, hext⟩ := hC
  have hch : (Zs kind).challengesOn (traceAnswer tr) C.1 C.2.1 C.2.2 =
      (Zs kind).challengesOn σ C.1 C.2.1 C.2.2 :=
    challengesOn_congr (Zs kind) C.1 C.2.1 C.2.2 fun e he => by
      rw [traceAnswer_of_mem htr
        (hin e (mem_trace_verify_transcript (Zs kind) _ C.1 C.2.1 C.2.2 he))]
      exact (OracleComp.eq_of_mem_trace he).symm
  have hout : (Zs kind).outcome (traceAnswer tr) tr C.1 C.2.1 C.2.2 =
      (Zs kind).outcome σ tr C.1 C.2.1 C.2.2 := by
    simp only [outcome, hch]
  obtain ⟨-, -, -, -, -, hclaim, -⟩ := ((Zs kind).verify_run σ _ _ _).mp hacc
  have hc : ((Zs kind).outcome σ tr C.1 C.2.1 C.2.2).newClaim (Zs kind).step = C.2.1.claim :=
    hclaim.symm
  obtain ⟨ws, oldWs, hfound, hsat, -, hold⟩ := hext W.word (by rw [hc]; exact hW.1) hW.2
  obtain ⟨hh, -, hd⟩ := hold ⟨0, hl⟩
  simp only [idealExtract, hout, hfound]
  exact ⟨forall₂_ofFn hsat, hh, hd⟩

/-! ### The calls of the minimal final verifier -/

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind accepts exactly when the compiled verifier accepts every checked
certificate of the kind and the decider accepts the accumulator it reads, if there is one. -/
theorem run_kindCheckM (O : Block F r c → Block F r c)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) (kind : CircuitKind) :
    (kindCheckM f kind).run O = true ↔
      (∀ C ∈ f.checked kind, ((Zs kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
        ∀ a W, f.last kind = some (a, W) → ((Zs kind).decideM a W).run O = true := by
  unfold kindCheckM
  rcases f.last kind with _ | ⟨a, W⟩ <;>
    simp [OracleComp.run_bind, OracleComp.run_pure', (Zs kind).run_verifyAll]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of the compiled verifier on each checked
certificate of the kind, whatever the verifier answers on the others. -/
theorem mem_trace_kindCheckM_checked (O : Block F r c → Block F r c)
    {f : IdealFinal (idealShape Zs PD AD ED hl)} {kind : CircuitKind} {C : (Zs kind).Entry}
    (h : C ∈ f.checked kind) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).verify C.1 C.2.1 C.2.2).trace O) : p ∈ (kindCheckM f kind).trace O := by
  simp only [kindCheckM, OracleComp.trace_bind, List.mem_append]
  exact Or.inl ((Zs kind).mem_trace_verifyAll O h hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of its decider. -/
theorem mem_trace_kindCheckM_last (O : Block F r c → Block F r c)
    {f : IdealFinal (idealShape Zs PD AD ED hl)} {kind : CircuitKind}
    {a : AccInstance (Zs kind).acc.Digest K m κ ν} {W : AccWitness K k ν}
    (h : f.last kind = some (a, W)) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).decideM a W).trace O) : p ∈ (kindCheckM f kind).trace O := by
  simp only [kindCheckM, h, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

variable (Zs) in
/-- The calls of the check of one kind at rate `r` with at most `bound` exported certificates of
the kind: `verifyCalls` for each of them and for the tail certificate, and one decider. -/
def kindCalls (r bound : ℕ) (kind : CircuitKind) : ℕ :=
  (bound + 1) * (Zs kind).verifyCalls r + (Zs kind).decideCalls r

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind with at most `bound` exported certificates calls the permutation at
most `kindCalls r bound` times. -/
theorem queryBound_kindCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (f : IdealFinal (idealShape Zs PD AD ED hl))
    (kind : CircuitKind) {bound : ℕ} (hL : (f.exports kind).length ≤ bound) :
    (kindCheckM (r := r) f kind).QueryBound (kindCalls Zs r bound kind) := by
  unfold kindCheckM
  have hlen : (f.checked kind).length ≤ bound + 1 := by
    simp only [IdealFinal.checked, List.length_append]
    have : (f.tail kind).toList.length ≤ 1 := by cases f.tail kind <;> simp
    omega
  have hall : ((Zs kind).verifyAll (r := r) (f.checked kind)).QueryBound
      ((bound + 1) * (Zs kind).verifyCalls r) :=
    ((Zs kind).queryBound_verifyAll hr (hw kind) (hmid kind) _).mono
      (Nat.mul_le_mul_right _ hlen)
  have hlast : (match f.last kind with
      | some aW => (Zs kind).decideM (r := r) aW.1 aW.2
      | none => .pure true).QueryBound ((Zs kind).decideCalls r) := by
    cases f.last kind with
    | none => exact .pure _ _
    | some aW => exact queryBound_decideM _ _
  exact hall.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
    (hlast.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

variable (Zs) in
/-- **The calls of the minimal final verifier** at rate `r` with at most `bound kind` exported
certificates of each kind: for each kind, `verifyCalls` for each exported certificate and for
the tail certificate, and one decider. It does not depend on the number of steps. -/
def idealCalls (r : ℕ) (bound : CircuitKind → ℕ) : ℕ :=
  kindCalls Zs r (bound .light) .light + kindCalls Zs r (bound .refresh) .refresh

omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
/-- The closed form of `idealCalls`. -/
theorem idealCalls_eq (r : ℕ) (bound : CircuitKind → ℕ) :
    idealCalls Zs r bound =
      ((bound .light + 1) * (Zs .light).verifyCalls r + (Zs .light).decideCalls r) +
        ((bound .refresh + 1) * (Zs .refresh).verifyCalls r + (Zs .refresh).decideCalls r) :=
  rfl

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The calls of the minimal final verifier accept exactly when** each kind has at most its
bound of exported certificates and the check of each kind accepts. -/
theorem run_idealCheckM (O : Block F r c → Block F r c) (bound : CircuitKind → ℕ)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) :
    (idealCheckM bound f).run O = true ↔
      (∀ kind, (f.exports kind).length ≤ bound kind) ∧
        ∀ kind, (kindCheckM f kind).run O = true := by
  have hall : ∀ p : CircuitKind → Prop, (∀ kind, p kind) ↔ p .light ∧ p .refresh := fun p =>
    ⟨fun h => ⟨h _, h _⟩, fun h kind => by cases kind <;> [exact h.1; exact h.2]⟩
  rw [hall, hall]
  by_cases hL : (f.exports .light).length ≤ bound .light ∧
      (f.exports .refresh).length ≤ bound .refresh
  · simp only [idealCheckM, hL, and_self, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure',
      Bool.and_eq_true, true_and]
  · simp [idealCheckM, hL]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the minimal final verifier, when each kind has at most its bound of exported
certificates, hold the calls of the check of each kind. -/
theorem mem_trace_idealCheckM_kind (O : Block F r c → Block F r c) {bound : CircuitKind → ℕ}
    {f : IdealFinal (idealShape Zs PD AD ED hl)}
    (hL : ∀ kind, (f.exports kind).length ≤ bound kind)
    (kind : CircuitKind) {p : Block F r c × Block F r c}
    (hp : p ∈ (kindCheckM f kind).trace O) : p ∈ (idealCheckM bound f).trace O := by
  simp only [idealCheckM, hL, and_self, ↓reduceIte, OracleComp.trace_bind, List.mem_append]
  cases kind
  exacts [Or.inl hp, Or.inr (Or.inl hp)]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The minimal final verifier calls the permutation at most `idealCalls r bound` times**,
on every final proof: more exports of a kind than its bound cost no call. -/
theorem queryBound_idealCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : CircuitKind → ℕ)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) :
    (idealCheckM (r := r) bound f).QueryBound (idealCalls Zs r bound) := by
  by_cases hL : (f.exports .light).length ≤ bound .light ∧
      (f.exports .refresh).length ≤ bound .refresh
  · simp only [idealCheckM, hL, and_self, ↓reduceIte]
    exact ((queryBound_kindCheckM hr hw hmid f .light hL.1).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
        (queryBound_kindCheckM hr hw hmid f .refresh hL.2).bind
          (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b' (_ : True) =>
            OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
  · simp only [idealCheckM, hL, ↓reduceIte]
    exact .pure _ _

/-! ### The certificates the first-fail adversary ranges over -/

/-- The certificates of `kind` that the final verifier checks on a claim: the exported ones in
order, then the tail certificate. -/
def idealPicks (kind : CircuitKind)
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) : List (Zs kind).Entry :=
  (idealFinal claim).checked kind

/-! ### Knowledge soundness -/

section Sound

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]
  (R : IdealScheme T (idealShape Zs PD AD ED hl)) {decide : ℕ → T.Running → P → Prop}
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Claim T (P × IdealFinal (idealShape Zs PD AD ED hl)))}

omit [Fintype K] [DecidableEq PD] [DecidableEq AD] [DecidableEq ED] in
/-- **Off both kinds' bad events every checked certificate is good and the decider's witnesses
are near their accumulators**, on a permutation where the calls of the minimal final verifier
accept the adversary's claim, on the trace of the adversary followed by those calls. An accepted
final check has run the compiled verifier on every exported certificate and on the tail
certificate of each kind (`mem_trace_kindCheckM_checked`), so that trace holds the calls on
every certificate the first-fail adversary ranges over, which is what
`CompiledStep.extracts_of_not_firstFail` needs. -/
theorem checked_good_of_not_picksFirstBad
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    (hrun : (idealClaimCheckM bound (A.run (answer σ))).run σ = true)
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
      (idealPicks kind) (bound kind + 1) σ) :
    (∀ kind, ∀ C ∈ (idealFinal (A.run (answer σ))).checked kind,
      (Zs kind).EntryGood C₀ ec σ ((logGame A (idealClaimCheckM bound)).trace (answer σ)) C) ∧
      ∀ kind a W, (idealFinal (A.run (answer σ))).last kind = some (a, W) →
        (Zs kind).AccNear ((logGame A (idealClaimCheckM bound)).trace (answer σ)) a W := by
  have htr : ∀ e ∈ (logGame A (idealClaimCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  have hEa : ∀ kind, ¬ TraceEscapes (treeEsc roots (digestOf (r := r) (Zs kind).acc.digest)) []
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)) := fun kind h =>
    hgood kind (Or.inr (Or.inr h))
  obtain ⟨hlen, hkind⟩ := (run_idealCheckM σ bound _).mp hrun
  have hin : ∀ q ∈ (idealCheckM bound (idealFinal (A.run (answer σ)))).trace σ,
      ((Sum.inl q.1, q.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A (idealClaimCheckM bound)).trace (answer σ) := fun q hq =>
    mem_trace_logGame (answer σ) hq
  have htake : ∀ kind, (idealPicks kind (A.run (answer σ))).take (bound kind + 1) =
      (idealFinal (A.run (answer σ))).checked kind := fun kind => by
    rw [idealPicks]
    refine List.take_of_length_le ?_
    simp only [IdealFinal.checked, List.length_append]
    have : ((idealFinal (A.run (answer σ))).tail kind).toList.length ≤ 1 := by
      cases (idealFinal (A.run (answer σ))).tail kind <;> simp
    have := hlen kind
    omega
  refine ⟨fun kind C hC => ?_, fun kind a W hW => ?_⟩
  · refine entryGood_of_not_picksFirstBad (hfl kind) (hfn kind) (hal kind) (han kind)
      (hgood kind) (fun o ho q hq => ?_) (by rw [htake]; exact hC)
      (((run_kindCheckM σ _ kind).mp (hkind kind)).1 C hC)
    rw [htake] at ho
    exact hin q (mem_trace_idealCheckM_kind σ hlen kind (mem_trace_kindCheckM_checked σ ho hq))
  · exact accNear_of_decideM (hal kind) (han kind) (had kind) (har kind) htr (hEa kind)
      (((run_kindCheckM σ _ kind).mp (hkind kind)).2 a W hW) fun q hq =>
        hin q (mem_trace_idealCheckM_kind σ hlen kind (mem_trace_kindCheckM_last σ hW hq))

omit [Fintype K] in
/-- **Off both kinds' bad events the extraction of an accepted claim is valid.** Let every
satisfying assignment of a step circuit read as `IdealScheme.Binds` says. On a permutation
where the minimal final verifier accepts the adversary's claim and neither kind has the bad
event of its checked certificates with one adversary (`CompiledStep.PicksFirstBad`), the
extractor on the trace of the adversary followed by the final verifier's calls returns the
witnesses of a run on the schedule, two hash inputs that `Col` relates, or two different inputs with
one hash for the pending hash, the accumulator hash of a kind or the export hash of a kind.

The bad event and the extractor read one trace (`checked_good_of_not_picksFirstBad`). -/
theorem idealExtractionOf_valid (Col : HashInput T → HashInput T → Prop) (G : T.Running → Prop)
    {limit : ℕ}
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (top : ∀ (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) p,
      R.scheme.Accepts (fun n U p => decide n U p.1) claim → claim.proof = some p →
      G p.running)
    (col : ∀ j z0 zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j < limit → G U →
      (Zs kind).step.system.Sat x w →
      (⟨R.scheme.key, j, z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    (hacc : IdealAccepts R.toIdealState decide σ bound limit (A.run (answer σ)))
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
      (idealPicks kind) (bound kind + 1) σ) :
    (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
      (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ)) := by
  obtain ⟨accepted, hrun, hopens, hshort⟩ := hacc
  have htr : ∀ e ∈ (logGame A (idealClaimCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  obtain ⟨hC, hL⟩ := checked_good_of_not_picksFirstBad hfl hfn hal han had har hrun hgood
  refine R.extraction_valid
    (Sat := fun kind (x : Fin κ → F) (w : Fin k → F) => (Zs kind).step.system.Sat x w)
    (Rel := fun kind => (Zs kind).AccNear ((logGame A (idealClaimCheckM bound)).trace (answer σ)))
    (Good := fun kind => (Zs kind).EntryGood C₀ ec σ
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)))
    _ Col G hbind (fun kind C W hC hW => idealExtract_sat htr hC hW) good
    (fun j zi U kind x w one le => col j _ zi U kind x w one (lt_of_le_of_lt le hshort))
    accepted fun p proof => ?_
  have hfin : idealFinal (A.run (answer σ)) = p.decider.2 := by
    simp only [idealFinal, proof]
  rw [hfin] at hC hL
  exact ⟨top _ p accepted proof, hopens p proof, hC, hL⟩

variable (Zs) in
/-- **The error of the minimal final verifier at `n` queries**: for each kind,
`CompiledStep.chainFirstError` at that kind's bound and one more for the tail certificate, which
is the kind's step error once, at `n + (bound kind + 1) · verifyCalls r` queries, and the tree
escapes at each of the kind's two digests at `n` queries. The step error is not multiplied by
the number of certificates. -/
noncomputable def idealError (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound : CircuitKind → ℕ) (n : ℕ) : ℝ :=
  (Zs .light).chainFirstError r roots (err .light) (bound .light + 1) n +
    (Zs .refresh).chainFirstError r roots (err .refresh) (bound .refresh + 1) n

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- The closed form of `idealError`: each kind's step error once and its two tree escapes. -/
theorem idealError_eq (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound : CircuitKind → ℕ) (n : ℕ) :
    idealError Zs r roots err bound n =
      (err .light (n + (bound .light + 1) * (Zs .light).verifyCalls r) +
          (treeEscapeShare F r c roots (Zs .light).fresh.digest n : ℝ) +
          (treeEscapeShare F r c roots (Zs .light).acc.digest n : ℝ)) +
        (err .refresh (n + (bound .refresh + 1) * (Zs .refresh).verifyCalls r) +
          (treeEscapeShare F r c roots (Zs .refresh).fresh.digest n : ℝ) +
          (treeEscapeShare F r c roots (Zs .refresh).acc.digest n : ℝ)) :=
  rfl

omit [Fintype K] in
open Classical in
/-- **Knowledge soundness of the ideal scheme of variant R with the minimal final verifier, at
the abstract level, with the extractor of the trace alone.**

Hypotheses, each with the unit of the roadmap that discharges it.
* `hstep`: each kind's compiled step is sound within `err kind`. It is `compiled_sound` at the
  instance (unit U10).
* `hbind`: every satisfying assignment of a step circuit reads as `IdealScheme.Binds` says: the
  augmented transition, and the pending, accumulator and export digests of the output running
  instance as `Appends` or `Refreshes` with the exported statement. No certificate is bound. It
  is the soundness of the step circuits of variant R (unit U6, on the gadgets of unit U3).
* `good`, `top`, `col`: every reading's input running instance and every accepted claim's last
  running instance satisfy `G`, and `Col` holds of every mismatch of the state hash between a
  reading's output and an input at a step from `1` to below `limit` on a running instance with
  `G`. The final verifier checks the step count below `limit`, so `col` names no claim. With
  `G` true and `Col` any two different inputs with one hash they hold with no assumption
  (`ideal_knowledgeSound_plain`). Unit U7 takes `limit = q`, the depths below `q` for `G` and
  the collisions in range for `Col`, from the ranged layouts of unit U6.
* Collisions are outcomes, never excluded: of the state hash through `Col`, and of the pending
  hash, the accumulator hash of a kind and the export hash of a kind in
  `IdealExtraction.Valid`.

Against an adversary of at most `Q` permutation queries, the share of the permutations on
which the minimal final verifier accepts the adversary's claim and the extraction from the
trace of the adversary followed by the verifier's calls is not valid is at most `idealError`
at `Q + idealCalls r bound` queries, at any number of steps: for each kind the step's error
once, at `Q + idealCalls r bound + (bound kind + 1) · verifyCalls r` queries, and the tree
escapes at the kind's two digests. No term is multiplied by the number of certificates
(`CompiledStep.card_picksFirstBad_le`, after ePrint 2023/1646, Theorem 1).

Scope. The final verifier compares no two exported certificates and reads every one of them,
so its work grows with the run. The scheme is the device of the proof, not the deployed one. The
conclusion uses nothing of the decider `decide` beyond the hash equation that the last fresh
instance carries. -/
theorem ideal_knowledgeSound_trace (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop) {limit : ℕ}
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (top : ∀ (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) p,
      R.scheme.Accepts (fun n U p => decide n U p.1) claim → claim.proof = some p →
      G p.running)
    (col : ∀ j z0 zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j < limit → G U →
      (Zs kind).step.system.Sat x w →
      (⟨R.scheme.key, j, z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec r (err kind))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block F r c) | IdealAccepts R.toIdealState decide σ bound limit (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ))} : ℝ) ≤
      idealError Zs r roots err bound (Q + idealCalls Zs r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, (idealClaimCheckM (Zs := Zs) (PD := PD) (AD := AD) (ED := ED) (hl := hl)
      (T := T) (P := P) (r := r) bound o).QueryBound (idealCalls Zs r bound) := fun o =>
    queryBound_idealCheckM hr hw hmid bound _
  have hlight := card_picksFirstBad_le (hstep .light) roots (hfr .light) (har .light) hr
    (hw .light) (hmid .light) hA hG (idealPicks .light) (bound .light + 1)
  have hrefresh := card_picksFirstBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh)
    hr (hw .refresh) (hmid .refresh) hA hG (idealPicks .refresh) (bound .refresh + 1)
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      IdealAccepts R.toIdealState decide σ bound limit (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ))) ⊆
      (univ.filter fun σ : Perm (Block F r c) =>
        (Zs .light).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound) (idealPicks .light)
          (bound .light + 1) σ) ∪
      univ.filter fun σ : Perm (Block F r c) =>
        (Zs .refresh).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
          (idealPicks .refresh) (bound .refresh + 1) σ := by
    intro σ hσ
    obtain ⟨hacc, hbad⟩ := (mem_filter.mp hσ).2
    by_contra hnot
    simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at hnot
    refine hbad (idealExtractionOf_valid R Col G hbind good top col hfl hfn hal han had har
      hacc fun kind => ?_)
    cases kind
    exacts [hnot.1, hnot.2]
  have hcast := (Nat.cast_le (α := ℝ)).mpr ((card_le_card hsub).trans (card_union_le _ _))
  push_cast at hcast
  rw [idealError, add_mul]
  linarith

omit [Fintype K] in
open Classical in
/-- **Knowledge soundness of the ideal scheme of variant R with the minimal final verifier,
with any collision of the state hash.** It is `ideal_knowledgeSound_trace` with no condition
on running instances, at any `limit` on the step count: a valid extraction is the witnesses of
a run on the schedule from `z_0` to `z_n`, or two different inputs with one hash, for the state
hash, the pending hash, the accumulator hash of a kind or the export hash of a kind. Its hypotheses
are the soundness of each kind's compiled step (`hstep`, unit U10), what the step circuits bind
(`hbind`, unit U6), and the sizes of the trees and the rate. -/
theorem ideal_knowledgeSound_plain
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec r (err kind))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) (limit : ℕ) :
    (#{σ : Perm (Block F r c) | IdealAccepts R.toIdealState decide σ bound limit (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R.toIdealState (fun a b => a ≠ b ∧ R.scheme.hash a = R.scheme.hash b)
            (A.run (answer σ))} : ℝ) ≤
      idealError Zs r roots err bound (Q + idealCalls Zs r bound) *
        (Fintype.card (Block F r c)).factorial :=
  ideal_knowledgeSound_trace R _ (fun _ => True) hbind (fun _ _ _ _ => trivial)
    (fun _ _ _ _ => trivial) (fun _ _ _ _ _ _ _ _ _ _ _ hne heq => ⟨hne, heq⟩) hstep hfl hfn
    hal han hfr had har hr hw hmid hA bound

end Sound

end ProtogaLattice.Protocols.IVC
