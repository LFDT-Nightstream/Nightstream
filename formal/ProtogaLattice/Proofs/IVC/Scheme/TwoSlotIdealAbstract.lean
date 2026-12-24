import ProtogaLattice.Spec.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange

/-!
# Knowledge soundness of the ideal scheme of variant R with the minimal final verifier

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Theorem 6.5.

The final verifier `IdealAccepts` compares no two exported certificates. The extraction still
goes through, because every dependence points from a later step to an earlier one: the witness
of step `i` comes from the tail certificate or from the certificate that a refresh step
`j > i` names, that certificate is identified by the witness of step `j` through the export
digest of the running instance after step `j`, which the walk already holds, and the witness of
the certificate's new accumulator comes from the decider or from a certificate of a refresh
step after `j`.

* `chainDigest_concat`, `hash_chainTop`, `chainTop_map_eq_some`: the chain digest of a list is
  the hash of `chainTop`, and a list whose `chainTop` is `(d, x)` ends in `x` after a list of
  digest `d`.
* `IdealWalk.Inv`: what the walk knows before it reads a step: every queued public input has a
  satisfying witness, each queue opens its pending digest, the next step's public input is the
  last of its kind's queue, each kind with an accumulator digest has an accumulator with that
  digest and a witness, and the unread exports open the export digest and are good.
* `IdealScheme.back_inv`: one step of `back` keeps `IdealWalk.Inv` or ends in two different
  inputs with one hash.
* `IdealScheme.walk_valid`, `IdealScheme.start_inv`, `IdealScheme.extraction_valid`: **the
  extraction of a claim with an accepted final proof is valid**, for any certificates with an
  extractor `ext` that turns a witness of a good certificate's new accumulator into satisfying
  witnesses of its public inputs and a witness of its old accumulator.
* `CompiledStep.EntryGood`, `CompiledStep.AccNear`, `idealExtract_sat`: on the compiled step, a
  good certificate is one the compiled verifier accepts with its calls in the trace and whose
  outcome has `Extracts`, and `idealExtract` is such an extractor for it.
* `CompiledStep.PicksBad`, `chainBad_iff_picksBad`, `card_picksBad_le`,
  `entryGood_of_not_picksBad`, `accNear_of_decideM`: the bad event of any family of
  certificates named by position, of which `ChainBad` is the case of a chain, its share, and
  off it the picked certificates are good and the decider's witness is near its accumulator.
* `run_verifyExports`, `run_kindCheckM`, `run_idealCheckM`, `idealCalls`,
  `queryBound_idealCheckM` and the `mem_trace` lemmas: the result and the calls of the minimal
  final verifier.
* `pickExport`, `idealPick`: the certificates of a kind that the final verifier checks, by
  position.
* `idealExtractionOf_valid`: off both kinds' bad events the extraction of an accepted claim is
  valid.
* `idealError`, `ideal_knowledgeSound_trace`, `ideal_knowledgeSound_plain`: **knowledge
  soundness of the ideal scheme with the minimal final verifier**, from the soundness of each
  kind's compiled step and what the step circuits bind.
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
with that digest and a witness; and the unread exports open the export digest and are good. -/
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
  exports : chainDigest R.expHash s.exports = R.exp U
  good : ∀ e ∈ s.exports, Good e.1 e.2

namespace IdealScheme

variable [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] [∀ kind, DecidableEq (I.Cert kind)]
  (R : IdealScheme T I)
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
    (hexp : chainDigest R.expHash s.exports = R.exp U)
    (hgood : ∀ e ∈ s.exports, Good e.1 e.2)
    (hb : match kind with
      | .light => R.Appends (R.read kind x w).1.running U (R.read kind x w).1.fresh
      | .refresh => R.Refreshes (R.read kind x w).1.running U (R.read kind x w).1.fresh
          (R.exported x w)) :
    match R.back ext kind x w s with
    | .inl e => ∀ {P : Type} (Col : HashInput T → HashInput T → Prop) (c : Claim T P),
        e.Valid R Col c
    | .inr s' => IdealWalk.Inv R Sat Rel Good (R.read kind x w).1.running
        (R.pub (R.read kind x w).1.fresh) s' := by
  cases kind with
  | light =>
    obtain ⟨hp, hh, he⟩ := hb
    simp only [back]
    split_ifs with htop
    · obtain ⟨e, hlast, hfst, hdrop⟩ := chainTop_map_eq_some R.pendHash htop
      refine ⟨hsat, fun j hj => ?_, ⟨e.2, ?_, hdrop⟩, fun j d hd => hacc j d (hh ▸ hd),
        hexp.trans he, hgood⟩
      · rw [hpend j, hp, Function.update_of_ne hj]
      · rw [hlast, ← hfst]
    · intro P Col c
      exact chainTop_collides R.pendHash
        (by rw [hpend, hp, Function.update_self]) htop
  | refresh =>
    obtain ⟨hin, hp, hold, hh, he⟩ := hb
    simp only [back]
    split_ifs with hexport hempty
    · obtain ⟨e, hlast, he', hdropE⟩ :=
        chainTop_map_eq_some (f := id) R.expHash (by simpa using hexport)
      have hmem : e ∈ s.exports := List.mem_of_getLast? hlast
      have hC := hgood e hmem
      simp only [id] at he'
      subst he'
      obtain ⟨a, W, hs, ha, hrel⟩ := hacc _ _ (by rw [hh, Function.update_self])
      rw [hs]
      simp only
      split_ifs with hnew htop
      · subst hnew
        obtain ⟨hws, hrelOld⟩ := hext _ _ W hC hrel
        have hfst : ((I.inputs _ (R.exported x w _)).zip (ext _ (R.exported x w _) W).1).map
            Prod.fst = I.inputs _ (R.exported x w _) :=
          List.map_fst_zip (le_of_eq hws.length_eq)
        obtain ⟨e, hlast', hfst', hdrop⟩ := chainTop_map_eq_some R.pendHash htop
        refine ⟨fun j e he => ?_, fun j hj => ?_, ⟨e.2, ?_, ?_⟩, fun j d hd => ?_, ?_,
          fun e he => hgood e (List.mem_of_mem_dropLast he)⟩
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
            exact ⟨_, _, by simp only [Function.update_self], hold d hd, hrelOld⟩
          · obtain ⟨a', W', hs', ha', hrel'⟩ :=
              hacc j d (by rw [hh, Function.update_of_ne hj]; exact hd)
            exact ⟨a', W', by simp only [Function.update_of_ne hj, hs'], ha', hrel'⟩
        · simpa using hdropE
      · subst hnew
        obtain ⟨hws, -⟩ := hext _ _ W hC hrel
        have hfst : ((I.inputs _ (R.exported x w _)).zip (ext _ (R.exported x w _) W).1).map
            Prod.fst = I.inputs _ (R.exported x w _) :=
          List.map_fst_zip (le_of_eq hws.length_eq)
        intro P Col c
        exact chainTop_collides R.pendHash (by rw [hfst, hin]) htop
      · intro P Col c
        exact ⟨hnew, ha⟩
    · intro P Col c
      exact chainTop_collides R.pendHash (by rw [hpend, hp, Function.update_self]) hempty
    · intro P Col c
      exact chainTop_collides R.expHash (hexp.trans he) hexport

/-- **The walk is valid.** Let every satisfying witness of a step circuit read as `Binds`
says, with an input running instance that satisfies `G`, let `ext` turn a witness of a good
certificate's new accumulator into satisfying witnesses of its public inputs and a witness of
its old accumulator, and let `Col` hold of every mismatch of the state hash at a running
instance with `G`. From step `i ≤ n` at a running instance with `G`, a position with
`IdealWalk.Inv` whose next public input carries `hash(vk, i, z_0, z_i, U)`, and witnesses `ws`
a valid run from `z_i` to the claim's `z_n`, the walk's result is valid for the claim. -/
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
      (i = 0 → zi = c.z0) → ws.length + i = c.steps → R.scheme.ValidRun zi ws →
      ws.foldl R.scheme.step zi = c.zn → (R.walk ext i c.z0 zi U s ws).Valid R Col c
  | 0, zi, U, s, ws, _, _, _, base, count, run, ends => by
    rw [base rfl] at run ends
    exact ⟨by simpa using count, run, ends⟩
  | i + 1, zi, U, s, ws, le, hG, inv, _, count, run, ends => by
    obtain ⟨y, inv, hout⟩ := inv (Nat.succ_pos i)
    obtain ⟨w, hlast, hdrop⟩ := inv.top
    have hsat : Sat (R.previous U) y w := inv.sat _ _ (List.mem_of_getLast? hlast)
    obtain ⟨⟨valid, next, hashed, cases⟩, hox, hb⟩ := hbind _ _ _ hsat
    unfold walk
    rw [hlast]
    simp only
    split_ifs with same zero
    · have start : (R.read (R.previous U) y w).1.z0 = c.z0 := congrArg HashInput.z0 same
      have index : (R.read (R.previous U) y w).1.iteration + 1 = i + 1 :=
        congrArg HashInput.iteration same
      have current : (R.read (R.previous U) y w).2.zNext = zi := congrArg HashInput.current same
      rcases cases with ⟨-, first, -⟩ | ⟨later, -, -⟩
      · refine ⟨by simp only [List.length_cons]; omega, ?_, ?_⟩
        · rw [← start, ← first]
          exact ⟨valid, by rw [← next, current]; exact run⟩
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
          (by simp only [List.length_cons]; omega) ⟨valid, ?_⟩ ?_
        · rw [← R.out_pub, carried, Input.prior, key, start,
            show (R.read (R.previous U) y w).1.iteration = i by omega]
        · rw [← next, current]
          exact run
        · rw [List.foldl_cons, ← next, current]
          exact ends
    · exact col (i + 1) zi U _ y w (by omega) le hG hsat (fun h => same h.symm)
        (hout.symm.trans (hox.trans hashed))

omit [DecidableEq I.PendDigest] [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)]
  [∀ kind, DecidableEq (I.Cert kind)] in
/-- **The walk starts with what it has to know.** At a final proof whose digests open at the
last running instance `U` and fresh instance `u`, whose exported and tail certificates are good
and whose deciders' accumulators have witnesses, the position `start` has `IdealWalk.Inv` at
`U` and the public input of `u`. -/
theorem start_inv
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    {U : T.Running} {u : T.Fresh} {f : IdealFinal I} (hopen : f.Opens R U u)
    (hE : ∀ e ∈ f.exports, Good e.1 e.2) (hT : ∀ kind C, f.tail kind = some C → Good kind C)
    (hL : ∀ kind a W, f.last kind = some (a, W) → Rel kind a W) :
    IdealWalk.Inv R Sat Rel Good U (R.pub u) (R.start ext U u f) := by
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
      simp only [tailInputs, hk, ↓reduceIte, List.append_nil]
    cases ht : f.tail kind with
    | none =>
      rw [(bare kind ht).1, ← hopen.pending kind, ← hin, (hopen.bare kind ht).1]
      rfl
    | some C =>
      obtain ⟨W, -, -, -, -, -, hfst⟩ := tailed kind C ht
      rw [hfst, hin, hopen.pending kind]
  · have hin : R.tailInputs U u f (R.previous U) = f.pending (R.previous U) ++ [R.pub u] := by
      simp only [tailInputs, ↓reduceIte]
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
(`IdealFinal.Opens`), whose exported and tail certificates are good and whose deciders'
accumulators have witnesses. Then the extraction is the witnesses of a valid run from `z_0` to
`z_n`, two hash inputs that `Col` relates, or two different inputs with one hash for one of
the three digests. No hypothesis relates two exported certificates. -/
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
    (final : ∀ p, c.proof = some p → G p.running ∧ p.decider.2.Opens R p.running p.fresh ∧
      (∀ e ∈ p.decider.2.exports, Good e.1 e.2) ∧
      (∀ kind C, p.decider.2.tail kind = some C → Good kind C) ∧
      ∀ kind a W, p.decider.2.last kind = some (a, W) → Rel kind a W) :
    (R.extraction ext c).Valid R Col c := by
  unfold extraction
  cases proof : c.proof with
  | none =>
    simp only [Scheme.Accepts, proof] at accepted
    exact ⟨accepted.1.symm, True.intro, accepted.2.symm⟩
  | some p =>
    obtain ⟨hG, hopen, hE, hT, hL⟩ := final p proof
    simp only [Scheme.Accepts, proof] at accepted
    obtain ⟨positive, out, -⟩ := accepted
    exact R.walk_valid c Col G hbind hext good col c.steps c.zn p.running _ [] le_rfl hG
      (fun _ => ⟨_, R.start_inv hext hopen hE hT hL, by rw [← R.out_pub, out]⟩)
      (fun zero => absurd zero (by omega)) (by simp) trivial rfl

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

/-- **The bad event of a family of certificates inside a final check**: the step fails against
the adversary restricted to one of the first `L` certificates that `pick` names, or the trace
of the adversary followed by the final check has an escape of `treeEsc` at the digest of
either tree. `ChainBad` is the case of a chain's entries. -/
def PicksBad (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (roots : Finset (Fin c → F)) (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool) (pick : ℕ → α → Z.Entry) (L : ℕ)
    (σ : Perm (Block F r c)) : Prop :=
  (∃ i < L, Z.Fails C₀ ec (stepAdversary A G (pick i)) σ) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
      ((logGame A G).trace (answer σ))

variable {Z}

omit [Fintype K] in
/-- The bad event of a chain is the bad event of its entries. -/
theorem chainBad_iff_picksBad {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} (log : α → Z.CertChain)
    (bound : ℕ) :
    Z.ChainBad C₀ ec roots A G log bound σ ↔
      Z.PicksBad C₀ ec roots A G (fun i o => (log o).entry i) bound σ :=
  Iff.rfl

omit [Fintype K] in
open Classical in
/-- **The bad event of a family of certificates is rare.** If the compiled step is sound
within `err`, then against a log adversary of at most `Q` queries whose final check asks at
most `g`, the bad event of the first `L` picked certificates has at most a `chainError` share
of the permutations at `Q + g` queries: `L · err` plus the tree escapes. -/
theorem card_picksBad_le {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℕ → ℝ}
    (hsound : Z.SoundWithin C₀ ec r err) (roots : Finset (Fin c → F))
    (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r) {Q g : ℕ} (hA : A.QueryBound Q)
    (hG : ∀ o, (G o).QueryBound g) (pick : ℕ → α → Z.Entry) (L : ℕ) :
    (#{σ : Perm (Block F r c) | Z.PicksBad C₀ ec roots A G pick L σ} : ℝ) ≤
      Z.chainError r roots err L (Q + g) * (Fintype.card (Block F r c)).factorial := by
  have hgame := logGame_queryBound hA hG
  have hfails := card_exists_fails_le hsound hA hG pick L
  have hescF := card_treeEscapes_digestOf_le roots hfr hgame
  have hescA := card_treeEscapes_digestOf_le roots har hgame
  have hsub : (univ.filter fun σ : Perm (Block F r c) => Z.PicksBad C₀ ec roots A G pick L σ) ⊆
      ((univ.filter fun σ : Perm (Block F r c) => ∃ i < L,
          Z.Fails C₀ ec (stepAdversary A G (pick i)) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
            ((logGame A G).trace (answer σ))) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
            ((logGame A G).trace (answer σ)) := by
    intro σ hσ
    simp only [mem_union, mem_filter, mem_univ, true_and]
    rcases (mem_filter.mp hσ).2 with h | h | h
    · exact Or.inl (Or.inl h)
    · exact Or.inl (Or.inr h)
    · exact Or.inr h
  have hcard := (card_le_card hsub).trans
    ((card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  rw [chainError, add_mul, add_mul]
  linarith

omit [Fintype K] in
/-- **Off the bad event a picked certificate is good** on the trace of the log adversary
followed by the final check, when the compiled verifier accepts it and that trace holds the
verifier's calls. -/
theorem entryGood_of_not_picksBad {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) {pick : ℕ → α → Z.Entry}
    {L : ℕ} (hgood : ¬ Z.PicksBad C₀ ec roots A G pick L σ) {i : ℕ} (hi : i < L)
    (hacc : (Z.verify (pick i (A.run (answer σ))).1 (pick i (A.run (answer σ))).2.1
      (pick i (A.run (answer σ))).2.2).run σ = true)
    (hin : ∀ p ∈ (Z.verify (pick i (A.run (answer σ))).1 (pick i (A.run (answer σ))).2.1
        (pick i (A.run (answer σ))).2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ)) :
    Z.EntryGood C₀ ec σ ((logGame A G).trace (answer σ)) (pick i (A.run (answer σ))) := by
  simp only [PicksBad, not_or, not_exists, not_and] at hgood
  exact ⟨hacc, hin, extracts_of_not_fails C₀ ec hfl hfn hal han hgood.2.1 hgood.2.2 hacc hin
    (hgood.1 i hi)⟩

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
/-- The verifier of the exports accepts exactly when the compiled verifier of its kind accepts
every exported certificate. -/
theorem run_verifyExports (O : Block F r c → Block F r c) :
    ∀ es : List (Σ kind, (Zs kind).Entry), (verifyExports Zs es).run O = true ↔
      ∀ e ∈ es, ((Zs e.1).verify e.2.1 e.2.2.1 e.2.2.2).run O = true
  | [] => by simp [verifyExports]
  | e :: es => by
    simp only [verifyExports, OracleComp.run_bind, OracleComp.run_map, Bool.and_eq_true,
      List.mem_cons, forall_eq_or_imp, run_verifyExports O es]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the verifier of the exports hold the calls of the compiled verifier on each
exported certificate. -/
theorem mem_trace_verifyExports (O : Block F r c → Block F r c) :
    ∀ {es : List (Σ kind, (Zs kind).Entry)} {e : Σ kind, (Zs kind).Entry}, e ∈ es →
      ∀ {p : Block F r c × Block F r c},
        p ∈ ((Zs e.1).verify e.2.1 e.2.2.1 e.2.2.2).trace O → p ∈ (verifyExports Zs es).trace O
  | e' :: es, e, he, p, hp => by
    simp only [verifyExports, OracleComp.trace_bind, OracleComp.trace_map, List.mem_append]
    rcases List.mem_cons.mp he with rfl | he
    · exact Or.inl hp
    · exact Or.inr (mem_trace_verifyExports O he hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The verifier of the exports calls the permutation at most the two kinds' `verifyCalls` an
exported certificate. -/
theorem queryBound_verifyExports (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) :
    ∀ es : List (Σ kind, (Zs kind).Entry), (verifyExports (r := r) Zs es).QueryBound
      (es.length * ((Zs .light).verifyCalls r + (Zs .refresh).verifyCalls r))
  | [] => .pure _ _
  | e :: es => by
    have hone : ((Zs e.1).verify (r := r) e.2.1 e.2.2.1 e.2.2.2).QueryBound
        ((Zs .light).verifyCalls r + (Zs .refresh).verifyCalls r) :=
      ((Zs e.1).verify_queryBound hr (hw e.1) (hmid e.1) e.2.1 e.2.2.1 e.2.2.2).mono (by
        cases e.1 <;> omega)
    have hb := hone.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun b (_ : True) => (queryBound_verifyExports hr hw hmid es).map (f := fun bs => b && bs)
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact hb

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind accepts exactly when the compiled verifier accepts the tail
certificate, if there is one, and the decider accepts the accumulator it reads, if there is
one. -/
theorem run_kindCheckM (O : Block F r c → Block F r c)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) (kind : CircuitKind) :
    (kindCheckM f kind).run O = true ↔
      (∀ C, f.tail kind = some C → ((Zs kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
        ∀ a W, f.last kind = some (a, W) → ((Zs kind).decideM a W).run O = true := by
  unfold kindCheckM
  rcases f.tail kind with _ | C <;> rcases f.last kind with _ | ⟨a, W⟩ <;>
    simp [OracleComp.run_bind, OracleComp.run_pure']

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of the compiled verifier on its tail
certificate. -/
theorem mem_trace_kindCheckM_tail (O : Block F r c → Block F r c)
    {f : IdealFinal (idealShape Zs PD AD ED hl)} {kind : CircuitKind} {C : (Zs kind).Entry}
    (h : f.tail kind = some C) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).verify C.1 C.2.1 C.2.2).trace O) : p ∈ (kindCheckM f kind).trace O := by
  simp only [kindCheckM, h, OracleComp.trace_bind, List.mem_append]
  exact Or.inl hp

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of its decider. -/
theorem mem_trace_kindCheckM_last (O : Block F r c → Block F r c)
    {f : IdealFinal (idealShape Zs PD AD ED hl)} {kind : CircuitKind}
    {a : AccInstance (Zs kind).acc.Digest K m κ ν} {W : AccWitness K k ν}
    (h : f.last kind = some (a, W)) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).decideM a W).trace O) : p ∈ (kindCheckM f kind).trace O := by
  simp only [kindCheckM, h, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind calls the permutation at most that kind's `verifyCalls` and
`decideCalls` times. -/
theorem queryBound_kindCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (f : IdealFinal (idealShape Zs PD AD ED hl))
    (kind : CircuitKind) :
    (kindCheckM (r := r) f kind).QueryBound
      ((Zs kind).verifyCalls r + (Zs kind).decideCalls r) := by
  unfold kindCheckM
  have htail : (match f.tail kind with
      | some C => (Zs kind).verify (r := r) C.1 C.2.1 C.2.2
      | none => .pure true).QueryBound ((Zs kind).verifyCalls r) := by
    cases f.tail kind with
    | none => exact .pure _ _
    | some C => exact (Zs kind).verify_queryBound hr (hw kind) (hmid kind) _ _ _
  have hlast : (match f.last kind with
      | some aW => (Zs kind).decideM (r := r) aW.1 aW.2
      | none => .pure true).QueryBound ((Zs kind).decideCalls r) := by
    cases f.last kind with
    | none => exact .pure _ _
    | some aW => exact queryBound_decideM _ _
  exact htail.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
    (hlast.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

variable (Zs) in
/-- The calls of the minimal final verifier at rate `r` with at most `bound` exported
certificates: the two kinds' `verifyCalls` an exported certificate, and for each kind one
tail certificate and one decider. It does not depend on the number of steps. -/
def idealCalls (r bound : ℕ) : ℕ :=
  bound * ((Zs .light).verifyCalls r + (Zs .refresh).verifyCalls r) +
    (((Zs .light).verifyCalls r + (Zs .light).decideCalls r) +
      ((Zs .refresh).verifyCalls r + (Zs .refresh).decideCalls r))

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The calls of the minimal final verifier accept exactly when** there are at most `bound`
exported certificates, the compiled verifier of its kind accepts each, and the check of each
kind accepts. -/
theorem run_idealCheckM (O : Block F r c → Block F r c) (bound : ℕ)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) :
    (idealCheckM bound f).run O = true ↔
      f.exports.length ≤ bound ∧
        (∀ e ∈ f.exports, ((Zs e.1).verify e.2.1 e.2.2.1 e.2.2.2).run O = true) ∧
        ∀ kind, (kindCheckM f kind).run O = true := by
  by_cases hL : f.exports.length ≤ bound
  · simp only [idealCheckM, hL, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure',
      Bool.and_eq_true, run_verifyExports, true_and]
    constructor
    · rintro ⟨⟨h, hlight⟩, hrefresh⟩
      exact ⟨h, fun kind => by cases kind <;> assumption⟩
    · rintro ⟨h, hkind⟩
      exact ⟨⟨h, hkind .light⟩, hkind .refresh⟩
  · simp [idealCheckM, hL]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the minimal final verifier on at most `bound` exports hold the calls of the
compiled verifier on each exported certificate. -/
theorem mem_trace_idealCheckM_export (O : Block F r c → Block F r c) {bound : ℕ}
    {f : IdealFinal (idealShape Zs PD AD ED hl)} (hL : f.exports.length ≤ bound)
    {e : Σ kind, (Zs kind).Entry} (he : e ∈ f.exports) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs e.1).verify e.2.1 e.2.2.1 e.2.2.2).trace O) :
    p ∈ (idealCheckM bound f).trace O := by
  simp only [idealCheckM, hL, ↓reduceIte, OracleComp.trace_bind, List.mem_append]
  exact Or.inl (mem_trace_verifyExports O he hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the minimal final verifier on at most `bound` exports hold the calls of the
check of each kind. -/
theorem mem_trace_idealCheckM_kind (O : Block F r c → Block F r c) {bound : ℕ}
    {f : IdealFinal (idealShape Zs PD AD ED hl)} (hL : f.exports.length ≤ bound)
    (kind : CircuitKind) {p : Block F r c × Block F r c}
    (hp : p ∈ (kindCheckM f kind).trace O) : p ∈ (idealCheckM bound f).trace O := by
  simp only [idealCheckM, hL, ↓reduceIte, OracleComp.trace_bind, List.mem_append]
  cases kind
  exacts [Or.inr (Or.inl hp), Or.inr (Or.inr (Or.inl hp))]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The minimal final verifier calls the permutation at most `idealCalls r bound` times**,
on every final proof: more than `bound` exports cost no call. -/
theorem queryBound_idealCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : ℕ)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) :
    (idealCheckM (r := r) bound f).QueryBound (idealCalls Zs r bound) := by
  by_cases hL : f.exports.length ≤ bound
  · simp only [idealCheckM, hL, ↓reduceIte]
    refine (((queryBound_verifyExports hr hw hmid f.exports).mono
      (Nat.mul_le_mul_right _ hL)).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun a (_ : True) => (queryBound_kindCheckM hr hw hmid f .light).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
          (queryBound_kindCheckM hr hw hmid f .refresh).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b' (_ : True) =>
              OracleComp.QueryBound.pure _ 0).mono ?_
    unfold idealCalls
    omega
  · simp only [idealCheckM, hL, ↓reduceIte]
    exact .pure _ _

/-! ### The certificates the union ranges over -/

/-- The exported certificate at position `i` of a claim's final proof when it is of `kind`,
and the blank certificate otherwise. -/
def pickExport (kind : CircuitKind) (i : ℕ)
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) : (Zs kind).Entry :=
  match (idealFinal claim).exports[i]? with
  | some e => if h : e.1 = kind then h ▸ e.2 else (Zs kind).blankEntry
  | none => (Zs kind).blankEntry

/-- The certificates of `kind` that the final verifier checks, by position: the exported
certificate at a position below `bound`, and the tail certificate at any other. -/
def idealPick (bound : ℕ) (kind : CircuitKind) (i : ℕ)
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) : (Zs kind).Entry :=
  if i < bound then pickExport kind i claim
  else ((idealFinal claim).tail kind).getD (Zs kind).blankEntry

omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
theorem idealPick_export {bound i : ℕ}
    {claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))}
    {e : Σ kind, (Zs kind).Entry} (hi : i < bound)
    (he : (idealFinal claim).exports[i]? = some e) : idealPick bound e.1 i claim = e.2 := by
  simp [idealPick, hi, pickExport, he]

omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
theorem idealPick_tail {bound : ℕ} {kind : CircuitKind}
    {claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))} {C : (Zs kind).Entry}
    (h : (idealFinal claim).tail kind = some C) : idealPick bound kind bound claim = C := by
  simp [idealPick, h]

/-! ### Knowledge soundness -/

section Sound

variable [DecidableEq PD] [DecidableEq ED] [∀ kind, DecidableEq (Zs kind).Entry]
  (R : IdealScheme T (idealShape Zs PD AD ED hl)) {decide : ℕ → T.Running → P → Prop}
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Claim T (P × IdealFinal (idealShape Zs PD AD ED hl)))}

omit [Fintype K] in
/-- **Off both kinds' bad events the extraction of an accepted claim is valid.** Let every
satisfying assignment of a step circuit read as `IdealScheme.Binds` says. On a permutation
where the minimal final verifier accepts the adversary's claim and neither kind has the bad
event of its checked certificates, the extractor on the trace of the adversary followed by the
final verifier's calls returns the witnesses of a valid run, two hash inputs that `Col`
relates, or two different inputs with one hash for one of the three digests. -/
theorem idealExtractionOf_valid (Col : HashInput T → HashInput T → Prop) (G : T.Running → Prop)
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (top : ∀ (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) p,
      R.scheme.Accepts (fun n U p => decide n U p.1) claim → claim.proof = some p →
      G p.running)
    (col : ∀ claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl)),
      R.scheme.Accepts (fun n U p => decide n U p.1) claim →
      ∀ j zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j ≤ claim.steps → G U →
        (Zs kind).step.system.Sat x w →
        (⟨R.scheme.key, j, claim.z0, zi, U⟩ : HashInput T) ≠
          (R.read kind x w).1.next (R.read kind x w).2 →
        R.scheme.hash ⟨R.scheme.key, j, claim.z0, zi, U⟩ =
          R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
        Col ⟨R.scheme.key, j, claim.z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    {bound : ℕ} {σ : Perm (Block F r c)}
    (hacc : IdealAccepts R decide σ bound (A.run (answer σ)))
    (hgood : ∀ kind, ¬ (Zs kind).PicksBad C₀ ec roots A (idealClaimCheckM bound)
      (idealPick bound kind) (bound + 1) σ) :
    (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
      (A.run (answer σ))).Valid R Col (A.run (answer σ)) := by
  obtain ⟨accepted, hrun, hopens⟩ := hacc
  have htr : ∀ e ∈ (logGame A (idealClaimCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  have hEa : ∀ kind, ¬ TraceEscapes (treeEsc roots (digestOf (r := r) (Zs kind).acc.digest)) []
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)) := fun kind h =>
    hgood kind (Or.inr (Or.inr h))
  refine R.extraction_valid
    (Sat := fun kind (x : Fin κ → F) (w : Fin k → F) => (Zs kind).step.system.Sat x w)
    (Rel := fun kind => (Zs kind).AccNear ((logGame A (idealClaimCheckM bound)).trace (answer σ)))
    (Good := fun kind => (Zs kind).EntryGood C₀ ec σ
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)))
    _ Col G hbind (fun kind C W hC hW => idealExtract_sat htr hC hW) good
    (col _ accepted) accepted fun p proof => ?_
  have hfin : idealFinal (A.run (answer σ)) = p.decider.2 := by
    simp only [idealFinal, proof]
  have hrun' : (idealCheckM bound p.decider.2).run σ = true := by
    rw [← hfin]
    exact hrun
  obtain ⟨hlen, hver, hkind⟩ := (run_idealCheckM σ bound _).mp hrun'
  have hin : ∀ q ∈ (idealCheckM bound p.decider.2).trace σ,
      ((Sum.inl q.1, q.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A (idealClaimCheckM bound)).trace (answer σ) := fun q hq =>
    mem_trace_logGame (answer σ) (by
      rw [idealClaimCheckM, hfin]
      exact hq)
  refine ⟨top _ p accepted proof, hopens p proof, fun e he => ?_, fun kind C hC => ?_,
    fun kind a W hW => ?_⟩
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp he
    have hpick := idealPick_export (bound := bound) (claim := A.run (answer σ))
      (lt_of_lt_of_le hi hlen) (by rw [hfin]; exact List.getElem?_eq_getElem hi)
    have key := entryGood_of_not_picksBad (hfl _) (hfn _) (hal _) (han _) (hgood _)
      (i := i) (by omega) (by rw [hpick]; exact hver _ he)
      (by rw [hpick]; exact fun q hq => hin q (mem_trace_idealCheckM_export σ hlen he hq))
    rwa [hpick] at key
  · have hpick := idealPick_tail (bound := bound) (claim := A.run (answer σ))
      (by rw [hfin]; exact hC)
    have key := entryGood_of_not_picksBad (hfl kind) (hfn kind) (hal kind) (han kind)
      (hgood kind) (i := bound) (Nat.lt_succ_self _)
      (by rw [hpick]; exact ((run_kindCheckM σ _ kind).mp (hkind kind)).1 C hC)
      (by
        rw [hpick]
        exact fun q hq => hin q (mem_trace_idealCheckM_kind σ hlen kind
          (mem_trace_kindCheckM_tail σ hC hq)))
    rwa [hpick] at key
  · exact accNear_of_decideM (hal kind) (han kind) (had kind) (har kind) htr (hEa kind)
      (((run_kindCheckM σ _ kind).mp (hkind kind)).2 a W hW) fun q hq =>
        hin q (mem_trace_idealCheckM_kind σ hlen kind (mem_trace_kindCheckM_last σ hW hq))

variable (Zs) in
/-- **The error of the minimal final verifier at `n` queries**: for each kind, the step's error
once for each of at most `bound` exported certificates and once for the tail certificate, and
the tree escapes at each digest. -/
noncomputable def idealError (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound n : ℕ) : ℝ :=
  (Zs .light).chainError r roots (err .light) (bound + 1) n +
    (Zs .refresh).chainError r roots (err .refresh) (bound + 1) n

omit [Fintype K] in
open Classical in
/-- **Knowledge soundness of the ideal scheme of variant R with the minimal final verifier, at
the abstract level, with the extractor of the trace alone.**

Hypotheses, each with the unit of the roadmap that discharges it.
* `hstep`: each kind's compiled step is sound within `err kind`. It is `compiled_sound` at the
  instance (unit U10).
* `hbind`: every satisfying assignment of a step circuit reads as `IdealScheme.Binds` says: the
  augmented transition, and the pending, accumulator and export digests of the output running
  instance as `Appends` or `Refreshes`. It is the soundness of the step circuits of variant R
  (unit U6, on the gadgets of unit U3).
* `good`, `top`, `col`: every reading's input running instance and every accepted claim's last
  running instance satisfy `G`, and `Col` holds of every mismatch of the state hash at a
  running instance with `G`. With `G` true and `Col` any two different inputs with one hash
  they hold with no assumption (`ideal_knowledgeSound_plain`). Unit U7 takes the depths below
  `q` for `G` and the collisions in range for `Col`, from the ranged layouts of unit U6.
* Collisions are outcomes, never excluded: of the state hash through `Col`, and of the pending
  hash, the accumulator hash and the export hash in `IdealExtraction.Valid`.

Against an adversary of at most `Q` permutation queries, the share of the permutations on
which the minimal final verifier accepts the adversary's claim and the extraction from the
trace of the adversary followed by the verifier's calls is not valid is at most `idealError`
at `Q + idealCalls r bound` queries, at any number of steps.

Scope. The final verifier compares no two exported certificates and reads every one of them,
so its work grows with the run. The scheme is the device of the proof, not the deployed one. The
bound has the step's error once a checked certificate. The conclusion uses nothing of the
decider `decide` beyond the hash equation that the last fresh instance carries. -/
theorem ideal_knowledgeSound_trace (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop)
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (top : ∀ (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) p,
      R.scheme.Accepts (fun n U p => decide n U p.1) claim → claim.proof = some p →
      G p.running)
    (col : ∀ claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl)),
      R.scheme.Accepts (fun n U p => decide n U p.1) claim →
      ∀ j zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j ≤ claim.steps → G U →
        (Zs kind).step.system.Sat x w →
        (⟨R.scheme.key, j, claim.z0, zi, U⟩ : HashInput T) ≠
          (R.read kind x w).1.next (R.read kind x w).2 →
        R.scheme.hash ⟨R.scheme.key, j, claim.z0, zi, U⟩ =
          R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
        Col ⟨R.scheme.key, j, claim.z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec r (err kind))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | IdealAccepts R decide σ bound (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R Col (A.run (answer σ))} : ℝ) ≤
      idealError Zs r roots err bound (Q + idealCalls Zs r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, (idealClaimCheckM (Zs := Zs) (PD := PD) (AD := AD) (ED := ED) (hl := hl)
      (T := T) (P := P) (r := r) bound o).QueryBound (idealCalls Zs r bound) := fun o =>
    queryBound_idealCheckM hr hw hmid bound _
  have hlight := card_picksBad_le (hstep .light) roots (hfr .light) (har .light) hA hG
    (idealPick bound .light) (bound + 1)
  have hrefresh := card_picksBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh) hA hG
    (idealPick bound .refresh) (bound + 1)
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      IdealAccepts R decide σ bound (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R Col (A.run (answer σ))) ⊆
      (univ.filter fun σ : Perm (Block F r c) =>
        (Zs .light).PicksBad C₀ ec roots A (idealClaimCheckM bound) (idealPick bound .light)
          (bound + 1) σ) ∪
      univ.filter fun σ : Perm (Block F r c) =>
        (Zs .refresh).PicksBad C₀ ec roots A (idealClaimCheckM bound)
          (idealPick bound .refresh) (bound + 1) σ := by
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
on running instances: a valid extraction is the witnesses of a valid run from `z_0` to `z_n`,
or two different inputs with one hash, for the state hash, the pending hash, the accumulator
hash of a kind or the export hash. Its hypotheses are the soundness of each kind's compiled
step (`hstep`) and what the step circuits bind (`hbind`). -/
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
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | IdealAccepts R decide σ bound (A.run (answer σ)) ∧
        ¬ (idealExtractionOf R C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R (fun a b => a ≠ b ∧ R.scheme.hash a = R.scheme.hash b)
            (A.run (answer σ))} : ℝ) ≤
      idealError Zs r roots err bound (Q + idealCalls Zs r bound) *
        (Fintype.card (Block F r c)).factorial :=
  ideal_knowledgeSound_trace R _ (fun _ => True) hbind (fun _ _ _ _ => trivial)
    (fun _ _ _ _ => trivial) (fun _ _ _ _ _ _ _ _ _ _ _ _ hne heq => ⟨hne, heq⟩) hstep hfl hfn
    hal han hfr had har hr hw hmid hA bound

end Sound

end ProtogaLattice.Protocols.IVC
