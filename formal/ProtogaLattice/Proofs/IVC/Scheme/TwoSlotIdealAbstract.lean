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
