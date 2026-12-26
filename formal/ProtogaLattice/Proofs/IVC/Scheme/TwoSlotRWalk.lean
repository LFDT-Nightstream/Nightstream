import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete

/-!
# The ideal scheme's extractor on the honest prover's claim returns the run

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". The extractor of the ideal scheme (`IdealScheme.extraction`) walks from
the last step down and ends early with two hash inputs whenever a check of the walk fails. On
the honest prover's claim no check fails: the walk's position follows the prover's books, and
its result is the run's witnesses. This needs layouts that read back what they write
(`StepReads`) and an extractor of one certificate that recovers the witnesses the honest
certificate holds (`Recovers`).

* `chainTop_concat`, `zip_map_fst_snd`, `zip_ofFn`, `filterMap_find_of_nodup`: lists.
* `IdealScheme.walk_one`, `IdealScheme.walk_succ`, `IdealScheme.back_light`,
  `IdealScheme.back_refresh`, `IdealScheme.start_queue_some`, `IdealScheme.start_acc_some`,
  `IdealScheme.start_queue_none`, `IdealScheme.start_acc_none`: the walk, one step of it and
  its start, when their checks pass.
* `StepReads`: a layout reads back what it writes.
* `trail`: the honest prover's states along a run.
* `Follows`, `Recovers`: the walk's position follows a prover's state, and an extractor of one
  certificate recovers the witnesses of a state's honest certificate.
* `ideal_read_entry`, `tailSet_previous`: the reading of a step instance, and the uncertified
  instances of the last fresh instance's kind.
* `walk_back`: one step back of the walk from a position that follows a folded state.
* `run_mem_trail`: the last state of a run is on its trail.
* `walk_first`, `walk_advance`, `walk_run`, `start_follows`: the walk at the base step, below a
  step of the honest prover, along a run, and where it starts.
* `extraction_honest`: **the extraction of the honest prover's claim is the run's witnesses.**
-/

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

/-- The hash input that gives the digest of a list with `x` appended. -/
theorem chainTop_concat {D α : Type} (h : Option (D × α) → D) (l : List α) (x : α) :
    chainTop h (l ++ [x]) = some (chainDigest h l, x) := by
  simp [chainTop]

theorem zip_map_fst_snd {α β : Type} (l : List (α × β)) :
    (l.map Prod.fst).zip (l.map Prod.snd) = l := by
  induction l with
  | nil => rfl
  | cons e l ih => simp only [List.map_cons, List.zip_cons_cons, ih]

theorem zip_ofFn {α β : Type} {n : ℕ} (f : Fin n → α) (g : Fin n → β) :
    (List.ofFn f).zip (List.ofFn g) = List.ofFn fun a => (f a, g a) := by
  refine List.ext_getElem (by simp) fun i h₁ h₂ => ?_
  simp

/-- Looking the first component of every pair of a list up in a list that holds those pairs,
and only pairs of that list, returns the list when no first component repeats. -/
theorem filterMap_find_of_nodup {α β : Type} [DecidableEq α] {l L : List (α × β)}
    (hsub : ∀ e ∈ l, e ∈ L) (hback : ∀ e ∈ L, e ∈ l) (hnd : (l.map Prod.fst).Nodup) :
    ((l.map Prod.fst).filterMap fun x => L.find? fun e => e.1 = x) = l := by
  rw [List.filterMap_map]
  have hfind : ∀ e ∈ l, (L.find? fun e' => decide (e'.1 = e.1)) = some e := fun e he => by
    cases hf : L.find? (fun e' => decide (e'.1 = e.1)) with
    | none =>
      have := List.find?_eq_none.mp hf _ (hsub e he)
      simp at this
    | some e' =>
      have he' : e'.1 = e.1 := by simpa using List.find?_some hf
      exact congrArg some (List.inj_on_of_nodup_map hnd (hback e' (List.mem_of_find?_eq_some hf))
        he he')
  calc l.filterMap ((fun x => L.find? fun e => decide (e.1 = x)) ∘ Prod.fst)
      = l.filterMap some := List.filterMap_congr fun e he => hfind e he
    _ = l := List.filterMap_some

namespace IdealScheme

variable {T : Types} {I : IdealShape} [DecidableEq I.Pub] [DecidableEq I.PendDigest]
  [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)]
  (R : IdealScheme T I)
  (ext : ∀ kind, I.Cert kind → I.Word kind → List I.Wit × I.Word kind)

/-- **The walk at the first step** whose entry reads as the hash input it holds: the step's
witness and the witnesses found. -/
theorem walk_one {z0 zi : T.State} {U : T.Running} {s : IdealWalk I} {ws : List T.Witness}
    {k : CircuitKind} {x : I.Pub} {w : I.Wit} {rd : Input T × Output T} (hk : R.previous U = k)
    (hq : (s.queue k).getLast? = some (x, w)) (hrd : R.read k x w = rd)
    (hn : rd.1.next rd.2 = ⟨R.scheme.key, 1, z0, zi, U⟩) :
    R.walk ext 1 z0 zi U s ws = .history (rd.1.witness :: ws) := by
  subst hk hrd
  unfold walk
  simp only [hq, hn, ite_true]

/-- **The walk below a step past the first** whose entry reads as the hash input it holds and
whose `back` passes: the walk below, from the reading's state and running instance. -/
theorem walk_succ {i : ℕ} {z0 zi : T.State} {U : T.Running} {s s' : IdealWalk I}
    {ws : List T.Witness} {k : CircuitKind} {x : I.Pub} {w : I.Wit} {rd : Input T × Output T}
    (hk : R.previous U = k) (hq : (s.queue k).getLast? = some (x, w)) (hrd : R.read k x w = rd)
    (hn : rd.1.next rd.2 = ⟨R.scheme.key, i + 1, z0, zi, U⟩) (hi : i ≠ 0)
    (hb : R.back ext k x w ⟨Function.update s.queue k (s.queue k).dropLast, s.acc, s.exports⟩ =
      .inr s') :
    R.walk ext (i + 1) z0 zi U s ws =
      R.walk ext i z0 rd.1.zi rd.1.running s' (rd.1.witness :: ws) := by
  subst hk hrd
  rw [walk]
  simp only [hq, hn, ite_true, hi, ite_false, hb]

/-- **One step of the extractor below a light step** whose kind's queue ends in the folded
instance's public input on the pending digest before the step. -/
theorem back_light {x : I.Pub} {w : I.Wit} {rd : Input T × Output T} {s : IdealWalk I}
    (hrd : R.read .light x w = rd)
    (h : chainTop R.pendHash ((s.queue (R.previous rd.1.running)).map Prod.fst) =
      some (R.pend rd.1.running (R.previous rd.1.running), R.pub rd.1.fresh)) :
    R.back ext .light x w s = .inr s := by
  subst hrd
  unfold back
  exact ite_eq_left h

/-- **One step of the extractor below a refresh step** whose checks pass: the unread exports of
the folded instance's kind `k` end in a certificate `C` with the exported statement on the
export digest before the step, the queue of `k` is empty, the accumulator of `k` is the new one
of `C` with a witness `W`, and the certificate's public inputs open the pending digest with the
folded instance's public input appended. -/
theorem back_refresh {x : I.Pub} {w : I.Wit} {rd : Input T × Output T} {s : IdealWalk I}
    {k : CircuitKind} {St : I.Stmt} {C : I.Cert k} {W : I.Word k}
    (hrd : R.read .refresh x w = rd) (hk : R.previous rd.1.running = k)
    (hSt : R.exported x w = St)
    (he : chainTop (R.expHash k) ((s.exports k).map (R.stmt k)) = some (R.exp rd.1.running k, St))
    (hq : chainTop R.pendHash ((s.queue k).map Prod.fst) = none)
    (hC : (s.exports k).getLast? = some C) (ha : s.acc k = some (I.new k C, W))
    (ht : chainTop R.pendHash (((I.inputs k C).zip (ext k C W).1).map Prod.fst) =
      some (R.pend rd.1.running k, R.pub rd.1.fresh)) :
    R.back ext .refresh x w s =
      .inr ⟨Function.update s.queue k ((I.inputs k C).zip (ext k C W).1),
        Function.update s.acc k (some (I.old k C, (ext k C W).2)),
        Function.update s.exports k (s.exports k).dropLast⟩ := by
  subst hrd hk hSt
  unfold back
  simp only [he, hq, hC, ha, ht, ite_true]

omit [DecidableEq I.PendDigest] [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] in
/-- The start's queue of a kind with a tail certificate and a decider's witness. -/
theorem start_queue_some {U : T.Running} {u : T.Fresh} {f : IdealFinal I} {kind : CircuitKind}
    {C : I.Cert kind} {a : I.Acc kind} {W : I.Word kind} (ht : f.tail kind = some C)
    (hl : f.last kind = some (a, W)) :
    (R.start ext U u f).queue kind = (R.tailInputs U u f kind).filterMap fun x =>
      ((I.inputs kind C).zip (ext kind C W).1).find? fun e => e.1 = x := by
  simp only [start, ht, hl]

omit [DecidableEq I.PendDigest] [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] in
/-- The start's accumulator of a kind with a tail certificate and a decider's witness. -/
theorem start_acc_some {U : T.Running} {u : T.Fresh} {f : IdealFinal I} {kind : CircuitKind}
    {C : I.Cert kind} {a : I.Acc kind} {W : I.Word kind} (ht : f.tail kind = some C)
    (hl : f.last kind = some (a, W)) :
    (R.start ext U u f).acc kind = some (I.old kind C, (ext kind C W).2) := by
  simp only [start, ht, hl]

omit [DecidableEq I.PendDigest] [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] in
/-- The start's queue of a kind with no tail certificate. -/
theorem start_queue_none {U : T.Running} {u : T.Fresh} {f : IdealFinal I} {kind : CircuitKind}
    (ht : f.tail kind = none) : (R.start ext U u f).queue kind = [] := by
  simp only [start, ht]

omit [DecidableEq I.PendDigest] [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest]
  [∀ kind, DecidableEq (I.Acc kind)] in
/-- The start's accumulator of a kind with no tail certificate. -/
theorem start_acc_none {U : T.Running} {u : T.Fresh} {f : IdealFinal I} {kind : CircuitKind}
    (ht : f.tail kind = none) : (R.start ext U u f).acc kind = f.last kind := by
  simp only [start, ht]

end IdealScheme

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  [Fact (NonSquare q r)] [NeZero N]

/-- **A layout reads back what it writes**, with `Checked` what a refresh circuit's statement
meets: at every input and output that the circuit binds and serves, with an iteration `i` such
that `i + 1 < q` and both depths below `q`, the reading of the written assignment has the
written hash input after the step, state `z_i`, running instance, witness and public input of
the fresh instance, and past the base step a refresh circuit's reading exports the written
statement. -/
def StepReads (kind : CircuitKind) (lay : R.Layout kind)
    (Checked : CircuitKind → RStmt q → Prop) : Prop :=
  ∀ inp out, R.Binds kind inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
    (kind = .refresh → 0 < inp.iteration →
      Checked inp.running.1.schedule.previous inp.proof.2) →
    (∀ slot, inp.running.1.schedule.depths.get slot < q) →
    (lay.read (lay.write inp out)).1.next (lay.read (lay.write inp out)).2 = inp.next out ∧
      (lay.read (lay.write inp out)).1.zi = inp.zi ∧
      (lay.read (lay.write inp out)).1.running = inp.running ∧
      (lay.read (lay.write inp out)).1.witness = inp.witness ∧
      pub (X := X) (lay.read (lay.write inp out)).1.fresh = pub (X := X) inp.fresh ∧
      (kind = .refresh → 0 < inp.iteration →
        (lay.read (lay.write inp out)).1.proof.2 = inp.proof.2)

/-- The honest prover's states along a run from `ps` after step `i`: `ps` and the state after
each further step. -/
noncomputable def trail (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (lay : ∀ kind, R.Layout kind) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (z0 : X.shape.State) : ℕ → R.ProverState → List X.shape.Witness → List R.ProverState
  | _, ps, [] => [ps]
  | i, ps, ω :: ωs => ps :: trail H G lay O z0 (i + 1) (R.advance H G lay O z0 i ps ω) ωs

/-- **The walk's position follows a prover's state**, for accumulator witnesses `Rel`: each
kind's queue holds the kind's uncertified step instances, each kind's accumulator is the book's
with a witness in `Rel`, and each kind's unread exports are the book's certificates. -/
structure Follows (Rel : ∀ kind, R.Acc kind → R.Word → Prop) (ps : R.ProverState)
    (w : IdealWalk R.shape) : Prop where
  queue : ∀ kind, w.queue kind = R.tailSet ps kind
  acc : ∀ kind aW, (ps.book kind).acc = some aW →
    ∃ W, w.acc kind = some (aW.1, W) ∧ Rel kind aW.1 W
  exports : ∀ kind, w.exports kind = (ps.book kind).exports

/-- **An extractor of one certificate recovers the honest certificate of a state's kind**, for
accumulator witnesses `Rel`: from a witness in `Rel` of the new accumulator of the certificate
over the kind's uncertified step instances, it returns the witnesses of that certificate's
family and a witness in `Rel` of its old accumulator. -/
def Recovers (ext : ∀ kind, R.Cert kind → R.Word → List (Fin (2 ^ ℓz) → ZMod q) × R.Word)
    (Rel : ∀ kind, R.Acc kind → R.Word → Prop) (G : R.Certifier)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (ps : R.ProverState)
    (kind : CircuitKind) : Prop :=
  ∀ W, Rel kind (R.certNew ((ps.book kind).certify G O (R.tailSet ps kind)).1) W →
    (ext kind ((ps.book kind).certify G O (R.tailSet ps kind)).1 W).1 =
        List.ofFn (family (R.steps kind).fresh.width ((R.tailSet ps kind).map Prod.snd) 0) ∧
      Rel kind (R.certOld ((ps.book kind).certify G O (R.tailSet ps kind)).1)
        (ext kind ((ps.book kind).certify G O (R.tailSet ps kind)).1 W).2

/-- The ideal scheme reads the step instance of an assignment with `1` in column `0` as its
layout reads the assignment. -/
theorem ideal_read_entry (lay : ∀ kind, R.Layout kind) (kind : CircuitKind)
    {z : Fin (2 ^ ℓz) → Fin q} (h0 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) :
    (R.ideal lay).read kind (R.entryOf kind z).1 (R.entryOf kind z).2 = (lay kind).read z := by
  show (lay kind).read (R.assignment kind _ _) = _
  refine congrArg _ ?_
  unfold assignment entryOf
  simp only [ofZ_toZ]
  exact (X.cs kind).assign_pubOf h0

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The uncertified step instances of the last fresh instance's kind end in that instance. -/
theorem tailSet_previous (ps : R.ProverState) :
    R.tailSet ps ps.running.1.schedule.previous =
      (ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z] := by
  rw [tailSet, ite_eq_left rfl]

section Walk

variable [DecidableEq K] {G : R.Certifier}
  {ext : ∀ kind, R.Cert kind → R.Word → List (Fin (2 ^ ℓz) → ZMod q) × R.Word}
  {Rel : ∀ kind, R.Acc kind → R.Word → Prop}

/-- **The walk below a step that reads back as the honest prover's.** -/
theorem walk_back (hG : G.Correct R O C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1) (lay : ∀ kind, R.Layout kind)
    {i : ℕ} (hi : i ≠ 0) {z0 : X.shape.State} {ω : X.shape.Witness} {ps ps' : R.ProverState}
    {k : CircuitKind} (hkind : ps.running.1.schedule.kind X.cap = k)
    (hprev' : ps'.running.1.schedule.previous = k) (hbook : ps'.book = (R.fold G O ps).2)
    (h1 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps'.z j = 1)
    (rnext : ((lay k).read ps'.z).1.next ((lay k).read ps'.z).2 =
      ⟨X.ppElems, i + 1, z0, ps'.zi, ps'.running⟩)
    (rzi : ((lay k).read ps'.z).1.zi = ps.zi)
    (rrun : ((lay k).read ps'.z).1.running = ps.running)
    (rwit : ((lay k).read ps'.z).1.witness = ω)
    (rpub : pub (X := X) ((lay k).read ps'.z).1.fresh = pub (X := X) ps.fresh)
    (rst : k = .refresh → ((lay k).read ps'.z).1.proof.2 = (R.fold G O ps).1)
    (htr : ps.Tracks R) (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hsat : ∀ e ∈ R.tailSet ps ps.running.1.schedule.previous,
      (R.steps ps.running.1.schedule.previous).step.system.Sat e.1 e.2)
    (hrec : k = .refresh → R.Recovers ext Rel G O ps ps.running.1.schedule.previous)
    (w : IdealWalk R.shape) (ws : List X.shape.Witness) (hF : R.Follows Rel ps' w) :
    ∃ w', R.Follows Rel ps w' ∧
      (R.ideal lay).walk ext (i + 1) z0 ps'.zi ps'.running w ws =
        (R.ideal lay).walk ext i z0 ps.zi ps.running w' (ω :: ws) := by
  have hpub : pub ps.fresh = (R.entryOf ps.running.1.schedule.previous ps.z).1 := by
    rw [← htr.kind]
    exact htr.fresh
  have hts := R.tailSet_previous ps
  have hqlast : (w.queue k).getLast? = some ((R.entryOf k ps'.z).1, (R.entryOf k ps'.z).2) := by
    rw [hF.queue, tailSet, ite_eq_left hprev'.symm, List.getLast?_concat]
  have hrd := R.ideal_read_entry lay k h1
  have hq0 : ∀ j, Function.update w.queue k (w.queue k).dropLast j = (ps'.book j).pending := by
    intro j
    by_cases hj : j = k
    · subst hj
      rw [Function.update_self, hF.queue, tailSet, ite_eq_left hprev'.symm,
        List.dropLast_concat]
    · rw [Function.update_of_ne hj, hF.queue, tailSet,
        ite_eq_right fun e => hj (e.trans hprev'), List.append_nil]
  have htop : chainTop R.pendHash
      ((R.tailSet ps ps.running.1.schedule.previous).map Prod.fst) =
      some (ps.running.2.pend.get ps.running.1.schedule.previous, pub ps.fresh) := by
    rw [hts, List.map_append, List.map_singleton, chainTop_concat, htr.pending, hpub]
  cases k with
  | light =>
    have hb' : ps'.book = Function.update ps.book ps.running.1.schedule.previous
        ⟨(ps.book ps.running.1.schedule.previous).pending ++
            [R.entryOf ps.running.1.schedule.previous ps.z],
          (ps.book ps.running.1.schedule.previous).acc,
          (ps.book ps.running.1.schedule.previous).exports⟩ :=
      hbook.trans (congrArg Prod.snd (R.fold_light G O hkind))
    have hpend : ∀ j, (ps'.book j).pending = R.tailSet ps j := by
      intro j
      rw [hb']
      by_cases hj : j = ps.running.1.schedule.previous
      · subst hj
        rw [Function.update_self]
        exact hts.symm
      · rw [Function.update_of_ne hj, tailSet, ite_eq_right hj, List.append_nil]
    have hacc : ∀ j, (ps'.book j).acc = (ps.book j).acc := by
      intro j
      rw [hb']
      by_cases hj : j = ps.running.1.schedule.previous
      · subst hj
        rw [Function.update_self]
      · rw [Function.update_of_ne hj]
    have hexp : ∀ j, (ps'.book j).exports = (ps.book j).exports := by
      intro j
      rw [hb']
      by_cases hj : j = ps.running.1.schedule.previous
      · subst hj
        rw [Function.update_self]
      · rw [Function.update_of_ne hj]
    refine ⟨⟨Function.update w.queue .light (w.queue .light).dropLast, w.acc, w.exports⟩,
      ⟨fun j => (hq0 j).trans (hpend j), fun j aW h => hF.acc j aW ((hacc j).trans h),
        fun j => (hF.exports j).trans (hexp j)⟩, ?_⟩
    rw [(R.ideal lay).walk_succ ext hprev' hqlast hrd rnext hi
      ((R.ideal lay).back_light ext hrd ?_), rzi, rrun, rwit]
    show chainTop R.pendHash ((Function.update w.queue .light (w.queue .light).dropLast
      ((lay .light).read ps'.z).1.running.1.schedule.previous).map Prod.fst) =
      some (((lay .light).read ps'.z).1.running.2.pend.get
        ((lay .light).read ps'.z).1.running.1.schedule.previous,
        pub ((lay .light).read ps'.z).1.fresh)
    rw [rrun, rpub, hq0, hpend]
    exact htop
  | refresh =>
    obtain ⟨hxs, hold, -, -, Wn, hbk⟩ := Book.certify_correct R hG
      (ps.book ps.running.1.schedule.previous) (hbooks _)
      (set := (ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z])
      (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _)) (hts ▸ hsat)
    have hfold := R.fold_refresh G O hkind
    have hb' : ps'.book = Function.update ps.book ps.running.1.schedule.previous
        ⟨[], some (R.certNew ((ps.book ps.running.1.schedule.previous).certify G O
            ((ps.book ps.running.1.schedule.previous).pending ++
              [R.entryOf ps.running.1.schedule.previous ps.z])).1, Wn),
          (ps.book ps.running.1.schedule.previous).exports ++
            [((ps.book ps.running.1.schedule.previous).certify G O
              ((ps.book ps.running.1.schedule.previous).pending ++
                [R.entryOf ps.running.1.schedule.previous ps.z])).1]⟩ :=
      hbook.trans ((congrArg Prod.snd hfold).trans
        (congrArg (Function.update ps.book ps.running.1.schedule.previous) hbk))
    obtain ⟨W, hsacc, hrel⟩ := hF.acc ps.running.1.schedule.previous _
      (by rw [hb', Function.update_self])
    have hr := hrec rfl
    unfold Recovers at hr
    rw [hts] at hr
    obtain ⟨hwits, hrelold⟩ := hr W hrel
    have hlen : ((ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z]).length =
        (R.steps ps.running.1.schedule.previous).fresh.width := by
      rw [R.length_refresh_set htr hkind, hwidth]
    generalize hC : ((ps.book ps.running.1.schedule.previous).certify G O
      ((ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z])).1 = C at *
    have hzip : (R.shape.inputs ps.running.1.schedule.previous C).zip
        (ext ps.running.1.schedule.previous C W).1 =
        (ps.book ps.running.1.schedule.previous).pending ++
          [R.entryOf ps.running.1.schedule.previous ps.z] := by
      show (List.ofFn C.1.xs).zip _ = _
      rw [hxs, hwits, ofFn_family (by rw [List.length_map]; exact hlen),
        ofFn_family (by rw [List.length_map]; exact hlen), zip_map_fst_snd]
    have hrun := congrArg (fun U : Running X.shape.Acc × RState q => U.1.schedule.previous) rrun
    have hSt : (R.ideal lay).exported (R.entryOf .refresh ps'.z).1 (R.entryOf .refresh ps'.z).2 =
        R.stmt C :=
      (congrArg (fun p : Input R.types × Output R.types => p.1.proof.2) hrd).trans
        ((rst rfl).trans (congrArg Prod.fst hfold))
    refine ⟨_, ?_, (R.ideal lay).walk_succ ext hprev' hqlast hrd rnext hi
      ((R.ideal lay).back_refresh ext (C := C) (W := W) hrd hrun hSt ?_ ?_ ?_ hsacc ?_) |>.trans
        (by rw [rzi, rrun, rwit])⟩
    · refine ⟨fun j => ?_, fun j aW hacc => ?_, fun j => ?_⟩
      · by_cases hj : j = ps.running.1.schedule.previous
        · subst hj
          show Function.update _ _ _ _ = _
          rw [Function.update_self, hzip]
          exact hts.symm
        · show Function.update _ _ _ _ = _
          rw [Function.update_of_ne hj]
          show Function.update w.queue .refresh (w.queue .refresh).dropLast j = _
          rw [hq0, hb', Function.update_of_ne hj, tailSet, ite_eq_right hj, List.append_nil]
      · by_cases hj : j = ps.running.1.schedule.previous
        · subst hj
          refine ⟨(ext _ C W).2, ?_, hold aW hacc ▸ hrelold⟩
          show Function.update _ _ _ _ = _
          rw [Function.update_self, ← hold aW hacc]
          rfl
        · obtain ⟨W', h1', h2'⟩ := hF.acc j aW (by
            rw [hb', Function.update_of_ne hj]
            exact hacc)
          refine ⟨W', ?_, h2'⟩
          show Function.update _ _ _ _ = _
          rw [Function.update_of_ne hj]
          exact h1'
      · by_cases hj : j = ps.running.1.schedule.previous
        · subst hj
          show Function.update _ _ _ _ = _
          rw [Function.update_self]
          show (w.exports _).dropLast = _
          rw [hF.exports, hb', Function.update_self, List.dropLast_concat]
        · show Function.update _ _ _ _ = _
          rw [Function.update_of_ne hj]
          show w.exports j = _
          rw [hF.exports, hb', Function.update_of_ne hj]
    · show chainTop (R.expHash ps.running.1.schedule.previous)
        ((w.exports ps.running.1.schedule.previous).map fun C => R.stmt C) =
        some (((lay .refresh).read ps'.z).1.running.2.exp.get ps.running.1.schedule.previous,
          R.stmt C)
      rw [rrun, hF.exports, hb', Function.update_self, List.map_append, List.map_singleton,
        chainTop_concat, htr.exports]
    · show chainTop R.pendHash ((Function.update w.queue .refresh (w.queue .refresh).dropLast
        ps.running.1.schedule.previous).map Prod.fst) = none
      rw [hq0, hb', Function.update_self]
      rfl
    · show (w.exports ps.running.1.schedule.previous).getLast? = some C
      rw [hF.exports, hb', Function.update_self, List.getLast?_concat]
    · rw [hzip]
      show chainTop R.pendHash _ =
        some (((lay .refresh).read ps'.z).1.running.2.pend.get ps.running.1.schedule.previous,
          pub ((lay .refresh).read ps'.z).1.fresh)
      rw [rrun, rpub, ← hts]
      exact htop

end Walk

section Start

variable [DecidableEq K] {G : R.Certifier}
  {ext : ∀ kind, R.Cert kind → R.Word → List (Fin (2 ^ ℓz) → ZMod q) × R.Word}
  {Rel : ∀ kind, R.Acc kind → R.Word → Prop}

omit [DecidableEq K] in
/-- **The walk starts at a position that follows the last state**, for a correct certifier
and a last state whose books follow it and are correct: when no kind's uncertified step
instances repeat a public input, the extractor of one certificate recovers each kind's tail
certificate, and the decider's witnesses are in `Rel`. -/
theorem start_follows (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1) (lay : ∀ kind, R.Layout kind)
    {ps : R.ProverState} (htr : ps.Tracks R) (hbooks : ∀ kind, (ps.book kind).Correct R O C₀)
    (hone : ∀ j : Fin (2 ^ ℓz), j.val = 0 → ps.z j = 1)
    (hsat : (X.cs ps.fresh.kind).satC ps.z = true)
    (hnodup : ∀ kind, ((R.tailSet ps kind).map Prod.fst).Nodup)
    (hrec : ∀ kind, R.tailSet ps kind ≠ [] → R.Recovers ext Rel G O ps kind)
    (hlast : ∀ kind aW, (R.final G O ps).last kind = some aW → Rel kind aW.1 aW.2) :
    R.Follows Rel ps ((R.ideal lay).start ext ps.running ps.fresh
      ((R.final G O ps).withExports R fun kind => (ps.book kind).exports)) := by
  refine ⟨fun kind => ?_, fun kind aW hacc => ?_, fun kind => rfl⟩
  · by_cases hne : R.tailSet ps kind = []
    · have ht : ((R.final G O ps).withExports R fun kind => (ps.book kind).exports).tail kind =
          none := by
        show (if R.tailSet ps kind = [] then none else some _) = none
        exact ite_eq_left hne
      rw [(R.ideal lay).start_queue_none ext ht, hne]
    · obtain ⟨hxs, -, -, -, Wn, hbk⟩ := Book.certify_correct R hG (ps.book kind)
        (hbooks kind) hne (R.tailSet_sat hsys htr hbooks hone hsat kind)
      have ht : ((R.final G O ps).withExports R fun kind => (ps.book kind).exports).tail kind =
          some ((ps.book kind).certify G O (R.tailSet ps kind)).1 := by
        show (if R.tailSet ps kind = [] then none else some _) = some _
        exact ite_eq_right hne
      have hl : (R.final G O ps).last kind =
          some (R.certNew ((ps.book kind).certify G O (R.tailSet ps kind)).1, Wn) := by
        show (if R.tailSet ps kind = [] then _ else _) = _
        rw [ite_eq_right hne, hbk]
      obtain ⟨hw, -⟩ := hrec kind hne Wn (hlast kind _ hl)
      rw [(R.ideal lay).start_queue_some ext ht hl]
      show ((R.tailInputs ps.running ps.fresh (R.final G O ps) kind).filterMap fun x =>
        ((List.ofFn ((ps.book kind).certify G O (R.tailSet ps kind)).1.1.xs).zip
          (ext kind ((ps.book kind).certify G O (R.tailSet ps kind)).1 Wn).1).find?
            fun e => e.1 = x) = _
      rw [R.tailInputs_final htr O kind, hxs, hw, zip_ofFn,
        show (fun a => (family (R.steps kind).fresh.width ((R.tailSet ps kind).map Prod.fst) 0 a,
            family (R.steps kind).fresh.width ((R.tailSet ps kind).map Prod.snd) 0 a)) =
          family (R.steps kind).fresh.width (R.tailSet ps kind) (0, 0) from funext fun a => by
            rw [family_map _ Prod.fst hne 0 (0, 0) a, family_map _ Prod.snd hne 0 (0, 0) a]]
      refine filterMap_find_of_nodup (fun e he => mem_ofFn_family (by
        rw [hwidth]
        exact R.length_tailSet_le htr kind) (0, 0) he) (fun e he => ?_) (hnodup kind)
      obtain ⟨a, rfl⟩ := (List.mem_ofFn' _ _).mp he
      exact family_mem _ hne _ a
  · by_cases hne : R.tailSet ps kind = []
    · have ht : ((R.final G O ps).withExports R fun kind => (ps.book kind).exports).tail kind =
          none := by
        show (if R.tailSet ps kind = [] then none else some _) = none
        exact ite_eq_left hne
      have hl : (R.final G O ps).last kind = some aW := by
        show (if R.tailSet ps kind = [] then _ else _) = _
        rw [ite_eq_left hne, hacc]
      rw [(R.ideal lay).start_acc_none ext ht]
      exact ⟨aW.2, hl, hlast kind aW hl⟩
    · obtain ⟨-, hold, -, -, Wn, hbk⟩ := Book.certify_correct R hG (ps.book kind)
        (hbooks kind) hne (R.tailSet_sat hsys htr hbooks hone hsat kind)
      have ht : ((R.final G O ps).withExports R fun kind => (ps.book kind).exports).tail kind =
          some ((ps.book kind).certify G O (R.tailSet ps kind)).1 := by
        show (if R.tailSet ps kind = [] then none else some _) = some _
        exact ite_eq_right hne
      have hl : (R.final G O ps).last kind =
          some (R.certNew ((ps.book kind).certify G O (R.tailSet ps kind)).1, Wn) := by
        show (if R.tailSet ps kind = [] then _ else _) = _
        rw [ite_eq_right hne, hbk]
      obtain ⟨-, hro⟩ := hrec kind hne Wn (hlast kind _ hl)
      rw [(R.ideal lay).start_acc_some ext ht hl]
      refine ⟨_, ?_, hold aW hacc ▸ hro⟩
      rw [← hold aW hacc]
      rfl

end Start

section Run

variable [DecidableEq K] {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {lay : ∀ kind, R.Layout kind} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}
  {ext : ∀ kind, R.Cert kind → R.Word → List (Fin (2 ^ ℓz) → ZMod q) × R.Word}
  {Rel : ∀ kind, R.Acc kind → R.Word → Prop}

omit [DecidableEq K] in
/-- The last state of a run is on its trail. -/
theorem run_mem_trail (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (lay : ∀ kind, R.Layout kind) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (z0 : X.shape.State) : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
      R.run H G lay O z0 i ps ωs ∈ R.trail H G lay O z0 i ps ωs
  | [], _, _ => List.mem_singleton.mpr rfl
  | _ :: ωs, i, _ => List.mem_cons_of_mem _ (run_mem_trail H G lay O z0 ωs (i + 1) _)

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepComplete kind (lay kind) (R.Certified O))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
  (hcapq : X.cap < q) (hread : ∀ kind, R.StepReads kind (lay kind) (R.Certified O))

include hlay hread in
/-- **The walk at the base step of the honest run** ends with the step's witness and the
witnesses found. -/
theorem walk_first (hq : 1 < q) (ω : X.shape.Witness) (valid : X.valid z0 ω)
    (w : IdealWalk R.shape) (ws : List X.shape.Witness)
    (hF : R.Follows Rel (R.first H lay z0 ω) w) :
    (R.ideal lay).walk ext 1 z0 (R.first H lay z0 ω).zi (R.first H lay z0 ω).running w ws =
      .history (ω :: ws) := by
  have htr : R.scheme.Transition
      ⟨X.ppElems, 0, z0, z0, R.scheme.default, H.blank, ω, (H.blankProof, R.blankStmt)⟩
      ⟨X.F z0 ω, R.scheme.default, R.stateHash ⟨X.ppElems, 1, z0, X.F z0 ω, R.scheme.default⟩⟩ :=
    (Scheme.extend_transition X.scheme R.extension _ _).mpr
      ⟨valid, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩
  have hbinds := R.binds_of_transition (kind := .light) htr (fun h => absurd h (lt_irrefl 0))
    nofun
  obtain ⟨h0, -⟩ := hlay .light _ _ hbinds hq (Or.inl rfl) nofun
  obtain ⟨rnext, -, -, rwit, -, -⟩ := hread .light _ _ hbinds hq (Or.inl rfl) nofun
    (fun slot => by cases slot <;> exact Nat.pos_of_ne_zero (NeZero.ne q))
  have hqlast : (w.queue .light).getLast? =
      some ((R.entryOf .light (R.first H lay z0 ω).z).1,
        (R.entryOf .light (R.first H lay z0 ω).z).2) := by
    rw [hF.queue, tailSet, ite_eq_left (show CircuitKind.light =
      (R.first H lay z0 ω).running.1.schedule.previous from rfl), List.getLast?_concat]
  have e : ((lay .light).read (R.first H lay z0 ω).z).1.witness = ω := rwit
  refine ((R.ideal lay).walk_one ext (k := .light) rfl hqlast
    (R.ideal_read_entry lay .light h0) rnext).trans ?_
  rw [e]

include hb hsys hG hwidth hlay correct hcapq hread in
/-- **The walk below a step of the honest prover**: from a position that follows the state
after step `i ≥ 1`, the walk from step `i + 1` is the walk from step `i` at a position that
follows the state before, with the step's witness found, when the extractor of one certificate
recovers the certificate over the folded instance's kind. -/
theorem walk_advance {i : ℕ} {ps : R.ProverState} (h : ps.Honest R O C₀ lat z0 i)
    (hi : 1 ≤ i) (hlt : i + 1 < q) (ω : X.shape.Witness) (valid : X.valid ps.zi ω)
    (hrec : R.Recovers ext Rel G O ps ps.running.1.schedule.previous)
    (w : IdealWalk R.shape) (ws : List X.shape.Witness)
    (hF : R.Follows Rel (R.advance H G lay O z0 i ps ω) w) :
    ∃ w', R.Follows Rel ps w' ∧
      (R.ideal lay).walk ext (i + 1) z0 (R.advance H G lay O z0 i ps ω).zi
          (R.advance H G lay O z0 i ps ω).running w ws =
        (R.ideal lay).walk ext i z0 ps.zi ps.running w' (ω :: ws) := by
  have h' := R.advance_honest hb hsys hG hwidth hlay correct h hi hlt ω valid
  obtain ⟨hbinds, hcert⟩ := R.advance_binds hsys hG hwidth correct h hi ω valid
  obtain ⟨rnext, rzi, rrun, rwit, rpub, rst⟩ := hread _ _ _ hbinds hlt (Or.inr rfl)
    (fun hk _ => hcert hk) (fun slot => lt_of_le_of_lt (h.tracks.within slot) hcapq)
  refine R.walk_back hG hwidth lay (Nat.pos_iff_ne_zero.mp hi) rfl ?_ rfl h'.one rnext rzi rrun
    rwit rpub
    (fun hk => rst hk hi) h.tracks h.books
    (R.tailSet_sat hsys h.tracks h.books h.one h.sat _) (fun _ => hrec) w ws hF
  show (R.latticeFold H ps).2.1.schedule.previous = _
  rw [R.latticeFold_schedule H ps]
  rfl

include hb hsys hG hwidth hlay correct hcapq hread in
/-- **The walk along the honest run**: from a position that follows the run's last state, the
walk from the last step is the walk from step `i` at a position that follows the state after
step `i`, with the run's witnesses found, when the extractor of one certificate recovers the
certificate of every state on the trail. -/
theorem walk_run : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → 1 ≤ i → i + ωs.length < q → R.scheme.ValidRun ps.zi ωs →
    (∀ p ∈ R.trail H G lay O z0 i ps ωs, ∀ kind, R.tailSet p kind ≠ [] →
      R.Recovers ext Rel G O p kind) →
    ∀ (w : IdealWalk R.shape) (ws : List X.shape.Witness),
      R.Follows Rel (R.run H G lay O z0 i ps ωs) w →
      ∃ w', R.Follows Rel ps w' ∧
        (R.ideal lay).walk ext (i + ωs.length) z0 (R.run H G lay O z0 i ps ωs).zi
            (R.run H G lay O z0 i ps ωs).running w ws =
          (R.ideal lay).walk ext i z0 ps.zi ps.running w' (ωs ++ ws)
  | [], _, _, _, _, _, _, _, w, _, hF => ⟨w, hF, rfl⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩, hrec, w, ws, hF => by
    have hlt : i + 1 < q := by
      simp only [List.length_cons] at fits
      omega
    have next := R.advance_honest hb hsys hG hwidth hlay correct h hi hlt ω valid
    obtain ⟨w₁, hF₁, e₁⟩ := walk_run ωs (i + 1) _ next (by omega)
      (by simp only [List.length_cons] at fits; omega) later
      (fun p hp => hrec p (List.mem_cons_of_mem _ hp)) w ws hF
    obtain ⟨w₂, hF₂, e₂⟩ := R.walk_advance hb hsys hG hwidth hlay correct hcapq hread h hi hlt
      ω valid (hrec ps (List.mem_cons_self ..) _ (by
        rw [R.tailSet_previous]
        exact List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))) w₁ (ωs ++ ws) hF₁
    refine ⟨w₂, hF₂, ?_⟩
    rw [show i + (ω :: ωs).length = i + 1 + ωs.length by
      simp only [List.length_cons]
      omega]
    exact e₁.trans e₂

include hb hsys hG hwidth hlay correct hcapq hread in
/-- **The extraction of the honest prover's claim is the run's witnesses.** Take the
hypotheses under which the honest run satisfies its step circuits (`prove_honest`), a cap below
`q` and layouts that read back what they write (`StepReads`). Let `ext` recover, for accumulator
witnesses `Rel`, the honest certificate of every state on the run's trail and kind with
uncertified step instances (`Recovers`); let the decider's witnesses of the final proof be in
`Rel`; and let no kind's uncertified step instances at the end repeat a public input. Then the
extractor of the ideal scheme with `ext`, on the honest prover's claim of a valid run of
`n ≥ 1` steps with `n < q`, returns the run's witnesses: no check of its walk fails, so it
returns no two inputs of a hash. -/
theorem extraction_honest (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.scheme.ValidRun z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (hrec : ∀ p ∈ R.trail H G lay O z0 1 (R.first H lay z0 ω) ωs, ∀ kind,
      R.tailSet p kind ≠ [] → R.Recovers ext Rel G O p kind)
    (hlast : ∀ kind aW,
      (R.final G O (R.run H G lay O z0 1 (R.first H lay z0 ω) ωs)).last kind = some aW →
        Rel kind aW.1 aW.2)
    (hnodup : ∀ kind,
      ((R.tailSet (R.run H G lay O z0 1 (R.first H lay z0 ω) ωs) kind).map Prod.fst).Nodup) :
    (R.ideal lay).extraction ext ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
      R.proveIdeal H G lay O z0 (ω :: ωs)⟩ = .history (ω :: ωs) := by
  have hlen : (ω :: ωs).length = 1 + ωs.length := by
    simp only [List.length_cons]
    omega
  have hq : 1 < q := by omega
  have start := R.first_honest (O := O) (C₀ := C₀) hb hlay correct (z0 := z0) hq ω valid.1
  obtain ⟨honest, state⟩ := R.prove_honest hb hsys hG hwidth hlay correct ω ωs valid short
  have hF := R.start_follows (ext := ext) (Rel := Rel) hsys hG hwidth lay honest.tracks
    honest.books honest.one honest.sat hnodup
    (fun kind => hrec _ (R.run_mem_trail H G lay O z0 ωs 1 _) kind) hlast
  obtain ⟨w₁, hF₁, e₁⟩ := R.walk_run hb hsys hG hwidth hlay correct hcapq hread ωs 1 _ start
    le_rfl (by omega) valid.2 hrec _ [] hF
  show (R.ideal lay).walk ext (ω :: ωs).length z0 ((ω :: ωs).foldl R.scheme.step z0)
    (R.run H G lay O z0 1 (R.first H lay z0 ω) ωs).running _ [] = _
  rw [← state, hlen, e₁,
    R.walk_first hlay hread hq ω valid.1 w₁ (ωs ++ []) hF₁, List.append_nil]

end Run

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
