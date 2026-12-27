import ProtogaLattice.Implementation.FPrime.TwoSlot.CloseLane
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSound
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepPre
import ProtogaLattice.Proofs.FPrime.TwoSlot.AccVerifierComplete

/-!
# Soundness and completeness of the closing lane of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
closing lane `closeLaneFC` (`Implementation.FPrime.TwoSlot.CloseLane`) holds exactly of inputs
that open: its rows give `CloseIn.Opens`, and from inputs with `CloseIn.Opens` the prover's
assignment makes every row hold. Each part's meaning comes from the proved meaning of its
gadget: `rStateHashFC_sound`, `digestFC_sound`, `wfFC_sound` and `openFC_sound`.

* `CheckIf`, `Check`: a circuit with no result that holds exactly of a predicate of the
  assignment below its start, and `CheckIf.guard`, `CheckIf.seq`, `CheckIf.each`,
  `CheckIf.compute` to put such circuits together.
* `pendVal`, `pendSlotsFC_sound`: the digest of the live members of a list of places.
* `PendOpens`, `AccOpens`, `CloseKindIn.Opens`, `stateVal`, `CloseIn.StateOpens`,
  `CloseIn.Opens`: **what the lane checks**, on values.
* `closePendFC_check`, `closeAccFC_check`, `openFC_check`, `closeStateFC_check`,
  `closeLaneFC_check`: each part holds exactly of its predicate.
* `closeLaneFC_sound`, `closeLaneFC_complete`: **the lane's rows give `CloseIn.Opens`, and the
  prover's assignment makes them hold of inputs with `CloseIn.Opens`.**
* `liveMembers`, `pendVal_eq_chainVal`, `PendOpens.chain`, `PendOpens.of_chain`: the digest of
  the live members is the chain digest of a list of at most `cap` members, and every such list
  is the live members of some places.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-! ## Circuits that hold exactly of a predicate -/

/-- **A circuit with no result holds exactly of `P`** from the start `n`, on assignments with
`S`: its assumptions hold from every later start, its rows give `P`, `P` is its precondition,
and `P` reads only the columns below `n`. -/
structure CheckIf (S : Env Q → Prop) (c : FormalCircuit Q Unit) (n : ℕ) (P : Env Q → Prop) :
    Prop where
  assume : ∀ m, n ≤ m → c.Assumptions m
  sound : ∀ m env, S env → c.Spec m env → P env
  pre : ∀ m env, n ≤ m → S env → P env → c.Pre m env
  stable : ∀ env env' : Env Q, (∀ i < n, env' i = env i) → S env → P env → P env'

/-- A circuit that holds exactly of `P` on every assignment. -/
abbrev Check (c : FormalCircuit Q Unit) (n : ℕ) (P : Env Q → Prop) : Prop :=
  CheckIf (fun _ => True) c n P

namespace CheckIf

variable {a b : FormalCircuit Q Unit} {n : ℕ} {S P : Env Q → Prop}

theorem of_check (h : Check a n P) (S : Env Q → Prop) : CheckIf S a n P :=
  ⟨h.assume, fun m env _ => h.sound m env trivial, fun m env hm _ => h.pre m env hm trivial,
    fun env env' hag _ => h.stable env env' hag trivial⟩

/-- **A check, then a check that needs the first one's predicate.** -/
theorem guard (ha : Check a n S) (hb : CheckIf S b n P) :
    Check (a.andThen fun _ => b) n fun env => S env ∧ P env where
  assume m hm := ⟨ha.assume m hm, hb.assume _ (hm.trans (a.le_next m))⟩
  sound m env _ h :=
    ⟨ha.sound m env trivial h.1, hb.sound _ env (ha.sound m env trivial h.1) h.2⟩
  pre m env hm _ h :=
    FormalCircuit.andThen_pre_of (ha.assume m hm) (ha.pre m env hm trivial h.1)
      fun env' hs hag =>
        hb.pre _ env' (hm.trans (a.le_next m)) (ha.sound m env' trivial hs)
          (hb.stable env env' (fun i hi => hag i (lt_of_lt_of_le hi hm)) h.1 h.2)
  stable env env' hag _ h := ⟨ha.stable env env' hag trivial h.1, hb.stable env env' hag h.1 h.2⟩

/-- **Two checks in turn.** -/
theorem seq (ha : Check a n S) (hb : Check b n P) :
    Check (a.andThen fun _ => b) n fun env => S env ∧ P env :=
  guard ha (of_check hb S)

/-- **One check for each index.** -/
theorem each {k : ℕ} {f : Fin k → FormalCircuit Q Unit} {P : Fin k → Env Q → Prop}
    (h : ∀ i, Check (f i) n (P i)) : Check (eachFC f) n fun env => ∀ i, P i env where
  assume m hm :=
    (forFC_assume () f (fun _ _ => True) (fun _ _ _ _ _ => trivial) fun i m' hm' =>
      ⟨(h i).assume m' (hm.trans hm'), trivial⟩).1
  sound m env _ hs i := by
    obtain ⟨m', hm'⟩ := forFC_spec () f hs i
    exact (h i).sound m' env trivial hm'
  pre m env hm _ hP :=
    forFC_pre_of () f fun i m' hm' env' hag =>
      ⟨(h i).assume m' (hm.trans hm'), (h i).pre m' env' (hm.trans hm') trivial
        ((h i).stable env env' (fun j hj => hag j (lt_of_lt_of_le hj hm)) trivial (hP i))⟩
  stable env env' hag _ hP i := (h i).stable env env' hag trivial (hP i)

/-- **A computed value, then a check of it.** `c` computes forms whose value `ev` is `V` of the
assignment on assignments with `S`, and `k` holds exactly of `P` of that value. -/
theorem compute {α γ : Type} {c : FormalCircuit Q α} {k : α → FormalCircuit Q Unit}
    {D : α → ℕ → Prop} {ev : α → Env Q → γ} {V : Env Q → γ} {P : γ → Env Q → Prop}
    (hc : ∀ m, n ≤ m → c.Assumptions m ∧ D (c.main.output m) (c.main.next m))
    (hV : ∀ m env, S env → c.Spec m env → ev (c.main.output m) env = V env)
    (hpre : c.NoPre)
    (hk : ∀ o m, n ≤ m → D o m →
      (k o).Assumptions m ∧ ∀ env, P (ev o env) env → (k o).Pre m env)
    (hks : ∀ o m env, (k o).Spec m env → P (ev o env) env)
    (hS : ∀ env env' : Env Q, (∀ i < n, env' i = env i) → S env → S env')
    (hst : ∀ env env' : Env Q, (∀ i < n, env' i = env i) → S env → P (V env) env →
      P (V env') env') :
    CheckIf S (c.andThen k) n fun env => P (V env) env where
  assume m hm := ⟨(hc m hm).1, (hk _ _ (hm.trans (c.le_next m)) (hc m hm).2).1⟩
  sound m env hs h := by
    have := hks _ _ env h.2
    rwa [hV m env hs h.1] at this
  pre m env hm hs hP :=
    FormalCircuit.andThen_pre_of (hc m hm).1 (hpre m env) fun env' hspec hag => by
      have hag' : ∀ i < n, env' i = env i := fun i hi => hag i (lt_of_lt_of_le hi hm)
      refine (hk _ _ (hm.trans (c.le_next m)) (hc m hm).2).2 env' ?_
      rw [hV m env' (hS env env' hag' hs) hspec]
      exact hst env env' hag' hs hP
  stable := hst

/-- A check's rows give its predicate. -/
theorem rows_sound (h : Check a n P) {env : Env Q}
    (hrows : RowsHold env (rows (a.main.ops n))) : P env :=
  h.sound n env trivial (a.sound n env (h.assume n le_rfl) hrows)

/-- From an assignment with a check's predicate, the prover's assignment makes its rows hold
and changes only its own columns. -/
theorem rows_complete (h : Check a n P) {env : Env Q} (hP : P env) :
    AgreesOutside env (fill (a.main.ops n) env) n (width (a.main.ops n)) ∧
      RowsHold (fill (a.main.ops n) env) (rows (a.main.ops n)) :=
  a.complete n env (h.assume n le_rfl) (h.pre n env le_rfl trivial hP)

end CheckIf

/-! ## Rows -/

theorem check_eq {x y : Lin Q} {n : ℕ} (hx : x.DependsBelow n) (hy : y.DependsBelow n) :
    Check (eqCircuit x y) n fun env => x.eval env = y.eval env where
  assume m hm := eqCircuit_assumptions (hx.mono hm) (hy.mono hm)
  sound _ _ _ h := h
  pre _ _ _ _ h := h
  stable env env' hag _ h := by
    rw [hx env' env hag, hy env' env hag]
    exact h

theorem check_bit {x : Lin Q} {n : ℕ} (hx : x.DependsBelow n) :
    Check (bitCircuit x) n fun env => x.eval env = 0 ∨ x.eval env = 1 where
  assume m hm := bitCircuit_assumptions (hx.mono hm)
  sound _ _ _ h := h
  pre _ _ _ _ h := h
  stable env env' hag _ h := by
    rw [hx env' env hag]
    exact h

theorem check_condEq {b x y : Lin Q} {n : ℕ} (hb : b.DependsBelow n) (hx : x.DependsBelow n)
    (hy : y.DependsBelow n) :
    Check (condEqCircuit b x y) n fun env => b.eval env = 0 ∨ x.eval env = y.eval env where
  assume m hm := condEqCircuit_assumptions (hb.mono hm) (hx.mono hm) (hy.mono hm)
  sound _ _ _ h := h
  pre _ _ _ _ h := h
  stable env env' hag _ h := by
    rw [hb env' env hag, hx env' env hag, hy env' env hag]
    exact h

theorem check_wf {v : Fin 13 → Lin Q} {n : ℕ} (hv : ∀ j, (v j).DependsBelow n) :
    Check (wfFC v) n fun env => SideWf fun j => (v j).eval env where
  assume m hm := wfFC_assume fun j => (hv j).mono hm
  sound _ _ _ h := wfFC_sound h
  pre m env hm _ h := wfFC_pre (fun j => (hv j).mono hm) h
  stable env env' hag _ h := by
    rwa [show (fun j => (v j).eval env') = fun j => (v j).eval env from
      funext fun j => hv j env' env hag]

/-! ## The digest of the live members -/

/-- **The digest of the live members of places** from the digest `d` of the list before, on
values: each place's bit takes the digest with the place's member appended or keeps the digest
before. -/
def pendVal (tag : Fin Q × Fin Q) (d : Fin 4 → Fin Q) (places : List (Fin Q × List (Fin Q))) :
    Fin 4 → Fin Q :=
  places.foldl (fun d place j => d j + place.1 *
    (Duplex.digestOf (Duplex.hash Duplex.v1 tag (1 :: (List.ofFn d ++ place.2)) 4) j - d j)) d

theorem pendVal_cons (tag : Fin Q × Fin Q) (d : Fin 4 → Fin Q) (place : Fin Q × List (Fin Q))
    (places : List (Fin Q × List (Fin Q))) :
    pendVal tag d (place :: places) = pendVal tag (fun j => d j + place.1 *
      (Duplex.digestOf (Duplex.hash Duplex.v1 tag (1 :: (List.ofFn d ++ place.2)) 4) j - d j))
      places :=
  rfl

theorem pendSlotsFC_sound (tag : Fin Q × Fin Q) :
    ∀ (places : List (Lin Q × List (Lin Q))) (d : Fin 4 → Lin Q) {n : ℕ} {env : Env Q},
      (pendSlotsFC tag d places).Spec n env →
        (fun j => ((pendSlotsFC tag d places).main.output n j).eval env) =
          pendVal tag (fun j => (d j).eval env)
            (places.map fun place => (place.1.eval env, place.2.map (·.eval env)))
  | [], _, _, _, _ => by
    rw [pendSlotsFC]
    rfl
  | place :: places, d, n, env, h => by
    rw [pendSlotsFC] at h ⊢
    obtain ⟨h₁, h₂, h₃⟩ := h
    have e := digestFC_sound _ _ h₁
    have e' := pickFC_sound _ _ _ h₂
    rw [FormalCircuit.andThen_output, FormalCircuit.andThen_output,
      pendSlotsFC_sound tag places _ h₃, List.map_cons, pendVal_cons]
    refine congrArg (fun d₀ => pendVal tag d₀ _) (funext fun j => ?_)
    rw [e' j, congrFun e j]
    simp only [List.map_cons, List.map_append, List.map_ofFn, Lin.eval_ofConst,
      Function.comp_def]

theorem pendSlotsFC_assume (tag : Fin Q × Fin Q) :
    ∀ (places : List (Lin Q × List (Lin Q))) (d : Fin 4 → Lin Q) (n : ℕ),
      (∀ j, (d j).DependsBelow n) →
      (∀ place ∈ places, place.1.DependsBelow n ∧ ∀ f ∈ place.2, f.DependsBelow n) →
      (pendSlotsFC tag d places).Assumptions n ∧
        ∀ j, ((pendSlotsFC tag d places).main.output n j).DependsBelow
          ((pendSlotsFC tag d places).main.next n)
  | [], _, _, hd, _ => by
    rw [pendSlotsFC]
    exact ⟨trivial, hd⟩
  | place :: places, d, n, hd, hp => by
    rw [pendSlotsFC]
    have h₁ := digestFC_assume (tag := tag) (xs := Lin.ofConst 1 :: (List.ofFn d ++ place.2))
      (n := n) fun f hf => by
        rcases List.mem_cons.mp hf with rfl | hf
        · exact Lin.dependsBelow_ofConst _ _
        · rcases List.mem_append.mp hf with hf | hf
          · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hf
            exact hd j
          · exact (hp place List.mem_cons_self).2 f hf
    refine FormalCircuit.andThen_assume
      (D₁ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (D₂ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k) h₁
      fun appended k hk ha => ?_
    refine FormalCircuit.andThen_assume
      (D₁ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (D₂ := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (pickFC_assumptions ((hp place List.mem_cons_self).1.mono hk) (fun j => (hd j).mono hk) ha)
      fun d' k' hk' hd' => ?_
    exact pendSlotsFC_assume tag places d' k' hd' fun other ho =>
      ⟨(hp other (List.mem_cons_of_mem _ ho)).1.mono (hk.trans hk'), fun f hf =>
        ((hp other (List.mem_cons_of_mem _ ho)).2 f hf).mono (hk.trans hk')⟩

theorem pendSlotsFC_noPre (tag : Fin Q × Fin Q) :
    ∀ (places : List (Lin Q × List (Lin Q))) (d : Fin 4 → Lin Q), (pendSlotsFC tag d places).NoPre
  | [], _ => by
    rw [pendSlotsFC]
    exact fun _ _ => trivial
  | place :: places, d => by
    rw [pendSlotsFC]
    exact FormalCircuit.andThen_noPre (digestFC_noPre _ _) fun _ =>
      FormalCircuit.andThen_noPre (pickFC_noPre _ _ _) fun _ => pendSlotsFC_noPre tag places _

theorem eqsFC_spec {k : ℕ} {x y : Fin k → Lin Q} {m : ℕ} {env : Env Q}
    (h : (eqsFC x y).Spec m env) (j : Fin k) : (x j).eval env = (y j).eval env := by
  obtain ⟨_, hj⟩ := forFC_spec () (fun j => eqCircuit (x j) (y j)) h j
  exact hj

theorem eqsFC_check {k : ℕ} {x y : Fin k → Lin Q} {n : ℕ} (hx : ∀ j, (x j).DependsBelow n)
    (hy : ∀ j, (y j).DependsBelow n) :
    Check (eqsFC x y) n fun env => ∀ j, (x j).eval env = (y j).eval env :=
  CheckIf.each fun j => check_eq (hx j) (hy j)

/-! ## What a kind's part checks -/

/-- **A kind's pending digest opens to the live members of its places**: every place's bit is
`0` or `1`, and the digest of the live members from the digest of the empty list is the side
state's pending digest. -/
def PendOpens {cap pw : ℕ} (C : RConsts) (side : Fin 13 → Fin Q) (live : Fin cap → Fin Q)
    (pubs : Fin cap → Fin pw → Fin Q) : Prop :=
  (∀ j, live j = 0 ∨ live j = 1) ∧
    pendVal C.pend C.pnone (List.ofFn fun j => (live j, List.ofFn (pubs j))) = sidePend side

/-- **A kind's accumulator digest is the hash of an instance's elements** when the side
state's flag is not `0`. -/
def AccOpens (C : RConsts) (side : Fin 13 → Fin Q) (elems : List (Fin Q)) : Prop :=
  sideFlag side = 0 ∨ Duplex.digestOf (Duplex.hash Duplex.v1 C.acc elems 4) = sideHacc side

section Kind

variable (C : RConsts) (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  {cap pw m' κ' ν h tq : ℕ}

theorem closePendFC_check {side : Fin 13 → Lin Q} {live : Fin cap → Lin Q}
    {pubs : Fin cap → Fin pw → Lin Q} {n : ℕ} (hside : ∀ j, (side j).DependsBelow n)
    (hlive : ∀ j, (live j).DependsBelow n) (hpubs : ∀ j c, (pubs j c).DependsBelow n) :
    Check (closePendFC C side live pubs) n fun env =>
      PendOpens C (fun j => (side j).eval env) (fun j => (live j).eval env)
        fun j c => (pubs j c).eval env := by
  refine CheckIf.guard (CheckIf.each fun j => check_bit (hlive j))
    (CheckIf.compute (D := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (ev := fun g env => fun j => (g j).eval env)
      (V := fun env => pendVal C.pend C.pnone
        (List.ofFn fun j => ((live j).eval env, List.ofFn fun c => (pubs j c).eval env)))
      (P := fun v env => v = fun j => (sidePend side j).eval env)
      (fun m hm => pendSlotsFC_assume _ _ _ m (fun j => Lin.dependsBelow_ofConst _ _)
        fun place hp => ?_)
      (fun m env _ hs => (pendSlotsFC_sound _ _ _ hs).trans ?_)
      (pendSlotsFC_noPre _ _ _)
      (fun o m hm ho => ?_)
      (fun o m env hs => funext fun j => eqsFC_spec hs j)
      (fun env env' hag hS j => by
        show (live j).eval env' = 0 ∨ (live j).eval env' = 1
        rw [hlive j env' env hag]
        exact hS j)
      (fun env env' hag _ hP => ?_))
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
    exact ⟨(hlive j).mono hm, fun f hf => by
      obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hf
      exact (hpubs j c).mono hm⟩
  · simp only [constForms, Lin.eval_ofConst, List.map_ofFn, Function.comp_def]
  · have hch := eqsFC_check (n := m) (y := sidePend side) ho fun j => (hside _).mono hm
    exact ⟨hch.assume m le_rfl, fun env hP => hch.pre m env le_rfl trivial fun j => congrFun hP j⟩
  · have e₁ : (fun j => ((live j).eval env', List.ofFn fun c => (pubs j c).eval env')) =
        fun j => ((live j).eval env, List.ofFn fun c => (pubs j c).eval env) :=
      funext fun j => by
        rw [hlive j env' env hag, show (fun c => (pubs j c).eval env') =
          fun c => (pubs j c).eval env from funext fun c => hpubs j c env' env hag]
    have e₂ : (fun j => (sidePend side j).eval env') = fun j => (sidePend side j).eval env :=
      funext fun j => hside _ env' env hag
    show pendVal C.pend C.pnone (List.ofFn fun j => ((live j).eval env',
      List.ofFn fun c => (pubs j c).eval env')) = fun j => (sidePend side j).eval env'
    rw [e₁, e₂]
    exact hP

theorem closeAccFC_check {d : ℕ} {side : Fin 13 → Lin Q} {inst : AccInstForms d m' κ' ν} {n : ℕ}
    (hside : ∀ j, (side j).DependsBelow n) (hinst : inst.DependsBelow n) :
    Check (closeAccFC C side inst) n fun env =>
      AccOpens C (fun j => (side j).eval env)
        ((List.ofFn inst.root ++ inst.claim.enc).map (·.eval env)) := by
  refine CheckIf.compute (D := fun (g : Fin 4 → Lin Q) k => ∀ j, (g j).DependsBelow k)
      (ev := fun g env => fun j => (g j).eval env)
      (V := fun env => Duplex.digestOf (Duplex.hash Duplex.v1 C.acc
        ((List.ofFn inst.root ++ inst.claim.enc).map (·.eval env)) 4))
      (P := fun v env => (sideFlag side).eval env = 0 ∨ v = fun j => (sideHacc side j).eval env)
      (fun m hm => digestFC_assume (accInst_depends (accInst_depends_mono hinst hm)))
      (fun m env _ hs => digestFC_sound _ _ hs)
      (digestFC_noPre _ _)
      (fun o m hm ho => ?_)
      (fun o m env hs => ?_)
      (fun _ _ _ _ => trivial)
      (fun env env' hag _ hP => ?_)
  · have hch := CheckIf.each (n := m) fun j : Fin 4 =>
      check_condEq ((hside _).mono hm) (ho j) ((hside _).mono hm)
        (b := sideFlag side) (y := sideHacc side j)
    exact ⟨hch.assume m le_rfl, fun env hP =>
      hch.pre m env le_rfl trivial fun j => hP.imp id fun e => congrFun e j⟩
  · by_cases h0 : (sideFlag side).eval env = 0
    · exact Or.inl h0
    · refine Or.inr (funext fun j => ?_)
      obtain ⟨_, hj⟩ := forFC_spec ()
        (fun j : Fin 4 => condEqCircuit (sideFlag side) (o j) (sideHacc side j)) hs j
      exact hj.resolve_left h0
  · show (sideFlag side).eval env' = 0 ∨ Duplex.digestOf (Duplex.hash Duplex.v1 C.acc
      ((List.ofFn inst.root ++ inst.claim.enc).map (·.eval env')) 4) =
        fun j => (sideHacc side j).eval env'
    rw [show (sideFlag side).eval env' = (sideFlag side).eval env from hside _ env' env hag,
      List.map_congr_left fun f hf => accInst_depends hinst f hf env' env hag,
      show (fun j => (sideHacc side j).eval env') = fun j => (sideHacc side j).eval env from
        funext fun j => hside _ env' env hag]
    exact hP

/-- **One opening holds exactly of the tree's check** of the root, the leaf and the path at the
position that the spot check reads from the squeezed element. -/
theorem openFC_check {x : Lin Q} {root : Fin T.digest → Lin Q} {leaf : Fin T.width → Lin Q}
    {kids : List (Fin T.arity → Fin T.digest → Lin Q)} {n : ℕ} (hν : ν ≤ 64)
    (hQ : T.arity ^ h < Q) (hleaves : 2 ^ ν ≤ T.arity ^ h) (hk : kids.length = h)
    (hx : x.DependsBelow n) (hr : ∀ k, (root k).DependsBelow n)
    (hl : ∀ i, (leaf i).DependsBelow n) (hkids : ∀ k ∈ kids, ∀ j c, (k j c).DependsBelow n) :
    Check ((openFC T hT hT2 x ν h root leaf kids).mapOut fun _ => ()) n fun env =>
      T.VerifiesOn (Duplex.poseidonZ Q) (fun k => (root k).zval env)
        (fun i => (leaf i).zval env)
        (zOpen env (digits T.arity h ((x.eval env).val % 2 ^ ν)) kids) where
  assume m hm := openFC_assume T hT hT2 x ν h root leaf kids hν (hx.mono hm)
    (fun k => (hr k).mono hm) (fun i => (hl i).mono hm) fun k hk' j c => (hkids k hk' j c).mono hm
  sound m env _ hs := by
    have := (openFC_sound T hT hT2 x ν h root leaf kids hν hQ hk hs).1
    rwa [← positionFC_draw] at this
  pre m env hm _ hver := by
    have hx' := hx.mono hm
    obtain ⟨hAp, hD⟩ := positionFC_assume x ν T.arity h hT hT2 hν hx'
    have hle := (positionFC x ν T.arity h hT hT2).le_next m
    show ((positionFC x ν T.arity h hT hT2).andThen fun es =>
      (pathFC T root leaf (es.zip kids)).mapOut fun _ => es).Pre m env
    refine FormalCircuit.andThen_pre_of hAp
      (positionFC_pre x ν T.arity h hT hT2 env hν hleaves hx') fun env' hspec hag => ?_
    obtain ⟨pos, hot, rfl⟩ := positionFC_sound x ν T.arity h hT hT2 hν hQ hspec
    have hlen : ((positionFC x ν T.arity h hT hT2).main.output m).length = kids.length := by
      rw [positionFC_length, hk]
    have hag' : ∀ i < n, env' i = env i := fun i hi => hag i (lt_of_lt_of_le hi hm)
    refine pathFC_pre T env' (fun k => ((hr k).mono hm).mono hle)
      (fun i => ((hl i).mono hm).mono hle) (fun s hs =>
        ⟨hD s.1 (List.of_mem_zip hs).1, fun j c =>
          ((hkids s.2 (List.of_mem_zip hs).2 j c).mono hm).mono hle⟩)
      (oneHot_zip kids hlen hot) ?_
    rw [zPath_zip env' _ _ kids hlen, zOpen_congr hag' _ hkids, hx env' env hag',
      show (fun k => (root k).zval env') = fun k => (root k).zval env from
        funext fun k => congrArg toZ (hr k env' env hag'),
      show (fun i => (leaf i).zval env') = fun i => (leaf i).zval env from
        funext fun i => congrArg toZ (hl i env' env hag')]
    exact hver
  stable env env' hag _ hP := by
    rw [zOpen_congr hag _ hkids, hx env' env hag,
      show (fun k => (root k).zval env') = fun k => (root k).zval env from
        funext fun k => congrArg toZ (hr k env' env hag),
      show (fun i => (leaf i).zval env') = fun i => (leaf i).zval env from
        funext fun i => congrArg toZ (hl i env' env hag)]
    exact hP

/-- **The position's rows hold of every assignment** when the tree has a leaf for each of the
`2^ν` positions. -/
theorem positionFC_check {x : Lin Q} {n : ℕ} (hν : ν ≤ 64) (hleaves : 2 ^ ν ≤ T.arity ^ h)
    (hx : x.DependsBelow n) :
    Check ((positionFC x ν T.arity h hT hT2).mapOut fun _ => ()) n fun _ => True where
  assume _ hm := (positionFC_assume x ν T.arity h hT hT2 hν (hx.mono hm)).1
  sound _ _ _ _ := trivial
  pre _ env hm _ _ := positionFC_pre x ν T.arity h hT hT2 env hν hleaves (hx.mono hm)
  stable _ _ _ _ _ := trivial

/-- **One opening of the lane's mode holds exactly of the tree's check in the deployed mode**,
and of every assignment in the ideal mode. -/
theorem closeOpenFC_check [mode : CloseMode T] {x : Lin Q} {root : Fin T.digest → Lin Q}
    {leaf : Fin T.width → Lin Q} {kids : List (Fin T.arity → Fin T.digest → Lin Q)} {n : ℕ}
    (hν : ν ≤ 64) (hQ : T.arity ^ h < Q) (hleaves : 2 ^ ν ≤ T.arity ^ h) (hk : kids.length = h)
    (hx : x.DependsBelow n) (hr : ∀ k, (root k).DependsBelow n)
    (hl : ∀ i, (leaf i).DependsBelow n) (hkids : ∀ k ∈ kids, ∀ j c, (k j c).DependsBelow n) :
    Check
      (match mode.hashed with
        | true => (openFC T hT hT2 x ν h root leaf kids).mapOut fun _ => ()
        | false => (positionFC x ν T.arity h hT hT2).mapOut fun _ => ()) n fun env =>
      CloseMode.Hashed T (T.VerifiesOn (Duplex.poseidonZ Q) (fun k => (root k).zval env)
        (fun i => (leaf i).zval env)
        (zOpen env (digits T.arity h ((x.eval env).val % 2 ^ ν)) kids)) := by
  obtain ⟨_ | _⟩ := mode
  · exact positionFC_check T hT hT2 hν hleaves hx
  · exact openFC_check T hT hT2 hν hQ hleaves hk hx hr hl hkids

/-- Every form of a kind's inputs depends only on the columns below `n`. -/
structure CloseKindIn.DependsBelow (I : CloseKindIn T cap pw m' κ' ν h tq) (n : ℕ) : Prop where
  live : ∀ j, (I.live j).DependsBelow n
  pubs : ∀ j c, (I.pubs j c).DependsBelow n
  inst : I.inst.DependsBelow n
  draws : ∀ k, (I.draws k).DependsBelow n
  leaves : ∀ k i, (I.leaves k i).DependsBelow n
  kids : ∀ k l j c, (I.kids k l j c).DependsBelow n

/-- **What a kind's part of the closing lane checks**, at the side state `side`: the pending
digest opens to the live members of the kind's places, the accumulator digest is the hash of
the instance when there is one, and each query's leaf opens against the instance's root at the
position that the spot check reads from the query's squeezed element. The last part is of the
deployed mode alone: the ideal lane checks no opening. -/
def CloseKindIn.Opens [mode : CloseMode T] (side : Fin 13 → Lin Q) (I : CloseKindIn T cap pw m' κ' ν h tq)
    (env : Env Q) : Prop :=
  PendOpens C (fun j => (side j).eval env) (fun j => (I.live j).eval env)
      (fun j c => (I.pubs j c).eval env) ∧
    AccOpens C (fun j => (side j).eval env)
      ((List.ofFn I.inst.root ++ I.inst.claim.enc).map (·.eval env)) ∧
    ∀ k, CloseMode.Hashed T (T.VerifiesOn (Duplex.poseidonZ Q)
      (fun i => (I.inst.root i).zval env) (fun i => (I.leaves k i).zval env)
      (zOpen env (digits T.arity h (((I.draws k).eval env).val % 2 ^ ν))
        (List.ofFn (I.kids k))))

/-- **A kind's part of the closing lane holds exactly of `CloseKindIn.Opens`**, for `ν ≤ 64`
and a tree of height `h` with `2^ν ≤ arity^h < q` leaves. -/
theorem closeKindFC_check [CloseMode T] {side : Fin 13 → Lin Q} {I : CloseKindIn T cap pw m' κ' ν h tq} {n : ℕ}
    (hν : ν ≤ 64) (hQ : T.arity ^ h < Q) (hleaves : 2 ^ ν ≤ T.arity ^ h)
    (hside : ∀ j, (side j).DependsBelow n) (hI : I.DependsBelow T n) :
    Check (closeKindFC C T hT hT2 side I) n (I.Opens C T side) :=
  CheckIf.seq (closePendFC_check C hside hI.live hI.pubs)
    (CheckIf.seq (closeAccFC_check C hside hI.inst)
      (CheckIf.each fun k => closeOpenFC_check T hT hT2 hν hQ hleaves List.length_ofFn (hI.draws k)
        hI.inst.1 (hI.leaves k) fun kid hkid j c => by
          obtain ⟨l, rfl⟩ := List.mem_ofFn.mp hkid
          exact hI.kids k l j c))

end Kind

/-! ## The state hash -/

section Lane

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (C : RConsts)
  {T : SpongeTree (ZMod Q) 4} {cap pw m' κ' ν h tq : ℕ}

/-- Every form of the lane's inputs depends only on the columns below `n`. -/
structure CloseIn.DependsBelow (I : CloseIn X T cap pw m' κ' ν h tq) (n : ℕ) : Prop where
  hash : ∀ j, (I.hash j).DependsBelow n
  keys : ∀ k j, (I.keys.get k j).DependsBelow n
  iter : I.iter.DependsBelow n
  z0 : ∀ j, (I.z0 j).DependsBelow n
  zi : ∀ j, (I.zi j).DependsBelow n
  prev : I.prev.DependsBelow n
  depths : ∀ k, (I.depths.get k).DependsBelow n
  accs : ∀ k, LaneAccDepends (I.accs.get k) n
  sides : ∀ k j, (I.sides.get k j).DependsBelow n
  kinds : ∀ k, (I.kinds.get k).DependsBelow T n

/-- **The state hash of the lane's inputs**, on values: `rHashVal` of the keys, the step count,
the two states, the kind that ran last, both depths and both running accumulators, with the
side states' 26 elements. -/
def stateVal (I : CloseIn X T cap pw m' κ' ν h tq) (env : Env Q) : Fin X.w → Fin Q :=
  rHashVal X C.state ⟨⟨fun j => (I.keys.light j).eval env, fun j => (I.keys.refresh j).eval env⟩,
    (I.iter.eval env).val, fun j => (I.z0 j).eval env, fun j => (I.zi j).eval env,
    ⟨⟨kindOf (I.prev.eval env), ⟨(I.depths.light.eval env).val, (I.depths.refresh.eval env).val⟩⟩,
      ⟨laneAccEval r I.accs.light env, laneAccEval r I.accs.refresh env⟩⟩⟩
    ((sideElems I.sides.light I.sides.refresh).map (·.eval env))

variable {X}

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem stateVal_agree {I : CloseIn X T cap pw m' κ' ν h tq} {n : ℕ} (hI : I.DependsBelow X n)
    {env env' : Env Q} (hag : ∀ i < n, env' i = env i) :
    stateVal X C I env' = stateVal X C I env := by
  have e₁ : (fun j => (I.keys.light j).eval env') = fun j => (I.keys.light j).eval env :=
    funext fun j => hI.keys .light j env' env hag
  have e₂ : (fun j => (I.keys.refresh j).eval env') = fun j => (I.keys.refresh j).eval env :=
    funext fun j => hI.keys .refresh j env' env hag
  have e₃ : I.iter.eval env' = I.iter.eval env := hI.iter env' env hag
  have e₄ : (fun j => (I.z0 j).eval env') = fun j => (I.z0 j).eval env :=
    funext fun j => hI.z0 j env' env hag
  have e₅ : (fun j => (I.zi j).eval env') = fun j => (I.zi j).eval env :=
    funext fun j => hI.zi j env' env hag
  have e₆ : I.prev.eval env' = I.prev.eval env := hI.prev env' env hag
  have e₇ : I.depths.light.eval env' = I.depths.light.eval env := hI.depths .light env' env hag
  have e₈ : I.depths.refresh.eval env' = I.depths.refresh.eval env :=
    hI.depths .refresh env' env hag
  have e₉ : laneAccEval r I.accs.light env' = laneAccEval r I.accs.light env :=
    laneAccEval_agree r (hI.accs .light) hag
  have e₁₀ : laneAccEval r I.accs.refresh env' = laneAccEval r I.accs.refresh env :=
    laneAccEval_agree r (hI.accs .refresh) hag
  have e₁₁ : (sideElems I.sides.light I.sides.refresh).map (·.eval env') =
      (sideElems I.sides.light I.sides.refresh).map (·.eval env) :=
    List.map_congr_left fun f hf =>
      sideElems_depends (hI.sides .light) (hI.sides .refresh) f hf env' env hag
  unfold stateVal
  rw [e₁, e₂, e₃, e₄, e₅, e₆, e₇, e₈, e₉, e₁₀, e₁₁]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeHashFC_sound (hX : X.sponge = Duplex.v1) (I : CloseIn X T cap pw m' κ' ν h tq)
    {m : ℕ} {env : Env Q} (hbit : I.prev.eval env = 0 ∨ I.prev.eval env = 1)
    (hs : (closeHashFC X C T I).Spec m env) :
    (fun j : Fin X.w => (((closeHashFC X C T I).main.output m).getD j 0).eval env) =
      stateVal X C I env := by
  unfold closeHashFC at hs ⊢
  obtain ⟨h₁, h₂, h₃⟩ := hs
  have e₁ := laneAccDigestFC_sound X.params r I.accs.light _ env h₁
  have e₂ := laneAccDigestFC_sound X.params r I.accs.refresh _ env h₂
  have hp : (Lin.ofConst (0 : Fin Q) : Lin Q).eval env = LaneTwoSlotIVC.kindElem .light :=
    (Lin.eval_ofConst _ _).trans kindElem_light.symm
  have hash := rStateHashFC_sound X hX C.state _ _ _ _ _ _ _ _ _ _ _ h₃ .light
    (kindOf (I.prev.eval env)) (I.iter.eval env).val (I.depths.light.eval env).val
    (I.depths.refresh.eval env).val _ _ hp (kindElem_kindOf hbit).symm
    (ofNat_val _).symm (ofNat_val _).symm (ofNat_val _).symm
    (map_ofFn_getD _ env e₁ (length_laneAccDigest _ _))
    (map_ofFn_getD _ env e₂ (length_laneAccDigest _ _))
  simp only [FormalCircuit.andThen_output]
  unfold stateVal
  exact hash

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeHashFC_assume {I : CloseIn X T cap pw m' κ' ν h tq} {n m : ℕ}
    (hI : I.DependsBelow X n) (hm : n ≤ m) :
    (closeHashFC X C T I).Assumptions m ∧
      ∀ f ∈ (closeHashFC X C T I).main.output m,
        f.DependsBelow ((closeHashFC X C T I).main.next m) := by
  unfold closeHashFC
  refine FormalCircuit.andThen_assume
    (D₁ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    (laneAccDigestFC_assumptions X.params ((hI.accs .light).mono hm)) fun light m₁ h₁ hl => ?_
  have hm₁ := hm.trans h₁
  refine FormalCircuit.andThen_assume
    (D₁ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    (D₂ := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
    (laneAccDigestFC_assumptions X.params ((hI.accs .refresh).mono hm₁))
    fun refresh m₂ h₂ hr => ?_
  have hm₂ := hm₁.trans h₂
  exact rStateHashFC_assume X (fun k j => (hI.keys k j).mono hm₂) (hI.iter.mono hm₂)
    (fun j => (hI.z0 j).mono hm₂) (fun j => (hI.zi j).mono hm₂) (Lin.dependsBelow_ofConst _ _)
    ((hI.depths .light).mono hm₂) ((hI.depths .refresh).mono hm₂)
    (fun j => Lin.getD_depends (fun f hf => (hl f hf).mono h₂) j)
    (fun j => Lin.getD_depends hr j) (hI.prev.mono hm₂)
    (sideElems_depends (fun j => (hI.sides .light j).mono hm₂)
      fun j => (hI.sides .refresh j).mono hm₂)

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeHashFC_noPre (I : CloseIn X T cap pw m' κ' ν h tq) : (closeHashFC X C T I).NoPre :=
  FormalCircuit.andThen_noPre (laneAccDigestFC_noPre _ _) fun _ =>
    FormalCircuit.andThen_noPre (laneAccDigestFC_noPre _ _) fun _ =>
      rStateHashFC_noPre X _ _ _ _ _ _ _ _ _ _ _ _

/-- **What the state hash's opening checks**: both side states are well formed, the kind that
ran last is `0` or `1`, and the lane's hash is the state hash of the lane's inputs. -/
def CloseIn.StateOpens (I : CloseIn X T cap pw m' κ' ν h tq) (env : Env Q) : Prop :=
  SideWf (fun j => (I.sides.light j).eval env) ∧ SideWf (fun j => (I.sides.refresh j).eval env) ∧
    (I.prev.eval env = 0 ∨ I.prev.eval env = 1) ∧
    stateVal X C I env = fun j => (I.hash j).eval env

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem closeStateFC_check (hX : X.sponge = Duplex.v1) {I : CloseIn X T cap pw m' κ' ν h tq}
    {n : ℕ} (hI : I.DependsBelow X n) : Check (closeStateFC X C T I) n (I.StateOpens C) :=
  CheckIf.seq (check_wf (hI.sides .light)) (CheckIf.seq (check_wf (hI.sides .refresh))
    (CheckIf.guard (check_bit hI.prev)
      (CheckIf.compute (D := fun (o : List (Lin Q)) k => ∀ f ∈ o, f.DependsBelow k)
        (ev := fun o env => fun j : Fin X.w => (o.getD j 0).eval env)
        (V := stateVal X C I)
        (P := fun v env => v = fun j => (I.hash j).eval env)
        (fun m hm => closeHashFC_assume C hI hm)
        (fun m env hbit hs => closeHashFC_sound C hX I hbit hs)
        (closeHashFC_noPre C I)
        (fun o m hm ho => by
          have hch := eqsFC_check (n := m) (x := fun j : Fin X.w => o.getD j 0) (y := I.hash)
            (fun j => Lin.getD_depends ho j) fun j => (hI.hash j).mono hm
          exact ⟨hch.assume m le_rfl, fun env hP =>
            hch.pre m env le_rfl trivial fun j => congrFun hP j⟩)
        (fun o m env hs => funext fun j => eqsFC_spec hs j)
        (fun env env' hag hS => by
          rw [hI.prev env' env hag]
          exact hS)
        (fun env env' hag _ hP => by
          show stateVal X C I env' = fun j => (I.hash j).eval env'
          rw [stateVal_agree C hI hag, show (fun j => (I.hash j).eval env') =
            fun j => (I.hash j).eval env from funext fun j => hI.hash j env' env hag]
          exact hP))))

/-! ## The closing lane -/

/-- **What the closing lane checks**: the state hash opens to the running instance and the
side state, and each kind's part opens on its side state. -/
def CloseIn.Opens [mode : CloseMode T] (I : CloseIn X T cap pw m' κ' ν h tq) (env : Env Q) : Prop :=
  I.StateOpens C env ∧ I.kinds.light.Opens C T I.sides.light env ∧
    I.kinds.refresh.Opens C T I.sides.refresh env

variable (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- **The closing lane holds exactly of `CloseIn.Opens`**, for DR-008's sponge, `ν ≤ 64` and a
tree of height `h` with `2^ν ≤ arity^h < q` leaves. -/
theorem closeLaneFC_check [CloseMode T] (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) {I : CloseIn X T cap pw m' κ' ν h tq} {n : ℕ}
    (hI : I.DependsBelow X n) : Check (closeLaneFC X C T hT hT2 I) n (I.Opens C) :=
  CheckIf.seq (closeStateFC_check C hX hI)
    (CheckIf.seq (closeKindFC_check C T hT hT2 hν hQ hleaves (hI.sides .light) (hI.kinds .light))
      (closeKindFC_check C T hT hT2 hν hQ hleaves (hI.sides .refresh) (hI.kinds .refresh)))

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- **Soundness of the closing lane.** For inputs on the columns below the start, the lane's
rows give `CloseIn.Opens`. -/
theorem closeLaneFC_sound [CloseMode T] (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) {I : CloseIn X T cap pw m' κ' ν h tq} {n : ℕ}
    (hI : I.DependsBelow X n) {env : Env Q}
    (hrows : RowsHold env (rows ((closeLaneFC X C T hT hT2 I).main.ops n))) : I.Opens C env :=
  (closeLaneFC_check C hT hT2 hX hν hQ hleaves hI).rows_sound hrows

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- **Completeness of the closing lane.** From an assignment whose inputs have `CloseIn.Opens`,
the prover's assignment `fill` makes every row hold and changes only the lane's own columns. -/
theorem closeLaneFC_complete [CloseMode T] (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) {I : CloseIn X T cap pw m' κ' ν h tq} {n : ℕ}
    (hI : I.DependsBelow X n) {env : Env Q} (hopens : I.Opens C env) :
    AgreesOutside env (fill ((closeLaneFC X C T hT hT2 I).main.ops n) env) n
        (width ((closeLaneFC X C T hT hT2 I).main.ops n)) ∧
      RowsHold (fill ((closeLaneFC X C T hT hT2 I).main.ops n) env)
        (rows ((closeLaneFC X C T hT hT2 I).main.ops n)) :=
  (closeLaneFC_check C hT hT2 hX hν hQ hleaves hI).rows_complete hopens

end Lane

/-! ## The live members are a list of at most `cap` public inputs -/

/-- The members of the places whose bit is `1`, in order. -/
def liveMembers (places : List (Fin Q × List (Fin Q))) : List (List (Fin Q)) :=
  (places.filter fun place => place.1 = 1).map (·.2)

theorem liveMembers_cons_zero {place : Fin Q × List (Fin Q)}
    {places : List (Fin Q × List (Fin Q))} (h : place.1 = 0) :
    liveMembers (place :: places) = liveMembers places := by
  unfold liveMembers
  rw [List.filter_cons_of_neg (by
    rw [decide_eq_true_eq, h]
    exact fun e => one_ne_zero_Q e.symm)]

theorem liveMembers_cons_one {place : Fin Q × List (Fin Q)}
    {places : List (Fin Q × List (Fin Q))} (h : place.1 = 1) :
    liveMembers (place :: places) = place.2 :: liveMembers places := by
  unfold liveMembers
  rw [List.filter_cons_of_pos (by rw [decide_eq_true_eq, h]), List.map_cons]

/-- **With every bit `0` or `1`, the digest of the live members is their chain digest.** -/
theorem pendVal_eq_chainVal (tag : Fin Q × Fin Q) :
    ∀ (places : List (Fin Q × List (Fin Q))) (d : Fin 4 → Fin Q),
      (∀ place ∈ places, place.1 = 0 ∨ place.1 = 1) →
        pendVal tag d places = chainVal tag d (liveMembers places)
  | [], _, _ => rfl
  | place :: places, d, hb => by
    rw [pendVal_cons, pendVal_eq_chainVal tag places _ fun other ho =>
      hb other (List.mem_cons_of_mem _ ho)]
    rcases hb place List.mem_cons_self with h0 | h1
    · rw [liveMembers_cons_zero h0]
      refine congrArg (fun d₀ => chainVal tag d₀ _) (funext fun j => ?_)
      rw [h0, zero_mul, add_zero]
    · rw [liveMembers_cons_one h1]
      refine congrArg (fun d₀ => chainVal tag d₀ _) (funext fun j => ?_)
      rw [h1, one_mul, add_sub_cancel]

theorem length_liveMembers_le (places : List (Fin Q × List (Fin Q))) :
    (liveMembers places).length ≤ places.length := by
  rw [liveMembers, List.length_map]
  exact List.length_filter_le _ _

/-- **A pending digest that opens is the chain digest of at most `cap` public inputs of `pw`
elements.** -/
theorem PendOpens.chain {cap pw : ℕ} {C : RConsts} {side : Fin 13 → Fin Q}
    {live : Fin cap → Fin Q} {pubs : Fin cap → Fin pw → Fin Q} (h : PendOpens C side live pubs) :
    ∃ members : List (List (Fin Q)), members.length ≤ cap ∧
      (∀ member ∈ members, member.length = pw) ∧
      chainVal C.pend C.pnone members = sidePend side := by
  refine ⟨liveMembers (List.ofFn fun j => (live j, List.ofFn (pubs j))),
    (length_liveMembers_le _).trans (by rw [List.length_ofFn]), fun member hm => ?_, ?_⟩
  · obtain ⟨place, hp, rfl⟩ := List.mem_map.mp hm
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp (List.mem_filter.mp hp).1
    exact List.length_ofFn
  · rw [← pendVal_eq_chainVal _ _ _ fun place hp => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
      exact h.1 j]
    exact h.2

/-- **Every list of at most `cap` public inputs is the live members of some places**: the bit
`1` and the member on the first places, and the bit `0` after. -/
theorem PendOpens.of_chain {cap pw : ℕ} {C : RConsts} {side : Fin 13 → Fin Q}
    (members : List (Fin pw → Fin Q)) (short : members.length ≤ cap)
    (opens : chainVal C.pend C.pnone (members.map List.ofFn) = sidePend side) :
    PendOpens C side (fun j : Fin cap => if j.val < members.length then 1 else 0)
      fun j => members.getD j.val fun _ => 0 := by
  refine ⟨fun j => ?_, ?_⟩
  · by_cases hj : j.val < members.length
    · exact Or.inr (ite_eq_left hj)
    · exact Or.inl (ite_eq_right hj)
  · rw [pendVal_eq_chainVal _ _ _ fun place hp => by
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hp
      by_cases hj : j.val < members.length
      · exact Or.inr (ite_eq_left hj)
      · exact Or.inl (ite_eq_right hj), ← opens]
    refine congrArg (chainVal C.pend C.pnone) ?_
    have split : (List.ofFn fun j : Fin cap =>
        ((if j.val < members.length then 1 else 0 : Fin Q),
          List.ofFn (members.getD j.val fun _ => 0))) =
        members.map (fun member => ((1 : Fin Q), List.ofFn member)) ++
          List.replicate (cap - members.length) ((0 : Fin Q), List.ofFn fun _ : Fin pw => 0) := by
      refine List.ext_getElem (by simp; omega) fun i h₁ h₂ => ?_
      rw [List.getElem_ofFn]
      by_cases hi : i < members.length
      · rw [List.getElem_append_left (by rwa [List.length_map]), List.getElem_map,
          ite_eq_left hi, List.getD_eq_getElem _ _ hi]
      · rw [List.getElem_append_right (by rw [List.length_map]; omega), List.getElem_replicate,
          ite_eq_right hi, List.getD_eq_default _ _ (show members.length ≤ i by omega)]
    rw [split, liveMembers, List.filter_append, List.map_append,
      List.filter_eq_self.mpr (by
        intro place hp
        obtain ⟨member, -, rfl⟩ := List.mem_map.mp hp
        exact decide_eq_true rfl),
      List.filter_eq_nil_iff.mpr (by
        intro place hp
        rw [(List.mem_replicate.mp hp).2, decide_eq_true_eq]
        exact fun e => one_ne_zero_Q e.symm),
      List.map_nil, List.append_nil, List.map_map]
    rfl

end ProtogaLattice.Exec.Circuit.TwoSlotStep
