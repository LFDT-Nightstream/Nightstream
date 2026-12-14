import ProtogaLattice.Proofs.Nebula.Memory.Routing
import ProtogaLattice.Proofs.Nebula.Memory.Trace
import ProtogaLattice.Proofs.Nebula.Memory.Scans
import ProtogaLattice.Proofs.Nebula.Memory.Partial
import ProtogaLattice.Spec.IVC.Scheme.Construction2

/-!
# Exact memory routing in the application fold

DR-038. The complete trace routes all records. The compiled check requires the
consumed records and terminal RAM. ROM values stay fixed at the boundary.
-/

namespace ProtogaLattice.Protocols.Memory.Unified

open ProtogaLattice.Protocols.IVC

abbrev Transition (σ : Type) := σ → List (Option PortAccess) → σ → Prop

inductive Run {σ : Type} (p : Geometry) (app : Transition σ) :
    σ → Machine → List (List (Option PortAccess)) → σ → Machine → Prop
  | nil (s : σ) (m : Machine) : Run p app s m [] s m
  | step {s t u : σ} {m mid n : Machine} {ports : List (Option PortAccess)}
      {rest : List (List (Option PortAccess))} :
      app s ports t → accessAll p m (ports.filterMap id) = some mid →
      Run p app t mid rest u n → Run p app s m (ports :: rest) u n

theorem run_iff_executes {σ : Type} {p : Geometry} (app : Application p σ)
    {s t : σ} {m n : Machine} {trace : List (List (Option PortAccess))} :
    Run p app.Step s m trace t n ↔ Executes p app s m trace t n := by
  constructor <;> intro run <;> induction run with
  | nil => exact .nil _ _
  | step h r _ ih => exact .step h r ih

variable {K : Type} [Field K] {σ : Type} {p : Geometry} {app : Transition σ}

abbrev Image (p : Geometry) := Fin p.cells → ℕ

def image (p : Geometry) (m : Machine) : Image p := fun i => (m.memory i.val).value

def reset (m : Machine) : Machine := ⟨fun g => ⟨(m.memory g).value, 0⟩, 0⟩

theorem access_values {p : Geometry} {m₁ m₂ m₁' : Machine} {a : PortAccess}
    (agree : image p m₁ = image p m₂) (h : access p m₁ a = some m₁') :
    ∃ m₂', access p m₂ a = some m₂' ∧ image p m₁' = image p m₂' := by
  unfold access at h ⊢
  split_ifs at h with ok
  cases h
  have same : (m₁.memory (a.globalIndex p)).value = (m₂.memory (a.globalIndex p)).value :=
    congrFun agree ⟨_, ok.1.globalIndex_lt⟩
  refine ⟨m₂.apply p a, by rw [ite_eq_left ⟨ok.1, same ▸ ok.2⟩], funext fun g => ?_⟩
  simp only [image, Machine.apply]
  by_cases hg' : g.val = a.globalIndex p
  · rw [hg']
    simp
  · simp [Function.update_of_ne hg', show (m₁.memory g.val).value = (m₂.memory g.val).value from congrFun agree g]

theorem accessAll_values {p : Geometry} :
    ∀ {as : List PortAccess} {m₁ m₂ m₁' : Machine}, image p m₁ = image p m₂ →
      accessAll p m₁ as = some m₁' → ∃ m₂', accessAll p m₂ as = some m₂' ∧ image p m₁' = image p m₂'
  | [], _, m₂, _, agree, h => by
    rw [accessAll_nil, Option.some.injEq] at h
    subst h
    exact ⟨m₂, rfl, agree⟩
  | a :: rest, m₁, m₂, m₁', agree, h => by
    have unfold : ∀ m, accessAll p m (a :: rest) = (access p m a).bind fun m' =>
        accessAll p m' rest := fun _ => rfl
    rw [unfold, Option.bind_eq_some_iff] at h
    obtain ⟨mid, first, h⟩ := h
    obtain ⟨mid₂, first₂, agreeMid⟩ := access_values agree first
    obtain ⟨m₂', rest₂, agree'⟩ := accessAll_values agreeMid h
    exact ⟨m₂', by rw [unfold, first₂]; exact rest₂, agree'⟩

def cells (p : Geometry) (m : Mem) : List Tuple :=
  (List.range p.cells).map fun i => ((m i).stamp, i, (m i).value)

def wireWords (K : Type) [Field K] (p : Geometry) (f : MemOp → Tuple) :
    ℕ → List OpSlot → List K
  | _, [] => []
  | ts, s :: rest =>
    match s.port with
    | none => 0 :: wireWords K p f ts rest
    | some a => ((f ⟨a, s.rt, ts + 1⟩).word p : K) :: wireWords K p f (ts + 1) rest

def pads (K : Type) [Field K] (slots : List OpSlot) : List K :=
  slots.filterMap fun s => if s.port.isNone then some 0 else none

theorem wireWords_perm (p : Geometry) (f : MemOp → Tuple) (ts : ℕ) (slots : List OpSlot) :
    (wireWords K p f ts slots).Perm
      (((activeOps ts slots).map f).map (fun t => (t.word p : K)) ++ pads K slots) := by
  induction slots generalizing ts with
  | nil => exact .nil
  | cons s rest ih =>
    cases h : s.port with
    | none =>
      simp only [wireWords, activeOps, h, pads, List.filterMap_cons, Option.isNone_none, ite_true]
      exact ((ih ts).cons 0).trans List.perm_middle.symm
    | some a =>
      simp only [wireWords, activeOps, h, pads, List.filterMap_cons, Option.isNone_some,
        Bool.false_eq_true, ite_false, List.map_cons, List.cons_append]
      exact (ih (ts+1)).cons _

def source (K : Type) [Field K] (p : Geometry) (m : Machine) (slots : List OpSlot) : List K :=
  (cells p (reset m).memory).map (fun t => (t.word p : K)) ++ wireWords K p (MemOp.write p) 0 slots

def target (K : Type) [Field K] (p : Geometry) (n : Machine) (slots : List OpSlot) : List K :=
  wireWords K p (MemOp.read p) 0 slots ++ (cells p n.memory).map (fun t => (t.word p : K))

def inputs (p : Geometry) (m : Machine) (slots : List OpSlot) :=
  cells p (reset m).memory ++ (activeOps 0 slots).map (MemOp.write p)

def targets (p : Geometry) (n : Machine) (slots : List OpSlot) :=
  (activeOps 0 slots).map (MemOp.read p) ++ cells p n.memory

theorem wire_perm (p : Geometry) (m n : Machine) (slots : List OpSlot) :
    (source K p m slots).Perm (target K p n slots) ↔
      ((inputs p m slots).map (fun t => (t.word p : K))).Perm
        ((targets p n slots).map (fun t => (t.word p : K))) := by
  have a := (wireWords_perm (K := K) p (MemOp.write p) 0 slots).append_left
    ((cells p (reset m).memory).map (fun t => (t.word p : K)))
  have b := (wireWords_perm (K := K) p (MemOp.read p) 0 slots).append_right
    ((cells p n.memory).map (fun t => (t.word p : K)))
  rw [List.append_assoc] at b
  have c := b.trans ((List.perm_append_comm).append_left _)
  rw [← List.append_assoc] at a c
  unfold source target inputs targets
  rw [List.map_append, List.map_append]
  exact ⟨fun h => (List.perm_append_right_iff _).mp (a.symm.trans (h.trans c)),
    fun h => a.trans (((List.perm_append_right_iff _).mpr h).trans c.symm)⟩

structure Step (σ : Type) where
  before : Machine
  after : Machine
  input : σ
  output : σ
  slots : List OpSlot

def Step.ports (w : Step σ) := w.slots.map OpSlot.port

structure StepFacts (p : Geometry) (app : Transition σ) (w : Step σ) : Prop where
  width : w.slots.length = p.bOps
  application : app w.input w.ports w.output
  rows : ∀ s ∈ w.slots, s.Fits p ∧ s.Rows p
  fresh : ∀ o ∈ activeOps 0 w.slots, o.rt < o.wt
  ranges : ∀ t ∈ (inputs p w.before w.slots : Multiset Tuple) +
    (targets p w.after w.slots : Multiset Tuple), t.Small p

structure Holds (K : Type) [Field K] (p : Geometry) (app : Transition σ) (w : Step σ) : Prop
    extends StepFacts p app w where
  wiring : Network (source K p w.before w.slots) (target K p w.after w.slots)

def Covers (K : Type) [Field K] (p : Geometry) (w : Step σ) : Prop :=
  let ys := target K p w.after w.slots
  ((ys.take p.bOps ++ ys.drop (p.bOps + p.romSize) : List K) : Multiset K) ≤
    (source K p w.before w.slots : Multiset K)

structure Covered (K : Type) [Field K] (p : Geometry) (app : Transition σ) (w : Step σ) : Prop
    extends StepFacts p app w where
  wiring : Covers K p w
  rom : ∀ i < p.romSize, (w.after.memory i).value = (w.before.memory i).value

theorem wireWords_length (p : Geometry) (f : MemOp → Tuple) (ts : ℕ) (slots : List OpSlot) :
    (wireWords K p f ts slots).length = slots.length := by
  induction slots generalizing ts with
  | nil => rfl
  | cons s rest ih =>
    cases h : s.port <;> simp [wireWords, h, ih]

theorem Covered.tuple_cover {q : ℕ} [CharP K q] (fits : p.FitsWord q) {w : Step σ}
    (h : Covered K p app w) :
    (((activeOps 0 w.slots).map (MemOp.read p) : List Tuple) : Multiset Tuple) +
      ((cells p w.after.memory).drop p.romSize : Multiset Tuple) ≤
      (inputs p w.before w.slots : Multiset Tuple) := by
  have small : ∀ t ∈ (((activeOps 0 w.slots).map (MemOp.read p) : List Tuple) : Multiset Tuple) +
      ((cells p w.after.memory).drop p.romSize : Multiset Tuple) +
      (inputs p w.before w.slots : Multiset Tuple), t.Small p := by
    intro t ht
    apply h.ranges
    rw [Multiset.mem_add] at ht ⊢
    refine ht.elim (fun a => Or.inr ?_) Or.inl
    rw [targets, ← Multiset.coe_add, Multiset.mem_add]
    exact (Multiset.mem_add.mp a).imp_right
      (Multiset.mem_of_le (Multiset.coe_le.mpr (List.drop_sublist _ _).subperm))
  apply (padded_cover (K := K) fits _ _ (pads K w.slots) small).mp
  have cov := h.wiring
  have len := (wireWords_length (K := K) p (MemOp.read p) 0 w.slots).trans h.width
  simp only [Covers, target, source] at cov
  rw [← len, List.take_left, ← List.drop_drop, List.drop_left, ← List.map_drop,
    ← Multiset.coe_add, ← Multiset.coe_add,
    Multiset.coe_eq_coe.mpr (wireWords_perm (K := K) p (MemOp.read p) 0 w.slots),
    Multiset.coe_eq_coe.mpr (wireWords_perm (K := K) p (MemOp.write p) 0 w.slots),
    ← Multiset.coe_add, ← Multiset.coe_add] at cov
  rw [inputs, ← Multiset.coe_add, Multiset.map_add, Multiset.map_add]
  simpa only [Multiset.map_coe, add_comm, add_left_comm, add_assoc] using cov

theorem covered_step_sound {q : ℕ} [CharP K q] (fits : p.FitsWord q)
    {w : Step σ} (h : Covered K p app w) {real : Machine} (same : image p w.before = image p real) :
    ∃ next, accessAll p real (w.ports.filterMap id) = some next ∧ image p next = image p w.after := by
  have cover := h.tuple_cover fits
  rw [inputs, ← Multiset.coe_add] at cover
  have valid : ∀ o ∈ activeOps 0 w.slots, o.access.Valid p := by
    intro o ho
    obtain ⟨s,hs,port,-⟩ := mem_activeOps ho
    exact port_valid (h.rows _ hs).2 (h.rows _ hs).1 port
  obtain ⟨m,run,inc⟩ := partial_run p (start := reset w.before)
    (activeOps_wt 0 w.slots) h.fresh valid cover
  rw [activeOps_access] at run
  obtain ⟨next,exec,values⟩ := accessAll_values (m₁ := reset w.before) (m₂ := real) same run
  rw [Step.ports, List.filterMap_map, Function.id_comp]
  refine ⟨next,exec,values.symm.trans (funext fun i => ?_)⟩
  change (m.memory i.val).value = (w.after.memory i.val).value
  by_cases rom : i.val < p.romSize
  · exact (rom_unchanged run rom).trans (h.rom _ rom).symm
  · refine (agree_required p inc (i := i.val) (t := (w.after.memory i.val).stamp) ?_).1
    rw [Multiset.mem_coe, List.mem_iff_getElem]
    refine ⟨i.val - p.romSize, by simp [cells]; omega, ?_⟩
    simp only [List.getElem_drop, cells, List.getElem_map, List.getElem_range,
      Nat.add_sub_of_le (Nat.le_of_not_lt rom)]

theorem step_sound {q : ℕ} [CharP K q] (fits : p.FitsWord q)
    {w : Step σ} (h : Holds K p app w) {real : Machine} (same : image p w.before = image p real) :
    ∃ next, accessAll p real (w.ports.filterMap id) = some next ∧ image p next = image p w.after := by
  have eq : (inputs p w.before w.slots : Multiset Tuple) = targets p w.after w.slots := by
    by_contra ne
    exact words_ne (K := K) fits ne h.ranges (Multiset.coe_eq_coe.mpr
      ((wire_perm p _ _ _).mp (route_iff.mp (network_sound h.wiring))))
  unfold inputs targets at eq
  rw [← Multiset.coe_add, ← Multiset.coe_add] at eq
  have valid : ∀ o ∈ activeOps 0 w.slots, o.access.Valid p := by
    intro o ho
    obtain ⟨s,hs,port,-⟩ := mem_activeOps ho
    exact port_valid (h.rows _ hs).2 (h.rows _ hs).1 port
  obtain ⟨mem, run, agree⟩ := run_sequential p (start := reset w.before) (final := w.after.memory)
    (activeOps_wt 0 w.slots) h.fresh valid eq
  rw [activeOps_access] at run
  obtain ⟨next, exec, values⟩ := accessAll_values (m₁ := reset w.before) (m₂ := real) same run
  rw [Step.ports, List.filterMap_map, Function.id_comp]
  exact ⟨next, exec, funext fun i => (congrFun values i).symm.trans
    (congrArg Cell.value (agree (Set.mem_Iio.mpr i.isLt)))⟩

theorem step_complete (K : Type) [Field K] (room : p.bOps < 2^p.wTs)
    {s t : σ} {m n : Machine} {ports : List (Option PortAccess)}
    (initial : ∀ i < p.cells, (m.memory i).value < 2^32)
    (width : ports.length = p.bOps) (application : app s ports t)
    (run : accessAll p m (ports.filterMap id) = some n) :
    ∃ final, image p final = image p n ∧
      Holds K p app ⟨m, final, s, t, honestSlots p (reset m) ports⟩ := by
  obtain ⟨final, exec, agree⟩ := accessAll_values (m₁ := m) (m₂ := reset m) rfl run
  have below : ∀ i, ((reset m).memory i).stamp ≤ (reset m).ts := fun _ => le_rfl
  obtain ⟨link, fresh, stamps, balanced, -⟩ := honest_balanced p below exec
  have enough : (reset m).ts + (ports.filterMap id).length < 2^p.wTs := by
    simpa [reset, width] using Nat.lt_of_le_of_lt
      (List.length_filterMap_le id ports) (width.symm ▸ room : ports.length < 2^p.wTs)
  let slots := honestSlots p (reset m) ports
  have honest : activeOps 0 slots = honestOps p (reset m) (ports.filterMap id) :=
    activeOps_honestSlots p (reset m) ports
  have eq : (inputs p m slots : Multiset Tuple) = targets p final slots := by
    unfold inputs targets
    rw [honest, ← Multiset.coe_add, ← Multiset.coe_add]
    exact balanced
  have valid := (accessAll_eq_some run).2
  refine ⟨final, agree.symm, ⟨(honestSlots_length _ _ _).trans width, ?_,
    honestSlots_fit below enough valid, ?_, ?_⟩, ?_⟩
  · simpa only [Step.ports, honestSlots_ports] using application
  · change ∀ o ∈ activeOps 0 slots, _
    rw [honest]
    exact fresh
  · change ∀ t ∈ (inputs p m slots : Multiset Tuple) + (targets p final slots : Multiset Tuple), _
    rw [← eq]
    intro u hu
    have mem := (Multiset.mem_add.mp hu).elim id id
    unfold inputs at mem
    rw [honest] at mem
    rcases List.mem_append.mp (Multiset.mem_coe.mp mem) with cell | write
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp cell
      have lt := List.mem_range.mp hi
      exact ⟨Nat.two_pow_pos _, lt, initial i lt⟩
    · obtain ⟨o, ho, rfl⟩ := List.mem_map.mp write
      have v := valid o.access (link ▸ List.mem_map_of_mem (f := MemOp.access) ho)
      have len := congrArg List.length link
      rw [List.length_map] at len
      refine ⟨?_, v.globalIndex_lt, v.2.2.1⟩
      obtain ⟨⟨k,hk⟩,rfl⟩ := List.get_of_mem ho
      change ((honestOps p (reset m) (ports.filterMap id)).get ⟨k,hk⟩).wt < _
      rw [stamps k hk]
      omega
  · exact network_complete ((wire_perm p m final slots).mpr ((Multiset.coe_eq_coe.mp eq).map _))

variable {T : Types} (S : Scheme T) (commit : σ × Image p → T.State)
  (read : T.Witness → Step σ)

def LinkCollision (app : Transition σ) (s : σ) (m : Machine) (ws : List T.Witness) : Prop :=
  ∃ i t n w, ws[i]? = some w ∧
    Run p app s m ((ws.take i).map fun a => (read a).ports) t n ∧
    (t, image p n) ≠ ((read w).input, image p (read w).before) ∧
    commit (t, image p n) = commit ((read w).input, image p (read w).before)

structure RefinesStep (K : Type) [Field K] (app : Transition σ) : Prop where
  holds : ∀ z w, S.valid z w → Covered K p app (read w)
  opens : ∀ z w, S.valid z w → z = commit ((read w).input, image p (read w).before)
  closes : ∀ z w, S.valid z w → S.step z w = commit ((read w).output, image p (read w).after)

theorem run_sound {q : ℕ} [CharP K q] (fits : p.FitsWord q)
    (refines : RefinesStep S commit read K app)
    {s : σ} {m : Machine} {ws : List T.Witness}
    (run : S.ValidRun (commit (s, image p m)) ws) :
    (∃ t n, Run p app s m (ws.map fun a => (read a).ports) t n ∧
      ws.foldl S.step (commit (s, image p m)) = commit (t, image p n)) ∨
    LinkCollision commit read app s m ws := by
  induction ws generalizing s m with
  | nil => exact .inl ⟨s, m, .nil s m, rfl⟩
  | cons w ws ih =>
    obtain ⟨ok, tail⟩ := run
    by_cases same : (s, image p m) = ((read w).input, image p (read w).before)
    · obtain ⟨rfl, eq⟩ := Prod.mk.inj same
      have block := refines.holds _ _ ok
      obtain ⟨mid, access, values⟩ := covered_step_sound fits block eq.symm
      have next := refines.closes _ _ ok
      rw [← values] at next
      rw [next] at tail
      rw [List.foldl_cons, next]
      rcases ih tail with ⟨t,n,exec,last⟩ | ⟨i,t,n,other,atIndex,exec,ne,collision⟩
      · exact .inl ⟨t,n,.step block.application access exec,last⟩
      · exact .inr ⟨i+1,t,n,other,atIndex,.step block.application access exec,ne,collision⟩
    · exact .inr ⟨0,s,m,w,rfl,.nil s m,same,refines.opens _ _ ok⟩

def RealizesStep (K : Type) [Field K] (app : Transition σ)
    (invariant : Machine → Prop := fun _ => True) : Prop :=
  ∀ w, Holds K p app w → invariant w.before →
    ∃ ω, S.valid (commit (w.input, image p w.before)) ω ∧
    S.step (commit (w.input, image p w.before)) ω = commit (w.output, image p w.after) ∧
    (read ω).ports = w.ports

variable {invariant : Machine → Prop}

def Preserved (p : Geometry) (invariant : Machine → Prop) : Prop :=
  ∀ {m n : Machine} {ports : List PortAccess}, accessAll p m ports = some n →
    invariant m → invariant n

theorem run_complete (room : p.bOps < 2^p.wTs)
    (realizes : RealizesStep S commit read K app invariant) (preserved : Preserved p invariant)
    {s t : σ} {m n : Machine} {trace : List (List (Option PortAccess))}
    (initial : ∀ i < p.cells, (m.memory i).value < 2^32)
    (start : invariant m) (width : ∀ row ∈ trace, row.length = p.bOps)
    (exec : Run p app s m trace t n) :
    ∃ ws, S.ValidRun (commit (s, image p m)) ws ∧
      ws.foldl S.step (commit (s, image p m)) = commit (t, image p n) ∧
      ws.map (fun a => (read a).ports) = trace := by
  induction exec with
  | nil => exact ⟨[], trivial, rfl, rfl⟩
  | @step s t u m mid n ports rest application run _ ih =>
    have next : ∀ i < p.cells, (mid.memory i).value < 2^32 := by
      obtain ⟨eq, valid⟩ := accessAll_eq_some run
      rw [eq]
      exact replay_values (fun a ha => (valid a ha).2.2.1) initial
    obtain ⟨ws, tail, last, trace⟩ := ih next (preserved run start)
      (fun row h => width row (List.mem_cons_of_mem _ h))
    obtain ⟨final, images, block⟩ :=
      step_complete K room initial (width ports (List.mem_cons_self ..)) application run
    obtain ⟨ω, valid, out, same⟩ := realizes _ block start
    change S.step (commit (s, image p m)) ω = commit (t, image p final) at out
    rw [images] at out
    refine ⟨ω::ws, ⟨valid, by rw [out]; exact tail⟩, ?_, ?_⟩
    · rw [List.foldl_cons, out, last]
    · rw [List.map_cons, trace, same]
      exact congrArg (fun row => row :: rest) (honestSlots_ports _ _ _)

theorem accepted_prefix {P : Type} {decider : ℕ → T.Running → P → Prop}
    {prove : T.State → List T.Witness → Option (FinalProof T P)} {cap : ℕ}
    (complete : S.Complete decider prove cap) (room : p.bOps < 2^p.wTs)
    (realizes : RealizesStep S commit read K app invariant) (preserved : Preserved p invariant)
    {s t : σ} {m n : Machine} {trace : List (List (Option PortAccess))}
    (initial : ∀ i < p.cells, (m.memory i).value < 2^32)
    (start : invariant m) (width : ∀ row ∈ trace, row.length = p.bOps)
    (exec : Run p app s m trace t n) (bound : trace.length ≤ cap) :
    ∃ ws, ws.map (fun a => (read a).ports) = trace ∧
      S.Accepts decider ⟨trace.length, commit (s, image p m), commit (t, image p n),
        prove (commit (s, image p m)) ws⟩ := by
  obtain ⟨ws, valid, last, ports⟩ :=
    run_complete S commit read room realizes preserved initial start width exec
  have length := congrArg List.length ports
  rw [List.length_map] at length
  have accepted := complete _ _ valid (length.symm ▸ bound)
  rw [length, last] at accepted
  exact ⟨ws, ports, accepted⟩

end ProtogaLattice.Protocols.Memory.Unified
