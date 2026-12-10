import ProtogaLattice.Spec.Nebula.Memory.Segmented
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness

/-!
# A segment is DR-037's whole run under a derived context

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A. Segment `k` opened from a
memory `mem` is DR-037's run of the context `segmentContext ctx k mem`: the plan's geometry with the
values of `mem` as its images, so its `D_init` is the root of `handoff mem`, and a challenge function
that reads `k` in the index field. Its open, steps and close are DR-037's, with the carry's segment
`k` in place of `0` (`relabel`, `finalCarry_segment`, `close_segment`), and its views, collisions and
bad challenges are the run's (`runInputs_segment`, `eta_segment`).

* `values_executes`: an execution reads and writes only values, so it runs from any machine that
  agrees with its start on the values of the cells below `R + M`, and ends in agreement.
* `executes_append`: executions compose.
-/

namespace ProtogaLattice.Protocols.Memory.Segmented

open WholeRun

variable {E Digest σ : Type} [CommRing E]

/-! ### Handoff memories and scans -/

theorem handoff_handoff (mem : Mem) : handoff (handoff mem) = handoff mem := rfl

theorem handoff_initialMemory (p : Plan) : handoff (initialMemory p) = initialMemory p := by
  funext g
  unfold handoff initialMemory
  split_ifs <;> rfl

theorem scansOf_handoff (p : Geometry) (mem : Mem) :
    scansOf p (handoff mem) = handoffScans (scansOf p mem) := by
  simp [scansOf, scanOf, handoffScans, handoff, List.map_map, Function.comp_def]

theorem handoffScans_shaped {p : Geometry} {scans : List (List ScanSlot)}
    (shaped : ScansShaped p scans) : ScansShaped p (handoffScans scans) := by
  intro c member
  simp only [handoffScans, List.mem_map] at member
  obtain ⟨d, hd, rfl⟩ := member
  refine ⟨by rw [List.length_map, (shaped d hd).1], fun s hs => ?_⟩
  simp only [List.mem_map] at hs
  obtain ⟨t, ht, rfl⟩ := hs
  exact ⟨((shaped d hd).2 t ht).1, Nat.two_pow_pos _⟩

/-- A memory whose chunks have the plan's shape fits the geometry. -/
theorem fits_of_scansOf {p : Geometry} (valid : p.Valid) {mem : Mem}
    (shaped : ScansShaped p (scansOf p mem)) : mem.Fits p := by
  intro g hg
  have hb := valid.positive.2.1
  have hj : g / p.bScan < p.n := by
    rw [Nat.div_lt_iff_lt_mul hb, valid.exactCover]
    exact hg
  have hi : g % p.bScan < p.bScan := Nat.mod_lt _ hb
  have chunk : scanOf p mem (g / p.bScan) ∈ scansOf p mem :=
    List.mem_map.2 ⟨_, List.mem_range.2 hj, rfl⟩
  have slot : (⟨(mem g).value, (mem g).stamp⟩ : ScanSlot) ∈ scanOf p mem (g / p.bScan) := by
    refine List.mem_map.2 ⟨g % p.bScan, List.mem_range.2 hi, ?_⟩
    rw [Nat.mul_comm, Nat.div_add_mod]
  exact (shaped _ chunk).2 _ slot

omit [CommRing E] in
/-- The root of a memory's scan with every stamp zero. -/
theorem memoryRoot_handoff (ctx : Context E Digest) (mem : Mem) :
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem) =
      chainRoot ctx.hash .mem ctx.planDigest
        (scanLanes ctx.plan.toGeometry (scansOf ctx.plan.toGeometry (handoff mem))) := by
  rw [memoryRoot, memoryLanes_eq]
  rfl

omit [CommRing E] in
/-- Two memories that agree on the values below `R + M` have one handoff root. -/
theorem memoryRoot_handoff_congr (ctx : Context E Digest) (valid : ctx.plan.toGeometry.Valid)
    {mem₁ mem₂ : Mem} (agree : ∀ g < ctx.plan.cells, (mem₁ g).value = (mem₂ g).value) :
    memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem₁) =
      memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem₂) := by
  refine memoryRoot_congr ctx.hash valid ctx.planDigest fun g hg => ?_
  simp only [handoff, agree g hg]

/-! ### The derived context -/

/-- The plan of a segment that opens from `mem`: the geometry, with the values of `mem` as its
images. -/
def handoffPlan (p : Plan) (mem : Mem) : Plan :=
  { p with rom := fun a => (mem a).value, ram := fun a => (mem (p.romSize + a)).value }

/-- Segment `k` opened from `mem` as DR-037's run: the plan with the values of `mem` as its images, and
a challenge function that reads `k` in the index field. -/
def segmentContext (ctx : Context E Digest) (k : ℕ) (mem : Mem) : Context E Digest :=
  ⟨handoffPlan ctx.plan mem, ctx.hash,
    fun i e => ctx.eta i ⟨e.planDigest, k, e.opsRoot, e.memRoot, e.finalRoot⟩, ctx.planDigest⟩

theorem initialMemory_handoffPlan (p : Plan) (mem : Mem) :
    initialMemory (handoffPlan p mem) = handoff mem := by
  funext g
  unfold initialMemory handoffPlan handoff
  split_ifs with h
  · rfl
  · show (⟨(mem (p.romSize + (g - p.romSize))).value, 0⟩ : Cell) = _
    rw [Nat.add_sub_cancel' (Nat.le_of_not_lt h)]

omit [CommRing E] in
theorem segmentContext_initRoot (ctx : Context E Digest) (k : ℕ) (mem : Mem) :
    (segmentContext ctx k mem).initRoot =
      memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem) := by
  show memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (initialMemory (handoffPlan ctx.plan mem)) = _
  rw [initialMemory_handoffPlan]

theorem initialMachine_handoffPlan (p : Plan) (mem : Mem) :
    initialMachine (handoffPlan p mem) = ⟨handoff mem, 0⟩ := by
  rw [initialMachine, initialMemory_handoffPlan]

/-- The plan of a segment is valid when the values it opens from fit 32 bits. -/
theorem handoffPlan_valid {p : Plan} (valid : p.Valid) {mem : Mem}
    (fits : ∀ g < p.cells, (mem g).value < 2 ^ 32) : (handoffPlan p mem).Valid where
  toValid := valid.toValid
  romWords a ha := fits a (Nat.lt_of_lt_of_le ha (Nat.le_add_right _ _))
  ramWords _ ha := fits _ (Nat.add_lt_add_left ha _)

theorem step_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) :
    step (segmentContext ctx k mem).setup = step (E := E) ctx.setup := rfl

/-- A carry with segment `k` and opening root `root`. Only the open reads them. -/
def relabel (k : ℕ) (root : Digest) (c : Carry E Digest) : Carry E Digest :=
  { c with segment := k, opening := root }

open Classical in
theorem step_relabel (s : VerifierSetup E Digest) (k : ℕ) (root : Digest) (c : Carry E Digest)
    (ops : List OpSlot) : step s (relabel k root c) ops = (step s c ops).map (relabel k root) := by
  show (if OpsRows s.geometry c.ts ops then some (advance s (relabel k root c) ops) else none) = _
  unfold step
  split_ifs <;> rfl

theorem foldlM_relabel (s : VerifierSetup E Digest) (k : ℕ) (root : Digest) :
    ∀ (ops : List (List OpSlot)) (c : Carry E Digest),
      ops.foldlM (step s) (relabel k root c) = (ops.foldlM (step s) c).map (relabel k root)
  | [], _ => rfl
  | o :: rest, c => by
    rw [List.foldlM_cons, List.foldlM_cons, step_relabel]
    cases step s c o with
    | none => rfl
    | some c' => exact foldlM_relabel s k root rest c'

theorem advanceAll_relabel (s : VerifierSetup E Digest) (k : ℕ) (root : Digest) :
    ∀ (ops : List (List OpSlot)) (c : Carry E Digest),
      ops.foldl (advance s) (relabel k root c) = relabel k root (ops.foldl (advance s) c)
  | [], _ => rfl
  | o :: rest, c => advanceAll_relabel s k root rest (advance s c o)

theorem close_relabel (ctx : Context E Digest) (k : ℕ) (root : Digest) (c : Carry E Digest)
    (scan : Scan) : WholeRun.close ctx (relabel k root c) scan = WholeRun.close ctx c scan := rfl

theorem openCarry_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) (proposal : Digest × Digest) :
    relabel k (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem))
        (WholeRun.openCarry (segmentContext ctx k mem) proposal) =
      openCarry ctx k (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem))
        proposal := by
  rw [WholeRun.openCarry, openCarry, WholeRun.etaInput, segmentContext_initRoot]
  rfl

/-- The open and steps of segment `k` from `mem` are DR-037's under the derived context, with the
carry's segment `k`. -/
theorem finalCarry_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) (proposal : Digest × Digest)
    (run : List (Invocation σ)) :
    (WholeRun.finalCarry (segmentContext ctx k mem) proposal run).map
        (relabel k (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem))) =
      finalCarry ctx k (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem))
        proposal run := by
  rw [WholeRun.finalCarry, finalCarry, ← openCarry_segment, foldlM_relabel, step_segment]

/-- The close of a segment is DR-037's under the derived context, with the handoff root beside its
output. -/
theorem close_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) (c : Carry E Digest) (scan : Scan) :
    close ctx (memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (handoff mem)) c scan =
      (WholeRun.close (segmentContext ctx k mem) c scan).map
        fun out => (out.1, out.2, handoffRoot ctx scan.final) := by
  unfold close WholeRun.close
  rw [segmentContext_initRoot]
  split <;> split <;> rename_i h₁ h₂ <;> first | rfl | exact absurd h₁ h₂ | exact absurd h₂ h₁

omit [CommRing E] in
/-- The challenge of a segment is DR-037's under the derived context. -/
theorem eta_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) (v : View Digest) :
    v.eta (segmentContext ctx k mem) =
      (⟨k, scansOf ctx.plan.toGeometry (handoff mem), v⟩ : SegmentView Digest).eta ctx := by
  rw [View.eta, SegmentView.eta, SegmentView.root, WholeRun.etaInput, segmentContext_initRoot,
    memoryRoot_handoff]
  rfl

omit [CommRing E] in
/-- The hash inputs of a segment are DR-037's under the derived context. -/
theorem runInputs_segment (ctx : Context E Digest) (k : ℕ) (mem : Mem) (v : View Digest) :
    runInputs (segmentContext ctx k mem) v =
      (⟨k, scansOf ctx.plan.toGeometry (handoff mem), v⟩ : SegmentView Digest).inputs ctx := by
  show Memory.chainInputs ctx.hash .mem ctx.planDigest
      (memoryLanes ctx.plan.toGeometry (initialMemory (handoffPlan ctx.plan mem))) ++ _ = _
  rw [initialMemory_handoffPlan, memoryLanes_eq]
  rfl

/-! ### Executions read only values -/

/-- Two machines agree on the values of the cells below `R + M`. -/
def ValuesAgree (p : Geometry) (m₁ m₂ : Machine) : Prop :=
  ∀ g < p.cells, (m₁.memory g).value = (m₂.memory g).value

theorem ValuesAgree.symm {p : Geometry} {m₁ m₂ : Machine} (h : ValuesAgree p m₁ m₂) :
    ValuesAgree p m₂ m₁ := fun g hg => (h g hg).symm

theorem ValuesAgree.trans {p : Geometry} {m₁ m₂ m₃ : Machine} (h₁ : ValuesAgree p m₁ m₂)
    (h₂ : ValuesAgree p m₂ m₃) : ValuesAgree p m₁ m₃ := fun g hg => (h₁ g hg).trans (h₂ g hg)

theorem valuesAgree_handoff (p : Geometry) (m : Machine) (ts : ℕ) :
    ValuesAgree p m ⟨handoff m.memory, ts⟩ := fun _ _ => rfl

theorem access_values {p : Geometry} {m₁ m₂ m₁' : Machine} {a : PortAccess}
    (agree : ValuesAgree p m₁ m₂) (h : access p m₁ a = some m₁') :
    ∃ m₂', access p m₂ a = some m₂' ∧ ValuesAgree p m₁' m₂' := by
  unfold access at h ⊢
  split_ifs at h with ok
  cases h
  have same := agree _ ok.1.globalIndex_lt
  refine ⟨m₂.apply p a, by rw [ite_eq_left ⟨ok.1, same ▸ ok.2⟩], fun g hg => ?_⟩
  simp only [Machine.apply]
  by_cases hg' : g = a.globalIndex p
  · subst hg'
    simp
  · simp [Function.update_of_ne hg', agree g hg]

theorem accessAll_values {p : Geometry} :
    ∀ {as : List PortAccess} {m₁ m₂ m₁' : Machine}, ValuesAgree p m₁ m₂ →
      accessAll p m₁ as = some m₁' → ∃ m₂', accessAll p m₂ as = some m₂' ∧ ValuesAgree p m₁' m₂'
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

/-- An execution runs from any machine that agrees with its start on the values below `R + M`, and
ends in agreement with its end. -/
theorem values_executes {p : Geometry} {app : Application p σ} {s s' : σ}
    {m₁ m₁' : Machine} {ports : List (List (Option PortAccess))}
    (exec : Executes p app s m₁ ports s' m₁') :
    ∀ {m₂ : Machine}, ValuesAgree p m₁ m₂ →
      ∃ m₂', Executes p app s m₂ ports s' m₂' ∧ ValuesAgree p m₁' m₂' := by
  induction exec with
  | nil s m => exact fun {m₂} agree => ⟨m₂, Executes.nil s m₂, agree⟩
  | step app_step first _ ih =>
    intro m₂ agree
    obtain ⟨mid₂, first₂, agreeMid⟩ := accessAll_values agree first
    obtain ⟨m₂', rest₂, agree'⟩ := ih agreeMid
    exact ⟨m₂', Executes.step app_step first₂ rest₂, agree'⟩

/-- Executions compose. -/
theorem executes_append {p : Geometry} {app : Application p σ} {s s₁ s' : σ}
    {m m₁ m' : Machine} {ports rest : List (List (Option PortAccess))}
    (first : Executes p app s m ports s₁ m₁) (second : Executes p app s₁ m₁ rest s' m') :
    Executes p app s m (ports ++ rest) s' m' := by
  induction first with
  | nil => exact second
  | step app_step accesses _ ih => exact Executes.step app_step accesses (ih second)

end ProtogaLattice.Protocols.Memory.Segmented
