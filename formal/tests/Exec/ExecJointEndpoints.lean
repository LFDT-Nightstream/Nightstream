import ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
import ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
import tests.Exec.ExecChange

/-! # DR-039 to DR-041. Joint memory histories, committed RAM and ordered executions -/

namespace ProtogaLattice.Tests.ExecJointEndpoints

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory Unified
  ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.Memory.Joint ProtogaLattice.Tests.ExecChange

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

/-- With bounded geometry and injective record packing, the DR-040 block checks and realizes
the joint relation using the fixed ROM and both nested boundary digests. -/
def V1CommittedSteps : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    let X := v1LaneIVC h8 seed (Committed.block prog rom) spans
    GeometryBounds p → p.FitsWord Q →
    RefinesStep X.scheme (Committed.commit prog rom) (Committed.read prog rom) (ZMod Q) (prog.step p) ∧
    RealizesStep X.scheme (Committed.commit prog rom) (Committed.read prog rom) (ZMod Q)
      (prog.step p) (Matches rom)

theorem v1CommittedSteps : V1CommittedSteps := by
  intro ℓz h8 seed p prog rom spans X bounds fits
  exact ⟨Committed.refines h8 seed prog rom spans bounds,
    fun _ h same => Committed.block_complete bounds fits h same⟩

/-- For bounded geometry and injective packing, a valid DR-040 witness run from trusted
32-bit memory matching the ROM reaches the opened application state and RAM commitment
or exhibits an inner or outer digest collision. -/
def V1CommittedSound : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    let X := v1LaneIVC h8 seed (Committed.block prog rom) spans
    GeometryBounds p → p.FitsWord Q →
    ∀ (s t : Fin prog.width → Memory.F) (m : Machine) (ram : Root) (ws : List X.types.Witness),
      let start := Committed.commit prog rom (s,image p m)
      Bounded p m → Matches rom m → X.scheme.ValidRun start ws →
      ws.foldl X.scheme.step start = Committed.opening prog rom ram t →
      (∃ n, Run p (prog.step p) s m (ws.map fun a => (Committed.read prog rom a).ports) t n ∧
        Committed.commitment p (image p n) = ram) ∨
      Committed.Collision prog rom (Committed.read prog rom) s m ws t ram

theorem v1CommittedSound : V1CommittedSound := by
  intro ℓz h8 seed p prog rom spans X bounds fits s t m ram ws start initial same
  exact Committed.sound h8 seed prog rom spans bounds fits initial same ws t ram

/-- Given bounded geometry, injective packing and fitting spans and layout, each run of
at most 64 steps from bounded memory matching the ROM has an accepted DR-040 proof. -/
def V1CommittedComplete : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (p : Geometry)
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    let B := Committed.block prog rom
    let X := v1LaneIVC h8 seed B spans
    GeometryBounds p → p.FitsWord Q → V1LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (s t : Fin prog.width → Memory.F) (m n : Machine) (trace : List (List (Option PortAccess))),
      let start := Committed.commit prog rom (s,image p m)
      Bounded p m → Matches rom m → Run p (prog.step p) s m trace t n → trace.length ≤ 64 →
      ∃ ws : List X.types.Witness, ws.map (fun a => (Committed.read prog rom a).ports) = trace ∧
        X.scheme.Accepts X.finalCheck ⟨trace.length,start,
          Committed.opening prog rom (Committed.commitment p (image p n)) t,
          X.prove (v1LaneLayout h8 seed B spans) start ws⟩

theorem v1CommittedComplete : V1CommittedComplete := by
  intro ℓz h8 seed p prog rom spans B X bounds fits layout sized s t m n trace start initial same run cap
  exact Committed.complete h8 seed prog rom spans bounds fits layout sized initial same run cap

/-- Under bounded geometry a DR-041 witness checks a committed memory step and links its
actual boundaries at an index between one and 64. -/
def V1OrderedStep : Prop :=
  ∀ {p : Geometry} (prog : Memory.Joint.Program) (rom : Rom p), GeometryBounds p →
    ∀ (z : Root) (w : Ordered.Witness prog rom), (Ordered.block prog rom).valid z w →
      let u := Ordered.read prog rom w
      let b := Committed.commit prog rom (u.input,image p u.before)
      let c := Committed.commit prog rom (u.output,image p u.after)
      Matches rom u.before ∧ Covered (ZMod Q) p (prog.step p) u ∧
      ∃ (P A : Root) (i : ℕ), i < 64 ∧ (i = 0 → b = A) ∧
        z = Ordered.input P A i b ∧ (Ordered.block prog rom).step z w = Ordered.link P A (i+1) c

theorem v1OrderedStep : V1OrderedStep := by
  intro p prog rom bounds z w valid u b c
  obtain ⟨P,A,x,i,lt,sat,start,left,right,_,_⟩ := Ordered.block_sound prog rom valid
  obtain ⟨covered,opened,closed⟩ := Committed.block_sound bounds sat
  have before : x = b := opened
  have after : (Committed.block prog rom).step x (Ordered.unpack prog rom w) = c := closed
  rw [before] at start left
  rw [after] at right
  exact ⟨Committed.matches_rom _,covered,P,A,i,lt,start,left,right⟩

/-- For bounded geometry and injective packing, a valid lane from zero with matching
total steps and final history decomposes in order at the positive claimed counts,
or two different link messages in the witness run or the claims have the same digest. Each part runs from its trusted bounded start with the fixed ROM to
its claimed state and RAM commitment, or exhibits a committed boundary collision. -/
def V1OrderedSound : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    GeometryBounds p → p.FitsWord Q →
    ∀ xs : List (Ordered.Execution prog), (∀ x ∈ xs, Ordered.Ready prog rom x) →
    let X := v1LaneIVC h8 seed (Ordered.block prog rom) spans
    ∀ ws : List X.types.Witness, X.scheme.ValidRun 0 ws →
      ws.length = (xs.map Ordered.Execution.steps).sum →
      ws.foldl X.scheme.step 0 = Ordered.history prog rom xs 0 →
      (∃ parts : List (List (Ordered.Witness prog rom)), parts.flatten = ws ∧
        List.Forall₂ (Ordered.Result prog rom) xs parts) ∨
        Ordered.LinkCollision (Ordered.Message prog rom xs ws)

theorem v1OrderedSound : V1OrderedSound := by
  intro ℓz h8 seed p prog rom spans bounds fits xs ready
  exact Ordered.sound h8 seed prog rom spans bounds fits ready

/-- For bounded geometry, injective packing and fitting layout, key and spans, positive
executions from bounded starts matching the ROM with at most 64 steps in total
have an accepted DR-041 lane proof in the given order. -/
def V1OrderedComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    let B := Ordered.block prog rom
    let X := v1LaneIVC h8 seed B spans
    GeometryBounds p → p.FitsWord Q → V1LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (xs : List (Ordered.Execution prog)) (traces : List Ordered.Trace),
      (∀ x ∈ xs, Ordered.Ready prog rom x) →
      List.Forall₂ (Ordered.Executes (p := p) prog) xs traces →
      (xs.map Ordered.Execution.steps).sum ≤ 64 →
      ∃ ws : List X.types.Witness, ws.map (Ordered.ports prog rom) = traces.flatten ∧
        X.scheme.Accepts X.finalCheck ⟨(xs.map Ordered.Execution.steps).sum,0,
          Ordered.history prog rom xs 0, X.prove (v1LaneLayout h8 seed B spans) 0 ws⟩

theorem v1OrderedComplete : V1OrderedComplete := by
  intro ℓz h8 seed p prog rom spans B X bounds fits layout sized xs traces ready execs cap
  exact Ordered.complete h8 seed prog rom spans bounds fits layout sized ready execs cap

private def chunk (bytes : Fin 32 → UInt8) (i : Fin 8) (j : Fin 4) : UInt8 :=
  bytes ⟨4 * i.val + j.val,by omega⟩

def transactionWords (bytes : Fin 32 → UInt8) : Id :=
  fun i => Memory.natWord (wordValue (List.ofFn (chunk bytes i)))

/-- The eight little-endian DR-039 transaction words uniquely determine all 32 bytes. -/
def V1TransactionWords : Prop := Function.Injective transactionWords

theorem transactionWords_injective : V1TransactionWords := by
  have recover (bytes : Fin 32 → UInt8) (i : Fin 8) :
      wordBytes 4 (transactionWords bytes i).val = List.ofFn (chunk bytes i) := by
    let bs := List.ofFn (chunk bytes i)
    have small : wordValue bs < Memory.fieldModulus := by
      have lt := wordValue_lt bs
      rw [show bs.length = 4 from List.length_ofFn] at lt
      exact lt.trans (by decide)
    rw [transactionWords,Memory.natWord_val small]
    have roundtrip := wordBytes_wordValue bs
    rw [show bs.length = 4 from List.length_ofFn] at roundtrip
    exact roundtrip
  intro a b same
  have chunks (i : Fin 8) : chunk a i = chunk b i := by
    apply List.ofFn_injective
    rw [← recover,← recover,same]
  funext i
  have eq := congrFun (chunks ⟨i.val / 4,by omega⟩) ⟨i.val % 4,by omega⟩
  simpa only [chunk,Nat.div_add_mod] using eq

variable {p : Geometry} (prog : Memory.Joint.Program) (rom : Rom p)

abbrev Call (prog : Memory.Joint.Program) := Id × Step (Fin prog.width → Memory.F)

def frame (p : Geometry) (call : Call prog) : Frame :=
  let w := call.2
  ⟨call.1,boundary p prog.inputWidth (w.input,image p w.before),
    boundary p prog.inputWidth (w.output,image p w.after)⟩

def decode (ω : Fin (4 + (History.block prog rom).k) → Memory.F) : Call prog :=
  (History.tx prog rom ω,History.read prog rom ω)

structure Executes (call : Call prog) : Prop where
  fixed : Matches rom call.2.before
  initial : Bounded p call.2.before
  app : prog.step p call.2.input call.2.ports call.2.output
  access : ∃ n, accessAll p call.2.before (call.2.ports.filterMap id) = some n ∧
    image p n = image p call.2.after

/-- For bounded geometry and injective packing, each valid DR-039 witness executes one
invocation and advances the prior digest by its transaction words and two full roots. -/
def V1HistoryStep : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    GeometryBounds p → p.FitsWord Q →
    let X := v1LaneIVC h8 seed (History.block prog rom) spans
    ∀ z w, X.scheme.valid z w →
      Executes prog rom (decode prog rom w) ∧
      X.scheme.step z w = ExecChange.advance z (frame prog p (decode prog rom w))

theorem v1HistoryStep : V1HistoryStep := by
  intro ℓz h8 seed p prog rom spans bounds fits X z w valid
  obtain ⟨covered,next⟩ := History.block_sound (prog := prog) (rom := rom) bounds valid
  exact ⟨⟨History.matches_rom w,covered.toStepFacts.bounded,covered.application,
    covered_step_sound fits covered rfl⟩,next⟩

/-- For bounded geometry and injective packing, a valid run matching a trusted count,
start and final history agrees on the ordered frames or exhibits a history collision. -/
def V1OrderedHistory : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    GeometryBounds p → p.FitsWord Q →
    let X := v1LaneIVC h8 seed (History.block prog rom) spans
    ∀ (ws : List X.types.Witness) (expected : List Frame) (start : Root),
      X.scheme.ValidRun start ws → ws.length = expected.length →
      ws.foldl X.scheme.step start = expected.foldl ExecChange.advance start →
      (∀ w ∈ ws, Executes prog rom (decode prog rom w)) ∧
      let actual := ws.map (fun w : X.types.Witness => frame prog p (decode prog rom w))
      actual = expected ∨ CollisionAt actual expected start

theorem v1OrderedHistory : V1OrderedHistory := by
  intro ℓz h8 seed p prog rom spans bounds fits X ws expected start valid count finish
  have step := v1HistoryStep h8 seed prog rom spans bounds fits
  constructor
  · clear count finish
    induction ws generalizing start with
    | nil => simp
    | cons w ws ih =>
      exact List.forall_mem_cons.mpr ⟨(step _ _ valid.1).1,ih _ valid.2⟩
  · have run := v1ChangeRun ℓz h8 seed (History.block prog rom) spans
      (fun w => frame prog p (decode prog rom w)) (fun z w h => (step z w h).2) ws start valid
    exact v1HistoryBinding _ _ start (by erw [List.length_map]; exact count) (run.symm.trans finish)

/-- For bounded geometry and injective packing, each legal invocation from bounded
memory matching the ROM has a DR-039 witness with the same ports and frame at any prior digest. -/
def V1HistoryStepComplete : Prop :=
  ∀ {p : Geometry} (prog : Memory.Joint.Program) (rom : Rom p),
    GeometryBounds p → p.FitsWord Q → ∀ (call : Call prog), Executes prog rom call → ∀ z : Root,
    ∃ ω, (History.block prog rom).valid z ω ∧
      frame prog p (decode prog rom ω) = frame prog p call ∧
      (decode prog rom ω).2.ports = call.2.ports

theorem v1HistoryStepComplete : V1HistoryStepComplete := by
  intro p prog rom bounds fits call exec z
  obtain ⟨fixed,initial,app,⟨n,access,eq⟩⟩ := exec
  obtain ⟨final,im,holds⟩ := step_complete (ZMod Q) bounds.room initial app.1 app access
  obtain ⟨ω,valid,tx,_,ports,first,last⟩ := History.block_complete z call.1 bounds fits holds fixed
  refine ⟨ω,valid,?_,ports.trans (honestSlots_ports _ _ _)⟩
  unfold frame decode
  simp only [tx,first,last,im,eq]

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span)

private theorem realize (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    (calls : List (Call prog)) (honest : ∀ call ∈ calls, Executes prog rom call) :
    let X := v1LaneIVC h8 seed (History.block prog rom) spans
    ∀ z : Root, ∃ ws : List X.types.Witness, X.scheme.ValidRun z ws ∧
      ws.map (fun w : X.types.Witness => frame prog p (decode prog rom w)) = calls.map (frame prog p) ∧
      ws.map (fun w : X.types.Witness => (decode prog rom w).2.ports) = calls.map (fun c => c.2.ports) := by
  intro X
  induction calls with
  | nil => exact fun _ => ⟨[],trivial,rfl,rfl⟩
  | cons call calls ih =>
    intro z
    obtain ⟨exec,tail⟩ := List.forall_mem_cons.mp honest
    obtain ⟨ω,valid,same,ports⟩ := v1HistoryStepComplete prog rom bounds fits call exec z
    obtain ⟨ws,run,frames,trace⟩ := ih tail (X.scheme.step z ω)
    exact ⟨ω :: ws,⟨valid,run⟩,congrArg₂ List.cons same frames,congrArg₂ List.cons ports trace⟩

/-- With bounded geometry, injective packing and fitting layout and spans, up to 64
independent legal invocations yield an accepted DR-039 proof from zero in the given order. -/
def V1HistoryComplete : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    GeometryBounds p → p.FitsWord Q → V1LaneFits h8 (History.block prog rom) spans →
    (History.block prog rom).FitsSpans spans →
    ∀ calls : List (Call prog), (∀ call ∈ calls, Executes prog rom call) → calls.length ≤ 64 →
    let X := v1LaneIVC h8 seed (History.block prog rom) spans
    ∃ ws : List X.types.Witness,
      ws.map (fun w : X.types.Witness => frame prog p (decode prog rom w)) = calls.map (frame prog p) ∧
      ws.map (fun w : X.types.Witness => (decode prog rom w).2.ports) = calls.map (fun c => c.2.ports) ∧
      X.scheme.Accepts X.finalCheck ⟨calls.length,0,(calls.map (frame prog p)).foldl ExecChange.advance 0,
        X.prove (v1LaneLayout h8 seed (History.block prog rom) spans) 0 ws⟩

theorem v1HistoryComplete : V1HistoryComplete := by
  intro ℓz h8 seed p prog rom spans bounds fits layout sized calls honest cap X
  obtain ⟨ws,valid,frames,trace⟩ := realize prog rom h8 seed spans bounds fits calls honest 0
  have step := v1HistoryStep h8 seed prog rom spans bounds fits
  have run := v1ChangeRun ℓz h8 seed (History.block prog rom) spans
    (fun w => frame prog p (decode prog rom w)) (fun z w h => (step z w h).2) ws 0 valid
  have len := congrArg List.length frames
  rw [List.length_map,List.length_map] at len
  have accepted := (v1Lane_complete h8 seed (History.block prog rom) spans layout sized).1 0 ws valid
    (by rw [len]; exact cap)
  erw [frames] at run
  erw [len,run] at accepted
  exact ⟨ws,frames,trace,accepted⟩

def registration : ExecChange.Layout :=
  ⟨p.bOps,prog.inputWidth,List.ofFn fun i => (rom i).val⟩

variable (ramFits : p.ramSize < Q) (appFits : prog.width < Q)

private def endpoint (s : Fin prog.width → Memory.F) (m : Machine) : Endpoint :=
  ⟨((List.ofFn (image p m)).drop p.romSize).map UInt32.ofNat,List.ofFn s,
    by rw [List.length_map,List.length_drop,List.length_ofFn,Geometry.cells,Nat.add_sub_cancel_left]
       exact ramFits,
    by rw [List.length_ofFn]; exact appFits⟩

private theorem endpoint_eq (s : Fin prog.width → Memory.F) (m : Machine)
    (fixed : Matches rom m) (bounded : Bounded p m) :
    endpointRoot (registration prog rom) (endpoint prog ramFits appFits s m) =
      boundary p prog.inputWidth (s,image p m) := by
  have cells : (List.ofFn (image p m)).take p.romSize = List.ofFn fun i => (rom i).val := by
    apply List.ext_getElem (by rw [List.length_take,List.length_ofFn,List.length_ofFn,Geometry.cells]; omega)
    intro i _ hi
    simp only [List.getElem_take,List.getElem_ofFn]
    exact fixed ⟨i,by simpa using hi⟩
  have values : (((List.ofFn (image p m)).drop p.romSize).map UInt32.ofNat).map UInt32.toNat =
      (List.ofFn (image p m)).drop p.romSize := by
    rw [List.map_map]
    apply List.ext_getElem (by rw [List.length_map])
    intro i _ _
    simp only [List.getElem_map,Function.comp_apply,List.getElem_drop,List.getElem_ofFn,
      UInt32.toNat_ofNat']
    exact Nat.mod_eq_of_lt (bounded _ (by omega))
  simp only [endpointRoot,registration,endpoint,boundary,cells,values]

def invocation (call : Call prog) : Invocation :=
  ⟨call.1,endpoint prog ramFits appFits call.2.input call.2.before,
    endpoint prog ramFits appFits call.2.output call.2.after⟩

private theorem invocation_frame (call : Call prog) (exec : Executes prog rom call) :
    (invocation prog ramFits appFits call).frame (registration prog rom) = frame prog p call := by
  obtain ⟨fixed,initial,app,⟨n,access,eq⟩⟩ := exec
  have run : Run p (prog.step p) call.2.input call.2.before [call.2.ports] call.2.output n :=
    .step app access (.nil _ _)
  have final : Bounded p call.2.after :=
    fun i hi => (congrFun eq ⟨i,hi⟩).symm.trans_lt (run.bounded initial i hi)
  have same : Matches rom call.2.after := by
    intro i
    have lt : i.val < p.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    exact (congrFun eq ⟨i,lt⟩).symm.trans ((rom_unchanged access i.isLt).trans (fixed i))
  simp only [invocation,Invocation.frame,frame,
    endpoint_eq prog rom ramFits appFits _ _ fixed initial,endpoint_eq prog rom ramFits appFits _ _ same final]

/-- With bounded geometry, injective packing and fitting endpoint widths, a valid
three-invocation run from zero at the expected digest matches all three DR-039 openings
or exhibits an endpoint or history collision. -/
def V1ThreeInvocations : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) {p : Geometry}
    (prog : Memory.Joint.Program) (rom : Rom p) (spans : List Span),
    ∀ (ramFits : p.ramSize < Q) (appFits : prog.width < Q),
    GeometryBounds p → p.FitsWord Q →
    let X := v1LaneIVC h8 seed (History.block prog rom) spans
    let g := registration prog rom
    ∀ (ws : List X.types.Witness) (expected : Fin 3 → Invocation) (count : ws.length = 3),
      X.scheme.ValidRun 0 ws → ws.foldl X.scheme.step 0 = laneEnd g expected →
      let actual := fun i : Fin 3 =>
        invocation prog ramFits appFits (decode prog rom (ws.get ⟨i.val,by rw [count]; exact i.isLt⟩))
      (∀ w ∈ ws, Executes prog rom (decode prog rom w)) ∧
      (actual = expected ∨ EndpointCollision g actual expected ∨
        CollisionAt (laneFrames g actual) (laneFrames g expected) 0)

theorem v1ThreeInvocations : V1ThreeInvocations := by
  intro ℓz h8 seed p prog rom spans ramFits appFits bounds fits X g ws expected count valid finish actual
  obtain ⟨exec,bind⟩ := v1OrderedHistory h8 seed prog rom spans bounds fits ws
    (laneFrames g expected) 0 valid (by rw [count,laneFrames,List.length_ofFn]) finish
  refine ⟨exec,?_⟩
  have decoded : laneFrames g actual =
      ws.map (fun w : X.types.Witness => frame prog p (decode prog rom w)) := by
    apply List.ext_getElem (by rw [laneFrames,List.length_ofFn,List.length_map,count])
    intro i h₁ h₂
    simp only [laneFrames,List.getElem_ofFn,List.getElem_map,actual,List.get_eq_getElem]
    exact invocation_frame prog rom ramFits appFits _ (exec _ (List.getElem_mem _))
  rw [← decoded] at bind
  rcases bind with same | hit
  · by_cases equal : actual = expected
    · exact .inl equal
    · obtain ⟨i,ne⟩ := not_forall.mp (fun h => equal (funext h))
      exact .inr (.inl ⟨i,congrFun (List.ofFn_injective same) i,ne⟩)
  · exact .inr (.inr hit)

#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.vars_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.prepend_zero
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.rest_prepend
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_prepend
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_rest
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.rest_add
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.segment_at
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.shift_eval
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.checks
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.check_private
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.equations_iff
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Endpoints.honest
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.ramWords_length
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.targets private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.inner_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.outer_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.holds_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.matches_rom
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.targets private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.endpoint_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.appendFrame_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.holds_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.link_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.valid_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.matches_rom
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.History.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.refines
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.outer_collision private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.image_eq private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.run_matches private_in ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Committed.sound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1CommittedSteps
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1CommittedSound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1CommittedComplete
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.transactionWords_injective
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1HistoryStep
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1HistoryStepComplete
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedHistory
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.realize private_in tests.Exec.ExecJointEndpoints
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1HistoryComplete
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.endpoint_eq private_in tests.Exec.ExecJointEndpoints
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.invocation_frame private_in tests.Exec.ExecJointEndpoints
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1ThreeInvocations

#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.allZero_eval private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.offset_lt private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.first_eval private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.targets private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.gate_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.holds_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.wire private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.select_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.valid_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.select_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.links_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.segment_tail private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.links_complete private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_iff private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_sound private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.attach_complete private_in ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.path_append
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.distinct private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.strip private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.decompose
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.valid_append private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.wrap private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.realize private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.realize_all private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.complete
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.linked_path private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.step_eq private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.committed_path private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.recover private_in ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedLane
#audit_axioms ProtogaLattice.Exec.Memory.Joint.Ordered.sound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedStep
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedSound
#audit_axioms ProtogaLattice.Tests.ExecJointEndpoints.v1OrderedComplete

end ProtogaLattice.Tests.ExecJointEndpoints
