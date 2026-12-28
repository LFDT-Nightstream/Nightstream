import ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink
import ProtogaLattice.Proofs.Nebula.Circuit.JointCommittedLane
import ProtogaLattice.Proofs.Nebula.Circuit.JointOrderedHistory

/-! # DR-041. Ordered executions of one registered joint memory lane -/

namespace ProtogaLattice.Exec.Memory.Joint.Ordered

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory Unified
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC Endpoints

attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  {p : Geometry} (prog : Program) (rom : Rom p) (spans : List Span)

structure Execution (prog : Program) where
  state : Fin prog.width → F
  memory : Machine
  steps : ℕ
  terminal : Fin prog.width → F
  ram : Root

abbrev Trace := List (List (Option PortAccess))

def frame (x : Execution prog) : Frame :=
  ⟨Committed.commit prog rom (x.state,image p x.memory),x.steps,
    Committed.opening prog rom x.ram x.terminal⟩

def Ready (x : Execution prog) : Prop :=
  Bounded p x.memory ∧ Matches rom x.memory ∧ 0 < x.steps ∧ x.steps ≤ 64

def Executes (x : Execution prog) (trace : Trace) : Prop :=
  trace.length = x.steps ∧ ∃ n, Run p (prog.step p) x.state x.memory trace x.terminal n ∧
    Committed.commitment p (image p n) = x.ram

def ports (w : Witness prog rom) := (read prog rom w).ports

private theorem valid_append {T : Types} (S : Scheme T) {xs ys : List T.Witness} {z : T.State}
    (first : S.ValidRun z xs) (last : S.ValidRun (xs.foldl S.step z) ys) :
    S.ValidRun z (xs ++ ys) := by
  induction xs generalizing z with
  | nil => exact last
  | cons w ws ih => exact ⟨first.1,ih first.2 last⟩

private theorem wrap :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    let Y := v1LaneIVC h8 seed (Committed.block prog rom) spans
    ∀ (ws : List Y.types.Witness) (P A x : Root) (k : ℕ),
      k + ws.length ≤ 64 → (k = 0 → x = A) → Y.scheme.ValidRun x ws →
      ∃ part : List X.types.Witness, part.map (unpack prog rom) = ws ∧
        X.scheme.ValidRun (input P A k x) part ∧
        part.foldl X.scheme.step (input P A k x) =
          input P A (k + ws.length) (ws.foldl Y.scheme.step x) := by
  intro X Y ws P A x k lt start valid
  induction ws generalizing x k with
  | nil => exact ⟨[],rfl,trivial,rfl⟩
  | cons w ws ih =>
    rw [List.length_cons] at lt
    obtain ⟨ω,sat,out,eq⟩ := block_complete prog rom P A x k (by omega) start valid.1
    have step : X.scheme.step (input P A k x) ω =
        input P A (k+1) (Y.scheme.step x w) := out
    obtain ⟨rest,payload,tail,finish⟩ :=
      ih (Y.scheme.step x w) (k+1) (by omega) (by omega) valid.2
    refine ⟨ω :: rest,congrArg₂ List.cons eq payload,⟨sat,?_⟩,?_⟩
    · rw [step]
      exact tail
    · exact (congrArg (fun u => rest.foldl X.scheme.step u) step).trans <|
        finish.trans (congrArg (fun i => input P A i (ws.foldl Y.scheme.step (Y.scheme.step x w)))
          (show k + 1 + ws.length = k + (ws.length + 1) by omega))

private theorem realize (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    {x : Execution prog} {trace : Trace} (ready : Ready prog rom x)
    (exec : Executes prog (p := p) x trace) (P : Root) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    ∃ part : List X.types.Witness, part.map (ports prog rom) = trace ∧ part.length = x.steps ∧
      X.scheme.ValidRun P part ∧
      part.foldl X.scheme.step P = link P (Committed.commit prog rom (x.state,image p x.memory))
        x.steps (Committed.opening prog rom x.ram x.terminal) := by
  intro X
  let Y := v1LaneIVC h8 seed (Committed.block prog rom) spans
  have realizes : RealizesStep Y.scheme (Committed.commit prog rom) (Committed.read prog rom)
      (ZMod Q) (prog.step p) (Matches rom) :=
    fun _ valid fixed => Committed.block_complete bounds fits valid fixed
  obtain ⟨initial,fixed,pos,cap⟩ := ready
  obtain ⟨len,n,run,ram⟩ := exec
  obtain ⟨ws,valid,last,traceEq⟩ := run_complete Y.scheme _ _ bounds.room realizes
    (matches_preserved p rom) initial fixed (trace_width p prog run) run
  have count := congrArg List.length traceEq
  rw [List.length_map,len] at count
  let A := Committed.commit prog rom (x.state,image p x.memory)
  obtain ⟨part,eq,ok,finish⟩ :=
    wrap h8 seed prog rom spans ws P A A 0 (by omega) (fun _ => rfl) valid
  have length := congrArg List.length eq
  erw [List.length_map,count] at length
  refine ⟨part,?_,length,ok,?_⟩
  · erw [← eq,List.map_map] at traceEq
    exact traceEq
  · refine finish.trans ((congrArg₂ (input P A) ((Nat.zero_add _).trans count) last).trans ?_)
    rw [input,ite_eq_right pos.ne',← ram]
    rfl

def history (xs : List (Execution prog)) (z : Root) : Root :=
  (xs.map (frame prog rom)).foldl Frame.advance z

private theorem realize_all (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    {xs : List (Execution prog)} {traces : List Trace} (ready : ∀ x ∈ xs, Ready prog rom x)
    (execs : List.Forall₂ (Executes (p := p) prog) xs traces) (P : Root) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    ∃ ws : List X.types.Witness, ws.map (ports prog rom) = traces.flatten ∧
      ws.length = (xs.map Execution.steps).sum ∧
      X.scheme.ValidRun P ws ∧ ws.foldl X.scheme.step P = history prog rom xs P := by
  intro X
  induction execs generalizing P with
  | nil => exact ⟨[],rfl,rfl,trivial,rfl⟩
  | @cons x trace xs traces exec _ ih =>
    obtain ⟨start,tail⟩ := List.forall_mem_cons.mp ready
    obtain ⟨part,portEq,len,valid,finish⟩ := realize h8 seed prog rom spans bounds fits start exec P
    obtain ⟨rest,portRest,lenRest,more,done⟩ := ih tail (Frame.advance P (frame prog rom x))
    have step : part.foldl X.scheme.step P = Frame.advance P (frame prog rom x) := finish
    refine ⟨part ++ rest,?_,?_,valid_append X.scheme valid ?_,?_⟩
    · exact (List.map_append ..).trans (congrArg₂ List.append portEq portRest)
    · exact List.length_append.trans (congrArg₂ Nat.add len lenRest)
    · rw [step]
      exact more
    · exact (List.foldl_append (f := X.scheme.step) ..).trans
        ((congrArg (fun z => rest.foldl X.scheme.step z) step).trans done)

theorem complete (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    (layout : V1LaneFits h8 (block prog rom) spans) (sized : (block prog rom).FitsSpans spans)
    {xs : List (Execution prog)} {traces : List Trace} (ready : ∀ x ∈ xs, Ready prog rom x)
    (execs : List.Forall₂ (Executes (p := p) prog) xs traces)
    (cap : (xs.map Execution.steps).sum ≤ 64) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    ∃ ws : List X.types.Witness, ws.map (ports prog rom) = traces.flatten ∧
      X.scheme.Accepts X.finalCheck ⟨(xs.map Execution.steps).sum,0,history prog rom xs 0,
        X.prove (v1LaneLayout h8 seed (block prog rom) spans) 0 ws⟩ := by
  obtain ⟨ws,portEq,len,valid,finish⟩ :=
    realize_all h8 seed prog rom spans bounds fits ready execs 0
  have accepted := (v1Lane_complete h8 seed (block prog rom) spans layout sized).1 0 ws valid
    (len.le.trans cap)
  erw [len,finish] at accepted
  exact ⟨ws,portEq,accepted⟩

private def edge (z : Root) (w : Witness prog rom) (t : Root) : Prop :=
  (Committed.block prog rom).valid z (unpack prog rom w) ∧
    (Committed.block prog rom).step z (unpack prog rom w) = t

def Message (xs : List (Execution prog)) (ws : List (Witness prog rom)) (msg : List F) : Prop :=
  Claimed 0 (xs.map (frame prog rom)) msg ∨ ∃ w ∈ ws, stepMessage prog rom w msg

private theorem linked_path (seen : List F → Prop) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    ∀ (ws : List X.types.Witness) (z : Root), X.scheme.ValidRun z ws →
      (∀ w ∈ ws, ∀ m, stepMessage prog rom w m → seen m) →
      Path (LinkedStep (edge prog rom) seen) z ws (ws.foldl X.scheme.step z) := by
  intro X ws z valid observed
  induction ws generalizing z with
  | nil => rfl
  | cons w ws ih =>
    obtain ⟨P,A,x,k,lt,sat,start,left,right,inside,outside⟩ := block_sound prog rom valid.1
    obtain ⟨head,tail⟩ := List.forall_mem_cons.mp observed
    exact ⟨X.scheme.step z w,⟨P,A,k,x,_,lt,start,left,right,⟨sat,rfl⟩,head _ inside,
      head _ outside⟩,ih _ valid.2 tail⟩

private theorem step_eq (B : Block Q 4) (z t : Root) (w : Fin (4 + B.k) → F)
    (step : B.step z w = t) : (v1LaneIVC h8 seed B spans).scheme.step z w = t := step

private theorem committed_path (z t : Root) (part : List (Witness prog rom))
    (path : Path (edge prog rom) z part t) :
    let Y := v1LaneIVC h8 seed (Committed.block prog rom) spans
    Y.scheme.ValidRun z (part.map (unpack prog rom)) ∧
      (part.map (unpack prog rom)).foldl Y.scheme.step z = t := by
  intro Y
  induction part generalizing z with
  | nil => exact ⟨trivial,path⟩
  | cons w part ih =>
    obtain ⟨u,⟨valid,step⟩,tail⟩ := path
    have transition := step_eq h8 seed spans (Committed.block prog rom) z u (unpack prog rom w) step
    obtain ⟨more,finish⟩ := ih u tail
    rw [← transition] at more finish
    exact ⟨⟨valid,more⟩,finish⟩

def Result (x : Execution prog) (part : List (Witness prog rom)) : Prop :=
  part.length = x.steps ∧
    (Executes (p := p) prog x (part.map (ports prog rom)) ∨
      Committed.Collision prog rom (Committed.read prog rom) x.state x.memory
        (part.map (unpack prog rom)) x.terminal x.ram)

include h8 seed spans in
private theorem recover (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    {x : Execution prog} (ready : Ready prog rom x) {part : List (Witness prog rom)}
    (count : part.length = x.steps)
    (run : Path (edge prog rom) (frame prog rom x).start part (frame prog rom x).finish) :
    Result prog rom x part := by
  obtain ⟨valid,finish⟩ := committed_path h8 seed prog rom spans _ _ part run
  have actual := Committed.sound h8 seed prog rom spans bounds fits ready.1 ready.2.1
    (part.map (unpack prog rom)) x.terminal x.ram valid finish
  refine ⟨count,actual.imp_left fun executed => ⟨(List.length_map ..).trans count,?_⟩⟩
  change ∃ n, Run p (prog.step p) x.state x.memory
    ((part.map (unpack prog rom)).map fun w => (Committed.read prog rom w).ports) x.terminal n ∧
    Committed.commitment p (image p n) = x.ram at executed
  rw [List.map_map] at executed
  exact executed

theorem sound (bounds : GeometryBounds p) (fits : p.FitsWord Q)
    {xs : List (Execution prog)} (ready : ∀ x ∈ xs, Ready prog rom x) :
    let X := v1LaneIVC h8 seed (block prog rom) spans
    ∀ ws : List X.types.Witness, X.scheme.ValidRun 0 ws →
      ws.length = (xs.map Execution.steps).sum →
      ws.foldl X.scheme.step 0 = history prog rom xs 0 →
      (∃ parts : List (List (Witness prog rom)), parts.flatten = ws ∧
        List.Forall₂ (Result prog rom) xs parts) ∨ LinkCollision (Message prog rom xs ws) := by
  intro X ws valid len finish
  have path := linked_path h8 seed prog rom spans (Message prog rom xs ws) ws 0 valid
    (fun w mem _ msg => .inr ⟨w,mem,msg⟩)
  have limits : ∀ f ∈ xs.map (frame prog rom), 0 < f.steps ∧ f.steps ≤ 64 := by
    intro f hf
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hf
    exact (ready x hx).2.2
  have size : ws.length = ((xs.map (frame prog rom)).map Frame.steps).sum := by
    rw [List.map_map]
    exact len
  have final : Path (LinkedStep (edge prog rom) (Message prog rom xs ws)) 0 ws
      (history prog rom xs 0) := by
    rw [← finish]
    exact path
  rcases decompose (fun _ h => .inl h) final limits size with ⟨parts,eq,groups⟩|collision
  · refine Or.inl ⟨parts,eq,?_⟩
    rw [List.forall₂_map_left_iff] at groups
    clear path valid len finish final size eq limits
    induction groups with
    | nil => exact .nil
    | cons one _ ih =>
      obtain ⟨start,tail⟩ := List.forall_mem_cons.mp ready
      exact .cons (recover h8 seed prog rom spans bounds fits start one.1 one.2) (ih tail)
  · exact Or.inr collision

end ProtogaLattice.Exec.Memory.Joint.Ordered
