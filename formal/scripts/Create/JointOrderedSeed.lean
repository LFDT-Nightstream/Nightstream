import scripts.Create.JointOrderedState
import scripts.Create.JointSeed

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing
open private Endpoint.ofFn_getD from scripts.Create.JointEndpointProof
open private OrderedReady OrderedRelates orderedState orderedLimit from scripts.Create.JointOrderedState
open private Bits evalAll words_len route_sizes from scripts.Create.JointLoweringProof
open private Routable from scripts.Create.JointReady
open private value opStart finStart StateStep CommittedExecution same_state endpoint_eq matches_machine
  machine_fits decode_width wiring_of_rows execute_step from scripts.Create.JointRefinement
open private CompleteApp Fill Fill.join Fill.implies fill_header fill_vector fill_words
  fill_memory fill_app fill_switches supply demand Bank.image_eq from scripts.Create.JointSeed

local notation "K" => ZMod fieldModulus

private def OrderedAdmits {p : Geometry} (prog : Joint.Program) (rom : Joint.Rom p)
    (prior next : Joint.Endpoints.Root) (ports : List (Option PortAccess)) : Prop :=
  ∃ ω, (Joint.Ordered.block prog rom).valid prior ω ∧
    (Joint.Ordered.block prog rom).step prior ω = next ∧
    (Joint.Ordered.read prog rom ω).ports = ports

private def OrderedExecutes {p : Geometry} (prog : Joint.Program) (rom : Joint.Rom p)
    (prior next : Joint.Endpoints.Root) (ports : List (Option PortAccess)) : Prop :=
  ∃ P A k x y, k < 64 ∧ (k = 0 → x = A) ∧ prior = Joint.Ordered.input P A k x ∧
    next = Joint.Ordered.link P A (k+1) y ∧ CommittedExecution prog rom x y ports

private theorem ordered_admits_iff_executes {p : Geometry} {prog : Joint.Program} {rom : Joint.Rom p}
    {prior next : Joint.Endpoints.Root} {ports : List (Option PortAccess)}
    (bounds : GeometryBounds p) (fits : p.FitsWord fieldModulus) :
    OrderedAdmits prog rom prior next ports ↔ OrderedExecutes prog rom prior next ports := by
  constructor
  · rintro ⟨ω,valid,rfl,rfl⟩
    obtain ⟨P,A,x,k,lt,inner,start,linkIn,linkOut,_⟩ := Joint.Ordered.block_sound prog rom valid
    obtain ⟨ok,first,last⟩ := Joint.Committed.block_sound bounds inner
    have matchesRom := Joint.Committed.matches_rom (prog := prog) (rom := rom)
      (Joint.Ordered.unpack prog rom ω)
    exact ⟨P,A,k,x,_,lt,start,linkIn,linkOut,execute_step fits ok matchesRom ⟨first,last⟩⟩
  · rintro ⟨P,A,k,x,y,lt,start,rfl,rfl,m,n,s,t,same,initial,app,run,roots⟩
    obtain ⟨final,agree,hold⟩ := step_complete K bounds.room initial app.1 app run
    obtain ⟨first,last⟩ := same_state agree roots
    obtain ⟨ω,valid,target,read⟩ := Joint.Committed.block_complete bounds fits hold same
    rw [first] at start
    rw [first,last]
    obtain ⟨outer,sat,out,unpack⟩ := Joint.Ordered.block_complete prog rom P A _ k lt start valid
    refine ⟨outer,sat,by rw [out,target],?_⟩
    rw [Joint.Ordered.read,unpack,read,Step.ports,honestSlots_ports]

#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_admits_iff_executes private_in scripts.Create.JointOrderedSeed

private theorem fill_links (start : ℕ) (P A : Joint.Endpoints.Root) (k : ℕ) (lt : k < 64) :
    Fill start (start + 14) (fun z =>
      (fun i : Fin 4 => z (start + i.val)) = P ∧
      (fun i : Fin 4 => z (start + 4 + i.val)) = A ∧
      Bits z (start + 8) 6 ∧ value z (start + 8) 6 = k) := by
  have offset := fill_words (start + 8) 1 6 (fun _ => k) (fun _ _ => lt)
  apply Fill.implies (Fill.join (fill_vector start P) (Fill.join (fill_vector (start + 4) A) offset))
  rintro z ⟨prior,initial,bits,read⟩
  exact ⟨prior,initial,bits,read 0 (by decide)⟩

variable {l : Layout} {prog : Joint.Program} {w : Step (Fin prog.width → F)}
  {rom : Joint.Rom l.geometry} {data : Vector ℕ l.rom} {app : Fragment}
  {prior next P A x y : Joint.Endpoints.Root} {k : ℕ}

private theorem fill_ordered_step
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (route : Routable l) (appOk : CompleteApp l app prog)
    (h : Holds K l.geometry (prog.step l.geometry) w)
    (initial : Joint.Matches rom w.before) (final : Joint.Matches rom w.after)
    (lt : k < 64) (start : k = 0 → x = A)
    (linkIn : prior = Joint.Ordered.input P A k x)
    (linkOut : next = Joint.Ordered.link P A (k+1) y)
    (step : StateStep prog rom x y w.input w.output w.before w.after) :
    Fill 0 (orderedLimit l) (fun z => z 0 = 1 ∧ OrderedReady z l app data ∧
      (fun i : Fin 4 => z (1+i.val)) = prior ∧ (fun i : Fin 4 => z (5+i.val)) = next ∧
      (decode z l app rom prog).ports = w.ports) := by
  have mem := fill_memory width bounds h
  have application := fill_app (w := w) appOk h.application
  have switches := fill_switches contents width bounds route h initial
  apply Fill.implies (Fill.join (fill_header prior next)
    (Fill.join mem (Fill.join application (Fill.join switches (fill_links _ P A k lt)))))
  rintro z ⟨⟨one,input,output⟩,packed,realize,wired,p,a,bits,offset⟩
  obtain ⟨gates,inState,outState⟩ := realize one packed
  have mapped := wired packed
  obtain ⟨first,checked,slots,last,stamps⟩ := packed
  refine ⟨one,⟨gates,first.1,checked,last.1,stamps.1,?_,?_⟩,
    input,output,?_⟩
  · simpa only [supply,evalAll,List.length_map,opStart,finStart,demand] using mapped
  · dsimp only [orderedState]
    rw [p,a,offset]
    refine ⟨bits,x,y,?_,?_,start,input.trans linkIn,output.trans linkOut⟩
    · rw [inState,endpoint_eq w.input 9 false contents width appOk.1 appOk.2.1 first.1]
      simp only [Bank.image_eq first width initial false]
      exact congrArg List.ofFn step.1.symm
    · have after := endpoint_eq w.output (finStart l) true contents width appOk.1 appOk.2.1 last.1
      rw [outState,show 9 + l.ram*32 + l.slots*l.slotWidth = finStart l from rfl,after]
      simp only [Bank.image_eq last width final true]
      exact congrArg List.ofFn step.2.symm
  · simp only [decode,Step.ports,slots]

private theorem ordered_seed_exists {ports : List (Option PortAccess)}
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (bounds : GeometryBounds l.geometry)
    (fits : l.geometry.FitsWord fieldModulus) (route : Routable l) (appOk : CompleteApp l app prog)
    (run : OrderedAdmits prog rom prior next ports) :
    ∃ seed : Memory.Env, seed 0 = 1 ∧ ∀ z : Memory.Env, (∀ i < orderedLimit l, z i = seed i) →
      OrderedReady z l app data ∧ (fun i : Fin 4 => z (1+i.val)) = prior ∧
      (fun i : Fin 4 => z (5+i.val)) = next ∧ (decode z l app rom prog).ports = ports := by
  obtain ⟨P,A,k,x,y,lt,start,linkIn,linkOut,m,n,s,t,same,initial,step,exec,roots⟩ :=
    (ordered_admits_iff_executes bounds fits).mp run
  obtain ⟨final,agree,hold⟩ := step_complete K bounds.room initial step.1 step exec
  have last : Joint.Matches rom final := by
    intro i
    have hi : i.val < l.geometry.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    exact (congrFun agree ⟨i,hi⟩).trans ((rom_unchanged exec i.isLt).trans (same i))
  obtain ⟨_,seed,filled⟩ := fill_ordered_step contents width bounds route appOk hold same last
    lt start linkIn linkOut (same_state agree roots)
  refine ⟨seed,(filled seed (fun _ _ _ => rfl)).1,fun z assigned => ?_⟩
  simpa only [Step.ports,honestSlots_ports] using (filled z (fun i _ => assigned i)).2

#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_seed_exists private_in scripts.Create.JointOrderedSeed

private def OrderedEndpoints (z : Memory.Env) (l : Layout) (app : Fragment)
    (rom : Joint.Rom l.geometry) (prog : Joint.Program) : Prop :=
  let w := decode z l app rom prog
  let start := l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size
  orderedState z start
    (List.ofFn (Joint.Committed.commit prog rom (w.input,image l.geometry w.before)))
    (List.ofFn (Joint.Committed.commit prog rom (w.output,image l.geometry w.after)))

private theorem ordered_covered {z : Memory.Env}
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (output : app.output.size = l.width)
    (stateWidth : l.width = prog.width) (inputWidth : l.inputs = prog.inputWidth)
    (bounds : GeometryBounds l.geometry) (routed : Native.checkRouting l = true)
    (eq : OrderedRelates z l app data)
    {step : (Fin prog.width → F) → List (Option PortAccess) → (Fin prog.width → F) → Prop}
    (application : let w := decode z l app rom prog; step w.input w.ports w.output) :
    OrderedEndpoints z l app rom prog ∧
      Covered K l.geometry step (decode z l app rom prog) := by
  obtain ⟨_,first,checked,last,stamps,route,state⟩ := eq
  let w := decode z l app rom prog
  have ok : Covered K l.geometry step w := by
    refine covered_rows_hold bounds (decode_width ..) application
      (fun i hi => (machine_fits z rom 9 false i hi).1) (machine_fits z rom (finStart l) true)
      checked.slotRows
      (wiring_of_rows prog contents width bounds first checked last stamps
        (route (route_sizes l data routed))) ?_
    intro i lt
    exact (matches_machine z rom (finStart l) true ⟨i,lt⟩).trans
      (matches_machine z rom 9 false ⟨i,lt⟩).symm
  have appIn : Endpoint.words z (Endpoint.columns l.stateCol l.width) = List.ofFn w.input := by
    rw [Endpoint.words_columns,stateWidth]
    rfl
  have appOut : Endpoint.words z app.output = List.ofFn w.output :=
    (Endpoint.ofFn_getD _ 0 ((words_len z _).trans (output.trans stateWidth))).symm
  have before := endpoint_eq w.input 9 false contents width stateWidth inputWidth first
  have after := endpoint_eq w.output (finStart l) true contents width stateWidth inputWidth last
  unfold finStart opStart at after
  rw [appIn,appOut,before,after] at state
  exact ⟨state,ok⟩

#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_covered private_in scripts.Create.JointOrderedSeed

private theorem ordered_refines {z : Memory.Env}
    (contents : data.toArray.toList = List.ofFn fun i => (rom i).val)
    (width : l.ram = l.geometry.ramSize) (output : app.output.size = l.width)
    (bounds : GeometryBounds l.geometry) (fits : l.geometry.FitsWord fieldModulus)
    (routed : Native.checkRouting l = true) (sound : Implements l app prog)
    (one : z 0 = 1) (eq : OrderedRelates z l app data) :
    OrderedAdmits prog rom (fun i => z (1+i.val)) (fun i => z (5+i.val))
      (decode z l app rom prog).ports := by
  let w := decode z l app rom prog
  obtain ⟨state,ok⟩ := ordered_covered contents width output sound.1 sound.2.1 bounds routed eq
    (step := prog.step l.geometry) (sound.2.2 z rom one eq.2.2.1 eq.1)
  obtain ⟨_,x,y,hx,hy,start,linkIn,linkOut⟩ := state
  have step : StateStep prog rom x y w.input w.output w.before w.after :=
    ⟨(List.ofFn_injective hx).symm,(List.ofFn_injective hy).symm⟩
  exact (ordered_admits_iff_executes bounds fits).mpr ⟨_,_,_,x,y,bitsNat_lt _,start,linkIn,
    linkOut,execute_step fits ok (matches_machine z rom 9 false) step⟩

#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_refines private_in scripts.Create.JointOrderedSeed

end CreateHistory.JointCircuit.Lowering
