import scripts.Create.JointOrderedOutput

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open private Builder Emit takeBits operations routeRows boundary checkGeometry var
  from scripts.Create.Joint
open private orderedBuild orderedRegistration from scripts.Create.JointOrdered
open private OrderedReady OrderedRelates orderedRows orderedLimit from scripts.Create.JointOrderedState
open private Solved from scripts.Create.JointReady
open private height fresh valid emptyTail dot split_run boundary_sound emitRows emitRows_iff
  ramForms ram_iff publish checkCount count_eq words_len boundary_len ops_sound route_sound
  matrices_iff route_sizes sequence_if from scripts.Create.JointLoweringProof
open private AuxRowsHold Chain.prev Chain.next Chain.force steps_ram steps_boundary steps_ops steps_route steps_rows
  ops_complete route_complete from scripts.Create.JointComplete
open private orderedEnd steps_orderedEnd orderedEnd_sound orderedEnd_complete
  from scripts.Create.JointOrderedOutput

private def orderedStages (l : Layout) (app : Fragment) (route : Routing) (img : Image Linear) :
    Emit Unit := do
  let ram ← (Array.range l.ram).mapM fun _ => takeBits 32
  let initial ← boundary img.header ram (Endpoint.columns l.stateCol l.width)
  let (sources,targets,last) ← operations l img.sources ram
  checkCount l
  routeRows route l.switchCol sources targets
  emitRows app.gates.toList
  let terminal ← boundary img.header last app.output
  orderedEnd (l.switchCol + route.switches.size) initial terminal

private theorem ordered_build_eq {l : Layout}
    (app : Fragment) (route : Routing) (img : Image Linear) :
    orderedBuild l app route img = orderedStages l app route img := by
  simp only [orderedBuild,orderedStages,checkCount,orderedEnd,publish,emitRows,
    Endpoint.columns,var,Array.forIn_toList,bind_assoc,pure_bind,sequence_if]
  rfl

private def orderedBuilder (l : Layout) : Builder :=
  Builder.mk (orderedLimit l) 9 #[] #[] #[] #[] #[] (Erased.mk [])

variable {l : Layout} {app : Fragment} {data : Vector ℕ l.rom} {r : Registration}

private theorem ordered_extract (ok : registerOrdered l app data = .ok r) :
    app.output.size = l.width ∧
    l.ram = l.geometry.ramSize ∧ l.geometry.FitsWord fieldModulus ∧
    (∃ rom : Joint.Rom l.geometry, data.toArray.toList = List.ofFn fun i => (rom i).val) ∧
    ∃ b, (orderedStages l app (routingPlan l.slots l.rom l.ram) (concrete l data)).run
      (orderedBuilder l) = .ok ((),b) ∧ r.cells = #[Builder.a b,Builder.b b,Builder.c b,Builder.s b] ∧
      r.defines = Builder.defines b := by
  unfold registerOrdered at ok
  cases hg : checkGeometry l data with
  | error e => rw [hg] at ok; contradiction
  | ok _ =>
    rw [hg] at ok
    simp only [Bind.bind,Except.bind] at ok
    split at ok <;> try contradiction
    rename_i widths
    split at ok <;> try contradiction
    rw [checkGeometry] at hg
    split at hg <;> try contradiction
    rename_i facts
    simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at widths facts
    obtain ⟨⟨⟨⟨⟨size,width⟩,_⟩,fits⟩,_⟩,words⟩ := facts
    refine ⟨widths.1,width,?_,?_,?_⟩
    · have lengths : l.geometry.cells = l.rom + l.ram := congrArg₂ Nat.add size.symm width.symm
      rw [Geometry.FitsWord,lengths]
      exact fits
    · have romSize : l.rom = l.geometry.romSize := size
      simp only [Array.all_eq_true,decide_eq_true_eq] at words
      let rom : Joint.Rom l.geometry := fun i =>
        ⟨data[i.val]'(by rw [romSize];exact i.isLt),by apply words⟩
      refine ⟨rom,?_⟩
      apply List.ext_getElem (by simp [romSize])
      intro i _ _
      rw [List.getElem_ofFn,Array.getElem_toList]
      rfl
    unfold orderedRegistration at ok
    dsimp only at ok
    rw [ordered_build_eq] at ok
    cases hb : (orderedStages l app (routingPlan l.slots l.rom l.ram) (concrete l data)).run
        (orderedBuilder l) with
    | error e =>
      simp only [orderedBuilder,orderedLimit,show JointProgram.orderedWords = 14 from rfl] at hb ok
      rw [hb] at ok
      contradiction
    | ok pair =>
      obtain ⟨⟨⟩,b⟩ := pair
      refine ⟨b,rfl,?_⟩
      simp only [orderedBuilder,orderedLimit,show JointProgram.orderedWords = 14 from rfl] at hb ok
      rw [hb] at ok
      simp only [Bind.bind,Except.bind] at ok
      split at ok <;> try contradiction
      cases ok
      exact ⟨rfl,rfl⟩

private theorem ordered_rows {z : Memory.Env} {b : Builder}
    (run : (orderedStages l app (routingPlan l.slots l.rom l.ram) (concrete l data)).run
      (orderedBuilder l) = .ok ((),b))
    (one : z 0 = 1) :
    fresh z b ∧ (valid z b → OrderedRelates z l app data) ∧
    (Native.checkRouting l = true → OrderedReady z l app data → AuxRowsHold z b → valid z b) := by
  have h : fresh z (orderedBuilder l) := by
    simp [fresh,emptyTail,valid,orderedBuilder,height,dot,rowsHold_nil]
  rw [orderedStages] at run
  obtain ⟨ram,b₁,r₁,run⟩ := split_run run
  obtain ⟨initial,b₂,r₂,run⟩ := split_run run
  obtain ⟨⟨sources,targets,last⟩,b₃,r₃,run⟩ := split_run run
  obtain ⟨_,_,count,run⟩ := split_run run
  obtain rfl := count_eq count
  obtain ⟨_,b₄,r₄,run⟩ := split_run run
  obtain ⟨_,b₅,r₅,run⟩ := split_run run
  obtain ⟨terminal,b₆,r₆,r₇⟩ := split_run run
  obtain ⟨h₁,pos₁,mem₁,s₁⟩ := ram_iff one h r₁
  obtain ⟨h₂,pos₂,s₂⟩ := boundary_sound one h₁ r₂
  obtain ⟨h₃,mem₂,src,dst,s₃⟩ := ops_sound one h₂ r₃
  obtain ⟨h₄,s₄⟩ := route_sound one h₃ r₄
  obtain ⟨h₅,_,_,s₅⟩ := emitRows_iff one h₄ r₅
  obtain ⟨h₆,_,s₆⟩ := boundary_sound one h₅ r₆
  have pos : Builder.bit b₂ = 9+l.ram*32 := pos₂.trans pos₁
  rw [pos] at mem₂ src dst s₃
  have init : (ramForms 9 l.ram).toArray = ram := by
    rw [show ramForms 9 l.ram = ram.toList from mem₁.symm,Array.toArray_toList]
  have term : (ramForms (9+l.ram*32+l.slots*l.slotWidth) l.ram).toArray = last := by
    rw [← mem₂,Array.toArray_toList]
  dsimp only [OrderedRelates,OrderedReady,orderedRows]
  rw [init,term]
  obtain ⟨hb,output⟩ := orderedEnd_sound one h₆ r₇
  refine ⟨hb,?_,?_⟩
  · intro sat
    obtain ⟨v₆,state⟩ := output sat
    obtain ⟨v₅,final⟩ := s₆ v₆
    obtain ⟨v₄,rows⟩ := s₅.mp v₅
    obtain ⟨v₃,perm⟩ := s₄ v₄
    obtain ⟨v₂,ops,fin,stamps⟩ := s₃ v₃
    obtain ⟨v₁,first⟩ := s₂ v₂
    have len₁ : initial.size = 4 := by rw [← words_len z,first,boundary_len]
    have len₂ : terminal.size = 4 := by rw [← words_len z,final,boundary_len]
    refine ⟨rows,(s₁.mp v₁).2,ops,fin,stamps,?_,first ▸ final ▸ state len₁ len₂⟩
    rw [← src,← dst,Array.length_toList,Array.length_toList]
    exact perm
  · rintro routed ⟨rows,bits,ops,fin,stamps,⟨wire,wired,sel⟩,state⟩ db
    have base : 9 ≤ Builder.next (orderedBuilder l) := by
      simp [orderedBuilder,orderedLimit,Layout.switchCol,Layout.auxCol,Layout.stateCol,Nat.add_assoc]
    have v : valid z (orderedBuilder l) := by simp [orderedBuilder,valid,height]
    have p₁ := steps_ram one _ r₁
    have p₂ := steps_boundary (onlyDefs := true) one _ _ _ r₂
    have p₃ := steps_ops one _ _ _ r₃
    have p₄ := steps_route one _ _ _ _ r₄
    have p₅ := steps_rows one _ r₅
    have p₆ := steps_boundary (onlyDefs := true) one _ _ _ r₆
    have p₇ := steps_orderedEnd one _ _ _ r₇
    have d₆ := Chain.prev p₇ db
    have d₄ := Chain.prev p₅ (Chain.prev p₆ d₆)
    have d₃ := Chain.prev p₄ d₄
    have d₂ := Chain.prev p₃ d₃
    have n₁ := base.trans (Chain.next p₁)
    have n₂ := n₁.trans (Chain.next p₂)
    have n₃ := n₂.trans (Chain.next p₃)
    have n₅ := (n₃.trans (Chain.next p₄)).trans (Chain.next p₅)
    have checked := route_sizes l data routed
    dsimp only at checked
    rw [init,term,← src,← dst,Array.length_toList,Array.length_toList] at checked
    rw [← src,← dst] at wired
    rw [← src,Array.length_toList] at sel
    have v₁ := s₁.mpr ⟨v,bits⟩
    have v₂ := Chain.force p₂ rfl n₁ v₁ d₂
    have v₃ := ops_complete one h₂ r₃ n₂ v₂ d₃ (by rwa [pos]) (by rwa [pos]) (by rwa [pos])
    have v₄ := route_complete one h₃ r₄ n₃ v₃ d₄ checked wired sel
    have v₅ := s₅.mpr ⟨v₄,rows⟩
    have v₆ := Chain.force p₆ rfl n₅ v₅ d₆
    have first := (s₂ v₂).2
    have final := (s₆ v₆).2
    rw [← first,← final] at state
    exact orderedEnd_complete one h₆ r₇ (n₅.trans (Chain.next p₆)) v₆ db state

private def Emits (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) (rows : List Gate) : Prop :=
  let route := routingPlan l.slots l.rom l.ram
  ∃ b, (orderedBuild l app route (concrete l rom)).run (orderedBuilder l) = .ok ((),b) ∧
    (Builder.gates b).out = rows

private theorem register_iff (ok : registerOrdered l app data = .ok r) :
    ∃ rows, Emits l app data rows ∧
      ∀ z : Memory.Env, z 0 = 1 → (Satisfies z r ↔ RowsHold z rows) := by
  obtain ⟨_,_,_,_,b,run,cells,defs⟩ := ordered_extract ok
  refine ⟨_,⟨b,by rw [ordered_build_eq]; exact run,rfl⟩,fun env one => ?_⟩
  exact (matrices_iff cells defs).trans (ordered_rows run one).1.2

private theorem validated_iff {prior inputs assignment : Array ℕ} {bytes trace : ByteArray}
    (ok : Native.validate l app data prior inputs bytes trace = some (r,assignment)) :
    ∃ rows, Emits l app data rows ∧
      ∀ z : Memory.Env, z 0 = 1 → (Satisfies z r ↔ RowsHold z rows) :=
  register_iff ((Native.validate_iff ..).mp ok).2.2.1

private theorem ordered_bridge {z : Memory.Env}
    (ok : registerOrdered l app data = .ok r) (routed : Native.checkRouting l = true)
    (one : z 0 = 1) :
    (Satisfies z r → OrderedRelates z l app data) ∧
    (OrderedReady z l app data → Solved z r → Satisfies z r) := by
  obtain ⟨_,_,_,_,b,run,cells,defs⟩ := ordered_extract ok
  rw [matrices_iff cells defs]
  obtain ⟨_,sound,complete⟩ := ordered_rows run one
  exact ⟨sound,fun ready aux => complete routed ready (by
    simpa [Solved,AuxRowsHold,cells,defs] using aux)⟩

#audit_axioms CreateHistory.JointCircuit.Lowering.register_iff private_in scripts.Create.JointOrderedBridge
#audit_axioms CreateHistory.JointCircuit.Lowering.validated_iff private_in scripts.Create.JointOrderedBridge
#audit_axioms CreateHistory.JointCircuit.Lowering.ordered_bridge private_in scripts.Create.JointOrderedBridge

end CreateHistory.JointCircuit.Lowering
