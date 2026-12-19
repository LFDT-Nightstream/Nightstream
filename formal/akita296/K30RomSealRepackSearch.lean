import K30RomSealRepackTerminal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last

open NightstreamFPrime.Spec.Compression.Akita
open Extract

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section
open K30V29W29 (level₆ quarter₆ quarter₇)
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open scoped BigOperators

variable (s : Supply) (A : Fresh.Key)

def transfer (g : ℕ → E) (position : List E) (c : Fin level₆.shape.blocks → Rq 64) : Table :=
  let o := Registered.tower s A
  traceNext quarter₆ o.key₆ o.openKey₆ level₆.fold g position c

theorem transfer_live (g : ℕ → E) (position : List E) (c : Fin level₆.shape.blocks → Rq 64) :
    Live (packed (E := E) (transfer s A g position c)) := by
  intro cell large
  apply packed_of_le (bound := 77120) _ (by omega)
  intro j hj
  unfold transfer traceNext
  exact Witness.flat_of_le _ hj

variable (x : Input)

def fits (v : Coord → Replay.CodeSlot E) : Prop :=
  vecNormSq (traceResponse (S := Key30.terminal)
    (fun i => (Replay.CodeSlot.kept64 (v (index i))).getD 0) (source x.table)) ≤
      Key30.normTerminal.limit

def rate : ℝ := mass {v | fits x v}

theorem chance : mass {a | keep x.table a} = 1/8 * rate x := by
  have eq := mass_view (workZeros (Replay.CodeSlot E) 3) {v | fits x v}
  rw [SetupFold.work_mass 3 (by decide),show (2:ℝ)^3 = 8 by norm_num] at eq
  exact eq

theorem miss_exact :
    (𝔼 a : Reply, if (plan s x).keep a then (0 : ℝ) else 1) = 1 - 1/8 * rate x := by
  rw [← chance,eq_sub_iff_add_eq]
  unfold mass
  rw [← Finset.expect_add_distrib]
  refine Eq.trans (Finset.expect_congr rfl ?_) (Finset.expect_const Finset.univ_nonempty (1 : ℝ))
  intro a _
  by_cases ok : keep x.table a <;> simp [plan,ok]

variable (gen : Oracle Body → Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 626 → h k = g k) → gen h = gen g)

include prior in
theorem exhaustion_exact :
    mass {h | search s (gen h) h = none} = 𝔼 h : Oracle Body, (1 - 1/8 * rate (gen h))^4096 := by
  have law := Pages.adaptive 568 (fun h => plan s (gen h)) (fun h g eq =>
    congrArg (plan s) (prior h g eq))
  unfold mass
  refine Eq.trans (Eq.trans (Finset.expect_congr rfl ?_) law) (Finset.expect_congr rfl ?_)
  · intro h _
    unfold search
    simp only [Set.mem_ofPred_eq,plan]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · intro h _
    rw [miss_exact]

def recordedPath (n : Fin 4096) (h : Oracle Body) :=
  path s A x.targets x.cert x.table x.slot n h

variable (n : Fin 4096) (h : Oracle Body)

private theorem state_wire (w : Word Body) : (Registered.tower s A).stateOf w = w.opening.state := rfl

private theorem statement_wire (p : Path E (Word Body) maxStages) :
    (Registered.tower s A).terminal.statement p =
      (p.wire 626).opening.terminalStatement (supply .v29w29 s) := by
  change (((p.take 626).wire 626).opening.terminalStatement (supply .v29w29 s)) = _
  rw [Prefix.wire_take (level := 626) le_rfl p]

theorem state_read :
    (Registered.tower s A).stateOf ((recordedPath s A x n h).wire 533) =
      (prepare s x.table x.cert.opening).state := by
  rw [state_wire,recordedPath]
  rw [visible _ _ _ _ _ _ _ _ _ (by decide)]
  rfl

theorem statement_read :
    (Registered.tower s A).terminal.statement (recordedPath s A x n h) =
    (prepare s x.table x.cert.opening).terminalStatement (supply .v29w29 s) := by
  rw [statement_wire,recordedPath]
  rw [visible _ _ _ _ _ _ _ _ _ (by decide)]
  rfl

private theorem length (p : Path E (Word Body) maxStages) (a : Reply)
    (hit : p.reply 626 = some a) : 626 ≤ p.rest.length := by
  by_contra! short
  simp [Prefix.reply,List.getElem?_eq_none short.le] at hit

theorem linked
    (dec : (Packet.tier₆ s A).Decodes (recordedPath s A x n h))
    (game : (Packet.tier₆ s A).game (fun _ => 0) (recordedPath s A x n h) =
      .pure (some ((prepare s x.table x.cert.opening).last.tensor x.cert.opening.scale))) :
    Terminal.Linked (Packet.tier₆ s A) (Registered.tower s A).terminal quarter₇
      (Registered.tower s A).stateOf (recordedPath s A x n h) := by
  let m := prepare s x.table x.cert.opening
  refine ⟨?_,dec,List.ofFn m.last.block,List.ofFn m.last.position,List.ofFn m.last.pack,
    m.scale,m.last.value,game,?_,?_,?_,?_⟩
  · exact length _ _ (sampled s A x.targets x.cert x.table x.slot n h)
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [statement_read]
    have time : (Packet.tier₆ s A).start + 1 = 533 := rfl
    rw [time,state_read]
    rfl

theorem decodes (p : Path E (Word Body) maxStages) (kept : Key20.Kept)
    (a : Reply) (answered : p.reply 532 = some a)
    (work : a none ∈ workZeros (Replay.CodeSlot E) (Packet.tier₆ s A).foldBits)
    (rounds : ∀ i < (Packet.tier₆ s A).costs.length, ∀ r, p.reply (533+i) = some r →
      r none ∈ workZeros (Replay.CodeSlot E) ((Packet.tier₆ s A).bits.getD i 0)) :
    (Packet.tier₆ s A).Decodes p := by
  refine ⟨⟨a,answered,work,fun i => ?_⟩,rounds,?_⟩
  · exact Replay.kept64_isSome kept (a (some ((Registered.tower s A).block₆ i)))
  · exact nonce_bound (p.wire 532).body

include prior in
theorem packet_bound (kept : Key20.Kept) (live : ∀ u, Live (gen u).table) :
    mass {u | ¬generated s (gen u) A u} ≤
      mass {u | ∃ j, search s (gen u) u = some j ∧ ¬upstream s A (recordedPath s A (gen u) j u)} +
      𝔼 u : Oracle Body, (1 - 1/8 * rate (gen u))^4096 := by
  rw [← exhaustion_exact s gen prior]
  refine le_trans (mass_mono ?_) (mass_or_le _ _)
  intro u failed
  cases found : search s (gen u) u with
  | none => exact .inr found
  | some j => exact .inl ⟨j,found,fun links =>
      failed ⟨j,found,packet s (gen u) A u (live u) kept found links⟩⟩

structure Handoff where
  targets : Targets
  cert : Certificate
  slot : Wire.Opening.Slot
  polynomial : ℕ → E
  position : List E
  answer : Reply

def handoff (z : Handoff) : Input :=
  let c := fun i => (Replay.CodeSlot.kept64
    (z.answer (some ((Registered.tower s A).block₆ i)))).getD 0
  ⟨z.targets,z.cert,packed (transfer s A z.polynomial z.position c),z.slot⟩

theorem from_six (z : Handoff) : Live (handoff s A z).table :=
  transfer_live s A z.polynomial z.position (fun i => (Replay.CodeSlot.kept64
    (z.answer (some ((Registered.tower s A).block₆ i)))).getD 0)

theorem honest_tail (select : Oracle Body → Handoff)
    (early : ∀ u v : Oracle Body, (∀ k : Key Body, k.rest.length < 626 → u k = v k) →
      select u = select v) (kept : Key20.Kept) :
    let input := fun u => handoff s A (select u)
    mass {u | ¬generated s (input u) A u} ≤
      mass {u | ∃ j, search s (input u) u = some j ∧ ¬upstream s A (recordedPath s A (input u) j u)} +
      𝔼 u : Oracle Body, (1 - 1/8 * rate (input u))^4096 := by
  exact packet_bound s A _ (fun u v eq => congrArg (handoff s A) (early u v eq))
    kept (fun u => from_six s A (select u))

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.transfer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.transfer_live
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.fits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.rate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.chance
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.miss_exact
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.exhaustion_exact
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.recordedPath
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.state_read
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.statement_read
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.linked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.decodes
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.packet_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.Handoff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.handoff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.from_six
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Last.honest_tail
