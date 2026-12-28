import tests.Whiteout.Gate

/-! # Exact bytes of successful prover and verifier checks -/

namespace Whiteout.Completion

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

theorem prover_bytes (bs : Bytes) (out : ByteArray) :
    run (0 :: bs) = some out ↔ ∃ x t rows, Adapter.read bs = some x ∧
      x.prepare = some (t, rows) ∧ Adapter.encode x.registration t rows = out := by
  change Adapter.run bs = some out ↔ _
  constructor
  · intro h
    obtain ⟨x,hx,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨t,rows⟩,hr,h⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨x,t,rows,hx,hr,Option.some.inj h⟩
  · rintro ⟨x,t,rows,hx,hr,rfl⟩
    simp [Adapter.run, hx, hr]

theorem verifier_bytes (bs : Bytes) (out : ByteArray) :
    run (1 :: bs) = some out ↔ ∃ x v wire p t rows,
      Adapter.read (bs.take 9771) = some x ∧
      CompressedPrefix.readFixed (element.vector 241) (bs.drop 9771) = some (v,wire) ∧
      Opening.decode wire = some p ∧ SamePayload x p ∧ Consistent p v ∧
      check p (capture v) = true ∧ x.prepare = some (t, rows) ∧
      Adapter.encode x.registration t rows = out := by
  rw [run]
  constructor
  · intro h
    obtain ⟨x,hx,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨v,wire⟩,hv,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨p,hp,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,hg,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨t,rows⟩,hr,h⟩ := Option.bind_eq_some_iff.mp h
    simp only [guard, Option.ite_none_right_eq_some, pure, failure] at hg
    obtain ⟨link, intermediate, terminal⟩ := (gate_iff ..).mp hg.1
    exact ⟨x,v,wire,p,t,rows,hx,hv,hp,link,intermediate,terminal,hr,Option.some.inj h⟩
  · rintro ⟨x,v,wire,p,t,rows,hx,hv,hp,link,intermediate,terminal,hr,rfl⟩
    have hg := (gate_iff x p v).mpr ⟨link,intermediate,terminal⟩
    simp [hx,hv,hp,hg,hr]

end Whiteout.Completion
