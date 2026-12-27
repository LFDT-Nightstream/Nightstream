import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Calls
import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# Perfect completeness of a game compiled over the duplex sponge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

A prover that has, at each move of a game, a message with which the verifier ends in `P` at
every challenge (`CanEnsure`) has a proof string that the compiled verifier of
`Spec.Transcript.Duplex.GameCompile` accepts with a result in `P`, on every function in place
of the permutation.

* `CanEnsure.of_prob_one`: a strategy that ends in `P` with probability 1 shows `CanEnsure`,
  the converse of `CanEnsure.prob_one`.
* `honestProof`: the prover's computation from a sponge state. At a message it picks one from
  which `P` can still be ensured, absorbs its encoding and writes it to the proof. At a draw it
  squeezes and decodes as the verifier does.
* `compiledRun_honest`: **the compiled verifier accepts the honest proof with a result in
  `P`**, from every sponge state and on every function.
* `honestProof_queryBound`: the honest prover calls the function at most as often as the
  verifier, `Codec.callsFrom`.
* `honestProver`, `compiledVerify_honest`, `honestProver_queryBound`: the same from the tag,
  with the calls as forward queries of a permutation.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK
open scoped BigOperators

variable {α : Type}

/-- **A strategy that ends in `P` with probability 1 shows that `P` can be ensured.** -/
theorem CanEnsure.of_prob_one {P : α → Prop} (st : Strategy α) :
    ∀ {g : Game α}, prob st g P = 1 → CanEnsure g P := by
  classical
  intro g
  induction g with
  | pure a =>
    intro h
    by_contra not
    have absent : ¬ P a := not
    simp [prob, absent] at h
  | draw C bad next ih =>
    intro h c
    refine ih c ?_
    have gap : 𝔼 c, (1 - prob st (next c) P) = 0 := by
      rw [Finset.expect_sub_distrib, Fintype.expect_const]
      exact sub_eq_zero.mpr h.symm
    have each := (Finset.expect_eq_zero_iff_of_nonneg
      (fun c _ => sub_nonneg.mpr (prob_le_one st (next c) P))).mp gap c (Finset.mem_univ c)
    exact (sub_eq_zero.mp each).symm
  | recv M next ih => exact fun h => ⟨st M next, ih _ h⟩

variable {F : Type} [Add F] [Zero F] {r c : ℕ}

/-- The strategy `ensuring` picks a message from which `P` can be ensured, where there is
one. -/
theorem ensuring_spec {P : α → Prop} {M : Type} [Nonempty M] {next : M → Game α}
    (h : ∃ m, CanEnsure (next m) P) : CanEnsure (next (ensuring P M next)) P := by
  unfold ensuring
  rw [dite_eq_left h]
  exact h.choose_spec

/-- **The honest prover's proof from the sponge state `st`.** At a message it picks one from
which `P` can be ensured, where there is one, absorbs its encoding and writes it. At a draw it
squeezes and decodes. -/
noncomputable def honestProof (P : α → Prop) :
    (g : Game α) → Codec F g → DState F r c → BlockComp F r c (List F)
  | pure _, _, _ => .pure []
  | @recv _ M inst next, ⟨_len, enc, cods⟩, st =>
    (Duplex.absorb st (List.ofFn (enc.1 (@ensuring _ P M inst next)))).bind fun st' =>
      (honestProof P (next (@ensuring _ P M inst next)) (cods (@ensuring _ P M inst next))
        st').bind fun rest => .pure (List.ofFn (enc.1 (@ensuring _ P M inst next)) ++ rest)
  | draw _C _bad next, ⟨len, dec, cods⟩, st =>
    (Duplex.squeeze st len).bind fun p =>
      honestProof P (next (dec.1 (vecOf len p.1))) (cods (dec.1 (vecOf len p.1))) p.2

/-- **The compiled verifier accepts the honest proof with a result in `P`**, from every sponge
state and on every function in place of the permutation. -/
theorem compiledRun_honest (P : α → Prop) :
    ∀ (g : Game α) (cod : Codec F g) (st : DState F r c) (O : Block F r c → Block F r c),
      CanEnsure g P →
      ∃ a, (compiledRun g cod st ((honestProof P g cod st).run O)).run O = some a ∧ P a := by
  intro g
  induction g with
  | pure a =>
    intro _ _ _ h
    exact ⟨a, by simp [honestProof, compiledRun], h⟩
  | recv M next ih =>
    rintro ⟨len, enc, cods⟩ st O h
    have hm := ensuring_spec h
    simp only [honestProof, OracleComp.run_bind, OracleComp.run_pure']
    generalize ensuring P M next = m at hm ⊢
    have taken : ((List.ofFn (enc.1 m) ++ (honestProof P (next m) (cods m)
        ((Duplex.absorb st (List.ofFn (enc.1 m))).run O)).run O).take len) =
        List.ofFn (enc.1 m) := List.take_left' (List.length_ofFn)
    have dropped : ((List.ofFn (enc.1 m) ++ (honestProof P (next m) (cods m)
        ((Duplex.absorb st (List.ofFn (enc.1 m))).run O)).run O).drop len) =
        (honestProof P (next m) (cods m)
          ((Duplex.absorb st (List.ofFn (enc.1 m))).run O)).run O :=
      List.drop_left' (List.length_ofFn)
    simp only [compiledRun]
    split
    next parses =>
      have same : parses.choose = m :=
        enc.2 (List.ofFn_injective (parses.choose_spec.trans taken))
      simp only [OracleComp.run_bind]
      generalize parses.choose = m' at same
      subst same
      rw [taken, dropped]
      exact ih _ (cods _) _ O hm
    next no => exact absurd ⟨m, taken.symm⟩ no
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ st O h
    simp only [honestProof, compiledRun, OracleComp.run_bind]
    exact ih _ (cods _) _ O (h _)

/-- The honest prover from the state `st` calls the function at most `cod.callsFrom r g st.pos`
times, as the verifier does. -/
theorem honestProof_queryBound [Finite F] (P : α → Prop) :
    ∀ (g : Game α) (cod : Codec F g) (st : DState F r c),
      (honestProof P g cod st).QueryBound (cod.callsFrom r g st.pos) := by
  intro g
  induction g with
  | pure a => exact fun _ _ => .pure _ _
  | recv M next ih =>
    rintro ⟨len, enc, cods⟩ st
    have : Finite M := Codec.finite_recv enc
    simp only [honestProof, Codec.callsFrom]
    have hab := Duplex.absorb_queryBound st (List.ofFn (enc.1 (ensuring P M next)))
    have hen := Duplex.absorb_ensures st (List.ofFn (enc.1 (ensuring P M next)))
    rw [List.length_ofFn] at hab hen
    refine hab.bind hen fun st' hst' => ?_
    have rest := (ih (ensuring P M next) (cods _) st').bind (P := fun _ => True) (Q' := 0)
      (f := fun rest => .pure (List.ofFn (enc.1 (ensuring P M next)) ++ rest))
      (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun rest _ => .pure _ _
    refine rest.mono ?_
    rw [hst', Nat.add_zero]
    exact le_ciSup (f := fun m => Codec.callsFrom r (next m) (cods m)
      ((Duplex.absorbCalls st.absorbPos len).1, Fin.last r)) (Set.finite_range _).bddAbove
      (ensuring P M next)
  | draw C bad next ih =>
    rintro ⟨len, dec, cods⟩ st
    simp only [honestProof, Codec.callsFrom]
    refine (Duplex.squeeze_queryBound len st).bind (Duplex.squeeze_ensures len st) fun p hp => ?_
    refine (ih _ (cods _) p.2).mono ?_
    rw [hp]
    exact le_ciSup (f := fun c => Codec.callsFrom r (next c) (cods c)
      (Duplex.squeezeCalls st.pos len).1) (Set.finite_range _).bddAbove _

/-- **The honest prover of `g` under `cod` from the capacity `tag`**, its calls forward queries
of the permutation. -/
noncomputable def honestProver (P : α → Prop) (g : Game α) (tag : Fin c → F) (cod : Codec F g) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) (List F) :=
  (honestProof P g cod (Duplex.init tag)).mapQuery Sum.inl

/-- **The compiled verifier accepts the honest prover's proof with a result in `P`**, on every
answer to the forward and inverse queries. -/
theorem compiledVerify_honest {P : α → Prop} {g : Game α} (ensure : CanEnsure g P)
    (tag : Fin c → F) (cod : Codec F g) (O : PermQuery (Block F r c) → Block F r c) :
    ∃ a, (compiledVerify g tag cod ((honestProver P g tag cod).run O)).run O = some a ∧ P a := by
  simp only [compiledVerify, honestProver, OracleComp.run_mapQuery]
  exact compiledRun_honest P g cod (Duplex.init tag) _ ensure

/-- The honest prover asks at most `Game.calls g cod r` queries. -/
theorem honestProver_queryBound [Finite F] (P : α → Prop) (g : Game α) (tag : Fin c → F)
    (cod : Codec F g) : (honestProver (r := r) P g tag cod).QueryBound (calls g cod r) :=
  (honestProof_queryBound P g cod (Duplex.init tag)).mapQuery Sum.inl

end ProtogaLattice.Compression.Game
