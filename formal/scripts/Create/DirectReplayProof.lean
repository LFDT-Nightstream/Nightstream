import ProtogaLattice.Implementation.Compression.Files.DirectReplay
import tests.Meta.AxiomAudit

namespace CreateHistory.DirectCheck
open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix DirectFile
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem sampled_length (s : Sponge) (n : ℕ) : (squeeze s n).1.length = n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => simp [squeeze, ih]

private theorem alpha_length (s : Sponge) (n : ℕ) (a : List E)
    (ok : extensionValues (squeeze s (2*n)).1 = some a) : a.length = n := by
  have h := sampled_length s (2*n)
  rw [(extensionValues_iff _ _).mp ok] at h
  have l (a : List E) : (a.flatMap Circuit.eElems).length = 2*a.length := by
    induction a with
    | nil => rfl
    | cons x a ih => rw [List.flatMap_cons, List.length_append, ih, List.length_cons]
                     change 2 + _ = _
                     omega
  rw [l] at h
  omega

private theorem loop {α σ : Type} (step : α → σ → Option (ForInStep σ))
    (size : σ → ℕ) (push : ∀ x s out, step x s = some out →
        ∃ t, out = .yield t ∧ size t = size s + 1)
    (xs : List α) (s t : σ) (ok : forIn xs s step = some t) :
    size t = size s + xs.length := by
  induction xs generalizing s with
  | nil => simpa using congrArg size (Option.some.inj ok.symm)
  | cons x xs ih =>
    rw [List.forIn_cons] at ok
    obtain ⟨y,hy,hz⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨u,rfl,hu⟩ := push x s y hy
    rw [ih u hz, hu, List.length_cons]
    omega

private def many (t : Sponge × Array Batch × List (Chunk 7)) : List (ℕ × ℕ) :=
  t.2.1.toList.map fun b => (b.alpha.length,b.rho.length)

private theorem groups
    (step : ℕ → Sponge × Array Batch × List (Chunk 7) →
      Option (ForInStep (Sponge × Array Batch × List (Chunk 7))))
    (push : ∀ x s out, step x s = some out → ∃ t, out = .yield t ∧ many t = many s ++ [(x,x)])
    (xs : List ℕ) (s t : Sponge × Array Batch × List (Chunk 7))
    (ok : forIn xs s step = some t) : many t = many s ++ xs.map fun n => (n,n) := by
  induction xs generalizing s with
  | nil => simpa using congrArg many (Option.some.inj ok.symm)
  | cons x xs ih =>
    rw [List.forIn_cons] at ok
    obtain ⟨y,hy,hz⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨u,rfl,hu⟩ := push x s y hy
    rw [ih u hz, hu, List.map_cons, List.append_assoc]
    rfl

theorem replay_lengths {k : ℕ} {p : Profile} {valid : Bytes → Bool}
    {key : Key} {pp : Fin k → CompressedPrefix.State} {st : Fin k → Statement}
    {f : File k p valid} {d : Replay}
    (ok : replay key pp st f = some d) :
    (d.fresh.map fun b => (b.alpha.length,b.rho.length)) =
        p.rounds.map (fun n => (n,n)) ∧ d.rho.length = f.main.1.val := by
  unfold DirectFile.replay replayWords at ok
  obtain ⟨fresh,hfresh,ok⟩ := Option.bind_eq_some_iff.mp ok
  have hf := groups _ ?_ _ _ _ hfresh
  · obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨result,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    have hm := loop _ (fun t : Sponge × E × Array E => t.2.2.size) ?_ _ _ _ hr
    · cases Option.some.inj ok
      exact ⟨by simpa [many] using hf, by simpa using hm⟩
    · intro x s out hs
      obtain ⟨⟨r,y,state⟩,_,he⟩ := Option.bind_eq_some_iff.mp hs
      cases Option.some.inj he
      exact ⟨_,rfl,Array.size_push ..⟩
  · rintro n ⟨s,bs,msg⟩ out hs
    obtain ⟨a,ha,hs⟩ := Option.bind_eq_some_iff.mp hs
    have len := alpha_length s n a ha
    obtain ⟨result,hr,hs⟩ := Option.bind_eq_some_iff.mp hs
    have hm := loop _ (fun t : Sponge × List (Chunk 7) × E × Array E => t.2.2.2.size)
      ?_ _ _ _ hr
    · cases Option.some.inj hs
      exact ⟨_, rfl, by simp [many,hm,len]⟩
    · rintro x ⟨s,msg,v,rho⟩ out h
      cases msg with
      | nil => cases h
      | cons m ms =>
        obtain ⟨⟨r,y,state⟩,_,he⟩ := Option.bind_eq_some_iff.mp h
        cases Option.some.inj he
        exact ⟨_,rfl,Array.size_push ..⟩

end CreateHistory.DirectCheck
#audit_axioms CreateHistory.DirectCheck.replay_lengths
