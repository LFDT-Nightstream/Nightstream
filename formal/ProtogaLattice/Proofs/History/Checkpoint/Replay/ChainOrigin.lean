import ProtogaLattice.Proofs.History.Checkpoint.Replay.Preset.Return

/-! # First exposure of rooted duplex chain entries under two-sided queries -/

namespace ProtogaLattice.Exec.IVC.CheckpointChainOrigin

open CheckpointPermutation CheckpointPresetReturn RoK PermQuery Finset
open scoped Classical
attribute [local irreducible] Params.v1Modulus

abbrev Trace := List (PermQuery Block × Block)

def newForward : History → Trace → History
  | _, [] => []
  | h, (t,u)::tr =>
    let tail := newForward (reveal t u :: h) tr
    match t with
    | .inl x => if Known h (.inl x) then tail else (x,u)::tail
    | .inr _ => tail

private def Ordered (preset fresh ch : History) : Prop :=
  ∃ front back : History, ch = front ++ back ∧ front.Sublist fresh ∧ (∀ e ∈ back, e ∈ preset)

private theorem ordered_trace (p : Equiv.Perm Block) (roots : Finset Capacity) (preset : History)
    (tr : Trace) (h seen : History) (agree : Agrees p h) (valid : ∀ e ∈ tr, e.2 = answer p e.1)
    (old : ∀ s ch, BTChain roots h s ch → Ordered preset seen ch)
    (safe : ¬ TraceEscapes (capEsc roots) h tr) :
    ∀ s ch, BTChain roots (known h tr) s ch → Ordered preset ((newForward h tr).reverse ++ seen) ch := by
  induction tr generalizing h seen with
  | nil => exact old
  | cons head tr ih =>
    obtain ⟨t,u⟩ := head
    have eq : u = answer p t := valid (t,u) (by simp)
    subst u
    have agree' := agrees_reveal_cons.mpr ⟨agree,(rfl : answer p t = _)⟩
    have valid' := fun e he => valid e (List.mem_cons_of_mem _ he)
    simp only [TraceEscapes,not_or] at safe
    by_cases hk : Known h t
    · have prior := reveal_mem_of_known agree hk
      have next := ih _ seen agree' valid' (fun s ch hc =>
        old s ch (btChain_mono (fun _ he => (List.mem_cons.mp he).elim (fun eq => eq ▸ prior) id) hc)) safe.2
      cases t <;> simpa [newForward,hk,known] using next
    · have apart : (answer p t).2 ∉ knownCaps roots h t := fun hm => safe.1 ⟨hk,by simpa [capEsc] using hm⟩
      obtain ⟨hr,hs,hp⟩ := not_mem_knownCaps agree apart
      cases t with
      | inr y => exact ih _ seen agree' valid' (fun s ch hc => old s ch (btChain_cons_newIn hr hs hp hc)) safe.2
      | inl x =>
        let e := (x,p x)
        have step : ∀ s ch, BTChain roots (e :: h) s ch → Ordered preset (e::seen) ch := by
          intro s ch hc
          have fresh := btChain_cons_newOut hr hs.symm hp hc
          by_cases ends : s.2 = e.2.2
          · obtain ⟨tail,rfl,prev⟩ := fresh.2 ends
            obtain ⟨front,back,eq,sub,hb⟩ := old x tail prev
            exact ⟨e::front,back,by rw [eq]; rfl,sub.cons_cons e,hb⟩
          · obtain ⟨front,back,eq,sub,hb⟩ := old s ch (fresh.1 ends)
            exact ⟨front,back,eq,sub.cons e,hb⟩
        simpa [newForward,hk,List.append_assoc,known,e,answer,reveal] using ih _ (e::seen) agree' valid' step safe.2

theorem chain_order (p : Equiv.Perm Block) (roots : Finset Capacity) (preset : History)
    (agree : Agrees p preset) {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α)
    (safe : ¬ PermEscapes (capEsc roots) A preset p) :
    let tr := A.trace (answer p)
    ∀ s ch, BTChain roots (known preset tr) s ch → ∃ front back : History,
      ch = front ++ back ∧ front.Sublist (newForward preset tr).reverse ∧ (∀ e ∈ back, e ∈ preset) := by
  intro tr s ch hc
  have h := ordered_trace p roots preset tr preset [] agree (fun _ h => RoK.OracleComp.eq_of_mem_trace h)
    (fun s ch hch => ?_) (by rwa [← permEscapes_iff_traceEscapes]) s ch hc
  · simpa only [List.append_nil,Ordered] using h
  · refine ⟨[],ch,rfl,.slnil,?_⟩
    induction ch generalizing s with
    | nil => simp
    | cons x ch ih =>
      intro v hv
      exact (List.mem_cons.mp hv).elim (fun eq => eq ▸ hch.1) (ih _ hch.2.2 v)

theorem chain_split (p : Equiv.Perm Block) (roots : Finset Capacity) (preset : History)
    (agree : Agrees p preset) {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α)
    (safe : ¬ PermEscapes (capEsc roots) A preset p) :
    let tr := A.trace (answer p)
    ∀ s ch, BTChain roots (known preset tr) s ch →
      ∃ front back : History, ch = front ++ back ∧
        (∀ e ∈ front, e ∈ newForward preset tr) ∧ (∀ e ∈ back, e ∈ preset) := by
  intro tr s ch hc
  obtain ⟨front,back,eq,sub,hb⟩ := chain_order p roots preset agree A safe s ch hc
  exact ⟨front,back,eq,fun e he => List.mem_reverse.mp (sub.subset he),hb⟩

theorem chain_origin (p : Equiv.Perm Block) (roots : Finset Capacity) (preset : History)
    (agree : Agrees p preset) {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α)
    (safe : ¬ PermEscapes (capEsc roots) A preset p) :
    let tr := A.trace (answer p)
    ∀ s ch, BTChain roots (known preset tr) s ch → ∀ e ∈ ch, e ∈ newForward preset tr ∨ e ∈ preset := by
  intro tr s ch hc e he
  obtain ⟨front,back,eq,hfront,hback⟩ := chain_split p roots preset agree A safe s ch hc
  rw [eq] at he
  exact (List.mem_append.mp he).imp (hfront e) (hback e)

def InverseChain {α : Type} (roots : Finset Capacity) (preset : History)
    (A : RoK.OracleComp (PermQuery Block) Block α) (p : Equiv.Perm Block) : Prop :=
  let tr := A.trace (answer p)
  ∃ root ∈ roots, ∃ ops : List (SpongeOp (Fin Params.v1Modulus)),
    let calls := (RoK.Duplex.run (r := 12) root ops).trace p
    (∀ e ∈ calls, e ∈ known preset tr) ∧ ∃ e ∈ calls, e ∉ preset ∧ e ∉ newForward preset tr

open scoped Classical in
theorem inverse_chain_bound {α : Type} (roots : Finset Capacity) (preset : History)
    (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (A : RoK.OracleComp (PermQuery Block) Block α) (N : ℕ) (bounded : A.QueryBound N) :
    ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ InverseChain roots preset A p).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
      permEscapeSum (fun k => (2*k+1+roots.card)*Params.v1Modulus^12) (Fintype.card Block) (dom preset).card N := by
  classical
  have positive : 0 < (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card := card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩
  apply (div_le_iff₀ (by exact_mod_cast positive)).mpr
  apply le_trans _ (card_permEscapes_le_of_agrees (capEsc roots) _ _ bounded preset)
  · apply Nat.cast_le.mpr
    apply card_le_card
    intro p hp
    obtain ⟨agree,root,hr,ops,logged,e,he,outside,backward⟩ := (mem_filter.mp hp).2
    refine mem_filter.mpr ⟨mem_univ _,agree,?_⟩
    by_contra clean
    have ch := RoK.Duplex.btChain_follows (ch₀ := []) (RoK.Duplex.follows_run (r := 12) p root ops) logged hr
    exact (chain_origin p roots preset agree A clean _ _ ch e (by simpa using he)).elim backward outside
  · intro h t _
    simpa using card_capEsc_le roots h t

end ProtogaLattice.Exec.IVC.CheckpointChainOrigin
