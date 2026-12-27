use protogalattice::{
    Affine, JointMemoryError, JointMemoryShape, JointTransition, MemoryPort, Row, Span,
    StepBuilder, StepCircuit, Var,
};

use super::{Planned, op_fields, plan, span};
use crate::{ConvertError, Form, Fq, Run, live::LiveError};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transition {
    Standard(JointTransition),
    Ordered,
}

impl From<JointTransition> for Transition {
    fn from(transition: JointTransition) -> Self {
        Self::Standard(transition)
    }
}

impl Transition {
    pub(crate) fn opening(self) -> JointTransition {
        match self {
            Self::Standard(t) => t,
            Self::Ordered => JointTransition::CommittedBoundary,
        }
    }

    pub(crate) fn independent(self) -> bool {
        matches!(
            self,
            Self::Ordered | Self::Standard(JointTransition::History)
        )
    }
}

pub(crate) const INDEX_BITS: usize = 6;

pub(crate) struct JointBlock {
    pub shape: JointMemoryShape,
    pub application: StepCircuit,
    pub spans: Vec<Span>,
    pub inputs: Vec<u32>,
}

pub(crate) struct JointLayout<'a> {
    pub shape: JointMemoryShape,
    plans: Vec<super::Plan<'a>>,
    inputs: Vec<u32>,
    lane_count: usize,
}

impl<'a> JointLayout<'a> {
    pub(crate) fn new(run: &'a Run) -> Result<Self, LiveError> {
        let g = run.geometry;
        if g.r > 30 || g.mu > 30 || g.w_ts > 31 {
            return Err(LiveError::Input("memory geometry exceeds the field"));
        }
        if run.rom.len() != 1 << g.r {
            return Err(LiveError::Joint(JointMemoryError::InputLength {
                input: "ROM",
                expected: 1 << g.r,
                found: run.rom.len(),
            }));
        }
        let ranges = [&run.app_in, &run.app_out, &run.app_aux, &run.op_slots];
        if u32::try_from(run.variables).is_err()
            || run.declared_boolean.len() != run.variables
            || run.app_in.len() != run.state.len()
            || run.app_out.len() != run.state.len()
            || ranges.iter().enumerate().any(|(i, r)| {
                r.start > r.end
                    || r.end as usize > run.variables
                    || ranges[..i].iter().any(|b| {
                        b.contains(&r.start) && !r.is_empty()
                            || r.contains(&b.start) && !b.is_empty()
                    })
            })
            || run
                .rows
                .iter()
                .flat_map(|row| [&row.a, &row.b, &row.c])
                .flat_map(|f| &f.terms)
                .any(|&(v, _)| v as usize >= run.variables)
        {
            return Err(LiveError::Input("invalid trusted application layout"));
        }
        if run.op_words != g.op_words()
            || run.op_fields != op_fields(&g)
            || g.b_ops.checked_mul(run.op_words) != Some(run.op_slots.len())
        {
            return Err(LiveError::Convert(ConvertError::Slots));
        }
        let Planned { plans, bit, read } = plan(run).map_err(LiveError::Convert)?;
        let width = run.state.len();
        let offsets = |v| ((v - run.op_slots.start) as usize % run.op_words) < run.op_fields[6];
        for v in (0..run.variables as u32).filter(|&v| read[v as usize]) {
            if !(run.app_in.contains(&v)
                || run.app_out.contains(&v)
                || run.app_aux.contains(&v)
                || run.op_slots.contains(&v) && offsets(v))
            {
                return Err(LiveError::Convert(ConvertError::View { variable: v }));
            }
        }
        let mut inputs: Vec<u32> = run.app_aux.clone().filter(|&v| read[v as usize]).collect();
        inputs.sort_by_key(|&v| span(run, &bit, v) == Span::Field);
        let lane_count = inputs
            .iter()
            .take_while(|&&v| span(run, &bit, v) == Span::Lane)
            .count();
        inputs.extend(run.app_out.clone());
        let shape = JointMemoryShape::new(&run.rom, 1 << g.mu, g.b_ops, width, inputs.len())
            .map_err(LiveError::Joint)?;
        Ok(Self {
            shape,
            plans,
            inputs,
            lane_count,
        })
    }
}

impl JointBlock {
    pub(crate) fn new(run: &Run, transition: impl Into<Transition>) -> Result<Self, LiveError> {
        let JointLayout {
            shape,
            plans,
            inputs,
            lane_count,
        } = JointLayout::new(run)?;
        let transition = transition.into();
        let constrain =
            |b: &mut StepBuilder<Row>, state: &[Affine], aux: &[Var], ports: &[MemoryPort]| {
                let mut columns = vec![Affine::default(); run.variables];
                for (v, value) in run.app_in.clone().zip(state) {
                    columns[v as usize] = value.clone();
                }
                for (&v, &value) in inputs.iter().zip(aux) {
                    columns[v as usize] = value.into();
                }
                for (slot, port) in columns[run.op_slots.start as usize..run.op_slots.end as usize]
                    .chunks_mut(run.op_words)
                    .zip(ports)
                {
                    bind_slot(slot, port);
                }
                let var = |v: u32| columns[v as usize].clone();
                let affine = |form: &Form| {
                    form.terms
                        .iter()
                        .fold(Affine::from(form.constant), |f, &(v, c)| f + var(v) * c)
                };
                for row in &plans {
                    row.constrain(b, var, affine);
                }
                run.app_out.clone().map(var).collect()
            };
        let application = match transition {
            Transition::Standard(t) => shape.circuit_with_transition(t, constrain),
            Transition::Ordered => shape.ordered_circuit(constrain),
        }
        .map_err(LiveError::Joint)?;
        let mut spans = application.fields();
        spans[..shape.bit_inputs()].fill(Span::Lane);
        let start = shape.bit_inputs() + run.state.len();
        spans[start..start + lane_count].fill(Span::Lane);
        if transition == Transition::Ordered {
            let index = shape.private_inputs() + 8;
            spans[index..index + INDEX_BITS].fill(Span::Lane);
        }
        Ok(Self {
            shape,
            application,
            spans,
            inputs,
        })
    }
}

fn bind_slot(slot: &mut [Affine], port: &MemoryPort) {
    slot[0] = Affine::from(Fq::ONE) - port.active;
    slot[1] = port.store.into();
    slot[2] = port.is_ram.into();
    let bits = port
        .local_address_bits
        .iter()
        .chain(&port.read_bits)
        .chain(&port.write_bits);
    for (value, &bit) in slot[3..].iter_mut().zip(bits) {
        *value = bit.into();
    }
}
