impl StepCircuit {
    pub fn check_public_fixture(&self, z: &crate::support::backend::Assignment, trace: &[u8]) {
        assert_eq!(trace.len(), 8 * (1 + self.defines.len() + self.columns));
        let mut words = trace
            .chunks_exact(8)
            .map(|w| u64::from_le_bytes(w.try_into().unwrap()));
        assert_eq!(words.next(), Some(self.private_inputs as u64));
        for col in &self.defines {
            assert_eq!(words.next(), Some(col.map_or(0, |i| u64::from(i) + 1)));
        }
        assert_eq!(z.len(), self.ccs.assignment_len());
        assert!(z.len() >= self.columns);
        for (i, x) in z.iter().enumerate() {
            let expected = Fq::from_canonical(words.next().unwrap_or(0)).unwrap();
            assert!(x.ct_eq(expected).verdict(), "assignment column {i}");
        }
    }
}
