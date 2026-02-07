pub struct SpatialFilterScaffold {
    num_beams: usize,
}

impl SpatialFilterScaffold {
    pub fn new(num_beams: usize) -> Self {
        let n = num_beams.max(1);
        Self { num_beams: n }
    }

    pub fn num_beams(&self) -> usize {
        self.num_beams
    }

    pub fn effective_beams(&self) -> usize {
        // Current scaffold duplicates mono input for every beam. Limit inference
        // to one pass until real beamforming/DoA separation is implemented.
        1
    }

    pub fn process_mono<F>(&self, mono_chunk: &[f32], mut per_beam: F)
    where
        F: FnMut(usize, Option<f32>, &[f32]),
    {
        for beam_id in 0..self.effective_beams() {
            // Scaffold only: duplicate mono input across beams.
            // Replace with real multi-channel beamforming + DoA association.
            per_beam(beam_id, None, mono_chunk);
        }
    }
}
