/// Multi-beam score fusion strategies.
use clap::ValueEnum;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub enum BeamFusionArg {
    Max,
    #[value(name = "max2mean")]
    Max2Mean,
    Mean,
}

pub fn init_fused_scores(
    strategy: BeamFusionArg,
    len: usize,
    primary: &mut Vec<f32>,
    secondary: &mut Vec<f32>,
) {
    if primary.len() != len {
        primary.clear();
        primary.resize(len, 0.0);
    }
    match strategy {
        BeamFusionArg::Max | BeamFusionArg::Mean => {
            primary.fill(0.0);
            secondary.clear();
        }
        BeamFusionArg::Max2Mean => {
            primary.fill(f32::NEG_INFINITY);
            if secondary.len() != len {
                secondary.clear();
                secondary.resize(len, f32::NEG_INFINITY);
            } else {
                secondary.fill(f32::NEG_INFINITY);
            }
        }
    }
}

#[inline]
pub fn fuse_scores_one_beam(
    strategy: BeamFusionArg,
    primary: &mut Vec<f32>,
    secondary: &mut Vec<f32>,
    beam_scores: &[f32],
) {
    if primary.len() != beam_scores.len() {
        init_fused_scores(strategy, beam_scores.len(), primary, secondary);
    }
    match strategy {
        BeamFusionArg::Max => {
            for (dst, src) in primary.iter_mut().zip(beam_scores.iter()) {
                let v = if src.is_finite() { *src } else { 0.0 };
                if v > *dst {
                    *dst = v;
                }
            }
        }
        BeamFusionArg::Mean => {
            for (dst, src) in primary.iter_mut().zip(beam_scores.iter()) {
                let v = if src.is_finite() { *src } else { 0.0 };
                *dst += v;
            }
        }
        BeamFusionArg::Max2Mean => {
            for ((best, second), src) in primary
                .iter_mut()
                .zip(secondary.iter_mut())
                .zip(beam_scores.iter())
            {
                let v = if src.is_finite() { *src } else { 0.0 };
                if v >= *best {
                    *second = *best;
                    *best = v;
                } else if v > *second {
                    *second = v;
                }
            }
        }
    }
}

pub fn finalize_fused_scores(
    strategy: BeamFusionArg,
    primary: &mut Vec<f32>,
    secondary: &[f32],
    contributors: usize,
) {
    if contributors == 0 {
        primary.clear();
        return;
    }

    match strategy {
        BeamFusionArg::Max => {}
        BeamFusionArg::Mean => {
            let inv = 1.0f32 / contributors as f32;
            for score in primary.iter_mut() {
                *score = (*score * inv).clamp(0.0, 1.0);
            }
        }
        BeamFusionArg::Max2Mean => {
            if contributors >= 2 {
                for (best, second) in primary.iter_mut().zip(secondary.iter()) {
                    if second.is_finite() {
                        *best = 0.5 * (*best + *second);
                    }
                }
            }
            for score in primary.iter_mut() {
                if !score.is_finite() {
                    *score = 0.0;
                } else {
                    *score = (*score).clamp(0.0, 1.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beam_fusion_max2mean_averages_top_two_scores() {
        let mut primary = vec![0.0; 3];
        let mut secondary = vec![0.0; 3];
        init_fused_scores(BeamFusionArg::Max2Mean, 3, &mut primary, &mut secondary);
        fuse_scores_one_beam(
            BeamFusionArg::Max2Mean,
            &mut primary,
            &mut secondary,
            &[0.8, 0.2, 0.5],
        );
        fuse_scores_one_beam(
            BeamFusionArg::Max2Mean,
            &mut primary,
            &mut secondary,
            &[0.6, 0.4, 0.3],
        );
        finalize_fused_scores(BeamFusionArg::Max2Mean, &mut primary, &secondary, 2);
        assert!((primary[0] - 0.7).abs() < 1e-5);
        assert!((primary[1] - 0.3).abs() < 1e-5);
        assert!((primary[2] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn beam_fusion_mean_averages_all_scores() {
        let mut primary = vec![0.0; 2];
        let mut secondary = vec![0.0; 2];
        init_fused_scores(BeamFusionArg::Mean, 2, &mut primary, &mut secondary);
        fuse_scores_one_beam(
            BeamFusionArg::Mean,
            &mut primary,
            &mut secondary,
            &[0.8, 0.2],
        );
        fuse_scores_one_beam(
            BeamFusionArg::Mean,
            &mut primary,
            &mut secondary,
            &[0.4, 0.6],
        );
        finalize_fused_scores(BeamFusionArg::Mean, &mut primary, &secondary, 2);
        assert!((primary[0] - 0.6).abs() < 1e-5);
        assert!((primary[1] - 0.4).abs() < 1e-5);
    }
}
