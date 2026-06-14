//! RKNN NPU Runtime for Orange Pi 5 Pro
//! FFI bindings to RKNN Toolkit2 C API for hardware-accelerated inference.

use crate::inference::{BatchPredictionView, InferenceBackend, PredictionView};
use anyhow::{Context, Result};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;

#[link(name = "rknnrt")]
extern "C" {
    fn rknn_init(
        model: *mut rknn_context,
        model_data: *const c_void,
        model_size: c_uint,
        flag: c_uint,
        extend: *mut rknn_init_extend,
    ) -> c_int;

    fn rknn_destroy(ctx: rknn_context) -> c_int;

    fn rknn_set_core_mask(ctx: rknn_context, core_mask: rknn_core_mask) -> c_int;

    fn rknn_inputs_set(ctx: rknn_context, n_inputs: c_uint, inputs: *const rknn_input) -> c_int;

    fn rknn_run(ctx: rknn_context, extend: *mut rknn_run_extend) -> c_int;

    fn rknn_outputs_get(
        ctx: rknn_context,
        n_outputs: c_uint,
        outputs: *mut rknn_output,
        extend: *mut rknn_output_extend,
    ) -> c_int;

    fn rknn_outputs_release(
        ctx: rknn_context,
        n_outputs: c_uint,
        outputs: *mut rknn_output,
    ) -> c_int;
}

#[allow(non_camel_case_types)]
type rknn_context = u64;

#[allow(non_camel_case_types)]
#[allow(dead_code)]
#[repr(C)]
enum rknn_core_mask {
    RKNN_NPU_CORE_AUTO = 0,
    RKNN_NPU_CORE_0 = 1,
    RKNN_NPU_CORE_1 = 2,
    RKNN_NPU_CORE_2 = 4,
    RKNN_NPU_CORE_0_1 = Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize,
    RKNN_NPU_CORE_0_1_2 = Self::RKNN_NPU_CORE_0 as isize
        | Self::RKNN_NPU_CORE_1 as isize
        | Self::RKNN_NPU_CORE_2 as isize,
}

#[allow(non_camel_case_types)]
#[repr(C)]
struct rknn_init_extend {
    ctx_name: [c_char; 32],
    real_model: *const c_void,
    real_model_size: c_uint,
    reserved: [c_char; 120],
}

#[allow(non_camel_case_types)]
#[repr(C)]
struct rknn_run_extend {
    frame_id: u64,
    non_block: c_int,
    timeout_ms: c_int,
    fence_fd: c_int,
}

#[allow(non_camel_case_types)]
#[repr(C)]
struct rknn_input {
    index: c_uint,
    buf: *mut c_void,
    size: c_uint,
    pass_through: c_int,
    type_: c_int,
    fmt: c_int,
}

#[allow(non_camel_case_types)]
#[repr(C)]
struct rknn_output {
    want_float: c_int,
    is_prealloc: c_int,
    index: c_uint,
    buf: *mut c_void,
    size: c_uint,
}

#[allow(non_camel_case_types)]
#[repr(C)]
struct rknn_output_extend {
    frame_id: u64,
}

// Compile-time assertions: ensure FFI struct sizes match the RKNN Toolkit2 1.6.x
// C SDK on 64-bit targets. If these fail after an SDK update, the struct
// definitions above must be updated to match the new ABI before the code will
// compile — preventing silent memory corruption.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(
        std::mem::size_of::<rknn_init_extend>() == 168,
        "rknn_init_extend size mismatch"
    );
    assert!(
        std::mem::size_of::<rknn_run_extend>() == 24,
        "rknn_run_extend size mismatch"
    );
    assert!(
        std::mem::size_of::<rknn_input>() == 32,
        "rknn_input size mismatch"
    );
    assert!(
        std::mem::size_of::<rknn_output>() == 32,
        "rknn_output size mismatch"
    );
};

struct OutputReleaseGuard {
    context: rknn_context,
    outputs: *mut rknn_output,
    output_count: c_uint,
    active: bool,
}

impl OutputReleaseGuard {
    fn new(context: rknn_context, outputs: &mut [rknn_output]) -> Self {
        Self {
            context,
            outputs: outputs.as_mut_ptr(),
            output_count: outputs.len() as c_uint,
            active: true,
        }
    }
}

impl Drop for OutputReleaseGuard {
    fn drop(&mut self) {
        if self.active {
            // Safety: `outputs` is owned by caller slice and stays valid while guard is alive.
            unsafe {
                rknn_outputs_release(self.context, self.output_count, self.outputs);
            }
        }
    }
}

// SAFETY: RKNNRuntime wraps an opaque FFI context handle (rknn_context = u64) and
// raw pointer fields in rknn_output. The RKNN C API is NOT thread-safe — all calls
// (rknn_inputs_set, rknn_run, rknn_outputs_get, rknn_destroy) must happen from the
// same thread. This struct must NOT be shared across threads. Rust correctly prevents
// auto-deriving Send/Sync due to the raw pointers in rknn_output.
pub struct RKNNRuntime {
    context: rknn_context,
    input_buffer: Vec<f32>,
    scores_buffer: Vec<f32>,
    outputs: Vec<rknn_output>,
}

impl RKNNRuntime {
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        let model_data =
            std::fs::read(model_path.as_ref()).context("Failed to read RKNN model file")?;

        let mut context: rknn_context = 0;
        // Safety: FFI call with pointers into stable buffers for call duration.
        let ret = unsafe {
            rknn_init(
                &mut context,
                model_data.as_ptr() as *const c_void,
                model_data.len() as c_uint,
                0,
                std::ptr::null_mut(),
            )
        };

        if ret != 0 {
            anyhow::bail!("Failed to initialize RKNN context: error code {}", ret);
        }

        // Safety: valid RKNN context returned by rknn_init.
        let ret = unsafe { rknn_set_core_mask(context, rknn_core_mask::RKNN_NPU_CORE_0_1_2) };
        if ret != 0 {
            eprintln!("Warning: Failed to set NPU core mask (error: {})", ret);
        }

        let outputs = vec![rknn_output {
            want_float: 1,
            is_prealloc: 0,
            index: 0,
            buf: std::ptr::null_mut(),
            size: 0,
        }];

        Ok(RKNNRuntime {
            context,
            input_buffer: vec![0.0; 96 * 64],
            scores_buffer: Vec::with_capacity(521),
            outputs,
        })
    }

    pub fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        if spectrogram.len() != self.input_buffer.len() {
            anyhow::bail!(
                "Invalid spectrogram size: expected {}, got {}",
                self.input_buffer.len(),
                spectrogram.len()
            );
        }

        self.input_buffer.copy_from_slice(spectrogram);

        let input = rknn_input {
            index: 0,
            buf: self.input_buffer.as_mut_ptr() as *mut c_void,
            size: (self.input_buffer.len() * std::mem::size_of::<f32>()) as c_uint,
            pass_through: 0,
            type_: 1, // RKNN_TENSOR_FLOAT32
            fmt: 0,   // RKNN_TENSOR_NHWC
        };

        // Safety: context and input pointer are valid for call duration.
        let ret = unsafe { rknn_inputs_set(self.context, 1, &input) };
        if ret != 0 {
            anyhow::bail!("Failed to set inputs: error code {}", ret);
        }

        // Safety: valid context, synchronous call.
        let ret = unsafe { rknn_run(self.context, std::ptr::null_mut()) };
        if ret != 0 {
            anyhow::bail!("Failed to run inference: error code {}", ret);
        }

        for (idx, out) in self.outputs.iter_mut().enumerate() {
            out.want_float = 1;
            out.is_prealloc = 0;
            out.index = idx as c_uint;
            out.buf = std::ptr::null_mut();
            out.size = 0;
        }

        // Safety: outputs buffer is valid and mutable for call duration.
        let ret = unsafe {
            rknn_outputs_get(
                self.context,
                self.outputs.len() as c_uint,
                self.outputs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if ret != 0 {
            anyhow::bail!("Failed to get outputs: error code {}", ret);
        }
        let _guard = OutputReleaseGuard::new(self.context, &mut self.outputs);

        let out = &self.outputs[0];
        if out.buf.is_null() {
            anyhow::bail!("RKNN output buffer is null");
        }
        let byte_len = out.size as usize;
        if byte_len == 0 {
            anyhow::bail!("RKNN output buffer has zero bytes");
        }
        if !byte_len.is_multiple_of(std::mem::size_of::<f32>()) {
            anyhow::bail!("RKNN output byte size {} is not aligned to f32", byte_len);
        }
        let score_len = byte_len / std::mem::size_of::<f32>();

        self.scores_buffer.clear();
        // Safety: output ptr and len were validated above; guard keeps output allocated until copy finishes.
        let scores_slice = unsafe { std::slice::from_raw_parts(out.buf as *const f32, score_len) };
        self.scores_buffer.extend_from_slice(scores_slice);

        Ok(&self.scores_buffer)
    }
}

impl InferenceBackend for RKNNRuntime {
    fn backend_name(&self) -> &'static str {
        "rknn"
    }

    fn has_embeddings(&self) -> bool {
        false
    }

    fn describe_io(&self) -> String {
        "RKNN backend: spectrogram input [1,96,64], scores output [1,521]".to_string()
    }

    fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        RKNNRuntime::predict(self, spectrogram)
    }

    fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        let scores = RKNNRuntime::predict(self, spectrogram)?;
        Ok(PredictionView {
            scores,
            embeddings: None,
        })
    }

    fn predict_batch_scores(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<&[f32]> {
        if batch_size != 1 {
            anyhow::bail!(
                "RKNN backend only supports batch size 1, requested {}",
                batch_size
            );
        }
        RKNNRuntime::predict(self, spectrogram_batch)
    }

    fn predict_batch_with_embeddings(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<BatchPredictionView<'_>> {
        if batch_size != 1 {
            anyhow::bail!(
                "RKNN backend only supports batch size 1, requested {}",
                batch_size
            );
        }
        let scores = RKNNRuntime::predict(self, spectrogram_batch)?;
        Ok(BatchPredictionView::new(1, scores.len(), 0, scores, None))
    }
}

impl Drop for RKNNRuntime {
    fn drop(&mut self) {
        // Safety: context is owned by this instance and destroyed once on drop.
        unsafe {
            rknn_destroy(self.context);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only runs on Orange Pi with RKNN runtime installed
    fn test_rknn_inference() {
        let mut runtime = RKNNRuntime::new("../yamnet.rknn").expect("Failed to load model");
        let dummy_input = vec![0.0f32; 96 * 64];
        let scores = runtime.predict(&dummy_input).expect("Inference failed");
        assert_eq!(scores.len(), 521);
    }
}
