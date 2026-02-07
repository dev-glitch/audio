//! RKNN NPU Runtime for Orange Pi 5 Pro
//! FFI bindings to RKNN Toolkit2 C API for hardware-accelerated inference.

use anyhow::{Context, Result};
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;

// RKNN C API bindings (minimal subset)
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
    
    fn rknn_inputs_set(
        ctx: rknn_context,
        n_inputs: c_uint,
        inputs: *const rknn_input,
    ) -> c_int;
    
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

type rknn_context = u64;

#[repr(C)]
enum rknn_core_mask {
    RKNN_NPU_CORE_AUTO = 0,
    RKNN_NPU_CORE_0 = 1,
    RKNN_NPU_CORE_1 = 2,
    RKNN_NPU_CORE_2 = 4,
    RKNN_NPU_CORE_0_1 = Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize,
    RKNN_NPU_CORE_0_1_2 =
        Self::RKNN_NPU_CORE_0 as isize | Self::RKNN_NPU_CORE_1 as isize | Self::RKNN_NPU_CORE_2 as isize,
}

#[repr(C)]
struct rknn_init_extend {
    ctx_name: [c_char; 32],
    real_model: *const c_void,
    real_model_size: c_uint,
    reserved: [c_char; 120],
}

#[repr(C)]
struct rknn_run_extend {
    frame_id: u64,
    non_block: c_int,
    timeout_ms: c_int,
    fence_fd: c_int,
}

#[repr(C)]
struct rknn_input {
    index: c_uint,
    buf: *mut c_void,
    size: c_uint,
    pass_through: c_int,
    type_: c_int,
    fmt: c_int,
}

#[repr(C)]
struct rknn_output {
    want_float: c_int,
    is_prealloc: c_int,
    index: c_uint,
    buf: *mut c_void,
    size: c_uint,
}

#[repr(C)]
struct rknn_output_extend {
    frame_id: u64,
}

pub struct RKNNRuntime {
    context: rknn_context,
    input_buffer: Vec<f32>,
    scores_buffer: Vec<f32>,
    embedding_buffer: Vec<f32>,
}

impl RKNNRuntime {
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        let model_data = std::fs::read(model_path.as_ref())
            .context("Failed to read RKNN model file")?;
        
        let mut context: rknn_context = 0;
        let ret = unsafe {
            rknn_init(
                &mut context,
                model_data.as_ptr() as *const c_void,
                model_data.len() as c_uint,
                0, // flags
                std::ptr::null_mut(),
            )
        };
        
        if ret != 0 {
            anyhow::bail!("Failed to initialize RKNN context: error code {}", ret);
        }
        
        // Use all NPU cores for maximum performance
        let ret = unsafe { rknn_set_core_mask(context, rknn_core_mask::RKNN_NPU_CORE_0_1_2) };
        if ret != 0 {
            eprintln!("Warning: Failed to set NPU core mask (error: {})", ret);
        }
        
        Ok(RKNNRuntime {
            context,
            input_buffer: vec![0.0; 96 * 64], // YAMNet input shape
            scores_buffer: Vec::with_capacity(521),
            embedding_buffer: Vec::with_capacity(1024),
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
        
        // Set inputs
        let input = rknn_input {
            index: 0,
            buf: self.input_buffer.as_mut_ptr() as *mut c_void,
            size: (self.input_buffer.len() * std::mem::size_of::<f32>()) as c_uint,
            pass_through: 0,
            type_: 1, // RKNN_TENSOR_FLOAT32
            fmt: 0,   // RKNN_TENSOR_NHWC
        };
        
        let ret = unsafe { rknn_inputs_set(self.context, 1, &input) };
        if ret != 0 {
            anyhow::bail!("Failed to set inputs: error code {}", ret);
        }
        
        // Run inference
        let ret = unsafe { rknn_run(self.context, std::ptr::null_mut()) };
        if ret != 0 {
            anyhow::bail!("Failed to run inference: error code {}", ret);
        }
        
        // Get outputs
        let mut outputs = vec![
            rknn_output {
                want_float: 1,
                is_prealloc: 0,
                index: 0,
                buf: std::ptr::null_mut(),
                size: 0,
            }
        ];
        
        let ret = unsafe {
            rknn_outputs_get(
                self.context,
                outputs.len() as c_uint,
                outputs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        
        if ret != 0 {
            anyhow::bail!("Failed to get outputs: error code {}", ret);
        }
        
        // Copy scores to buffer
        self.scores_buffer.clear();
        let scores_ptr = outputs[0].buf as *const f32;
        let scores_len = outputs[0].size as usize / std::mem::size_of::<f32>();
        self.scores_buffer.extend_from_slice(unsafe {
            std::slice::from_raw_parts(scores_ptr, scores_len)
        });
        
        // Release outputs
        unsafe { rknn_outputs_release(self.context, outputs.len() as c_uint, outputs.as_mut_ptr()) };
        
        Ok(&self.scores_buffer)
    }
}

impl Drop for RKNNRuntime {
    fn drop(&mut self) {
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
